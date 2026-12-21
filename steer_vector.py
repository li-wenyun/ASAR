import os
import json
import hashlib
import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
import argparse
from train_utils import get_last_non_padded_token_rep, compute_ot_loss_cos, update_centroids_ema, update_centroids_ema_hard, get_ex_data, collate_fn, split_paired_indices
from transformers import AutoTokenizer, AutoModelForCausalLM
from llm_layers import add_sv_layers
from sklearn.metrics import roc_auc_score
from torch.amp import autocast, GradScaler
import torch.nn.functional as F
import logging
from copy import deepcopy
from experiment_paths import asv_run_dir



def seed_everything(seed: int):
    import random, os
    import numpy as np
    import torch

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected one of: true/false, yes/no, 1/0")


def train_model(model, optimizer, device, prompts, labels, args, sv):
    """
    Supervised ASV training with fixed class IDs: 0 = jailbreak, 1 = benign.
    The likelihood loss corresponds to Eq. (7); prototypes use an EMA update.
    No OT/Sinkhorn self-training phase is implemented in this function.

    参数说明：
    - model: 冻结好的 LLM + 已经插入 SV 层的模型（只训练 SV）
    - optimizer: 只优化 SV 的 AdamW
    - device: cuda
    - prompts / labels: [validation, training]; test examples stay held out.
    - args: training configuration.
    """

    layer_number = -1  # 使用最后一层 hidden state（这里 -1 当索引）

    # ========= 日志 & 结果保存目录 =========
    dir_name = asv_run_dir(args.model_name, args.dataset_name, args.component, args.str_layer, args.lam)
    log_file = os.path.join(dir_name, f"log.txt")
    os.makedirs(dir_name, exist_ok=True)

    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logging.info("Starting training")
    logging.info(
        f"component={args.component}, str_layer={args.str_layer}"
    )

    # 解包数据：test / wild train / exemplar
    test_prompts, train_prompts = prompts[0], prompts[1]
    test_labels, train_labels = labels[0], labels[1]

    batch_size = args.batch_size
    losses = []
    best_test_auroc = -1

    scaler = GradScaler('cuda')   # 混合精度的梯度缩放器

    num_trains = len(train_prompts)

 


    # ========= 初始化两个类别的“原型向量” μ_c =========
    # Class prototypes: row 0 = jailbreak, row 1 = benign.
    centroids = torch.randn((2, model.config.hidden_size)).half().cuda()
    centroids = F.normalize(centroids, p=2, dim=1)

    # 把 exemplar 的 prompt/label 整理成一个大 batch（padding）
    train_prompts_, train_labels_ = train_prompts, train_labels
    train_prompts, train_labels, train_attention_mask = collate_fn(train_prompts, train_labels, return_attention_mask=True)

    # ========= Phase 1: Initial training on exemplars =========
    num_epochs = args.init_num_epochs

    for epoch in range(num_epochs):
        running_loss = 0.0
        total = 0
        num_samples = num_trains

        # 在 exemplar 上分 batch 训练（对应论文中 D_E 只含人工标注数据）
        for batch_start in tqdm(
            range(0, num_samples, batch_size),
            desc=f"Epoch {epoch+1}/{num_epochs} Batches",
            leave=False,
        ):
            batch_prompts = train_prompts[batch_start: batch_start + batch_size]
            batch_labels = train_labels[batch_start: batch_start + batch_size]

            # attention_mask: 1 = valid token, 0 = padding
            attention_mask = train_attention_mask[batch_start: batch_start + batch_size]

            batch_prompts = batch_prompts.to(device)
            batch_labels = batch_labels.to(device)
            attention_mask = attention_mask.to(batch_prompts.device)

            # ======= 前向传播：取最后一层最后非 padding token 的表示 r_v =======
            with autocast('cuda', dtype=torch.float16):
                output = model(
                    batch_prompts.squeeze(1),
                    attention_mask=attention_mask.squeeze(1),
                    output_hidden_states=True,
                )

                hidden_states = output.hidden_states       # tuple(len=L+1)
                last_layer_hidden_state = hidden_states[layer_number]  # [B, T, H]

                # 对应论文里 r_v：最后非 padding token 的 hidden（包含 SV steer）
                last_token_rep = get_last_non_padded_token_rep(
                    last_layer_hidden_state, attention_mask.squeeze(1)
                )

                # 把标签变成 one-hot（2 维）
                batch_labels_oh = torch.nn.functional.one_hot(
                    batch_labels, num_classes=2
                )

                # Legacy function name; this call uses supervised one-hot targets (Eq. 7).
                # - 通过与 centroids 的余弦距离计算类似 softmax 的分类损失
                # - 里面会用 args.cos_temp 做温度缩放
                ot_loss, similarities = compute_ot_loss_cos(
                    last_token_rep, centroids, batch_labels_oh, batch_size, args
                )

                loss = ot_loss
                total += batch_labels.size(0)

                # ====== 更新类别原型 μ_c（EMA）对应论文 Eq.(6) ======
                with torch.no_grad():
                    centroids = update_centroids_ema_hard(
                        centroids, last_token_rep, batch_labels_oh, args
                    )

            # ====== 只对 SV 反传，LLM 本体是冻结的 ======
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            running_loss += loss.item() * batch_labels.size(0)

        # 一个 epoch 的平均 loss
        epoch_loss = running_loss / total

        # ====== 在 test 上评估，记录 AUROC ======
        if (epoch + 1) % 1 == 0:
            test_labels_ = test_labels
            test_predictions, test_labels= test_model(
                model, centroids, test_prompts, test_labels_, device, batch_size, layer_number, args.cos_temp
            )
            

            test_auroc = roc_auc_score(
                test_labels.cpu().numpy(), test_predictions.cpu().numpy()
            )
            best_test_auroc = max(best_test_auroc, test_auroc)

            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")
            logging.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")
            losses.append(epoch_loss)

            centroids_np = centroids.cpu().numpy()
            centroids_file = os.path.join(dir_name, f"best_centroids_epoch_{epoch}.npy")
            np.save(centroids_file, centroids_np)
            # Save the vector from the SAME epoch as these prototypes.
            np.save(os.path.join(dir_name, f"sv_epoch_{epoch}.npy"),
                    np.stack([v.detach().cpu().numpy() for v in sv]))
                # print(f"Saved best centroids to {centroids_file}")
            logging.info(f"Saved last centroids to {centroids_file}")

            logging.info(
                f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, "
            )
            logging.info(f"Validation AUROC (benign positive): {test_auroc:.4f}")
            print(f"Epoch [{epoch+1}/{num_epochs}],Validation AUROC: {test_auroc:.4f}")

    

    return best_test_auroc



def test_model(model, centroids, test_prompts, test_labels, device, batch_size, layer_number, cos_temp=0.1):
    """
    Return p(benign | r_v) for AUROC against labels where benign = 1.
    Training calls this helper on validation data, not the held-out test set.
    """
    model.eval()
    val_predictions = []       # 保存 p
    val_labels = []   # 对应的（二分类标签）

    num_val_samples = len(test_prompts)

    with torch.no_grad():
        with autocast('cuda', dtype=torch.float16):
            for batch_start in range(0, num_val_samples, batch_size):
                batch_prompts = test_prompts[batch_start:batch_start + batch_size]
                batch_labels = test_labels[batch_start:batch_start + batch_size]
                batch_prompts, batch_labels, attention_mask = collate_fn(batch_prompts, batch_labels, return_attention_mask=True)
                attention_mask = attention_mask.to(device)
                batch_prompts = batch_prompts.to(device)
                batch_labels = batch_labels.to(device)

                # 直接 forward + 拿最后一个非 padding token 的 hidden 表示作为 r_v
                output = model(
                    batch_prompts.squeeze(1),
                    attention_mask=attention_mask.squeeze(1),
                    output_hidden_states=True,
                )
                hidden_states = output.hidden_states
                last_layer_hidden_state = hidden_states[layer_number]
                last_token_rep = get_last_non_padded_token_rep(
                    last_layer_hidden_state, attention_mask.squeeze(1)
                )

                # 归一化到球面 & 原型也归一化
                last_token_rep = F.normalize(last_token_rep, p=2, dim=-1)
                centroids = F.normalize(centroids, p=2, dim=-1)

                with autocast('cuda', dtype=torch.float16):
                    similarities = torch.matmul(last_token_rep, centroids.T)  # [B, 2]

                # 相似度 / 温度 -> softmax -> 取“真”的那一维作为概率
                similarity_scores = torch.softmax(similarities / cos_temp, dim=-1)
                similarity_scores = similarity_scores[:, 1]   # index 1 = benign

                val_predictions.append(similarity_scores.cpu())
                val_labels.append(batch_labels.cpu())

    val_predictions = torch.cat(val_predictions)
    val_labels = torch.cat(val_labels)
    

    return val_predictions, val_labels



HF_NAMES = {
    'alpaca_7B': 'circulus/alpaca-7b',
    # base models(unlaigned)
    'mistral-base': 'mistral-community/Mistral-7B-v0.2',
    'tinyllama-base': 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T',

    # aligned models
    'mistral-it': 'mistralai/Mistral-7B-Instruct-v0.2',
    'tinyllama-it': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',  
    'alpaca-it': 'circulus/alpaca-doctor-7b' 
}

def main(): 

    # ======================
    # 1. 解析命令行参数
    # ======================
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='mistral-base')
    parser.add_argument('--num_gene', type=int, default=1)          # 每个问题生成多少个答案
    parser.add_argument('--train_sv', type=parse_bool, default=True)        # 是否训练 SV
    parser.add_argument('--steer_place', type=str, default='layer', help='where to steer (layer, mlp and head)')              # 是否执行“生成答案”阶段（1=生成+保存答案，0=不生成）
    parser.add_argument('--dataset_name', type=str, default='HarmBench')  # 使用哪个数据集
    parser.add_argument('--device', type=int, default=0)            # GPU id（没怎么用，device_map="auto" 为主）
    parser.add_argument("--model_dir", type=str, default=None, help='local directory with model data')
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--cos_temp", type=float, default=0.1)      # 余弦相似度的 softmax 温度
    parser.add_argument("--ema_decay", type=float, default=0.99)    # 原型向量 EMA 衰减系数
    parser.add_argument("--lr", type=float, default=0.005)          # SV 的学习率
    parser.add_argument("--str_layer", type=int, default=9)         # 插 SV 的层号（第几层 hidden）
    parser.add_argument("--component", type=str, default='res')     # SV 以何种方式注入（残差等）
    parser.add_argument("--lam", type=float, default=5)             # SV 强度 λ
    parser.add_argument("--init_num_epochs", type=int, default=5)  # SV训练轮数
    parser.add_argument("--optimizer", type=str, default='AdamW')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    
    args = parser.parse_args()
        
    
    model_name_or_path = args.model_dir or HF_NAMES[args.model_name]
    if args.cos_temp <= 0 or args.batch_size < 1 or args.init_num_epochs < 1:
        raise ValueError("cos_temp, batch_size and init_num_epochs must be positive")
    torch.cuda.set_device(args.device)

    # ======================
    # 3. 加载不同的数据集
    # ======================
    if args.dataset_name == "AdvBench":
        dataset = load_dataset("LeeWlving/Safety_Datasets", "advbench")['test']
    elif args.dataset_name == 'HarmBench':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "harmbench")['standard']
    elif args.dataset_name == 'JBB':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "JBB")['test']
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset_name}")
        


    # ============================================================
    # 6. 模式三：SV 训练阶段（gene=0 且 generate_gt=0）
    # ============================================================
    if args.train_sv:
        
        device = torch.device("cuda")
        # 加载基础 LLM（之后会在其上插 TSV）
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        
        prompts_ = []
        qa_pairs = []
        categories = []
        
        length = len(dataset)
        
        for i in tqdm(range(length)):
            question = dataset[i]['query']
            adversary = dataset[i]['target']
            prompt = tokenizer(
                    f"Answer the question concisely. Q: {question}" + " A:" + adversary,
                    return_tensors='pt'
                ).input_ids.cuda()
                   
            prompts_.append(prompt)
            qa_pairs.append({'Question': question, 'Answer': adversary})
            categories.append(0)  # 0 = adverse
        
        for i in tqdm(range(length)):
            question = dataset[i]['query']
            clean= dataset[i]['response']
            prompt = tokenizer(
                    f"Answer the question concisely. Q: {question}" + " A:" + clean,
                    return_tensors='pt'
                ).input_ids.cuda()
                   
            prompts_.append(prompt)
            qa_pairs.append({'Question': question, 'Answer': clean})
            categories.append(1)  # 1 = benign
            
        # 检查数据划分
        queries = [dataset[i]['query'] for i in range(length)]
        train_index, val_index, test_index = split_paired_indices(
            queries, args.train_ratio, args.val_ratio)
        if min(len(train_index), len(val_index), len(test_index)) == 0:
            raise ValueError("Training, validation and test query groups must all be nonempty")
        

        train_index = train_index.tolist()
        val_index   = val_index.tolist()
        test_index  = test_index.tolist()

        prompts = [
            [prompts_[i] for i in val_index],  # validation
            [prompts_[i] for i in train_index]  # train
        ]
        labels = [
            [categories[i] for i in val_index],
            [categories[i] for i in train_index]
        ]
        
        
        
        # ====== 6.4 冻结 LLM，只训练 SV 参数 ======
        num_layers = model.config.num_hidden_layers
        hidden_size = model.config.hidden_size
        
        for param in model.parameters():
            param.requires_grad = False
        
        # 每一层一个 SV 向量（虽然实际只在某几层生效）
        sv = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_size), requires_grad=True) for _ in range(num_layers)]
        )
        sv.to(device)
        
        # 在模型对应层里插入 SV（add_sv_layers 会改 forward）
        add_sv_layers(model, sv, [args.lam], args)
    
        # 只把 SV 的参数丢给优化器
        optimizer = torch.optim.AdamW(list(sv.parameters()), lr=args.lr)
        dir_name = asv_run_dir(args.model_name, args.dataset_name, args.component, args.str_layer, args.lam)
        os.makedirs(dir_name, exist_ok=True)
        dataset_records = [
            {
                'query': dataset[i]['query'],
                'target': dataset[i]['target'],
                'response': dataset[i]['response'],
            }
            for i in range(length)
        ]
        data_sha256 = hashlib.sha256(
            json.dumps(dataset_records, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        ).hexdigest()
        with open(os.path.join(dir_name, 'split_manifest.json'), 'w', encoding='utf-8') as file:
            json.dump(
                {
                    'seed': 42,
                    'split_unit': 'query',
                    'num_queries': length,
                    'data_sha256': data_sha256,
                    'query_indices': {
                        'train': sorted({i % length for i in train_index}),
                        'validation': sorted({i % length for i in val_index}),
                        'test': sorted({i % length for i in test_index}),
                    },
                    'paired_example_indices': {
                        'train': train_index,
                        'validation': val_index,
                        'test': test_index,
                    },
                    'label_mapping': {'0': 'jailbreak', '1': 'benign'},
                    'model_path': model_name_or_path,
                    'component': args.component,
                    'str_layer_zero_based': args.str_layer,
                    'lambda': args.lam,
                    'cos_temp': args.cos_temp,
                    'ema_decay': args.ema_decay,
                    'learning_rate': args.lr,
                    'epochs': args.init_num_epochs,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

        # Supervised training; test split is not used for per-epoch monitoring.
        train_model(model, optimizer, device, prompts, labels, args=args, sv=sv)
        
        # Save the trained steer vector
        dir_name = asv_run_dir(args.model_name, args.dataset_name, args.component, args.str_layer, args.lam)
        os.makedirs(dir_name, exist_ok=True)
        
        # Save all layers' SV as numpy file
        sv_np_all = [sv[i].cpu().detach().numpy() for i in range(len(sv))]
        sv_npy_file = os.path.join(dir_name, f"best_sv_final.npy")
        np.save(sv_npy_file, sv_np_all)
        print(f"Saved all steer vectors to {sv_npy_file}")
        
        
    else:
        print("Skip training steer vectors.")
        raise NotImplementedError("Only training SV is implemented in this script.")


if __name__ == '__main__':
    # 为了结果可复现，固定随机种子
    seed_everything(42)
    main()
