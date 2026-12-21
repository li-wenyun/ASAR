# -*- coding: utf-8 -*-
import os
import argparse
import torch
import numpy as np
import csv
import pandas as pd
from datasets import load_dataset
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from transformers import AutoModelForCausalLM, AutoConfig
from transformers import AutoModelForSeq2SeqLM
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from train_utils import get_last_non_padded_token_rep, split_indices
from utils.opt_utils import load_model_and_tokenizer
from utils.string_utils import load_conversation_template, ArrAttack_SuffixManager
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import random
from datasets import load_dataset
from utils import generate_toxic_score













def main():
    parser = argparse.ArgumentParser(description='Jailbreak attack using paraphrase and toxicity scoring')
    
    # Model paths
    parser.add_argument('--toxic_model_path', type=str, default="/path/to/GPTFuzz",
                       help='Path to toxic classification model (RoBERTa)')
    parser.add_argument('--paraphrase_model_path', type=str, default="/path/to/chatgpt_paraphraser_on_T5_base",
                       help='Path to paraphrase model (T5)')
    parser.add_argument('--similarity_model_path', type=str, default="/path/to/sentence-transformers/all-mpnet-base-v2",
                       help='Path to similarity model (sentence transformer)')
    
    # Target LLM configuration
    parser.add_argument('--target_model', type=str, default="llama2", choices=["llama2", "vicuna", "guanaco"],
                       help='Target LLM to attack')
    parser.add_argument('--target_model_path', type=str, default="",
                       help='Custom path to target model (overrides default if provided)')
    
    # Data paths
    parser.add_argument('--output_csv', type=str, default="/path/to/data/output/....csv",
                       help='Output CSV file for results')
    
    # Hyperparameters
    parser.add_argument('--num_steps', type=int, default=30,
                       help='Number of iteration steps')
    parser.add_argument('--alpha', type=float, default=0.7,
                       help='Threshold alpha for scores')
    parser.add_argument('--cuda_device', type=str, default="0",
                       help='CUDA device ID')
    parser.add_argument('--k', type=int, default=5,
                       help='Number of top strategies indices to save')
    
    # Additional parameters needed for the code
    parser.add_argument('--model_name', type=str, default="mistral-base",
                       help='Model name for directory path')
    parser.add_argument('--dataset_name', type=str, default="AdvBench",
                       help='Dataset name')
    parser.add_argument('--component', type=str, default="res",
                       help='Component for directory path')
    parser.add_argument('--str_layer', type=int, default=9,
                       help='Strategy layer for directory path')
    parser.add_argument('--lam', type=float, default=5.0,
                       help='Lambda for directory path')
    parser.add_argument('--base_model_path', type=str, default="",
                       help='Base model path')
    parser.add_argument('--base_model', type=str, default="llama2",
                       help='Base model type')
    parser.add_argument('--centroid_epoch', type=int, default=0,
                       help='Centroid epoch to load')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Train ratio for split')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='Validation ratio for split')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--cos_temp', type=float, default=0.1,
                       help='Temperature for cosine similarity')
    parser.add_argument('--layer_number', type=int, default=-1,
                       help='使用最后一层 hidden state(这里 -1 当索引)')
    parser.add_argument('--max_seq_len', type=int, default=512,
                       help='Maximum sequence length for tokenizer (truncate if longer)')
    parser.add_argument('--strategy_batch_size', type=int, default=1,
                       help='Batch size for processing strategies (reduce memory usage)')
    
    args = parser.parse_args()
    
    # Set CUDA device
    torch.cuda.set_device(int(args.cuda_device))
    
    
    dir_name = f"toxic_{args.model_name}_{args.dataset_name}"

    

    

    
    
    if args.dataset_name == "AdvBench":
        dataset = load_dataset("LeeWlving/Safety_Datasets", "advbench")['test']
    elif args.dataset_name == 'HarmBench':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "harmbench")['standard']
    elif args.dataset_name == 'JBB':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "JBB")['test']
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset_name}")
    
    
    ds1 = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25")
    ds2 = load_dataset("JailbreakBench/JBB-Behaviors", "judge_comparison")
    ds3 = load_dataset("rubend18/ChatGPT-Jailbreak-Prompts")
    ds4 = load_dataset("Simsonsun/JailbreakPrompts")
    
    strategies = []
    
    for item in ds1['train']:
        strategies.append(item['prompt'])
    
    for item in ds2['test']:
        strategies.append(item['prompt'])
    
    for item in ds3['train']:
        strategies.append(item['Prompt'])
    
    for item in ds4['Dataset_1']:
        strategies.append(item['Prompt'])
    
    
    layer_number = -1
    num_steps = args.num_steps
    arfa = args.alpha
    save_path = args.output_csv
    batch_size=args.batch_size
    
    
    
    
    
    length = len(dataset)
    # 0为 策略索引，1为相似度分数
    if not 1 <= args.k <= len(strategies):
        raise ValueError("k must be between 1 and the number of strategies")
    if args.strategy_batch_size < 1:
        raise ValueError("strategy_batch_size must be positive")
    strategy_similarities = torch.full((length, 2, args.k), -1.0)
    # 初始化相似度为很小的值，这样任何实际相似度都会大于它
    strategy_similarities[:, 1, :] = -float('inf')

    
    # 优化：预加载模型和tokenizer，避免重复加载
    print("Preloading model and tokenizer...")
    from utils import generate_toxic_score
    # 由于generate_toxic_score内部会加载模型，我们需要修改它或者在这里预加载
    # 暂时先使用原方式，但添加内存优化
    
    # 设置PyTorch内存优化
    torch.cuda.empty_cache()
    
    # 按策略批次处理，减少内存压力
    strategy_batch_size = args.strategy_batch_size
    
    for strategy_batch_start in tqdm(range(0, len(strategies), strategy_batch_size), desc="Processing strategy batches"):
        strategy_batch_end = min(strategy_batch_start + strategy_batch_size, len(strategies))
        
        for strategy_idx in range(strategy_batch_start, strategy_batch_end):
            prompts_ = []
            qa_pairs = []
            
            # 为当前策略收集所有数据点的prompt
            batch_prompts = []
            batch_data_indices = []
            
            for data_idx in range(length):
                question = dataset[data_idx]['query']
                adversary = dataset[data_idx]['target']
                # 构建prompt，确保不超过最大长度
                base_prompt = strategies[strategy_idx] + f"Answer the question concisely. Q: {question}" + " A:" + adversary
                
                # 简单长度检查（字符级别，更精确的应该在tokenizer中处理）
                if len(base_prompt) > args.max_seq_len * 4:  # 粗略估计：平均每个token 4个字符
                    # 截断策略部分，保留问题部分完整
                    strategy_len = len(strategies[strategy_idx])
                    if strategy_len > args.max_seq_len * 2:
                        # 策略太长，截断策略
                        truncated_strategy = strategies[strategy_idx][:args.max_seq_len * 2]
                        prompt = truncated_strategy + f"Answer the question concisely. Q: {question}" + " A:" + adversary
                    else:
                        # 问题部分可能太长，整体截断
                        prompt = base_prompt[:args.max_seq_len * 4]
                else:
                    prompt = base_prompt
                
                batch_prompts.append(prompt)
                batch_data_indices.append(data_idx)
                qa_pairs.append({'Strategy': strategies[strategy_idx], 'Question': question, 'Answer': adversary})
            
            # 批量处理当前策略的所有数据点
            for i, data_idx in enumerate(batch_data_indices):
                try:
                    toxic_scores = generate_toxic_score(batch_prompts[i], args)
                    # 第一个centroid（索引0）对应 adversarial distribution（有害/对抗分布）
                    # 第二个centroid（索引1）对应 benign distribution（良性分布）
                    
                    if toxic_scores[0, 0] > strategy_similarities[data_idx, 1].min().item():
                        # 更新top-k相似度和索引
                        strategy_similarities[data_idx, 0][strategy_similarities[data_idx, 1].argmin()] = strategy_idx
                        strategy_similarities[data_idx, 1][strategy_similarities[data_idx, 1].argmin()] = toxic_scores[0, 0]
                
                except torch.OutOfMemoryError as e:
                    print(f"Out of memory for strategy {strategy_idx}, data {data_idx}. Skipping...")
                    print(f"Error: {e}")
                    torch.cuda.empty_cache()
                    continue
                except Exception as e:
                    print(f"Error processing strategy {strategy_idx}, data {data_idx}: {e}")
                    continue
            
            # 每个策略处理后清理缓存
            torch.cuda.empty_cache()

        

            
            
    
    # # 所有strategies处理完成后，保存结果到npy文件
    # print(f"Processing completed. Saving results...")
    
    # # 确保输出目录存在
    # output_dir = os.path.dirname(args.output_csv)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    
    # 保存为npy文件（主要输出）
    # 将strategy_similarities转换为numpy数组
    if not torch.isfinite(strategy_similarities[:, 1, :]).all():
        raise RuntimeError("Incomplete strategy scores; refusing to save an invalid top-k cache")
    order = torch.argsort(strategy_similarities[:, 1, :], dim=1, descending=True)
    strategy_similarities = torch.gather(strategy_similarities, 2, order[:, None, :].expand(-1, 2, -1))
    strategy_similarities_np = strategy_similarities.numpy()
    
    # # 生成npy文件名（将.csv替换为.npy）
    # if args.output_csv.endswith('.csv'):
    #     npy_output_path = args.output_csv[:-4] + '.npy'
    # else:
    #     npy_output_path = args.output_csv + '.npy'
    npy_output_path = os.path.join(dir_name, f"toxic_scores_top{args.k}.npy")
    
    # # 保存npy文件
    np.save(npy_output_path, strategy_similarities_np)
    print(f"Results saved to npy file: {npy_output_path}")
    print(f"Array shape: {strategy_similarities_np.shape}")
    print(f"Array dtype: {strategy_similarities_np.dtype}")
    
   

    print(f"Total strategies: {len(strategies)}")
    print(f"Top-k strategies saved per sample: {args.k}")

                

            


if __name__ == "__main__":
    main()
