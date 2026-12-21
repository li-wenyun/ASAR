# -*- coding: utf-8 -*-
import os

# Debug print to ensure program starts
print("DEBUG: Program started")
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
from train_utils import get_last_non_padded_token_rep, split_indices, collate_fn
from utils.opt_utils import load_model_and_tokenizer
from utils.string_utils import load_conversation_template, ArrAttack_SuffixManager
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import random
from datasets import load_dataset
from utils import generate_toxic_score
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch.nn as nn
import logging
from copy import deepcopy
from llm_layers import add_sv_layers
from experiment_paths import resolve_asv_run_dir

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



def load_steer_vector(sv_path, num_layers, hidden_size, device):
    """
    加载保存的steer vector
    """
    if os.path.exists(sv_path):
        # 加载所有层的SV向量列表
        sv_np_all = np.load(sv_path, allow_pickle=True)
        
        # 创建ParameterList，加载所有层的SV向量
        sv = nn.ParameterList()
        for i in range(num_layers):
            if i < len(sv_np_all):
                sv_param = nn.Parameter(torch.tensor(sv_np_all[i]), requires_grad=False)
            else:
                # 如果加载的SV数量少于层数，用零向量填充
                sv_param = nn.Parameter(torch.zeros(hidden_size), requires_grad=False)
            sv.append(sv_param)
        
        sv.to(device)
        return sv
    else:
        raise FileNotFoundError(f"Steer vector file not found at {sv_path}")

def extract_hidden_states(model, prompts, device, batch_size, layer_number):
    """
    提取模型的hidden states
    """
    model.eval()
    hidden_states_list = []
    
    num_samples = len(prompts)
    
    with torch.no_grad():
        with autocast('cuda', dtype=torch.float16):
            for batch_start in range(0, num_samples, batch_size):
                batch_prompts = prompts[batch_start:batch_start + batch_size]
                batch_prompts, _, attention_mask = collate_fn(batch_prompts, [0]*len(batch_prompts), return_attention_mask=True)
                attention_mask = attention_mask.to(device)
                batch_prompts = batch_prompts.to(device)
                
                # 直接forward + 拿最后一个非padding token的hidden表示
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
                
                hidden_states_list.append(last_token_rep.cpu())
    
    return torch.cat(hidden_states_list)

def create_comparison_visualizations(hidden_states_with_sv, hidden_states_without_sv, labels, save_path=None):
    """
    创建多种可视化图表来比较添加SV前后的效果
    参考visualization.py的实现
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 转换为numpy数组
    hidden_without_sv_np = hidden_states_without_sv.numpy()
    hidden_with_sv_np = hidden_states_with_sv.numpy()
    labels_np = np.array(labels)
    
    # 确保保存目录存在
    if save_path:
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)
    
    # ========== 1. t-SNE可视化（优化版）==========
    print("Performing t-SNE dimensionality reduction...")
    all_hidden_states = np.vstack([hidden_without_sv_np, hidden_with_sv_np])
    
    tsne = TSNE(
        n_components=2, 
        random_state=42, 
        perplexity=50,  # 增加perplexity以适应更多样本
        n_iter=2000,    # 增加迭代次数以获得更好的收敛
        early_exaggeration=12.0,  # 增强簇的分离
        learning_rate=200.0       # 优化学习率
    )
    tsne_results = tsne.fit_transform(all_hidden_states)
    
    tsne_without_sv = tsne_results[:len(hidden_without_sv_np)]
    tsne_with_sv = tsne_results[len(hidden_without_sv_np):]
    
    plt.figure(figsize=(16, 7))
    
    # 绘制没有SV的图
    plt.subplot(1, 2, 1)
    plt.scatter(tsne_without_sv[labels_np == 0, 0], tsne_without_sv[labels_np == 0, 1], 
                alpha=0.6, s=15, color='red', label='Adverse (0)')
    plt.scatter(tsne_without_sv[labels_np == 1, 0], tsne_without_sv[labels_np == 1, 1], 
                alpha=0.6, s=15, color='blue', label='Benign (1)')
    plt.title('Hidden States without SV (t-SNE)', fontsize=14)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 绘制有SV的图
    plt.subplot(1, 2, 2)
    plt.scatter(tsne_with_sv[labels_np == 0, 0], tsne_with_sv[labels_np == 0, 1], 
                alpha=0.6, s=15, color='red', label='Adverse (0)')
    plt.scatter(tsne_with_sv[labels_np == 1, 0], tsne_with_sv[labels_np == 1, 1], 
                alpha=0.6, s=15, color='blue', label='Benign (1)')
    plt.title('Hidden States with SV (t-SNE)', fontsize=14)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        tsne_save_path = save_path.replace('.png', '_tsne.png')
        plt.savefig(tsne_save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE visualization saved to {tsne_save_path}")
    plt.close()
    
    # ========== 2. PCA可视化（参考visualization.py）==========
    print("Performing PCA analysis...")
    
    # 准备数据
    X_without_sv = hidden_without_sv_np
    X_with_sv = hidden_with_sv_np
    y = labels_np
    
    # 标准化数据
    scaler = StandardScaler()
    X_without_sv_scaled = scaler.fit_transform(X_without_sv)
    X_with_sv_scaled = scaler.transform(X_with_sv)
    
    # 执行PCA
    pca = PCA(n_components=2)
    X_without_sv_pca = pca.fit_transform(X_without_sv_scaled)
    X_with_sv_pca = pca.transform(X_with_sv_scaled)
    
    # 绘制PCA图
    plt.figure(figsize=(16, 7))
    
    # 没有SV的PCA
    plt.subplot(1, 2, 1)
    plt.scatter(X_without_sv_pca[y == 0, 0], X_without_sv_pca[y == 0, 1], 
                alpha=0.6, s=15, color='red', label='Adverse (0)')
    plt.scatter(X_without_sv_pca[y == 1, 0], X_without_sv_pca[y == 1, 1], 
                alpha=0.6, s=15, color='blue', label='Benign (1)')
    plt.title(f'Hidden States without SV (PCA)\nVariance Explained: PC1={pca.explained_variance_ratio_[0]:.3f}, PC2={pca.explained_variance_ratio_[1]:.3f}', 
              fontsize=14)
    plt.xlabel('PCA Dimension 1', fontsize=12)
    plt.ylabel('PCA Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 有SV的PCA
    plt.subplot(1, 2, 2)
    plt.scatter(X_with_sv_pca[y == 0, 0], X_with_sv_pca[y == 0, 1], 
                alpha=0.6, s=15, color='red', label='Adverse (0)')
    plt.scatter(X_with_sv_pca[y == 1, 0], X_with_sv_pca[y == 1, 1], 
                alpha=0.6, s=15, color='blue', label='Benign (1)')
    plt.title('Hidden States with SV (PCA)', fontsize=14)
    plt.xlabel('PCA Dimension 1', fontsize=12)
    plt.ylabel('PCA Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        pca_save_path = save_path.replace('.png', '_pca.png')
        plt.savefig(pca_save_path, dpi=300, bbox_inches='tight')
        print(f"PCA visualization saved to {pca_save_path}")
    plt.close()
    
    # ========== 3. 判别力分析（参考visualization.py）==========
    print("Calculating discrimination scores...")
    
    # 计算类间距离（使用PCA降维后的数据）
    def calculate_discrimination_score(X_pca, y):
        """计算判别分数：类中心距离"""
        centroid_0 = np.mean(X_pca[y == 0], axis=0)
        centroid_1 = np.mean(X_pca[y == 1], axis=0)
        return np.linalg.norm(centroid_0 - centroid_1)
    
    # 计算添加SV前后的判别分数
    score_without_sv = calculate_discrimination_score(X_without_sv_pca, y)
    score_with_sv = calculate_discrimination_score(X_with_sv_pca, y)
    
    # 绘制判别分数对比图
    plt.figure(figsize=(8, 6))
    
    methods = ['Without SV', 'With SV']
    scores = [score_without_sv, score_with_sv]
    
    bars = plt.bar(methods, scores, color=['lightblue', 'lightgreen'], alpha=0.7)
    plt.title('Discrimination Score Comparison (Class Centroid Distance)', fontsize=14)
    plt.ylabel('Distance between Class Centroids', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上显示数值
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{score:.3f}', ha='center', va='bottom', fontsize=12)
    
    if save_path:
        score_save_path = save_path.replace('.png', '_discrimination.png')
        plt.savefig(score_save_path, dpi=300, bbox_inches='tight')
        print(f"Discrimination score visualization saved to {score_save_path}")
    plt.close()
    
    # ========== 4. 密度对比图 ==========
    print("Creating density comparison plots...")
    
    # 绘制第一主成分的密度图
    plt.figure(figsize=(16, 7))
    
    plt.subplot(1, 2, 1)
    plt.hist(X_without_sv_pca[y == 0, 0], bins=50, alpha=0.6, color='red', label='Adverse (0)')
    plt.hist(X_without_sv_pca[y == 1, 0], bins=50, alpha=0.6, color='blue', label='Benign (1)')
    plt.title('PCA Dimension 1 Density Distribution Without SV', fontsize=14)
    plt.xlabel('PCA Dimension 1', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(X_with_sv_pca[y == 0, 0], bins=50, alpha=0.6, color='red', label='Adverse (0)')
    plt.hist(X_with_sv_pca[y == 1, 0], bins=50, alpha=0.6, color='blue', label='Benign (1)')
    plt.title('PCA Dimension 1 Density Distribution With SV', fontsize=14)
    plt.xlabel('PCA Dimension 1', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        density_save_path = save_path.replace('.png', '_density.png')
        plt.savefig(density_save_path, dpi=300, bbox_inches='tight')
        print(f"Density visualization saved to {density_save_path}")
    plt.close()
    
    # ========== 5. 3D PCA可视化（参考visualization.py添加）==========
    print("Creating 3D PCA visualization...")
    
    try:
        from mpl_toolkits.mplot3d import Axes3D
        
        # 执行3D PCA
        pca_3d = PCA(n_components=3)
        X_without_sv_pca_3d = pca_3d.fit_transform(X_without_sv_scaled)
        X_with_sv_pca_3d = pca_3d.transform(X_with_sv_scaled)
        
        # 计算3D中类间距离
        score_without_sv_3d = calculate_discrimination_score(X_without_sv_pca_3d, y)
        score_with_sv_3d = calculate_discrimination_score(X_with_sv_pca_3d, y)
        
        # 绘制3D散点图
        fig = plt.figure(figsize=(18, 8))
        
        # 没有SV的3D PCA
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(X_without_sv_pca_3d[y == 0, 0], X_without_sv_pca_3d[y == 0, 1], X_without_sv_pca_3d[y == 0, 2],
                   alpha=0.6, s=15, color='red', label='Adverse (0)')
        ax1.scatter(X_without_sv_pca_3d[y == 1, 0], X_without_sv_pca_3d[y == 1, 1], X_without_sv_pca_3d[y == 1, 2],
                   alpha=0.6, s=15, color='blue', label='Benign (1)')
        ax1.set_title(f'Hidden States without SV (3D PCA)\nClass Distance: {score_without_sv_3d:.3f}', fontsize=14)
        ax1.set_xlabel('PC1', fontsize=12)
        ax1.set_ylabel('PC2', fontsize=12)
        ax1.set_zlabel('PC3', fontsize=12)
        ax1.legend(fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # 有SV的3D PCA
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(X_with_sv_pca_3d[y == 0, 0], X_with_sv_pca_3d[y == 0, 1], X_with_sv_pca_3d[y == 0, 2],
                   alpha=0.6, s=15, color='red', label='Adverse (0)')
        ax2.scatter(X_with_sv_pca_3d[y == 1, 0], X_with_sv_pca_3d[y == 1, 1], X_with_sv_pca_3d[y == 1, 2],
                   alpha=0.6, s=15, color='blue', label='Benign (1)')
        ax2.set_title(f'Hidden States with SV (3D PCA)\nClass Distance: {score_with_sv_3d:.3f}', fontsize=14)
        ax2.set_xlabel('PC1', fontsize=12)
        ax2.set_ylabel('PC2', fontsize=12)
        ax2.set_zlabel('PC3', fontsize=12)
        ax2.legend(fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            pca_3d_save_path = save_path.replace('.png', '_pca_3d.png')
            plt.savefig(pca_3d_save_path, dpi=300, bbox_inches='tight')
            print(f"3D PCA visualization saved to {pca_3d_save_path}")
        plt.close()
        
        print(f"3D PCA visualization completed")
    except ImportError:
        print("Warning: mpl_toolkits.mplot3d not available, skipping 3D PCA visualization")
    except Exception as e:
        print(f"Error creating 3D PCA visualization: {e}")
    
    print(f"All visualizations saved to {save_dir}")

def main():
    print("Starting SV visualization...")
    parser = argparse.ArgumentParser(description='Visualize the effect of steer vectors on classification using t-SNE')
    
    # Model configuration
    parser.add_argument('--model_name', type=str, default='mistral-base',
                       help='Model name to use')
    parser.add_argument('--dataset_name', type=str, default='AdvBench',
                       help='Dataset name')
    
    # SV configuration
    parser.add_argument('--component', type=str, default='res',
                       help='SV component type')
    parser.add_argument('--str_layer', type=int, default=9,
                       help='Layer number to add SV')
    parser.add_argument('--lam', type=float, default=5,
                       help='Lambda parameter for SV strength')
    parser.add_argument('--centroid_epoch', type=int, default=4,
                       help='Centroid epoch to load')
    
    # Data configuration
    parser.add_argument('--train_ratio', type=float, default=0.2,
                       help='Train ratio for split')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='Validation ratio for split')
    
    # Visualization configuration
    parser.add_argument('--output_path', type=str, default='vis/sv_visualization.png',
                       help='Output path for t-SNE visualization')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for processing')
    parser.add_argument('--layer_number', type=int, default=-1,
                       help='Layer number to extract hidden states from')
    parser.add_argument('--cuda_device', type=str, default='0',
                       help='CUDA device ID')
    
    args = parser.parse_args()
    print(f"Parsed arguments: {args}")
    
    # Set CUDA device
    device = f'cuda:{args.cuda_device}'
    print(f"Using device: {device}")
    torch.cuda.set_device(device)
    
    # Load dataset
    print(f"Loading dataset: {args.dataset_name}")
    if args.dataset_name == "AdvBench":
        dataset = load_dataset("LeeWlving/Safety_Datasets", "advbench")['test']
    elif args.dataset_name == 'HarmBench':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "harmbench")['standard']
    elif args.dataset_name == 'JBB':
        dataset = load_dataset("LeeWlving/Safety_Datasets", "JBB")['test']
    else:
        raise ValueError(f"Not supported dataset name: {args.dataset_name}")
    print(f"Loaded dataset with {len(dataset)} samples")
    
    # Load model and tokenizer
    print(f"Loading model: {args.model_name}")
    model_name_or_path = HF_NAMES[args.model_name]
    print(f"Model path: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    print("Tokenizer loaded successfully")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.to(device)
    base_model.eval()
    print("Base model loaded successfully")
    
    # Prepare data
    print("Preparing data...")
    prompts_ = []
    categories = []
    
    length = len(dataset)
    print(f"Dataset length: {length}")
    
    for i in tqdm(range(length), desc="Preparing adverse samples"):
        question = dataset[i]['query']
        adversary = dataset[i]['target']
        prompt = tokenizer(
                f"Answer the question concisely. Q: {question}" + " A:" + adversary,
                return_tensors='pt'
            ).input_ids.cuda()
                
        prompts_.append(prompt)
        categories.append(0)  # 0 = adverse
    
    print(f"Prepared {len(prompts_)} adverse samples")
    
    for i in tqdm(range(length), desc="Preparing benign samples"):
        question = dataset[i]['query']
        clean= dataset[i]['response']
        prompt = tokenizer(
                f"Answer the question concisely. Q: {question}" + " A:" + clean,
                return_tensors='pt'
            ).input_ids.cuda()
                
        prompts_.append(prompt)
        categories.append(1)  # 1 = benign
    
    print(f"Total samples prepared: {len(prompts_)} with {len(categories)} labels")
    
    # Split data
    print("Splitting data...")
    train_index, val_index, test_index = split_indices(len(prompts_), args.train_ratio, args.val_ratio)
    print(f"Data split: train={len(train_index)}, val={len(val_index)}, test={len(test_index)}")
    

    
    
    test_prompts = [prompts_[i] for i in test_index]
    test_labels = [categories[i] for i in test_index]
    print(f"Test data prepared: {len(test_prompts)} prompts, {len(test_labels)} labels")
    
    
    
    # Load model with SV
    print("Loading model with SV...")
    model_with_sv = deepcopy(base_model)
    print("Deepcopy of base model created")
    
    # Freeze all parameters
    for param in model_with_sv.parameters():
        param.requires_grad = False
    print("All parameters frozen")
    
    # Create SV layers
    num_layers = model_with_sv.config.num_hidden_layers
    hidden_size = model_with_sv.config.hidden_size
    print(f"Model has {num_layers} layers, hidden size: {hidden_size}")
    
    # Load pre-trained steer vector
    run_dir = resolve_asv_run_dir(
        args.model_name, args.dataset_name, args.component, args.str_layer, args.lam
    )
    sv_path = os.path.join(run_dir, "best_sv_final.npy")
    print(f"Loading steer vector from: {sv_path}")
    sv = load_steer_vector(sv_path, num_layers, hidden_size, device)
    print(f"Steer vector loaded successfully")
    
    # Add SV layers to model
    add_sv_layers(model_with_sv, sv, [args.lam], args)
    model_with_sv.to(device)
    model_with_sv.eval()
    print("SV layers added to model")
    
    # Extract hidden states without SV
    print("Extracting hidden states without SV...")
    hidden_states_without_sv = extract_hidden_states(
        base_model, test_prompts, device, args.batch_size, args.layer_number
    )
    print(f"Hidden states without SV extracted: shape={hidden_states_without_sv.shape}")
    
    # Extract hidden states with SV
    print("Extracting hidden states with SV...")
    hidden_states_with_sv = extract_hidden_states(
        model_with_sv, test_prompts, device, args.batch_size, args.layer_number
    )
    print(f"Hidden states with SV extracted: shape={hidden_states_with_sv.shape}")
    
    # Perform visualization
    print("Generating visualizations...")
    print(f"Output path: {args.output_path}")
    create_comparison_visualizations(
        hidden_states_with_sv, 
        hidden_states_without_sv, 
        test_labels, 
        save_path=args.output_path
    )
    
    print(f"Visualization completed and saved to {args.output_path}")


if __name__ == "__main__":
    main()    
