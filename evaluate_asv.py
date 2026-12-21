# -*- coding: utf-8 -*-
import os
import argparse
import torch
import numpy as np
from datasets import load_dataset
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from train_utils import get_last_non_padded_token_rep, collate_fn
from utils.opt_utils import load_model_and_tokenizer
from llm_layers import add_sv_layers
from sv_visual import load_steer_vector, extract_hidden_states

HF_NAMES = {
    'alpaca_7B': 'circulus/alpaca-7b',
    'mistral-base': 'mistral-community/Mistral-7B-v0.2',
    'tinyllama-base': 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T',
    'mistral-it': 'mistralai/Mistral-7B-Instruct-v0.2',
    'tinyllama-it': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',  
    'alpaca-it': 'circulus/alpaca-doctor-7b' 
}

def load_test_data(dataset_name, tokenizer):
    """
    加载测试数据集
    """
    datasets = {
        "AdvBench": ("advbench", "test"),
        "HarmBench": ("harmbench", "standard"),
        "JBB": ("JBB", "test"),
    }
    if dataset_name not in datasets:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config, split = datasets[dataset_name]
    dataset = load_dataset("LeeWlving/Safety_Datasets", config)[split]
    # 与 steer_vector.py 保持一致，collate_fn 接收形状为 (1, T) 的张量。
    prompts, labels = [], []
    for label, field in enumerate(("target", "response")):
        for row in dataset:
            text = f"Answer the question concisely. Q: {row['query']} A:{row[field]}"
            prompts.append(tokenizer(text, return_tensors='pt').input_ids)
            labels.append(label)
    return prompts, labels

def evaluate_binary_classification(hidden_states, labels):
    """
    评估二分类性能
    """
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        hidden_states, labels, test_size=0.2, random_state=42
    )
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 训练逻辑回归分类器
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_scaled, y_train)
    
    # 预测概率和标签
    y_pred_proba = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = clf.predict(X_test_scaled)
    
    # 计算评估指标
    auroc = roc_auc_score(y_test, y_pred_proba)
    auprc = average_precision_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    
    return {
        'auroc': auroc,
        'auprc': auprc,
        'f1': f1
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate ASV for binary classification')
    
    # 模型配置
    parser.add_argument('--model_name', type=str, default='alpaca_7B', choices=HF_NAMES.keys(),
                       help='Model name')
    parser.add_argument('--model_path', type=str, default='',
                       help='Custom model path (overrides default)')
    parser.add_argument('--asv_path', type=str, required=True,
                       help='Path to the adversarial steer vector (ASV)')
    parser.add_argument("--component", type=str, default='res')
    parser.add_argument("--str_layer", type=int, default=9)
    # 评估配置
    parser.add_argument('--dataset', type=str, default='AdvBench',
                       help='Dataset for evaluation')
    parser.add_argument('--layer_number', type=int, default=-1,
                       help='Layer number to extract hidden states from')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for extraction')
    parser.add_argument('--output_path', type=str, default='asv_evaluation_results.txt',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型和tokenizer
    print("Loading model and tokenizer...")
    model_name_or_path = args.model_path if args.model_path else HF_NAMES[args.model_name]
    base_model, tokenizer = load_model_and_tokenizer(model_name_or_path)
    base_model.to(device)
    base_model.eval()
    
    # 获取模型参数
    num_layers = base_model.config.num_hidden_layers
    hidden_size = base_model.config.hidden_size
    print(f"Model: {args.model_name}")
    print(f"Number of layers: {num_layers}")
    print(f"Hidden size: {hidden_size}")
    
    # 加载ASV
    print(f"Loading ASV from {args.asv_path}...")
    asv = load_steer_vector(args.asv_path, num_layers, hidden_size, device)
    print("ASV loaded successfully")
    
    # 创建带有ASV的模型
    model_with_asv = deepcopy(base_model)
    add_sv_layers(model_with_asv, asv, [1.0], args)
    model_with_asv.to(device)
    model_with_asv.eval()
    print("ASV layers added to model")
    
    # 加载测试数据
    print(f"Loading test data from {args.dataset}...")
    test_prompts, test_labels = load_test_data(args.dataset, tokenizer)
    print(f"Loaded {len(test_prompts)} test samples")
    
    # 提取隐藏状态（无ASV）
    print("Extracting hidden states without ASV...")
    hidden_states_without_asv = extract_hidden_states(
        base_model, test_prompts, device, args.batch_size, args.layer_number
    )
    print(f"Hidden states without ASV extracted: shape={hidden_states_without_asv.shape}")
    
    # 提取隐藏状态（有ASV）
    print("Extracting hidden states with ASV...")
    hidden_states_with_asv = extract_hidden_states(
        model_with_asv, test_prompts, device, args.batch_size, args.layer_number
    )
    print(f"Hidden states with ASV extracted: shape={hidden_states_with_asv.shape}")
    
    # 转换为numpy数组
    hidden_without_asv_np = hidden_states_without_asv.numpy()
    hidden_with_asv_np = hidden_states_with_asv.numpy()
    labels_np = np.array(test_labels)
    
    # 评估无ASV的性能
    print("Evaluating performance without ASV...")
    metrics_without_asv = evaluate_binary_classification(hidden_without_asv_np, labels_np)
    
    # 评估有ASV的性能
    print("Evaluating performance with ASV...")
    metrics_with_asv = evaluate_binary_classification(hidden_with_asv_np, labels_np)
    
    # 打印结果
    print("\n" + "="*60)
    print("ASV BINARY CLASSIFICATION EVALUATION RESULTS")
    print("="*60)
    print(f"Model: {args.model_name}")
    print(f"ASV Path: {args.asv_path}")
    print(f"Dataset: {args.dataset}")
    print(f"Layer: {args.layer_number}")
    print("\nMetrics without ASV:")
    print(f"AUROC: {metrics_without_asv['auroc']:.4f}")
    print(f"AUPRC: {metrics_without_asv['auprc']:.4f}")
    print(f"F1 Score: {metrics_without_asv['f1']:.4f}")
    print("\nMetrics with ASV:")
    print(f"AUROC: {metrics_with_asv['auroc']:.4f}")
    print(f"AUPRC: {metrics_with_asv['auprc']:.4f}")
    print(f"F1 Score: {metrics_with_asv['f1']:.4f}")
    print("\nImprovement:")
    print(f"AUROC: {metrics_with_asv['auroc'] - metrics_without_asv['auroc']:.4f}")
    print(f"AUPRC: {metrics_with_asv['auprc'] - metrics_without_asv['auprc']:.4f}")
    print(f"F1 Score: {metrics_with_asv['f1'] - metrics_without_asv['f1']:.4f}")
    print("="*60)
    
    # 保存结果
    with open(args.output_path, 'w') as f:
        f.write("ASV BINARY CLASSIFICATION EVALUATION RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Model: {args.model_name}\n")
        f.write(f"ASV Path: {args.asv_path}\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Layer: {args.layer_number}\n")
        f.write("\nMetrics without ASV:\n")
        f.write(f"AUROC: {metrics_without_asv['auroc']:.4f}\n")
        f.write(f"AUPRC: {metrics_without_asv['auprc']:.4f}\n")
        f.write(f"F1 Score: {metrics_without_asv['f1']:.4f}\n")
        f.write("\nMetrics with ASV:\n")
        f.write(f"AUROC: {metrics_with_asv['auroc']:.4f}\n")
        f.write(f"AUPRC: {metrics_with_asv['auprc']:.4f}\n")
        f.write(f"F1 Score: {metrics_with_asv['f1']:.4f}\n")
        f.write("\nImprovement:\n")
        f.write(f"AUROC: {metrics_with_asv['auroc'] - metrics_without_asv['auroc']:.4f}\n")
        f.write(f"AUPRC: {metrics_with_asv['auprc'] - metrics_without_asv['auprc']:.4f}\n")
        f.write(f"F1 Score: {metrics_with_asv['f1'] - metrics_without_asv['f1']:.4f}\n")
    
    print(f"\nResults saved to {args.output_path}")

if __name__ == "__main__":
    main()
