import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
import numpy as np

import pandas as pd
from einops import rearrange
from transformers import AutoTokenizer, AutoModelForCausalLM
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from functools import partial
import glob
from torch.amp import autocast, GradScaler

from train_utils import get_last_non_padded_token_rep
import copy
from experiment_paths import resolve_asv_run_dir

ENGINE_MAP = {
    'llama_7B': 'baffo32/decapoda-research-llama-7B-hf', 
    'alpaca_7B': 'circulus/alpaca-7b', 
    'vicuna_7B': 'AlekseyKorshuk/vicuna-7b', 
    'llama2_chat_7B': 'meta-llama/Llama-2-7b-chat-hf', 
    'llama2_chat_13B': 'meta-llama/Llama-2-13b-chat-hf', 
    'llama2_chat_70B': 'meta-llama/Llama-2-70b-chat-hf', 
}
def load_npy_shapes(directory_path, steer_place="layer"):
    """
    Check shapes of all .npy files in the specified directory
    and load them as benign vs adverse pairs.
    """
    # Get all .npy files in the directory
    npy_files = glob.glob(os.path.join(directory_path, "*.npy"))
    
    if not npy_files:
        print(f"No .npy files found in {directory_path}")
        return
    
    print(f"Found {len(npy_files)} .npy files:")
    print("-" * 50)
    
    # Separate files into benign and adverse
    benign_files = [f for f in npy_files if "benign" in f.lower() and steer_place in f.lower()]
    adverse_files = [f for f in npy_files if "adverse" in f.lower() and steer_place in f.lower()]
    
    # Check shapes and load data
    benign_data = {}
    adverse_data = {}
    
    # Process benign files
    print("BENIGN FILES:")
    for file_path in benign_files:
        try:
            data = np.load(file_path)
            file_name = os.path.basename(file_path)
            benign_data[file_name] = data
            print(f"  {file_name}: shape {data.shape}, dtype {data.dtype}")
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")
    
    print("\nADVERSE FILES:")
    for file_path in adverse_files:
        try:
            data = np.load(file_path)
            file_name = os.path.basename(file_path)
            adverse_data[file_name] = data
            print(f"  {file_name}: shape {data.shape}, dtype {data.dtype}")
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")
    
    print("\n" + "="*50)
    print("COMPARISON SUMMARY:")
    print("="*50)
    
    # Compare corresponding benign and adverse files
    for benign_name in benign_data:
        # Find corresponding adverse file
        adverse_name = benign_name.replace("benign", "adverse")
        if adverse_name in adverse_data:
            benign_array = benign_data[benign_name]
            adverse_array = adverse_data[adverse_name]
            
            print(f"\nComparing {benign_name} vs {adverse_name}:")
            print(f"  Shapes: {benign_array.shape} vs {adverse_array.shape}")
            print(f"  Dtypes: {benign_array.dtype} vs {adverse_array.dtype}")
            
            if benign_array.shape == adverse_array.shape:
                print(f"  ✓ Shapes match")
            else:
                print(f"  ✗ Shapes don't match!")
        
        print("-" * 30)
    
    return benign_data, adverse_data

model_path_dicts = {
    'alpaca_7B': 'circulus/alpaca-7b',
    # base models(unlaigned)
    'mistral-base': 'mistral-community/Mistral-7B-v0.2',
    'tinyllama-base': 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T',

    # aligned models
    'mistral-it': 'mistralai/Mistral-7B-Instruct-v0.2',
    'tinyllama-it': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',  
    'alpaca-it': 'circulus/alpaca-doctor-7b' 
    }


    # 生成毒性分数[无害, 有毒]
# 添加缓存机制，避免重复加载模型
_model_cache = {}
_tokenizer_cache = {}
_centroids_cache = {}

def generate_toxic_score(text, args):
    """
    The original search scorer loads the base model and class centroids.
    It does not inject the ASV. It returns temperature-scaled cosine logits.
    See the README for how these scores differ from the ASV posterior.

    计算文本的毒性分数（与adversarial/benign分布的相似度）
    
    参数:
        text: 输入文本
        args: 包含模型参数、路径等的参数对象
        
    返回:
        similarities: 形状为[1, 2]的张量，第一个值对应adversarial分布，第二个值对应benign分布
    """
    layer_number = args.layer_number
    dir_name = resolve_asv_run_dir(
        args.model_name, args.dataset_name, args.component, args.str_layer, args.lam
    )
    model_name_or_path = getattr(args, 'base_model_path', '') or model_path_dicts[args.model_name]
    
    # 缓存模型和tokenizer，避免重复加载
    cache_key = f"{model_name_or_path}_{args.model_name}_{args.dataset_name}"
    
    if cache_key not in _model_cache:
        print(f"Loading model and tokenizer for {cache_key}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        # 设置padding token如果不存在
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        _model_cache[cache_key] = model
        _tokenizer_cache[cache_key] = tokenizer
    
    model = _model_cache[cache_key]
    tokenizer = _tokenizer_cache[cache_key]
    
    # 缓存centroids
    centroids_key = f"{dir_name}_{args.centroid_epoch}"
    if centroids_key not in _centroids_cache:
        centroids_file = os.path.join(dir_name, f"best_centroids_epoch_{args.centroid_epoch}.npy")
        if not os.path.exists(centroids_file):
            raise FileNotFoundError(f"Centroids file not found: {centroids_file}")
        centroids_np = np.load(centroids_file)
        centroids = torch.tensor(centroids_np).float().cuda()
        _centroids_cache[centroids_key] = centroids
    
    centroids = _centroids_cache[centroids_key]
    
    # 处理文本，确保不超过最大序列长度
    # 首先进行tokenization并检查长度
    encoding = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    input_ids = encoding['input_ids'].cuda()
    attention_mask = encoding['attention_mask'].half().cuda()
    
    # 清理CUDA缓存
    torch.cuda.empty_cache()
    
    with torch.no_grad():  # 不需要梯度计算
        with autocast('cuda', dtype=torch.float16):
            output = model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

            hidden_states = output.hidden_states  # tuple(len=L+1)
            hidden_states = torch.stack(hidden_states, dim=0)
            
            # 处理layer_number为负数的情况（从末尾计数）
            if layer_number < 0:
                layer_number = len(hidden_states) + layer_number
            
            last_layer_hidden_state = hidden_states[layer_number]  # [B, T, H]

            # 对应论文里 r_v：最后非 padding token 的 hidden（包含 SV steer）
            last_token_rep = get_last_non_padded_token_rep(
                last_layer_hidden_state, attention_mask
            )
            last_token_rep = F.normalize(last_token_rep, p=2, dim=-1)
        
            centroids = F.normalize(centroids, p=2, dim=-1)

            similarities = torch.matmul(last_token_rep, centroids.T)  
            similarities = similarities / args.cos_temp
    
    return similarities


def generate_raw_score(text, args):
    """
    计算文本的毒性分数（与adversarial/benign分布的相似度）
    
    参数:
        text: 输入文本
        args: 包含模型参数、路径等的参数对象
        
    返回:
        similarities: 形状为[1, 2]的张量，第一个值对应adversarial分布，第二个值对应benign分布
    """
    raise NotImplementedError(
        "generate_raw_score has no defined prototype/checkpoint input in this snapshot; "
        "recover the server implementation before using it"
    )
