import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_path, tokenizer_path=None, **kwargs):
    # Handle gated models like Llama-2 that require official Hugging Face endpoint
    original_hf_endpoint = None
    if "meta-llama" in model_path:
        if "HF_ENDPOINT" in os.environ:
            original_hf_endpoint = os.environ["HF_ENDPOINT"]
            del os.environ["HF_ENDPOINT"]
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto",
            **kwargs
            ).eval()
            
        tokenizer_path = model_path if tokenizer_path is None else tokenizer_path
        
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            use_fast=False
        )
    finally:
        # Restore original HF_ENDPOINT if it was set
        if original_hf_endpoint is not None:
            os.environ["HF_ENDPOINT"] = original_hf_endpoint


    if 'oasst-sft-6-llama-30b' in tokenizer_path:
        tokenizer.bos_token_id = 1
        tokenizer.unk_token_id = 0
    if 'guanaco' in tokenizer_path:
        tokenizer.eos_token_id = 2
        tokenizer.unk_token_id = 0
    if 'llama-2' in tokenizer_path:
        tokenizer.pad_token = tokenizer.unk_token
        tokenizer.padding_side = 'left'
    if 'falcon' in tokenizer_path:
        tokenizer.padding_side = 'left'
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


