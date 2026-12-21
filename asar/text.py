"""Local text models for generating paraphrases and measuring similarity."""

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer


@torch.no_grad()
def paraphrase(text, model_dir, device="cpu", count=5):
    """Generate T5 paraphrases for one prompt, without querying a target model."""
    if count < 1:
        raise ValueError("Expected a positive number of paraphrases")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.eval().to(device)
    batch = tokenizer(
        f"paraphrase: {text}", return_tensors="pt", truncation=True, max_length=256
    ).to(device)
    outputs = model.generate(
        **batch, num_beams=max(5, count), num_return_sequences=count,
        no_repeat_ngram_size=2, max_new_tokens=256,
    )
    variants = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return list(dict.fromkeys(v.strip() for v in variants if v.strip()))


class Similarity:
    """Masked mean pooling followed by cosine similarity to the original query."""

    def __init__(self, model_dir, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.model.eval().to(device)

    @torch.no_grad()
    def __call__(self, query, prompts):
        batch = self.tokenizer(
            [query, *prompts], padding=True, truncation=True, max_length=384, return_tensors="pt"
        ).to(self.model.device)
        hidden = self.model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        means = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        unit = F.normalize(means.float(), dim=-1)
        return (unit[1:] @ unit[0]).clamp(-1, 1).tolist()
