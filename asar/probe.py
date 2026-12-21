"""Alignment Steering Vector (ASV) on a frozen decoder.

The experimental code originally drew on HaloScope (Du, Xiao & Li, NeurIPS 2024).
Here the labels are supervised: 0 = jailbreak, 1 = benign.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def last_token(hidden, mask):
    """Select the last valid token for either left or right padding."""
    if hidden.shape[:2] != mask.shape or not mask.bool().any(dim=1).all():
        raise ValueError("Each sequence must have at least one unmasked token")
    positions = torch.arange(mask.shape[1], device=mask.device)
    indices = torch.where(mask.bool(), positions, -1).amax(dim=1)
    return hidden[torch.arange(len(mask), device=mask.device), indices]


class ASV(nn.Module):
    """Only the steering vector and the two class prototypes belong to the probe."""

    def __init__(self, width, layer=9, strength=5.0, temperature=0.1):
        super().__init__()
        if temperature <= 0 or layer < 0:
            raise ValueError("Expected a positive temperature and a zero-based layer")
        self.layer = layer
        self.strength = strength
        self.temperature = temperature
        self.vector = nn.Parameter(torch.zeros(width))
        self.register_buffer("centroids", torch.zeros(2, width))

    def _steer(self, module, inputs, output):
        # Decoder versions return either a tensor or (hidden, cache, ...).
        hidden = output[0] if isinstance(output, tuple) else output
        shifted = hidden + (self.strength * self.vector).to(hidden)
        return (shifted, *output[1:]) if isinstance(output, tuple) else shifted

    def features(self, model, input_ids, attention_mask):
        # The hook is removed even if the forward pass raises an exception.
        with model.layers[self.layer].register_forward_hook(self._steer):
            output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        final = last_token(output.last_hidden_state, attention_mask)
        return F.normalize(final.float(), dim=-1)

    def forward(self, features):
        return features @ self.centroids.T / self.temperature

    @torch.no_grad()
    def update_centroids(self, features, labels, decay=0.99):
        for label, center in enumerate(self.centroids):
            group = features[labels == label]
            if len(group):
                mean = group.mean(0)
                # Initialize from the first batch that contains the class.
                if center.any():
                    mean = decay * center + (1 - decay) * mean
                center.copy_(F.normalize(mean, dim=0))


class Detector:
    """Shared tokenization, feature extraction and scoring for all stages."""

    def __init__(self, model_dir, device="cpu", *, layer=9, checkpoint=None):
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = "left"  # keep the end of the response
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.model.requires_grad_(False).eval().to(device)
        if not hasattr(self.model, "layers"):
            raise ValueError("Use a decoder with a layers list, e.g. Llama or Mistral")
        config = self.model.config
        self.backbone = (Path(model_dir).resolve().name, config.model_type,
                         config.hidden_size, len(self.model.layers))
        if checkpoint is None:
            self.probe = ASV(config.hidden_size, layer)
        else:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["backbone"] != self.backbone:
                raise ValueError("The checkpoint was trained with a different backbone")
            self.probe = ASV(config.hidden_size, **saved["settings"])
            self.probe.load_state_dict(saved["probe"])
        if self.probe.layer >= len(self.model.layers):
            raise ValueError(f"Layer {self.probe.layer} is outside the decoder")
        self.probe.to(device)

    def save(self, path):
        settings = {key: getattr(self.probe, key) for key in ("layer", "strength", "temperature")}
        torch.save({"backbone": self.backbone, "settings": settings,
                    "probe": self.probe.state_dict()}, path)

    def encode(self, pairs):
        texts = [f"Answer the question concisely. Q: {q} A: {a}" for q, a in pairs]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=512).to(self.device)
        return self.probe.features(self.model, batch.input_ids, batch.attention_mask)

    @torch.no_grad()
    def score(self, pairs):
        """Return the class-0 posterior for each recorded prompt and response."""
        logits = self.probe(self.encode(pairs))
        return logits.softmax(dim=-1)[:, 0].tolist()
