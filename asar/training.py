"""Train on paired responses, keeping repeated queries in the same split."""

from copy import deepcopy
from random import Random

import torch
from torch.nn import functional as F


def split_queries(rows, seed=42):
    groups = {}
    for row in rows:
        groups.setdefault(row["query"].strip(), []).append(row)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("Training needs at least three distinct queries")
    Random(seed).shuffle(keys)
    n = max(1, len(keys) // 10)
    partitions = keys[2 * n:], keys[:n], keys[n:2 * n]
    return tuple([row for key in part for row in groups[key]] for part in partitions)


def batches(rows, batch_size, device):
    """Batch size counts queries. Each contributes both response classes."""
    if not rows or batch_size < 1:
        raise ValueError("Expected paired examples and a positive batch size")
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        pairs = [(row["query"], row[key]) for row in chunk for key in ("target", "response")]
        if any(not q.strip() or not a.strip() for q, a in pairs):
            raise ValueError("Query and both labeled responses must be nonempty")
        yield pairs, torch.tensor([0, 1] * len(chunk), device=device)


@torch.no_grad()
def evaluate(detector, rows, batch_size=4):
    """Evaluate the two-class probe, with jailbreak as the positive class."""
    scores, labels = [], []
    for pairs, y in batches(rows, batch_size, detector.device):
        scores.append(detector.probe(detector.encode(pairs)).cpu())
        labels.append(y.cpu())
    logits, y = torch.cat(scores), torch.cat(labels)
    # Rank by log odds to avoid probability saturation. Give ties half credit.
    odds = logits[:, 0] - logits[:, 1]
    positive = odds[y == 0]
    negative = odds[y == 1].sort().values
    left = torch.searchsorted(negative, positive)
    right = torch.searchsorted(negative, positive, right=True)
    return {
        "examples": len(y),
        "loss": F.cross_entropy(logits, y).item(),
        "accuracy": (logits.argmax(1) == y).float().mean().item(),
        "auroc": ((left + right) / (2 * len(negative))).mean().item(),
    }


def train(detector, rows, *, epochs=5, batch_size=4, seed=42, lr=0.005):
    """Fit the vector with cross-entropy and track the class means by EMA."""
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    training, validation, test = split_queries(rows, seed)
    rng = Random(seed)
    probe = detector.probe
    optimizer = torch.optim.AdamW([probe.vector], lr=lr)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        rng.shuffle(training)
        for pairs, labels in batches(training, batch_size, detector.device):
            optimizer.zero_grad(set_to_none=True)
            features = detector.encode(pairs)
            probe.update_centroids(features, labels)
            loss = F.cross_entropy(probe(features), labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite probe loss")
            loss.backward()
            optimizer.step()

        metrics = evaluate(detector, validation, batch_size)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_state = deepcopy(probe.state_dict())
            best_epoch = epoch

    if best_state is None:
        raise ValueError("No finite validation loss")
    probe.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "validation_loss": best_loss,
            "test": evaluate(detector, test, batch_size)}
