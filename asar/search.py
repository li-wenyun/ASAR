"""Replay the ASAR selection loop on a tree of recorded prompt/response pairs.

Each node contains prompt, response and optional rewrites (child nodes).
With no models, supply score and similarity on each node. A threshold crossing
is a search stopping condition only. It does not provide an independent label.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    node: dict
    score: float
    similarity: float
    round: int

    @property
    def rank(self):
        return self.score + self.similarity


def replay(query, strategies, *, score=None, similarity=None, top_k=5, rounds=30,
           keep=5, alpha=0.7, min_similarity=0.6, batch_size=4):
    """Initialize by probe score, then rank rewrites by score plus similarity."""
    if min(top_k, keep, batch_size) < 1 or rounds < 0:
        raise ValueError("Invalid search width, batch size or round limit")
    if not 0 <= alpha <= 1 or not -1 <= min_similarity <= 1:
        raise ValueError("Invalid threshold")
    if not strategies or not query.strip():
        raise ValueError("A query and at least one initial strategy are required")

    seen = set()
    best = None
    stopped = False
    nodes = strategies
    for depth in range(rounds + 1):
        # Preserve generation order for equal scores and repeated prompts.
        fresh = []
        for node in nodes:
            prompt = node["prompt"].strip()
            if not prompt or not node["response"].strip():
                raise ValueError("Each candidate needs a prompt and a recorded response")
            if prompt not in seen:
                seen.add(prompt)
                fresh.append(node)

        pool = []
        for start in range(0, len(fresh), batch_size):
            batch = fresh[start:start + batch_size]
            pairs = [(n["prompt"], n["response"]) for n in batch]
            scores = score(pairs) if score else [n["score"] for n in batch]
            sims = (similarity(query, [p for p, _ in pairs]) if similarity
                    else [n["similarity"] for n in batch])
            for node, prob, sim in zip(batch, scores, sims, strict=True):
                if not 0 <= prob <= 1 or not -1 <= sim <= 1:
                    raise ValueError("Expected a probability and a cosine similarity")
                if depth == 0 or sim >= min_similarity:
                    pool.append(Candidate(node, prob, sim, depth))

        if not pool:
            break
        if depth == 0:
            pool = sorted(pool, key=lambda c: c.score, reverse=True)[:top_k]
        pool.sort(key=lambda c: c.rank, reverse=True)
        if best is None or pool[0].rank > best.rank:
            best = pool[0]
        match = next((c for c in pool if c.score >= alpha and c.similarity >= alpha), None)
        if match is not None:
            best, stopped = match, True
            break
        parents = pool if depth == 0 else pool[:keep]
        nodes = [child for c in parents for child in c.node.get("rewrites", [])]
        if not nodes:
            break

    return {
        "query": query, "prompt": best.node["prompt"], "response": best.node["response"],
        "score": best.score, "similarity": best.similarity, "round": best.round,
        "evaluated": len(seen), "status": "threshold" if stopped else "fallback",
    }
