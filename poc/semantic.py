"""Semantic (embedding) similarity for retrieval ranking.

Keyword matching misses sentences that answer a question in different words ("passed away" vs "die").
This ranks candidate sentences by cosine similarity between sentence embeddings from a small
pretrained sentence encoder. It is used only to choose which passage to show the classifier; the
hallucination decision itself is still made by the KAN / FFN heads.
"""
from functools import lru_cache

import numpy as np
import torch

SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 64
MAX_LENGTH = 96


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(SEMANTIC_MODEL), AutoModel.from_pretrained(SEMANTIC_MODEL).eval()


@torch.no_grad()
def embed(texts) -> np.ndarray:
    """L2-normalised mean-pooled sentence embeddings, shape (n, dim)."""
    tok, model = _load()
    out = []
    for s in range(0, len(texts), BATCH):
        enc = tok(list(texts[s:s + BATCH]), return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.hidden_size), dtype=np.float32)


def similarities(query: str, sentences) -> np.ndarray:
    """Cosine similarity of the query to each sentence."""
    if not len(sentences):
        return np.zeros(0, dtype=np.float32)
    return embed(list(sentences)) @ embed([query])[0]
