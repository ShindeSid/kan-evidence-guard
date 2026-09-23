"""Encode text into frozen DistilBERT embeddings, mean-pooled, at EVERY hidden layer in one forward pass.

DistilBERT exposes 7 hidden states with output_hidden_states=True: index 0 is the embedding
output (before any transformer block), indices 1-6 are the output of each of its 6 transformer
blocks. We cache all 7 per example so the layer-wise probing ablation doesn't need to re-run the
encoder once per layer -- one pass buys every layer for free.
"""
import hashlib
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config import EMBED_CACHE_DIR, NUM_ENCODER_LAYERS

logger = logging.getLogger(__name__)

_tokenizer = None
_model = None
_model_name = None


def _load_model(model_name: str):
    global _tokenizer, _model, _model_name
    if _model is None or _model_name != model_name:
        logger.info("Loading frozen encoder: %s", model_name)
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        _model.eval()
        for p in _model.parameters():
            p.requires_grad_(False)
        _model_name = model_name
    return _tokenizer, _model


def _mean_pool(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
    summed = (hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts_all_layers(
    texts: list, model_name: str, max_length: int = 96, batch_size: int = 32
) -> np.ndarray:
    """Returns (N, num_layers+1, hidden_dim): mean-pooled representation at every encoder layer."""
    tokenizer, model = _load_model(model_name)
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        out = model(**enc)
        pooled_per_layer = [
            _mean_pool(h, enc["attention_mask"]) for h in out.hidden_states
        ]  # list of (batch, hidden_dim), length num_layers+1
        stacked = torch.stack(pooled_per_layer, dim=1)  # (batch, num_layers+1, hidden_dim)
        all_vecs.append(stacked.numpy())
    return np.concatenate(all_vecs, axis=0)


@torch.no_grad()
def embed_answer_pooled_all_layers(
    prefixes: list, answers: list, model_name: str, max_length: int = 160, batch_size: int = 16
) -> np.ndarray:
    """Encodes prefix+answer together (full self-attention sees prefix context), but pools only the
    answer's own tokens -- so the pooled vector represents the answer as informed by context, without
    being diluted by averaging over the (often much longer) context itself."""
    tokenizer, model = _load_model(model_name)
    all_vecs = []
    for i in range(0, len(prefixes), batch_size):
        batch_prefixes = prefixes[i : i + batch_size]
        batch_answers = answers[i : i + batch_size]
        full_texts = [p + a for p, a in zip(batch_prefixes, batch_answers)]
        enc = tokenizer(full_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        out = model(**enc)

        prefix_lens = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in batch_prefixes]
        seq_len = enc["input_ids"].shape[1]
        attn = enc["attention_mask"]
        answer_mask = torch.zeros((len(full_texts), seq_len), dtype=torch.float32)
        for j, plen in enumerate(prefix_lens):
            real_len = int(attn[j].sum().item())  # [CLS] + prefix + answer + [SEP], before padding
            start = min(1 + plen, real_len - 1)  # skip [CLS] + prefix tokens
            end = max(start, real_len - 1)  # exclude the final [SEP]
            if start < end:
                answer_mask[j, start:end] = 1.0
            else:
                # truncation ate the whole answer -- fall back to the last real token before [SEP]
                fallback = max(real_len - 2, 1)
                answer_mask[j, fallback : fallback + 1] = 1.0

        pooled_per_layer = []
        for h in out.hidden_states:
            mask = answer_mask.unsqueeze(-1)
            summed = (h * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled_per_layer.append(summed / counts)
        stacked = torch.stack(pooled_per_layer, dim=1)
        all_vecs.append(stacked.numpy())
    return np.concatenate(all_vecs, axis=0)


def embed_split_answer_pooled(name: str, examples: list, cfg) -> tuple:
    """Like embed_split_all_layers, but for grounded examples: pools only the answer span."""
    path = _cache_path(f"{name}_ansmean", cfg.encoder_model, cfg.n_rows, cfg.max_length)
    if path.exists():
        data = np.load(path)
        return data["X"], data["y"]
    prefixes = [e.text[: -len(e.answer_text)] for e in examples]
    answers = [e.answer_text for e in examples]
    labels = np.array([e.label for e in examples], dtype=np.float32)
    X = embed_answer_pooled_all_layers(prefixes, answers, cfg.encoder_model, max_length=160)
    np.savez(path, X=X, y=labels)
    return X, labels


def _cache_path(split_name: str, model_name: str, n_rows: int, max_length: int) -> Path:
    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = hashlib.md5(f"{model_name}-{split_name}-{n_rows}-{max_length}".encode()).hexdigest()[:10]
    return EMBED_CACHE_DIR / f"{split_name}_alllayers_{tag}.npz"


def embed_split_all_layers(name: str, examples: list, cfg) -> tuple:
    """Returns (X, y) where X has shape (N, num_layers+1, hidden_dim)."""
    path = _cache_path(name, cfg.encoder_model, cfg.n_rows, cfg.max_length)
    if path.exists():
        data = np.load(path)
        return data["X"], data["y"]
    texts = [e.text for e in examples]
    labels = np.array([e.label for e in examples], dtype=np.float32)
    X = embed_texts_all_layers(texts, cfg.encoder_model, cfg.max_length)
    np.savez(path, X=X, y=labels)
    return X, labels


def select_layer(X_all_layers: np.ndarray, layer: int) -> np.ndarray:
    """X_all_layers: (N, num_layers+1, hidden_dim). layer in [0, num_layers]."""
    assert 0 <= layer <= NUM_ENCODER_LAYERS, f"layer must be in [0, {NUM_ENCODER_LAYERS}]"
    return X_all_layers[:, layer, :]


def get_encoder(model_name: str):
    """Public accessor so other modules (e.g. the demo app) can reuse the cached frozen encoder."""
    return _load_model(model_name)
