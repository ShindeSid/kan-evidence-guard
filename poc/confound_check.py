"""Diagnoses whether the classifier is exploiting the answer-length confound in HaluEval QA
(right_answer is a short gold span, hallucinated_answer is a full generated sentence -- a raw
~5x length gap that's trivially learnable on its own), and measures how much real signal
survives once that confound is fully controlled for (see data.row_to_examples_length_controlled).
"""
import json
import logging
import random
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from config import EXPERIMENTS_DIR, Config
from data import build_splits
from encode import embed_split_all_layers, select_layer
from metrics import compute_metrics
from models import KANHead, StandardFFNHead
from train import predict_proba, train_head

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def length_only_baseline(splits) -> dict:
    def feats(examples):
        X = np.array([[len(e.text.split())] for e in examples], dtype=float)
        y = np.array([e.label for e in examples], dtype=float)
        return X, y

    Xtr, ytr = feats(splits["train"])
    Xte, yte = feats(splits["test"])
    clf = LogisticRegression()
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(yte, preds)),
        "f1": float(f1_score(yte, preds)),
        "auroc": float(roc_auc_score(yte, probs)),
    }


def mean_word_counts(splits) -> dict:
    import re
    def counts(examples, label):
        lens = [len(e.text.split("Answer: ")[-1].split()) for e in examples if e.label == label]
        return float(np.mean(lens)), float(np.median(lens))
    train = splits["train"]
    right_mean, right_med = counts(train, 0)
    hall_mean, hall_med = counts(train, 1)
    return {
        "right_answer_mean_words": right_mean, "right_answer_median_words": right_med,
        "hallucinated_answer_mean_words": hall_mean, "hallucinated_answer_median_words": hall_med,
    }


def main():
    cfg = Config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.time()

    logger.info("=== Confound check: does answer length alone predict the label? ===")
    raw_splits = build_splits(n_rows=cfg.n_rows, seed=cfg.seed, length_controlled=False)
    lc_splits = build_splits(n_rows=cfg.n_rows, seed=cfg.seed, length_controlled=True)

    word_counts = mean_word_counts(raw_splits)
    logger.info("Raw word counts: %s", word_counts)

    raw_len_baseline = length_only_baseline(raw_splits)
    lc_len_baseline = length_only_baseline(lc_splits)
    logger.info("Length-only baseline on RAW data: %s", raw_len_baseline)
    logger.info("Length-only baseline on LENGTH-CONTROLLED data: %s", lc_len_baseline)

    logger.info("Training real FFN/KAN heads on length-controlled data (confound removed)...")
    Xtr_all, ytr = embed_split_all_layers("train_lc", lc_splits["train"], cfg)
    Xv_all, yv = embed_split_all_layers("val_lc", lc_splits["val"], cfg)
    Xte_all, yte = embed_split_all_layers("test_lc", lc_splits["test"], cfg)
    Xtr = select_layer(Xtr_all, cfg.layer)
    Xv = select_layer(Xv_all, cfg.layer)
    Xte = select_layer(Xte_all, cfg.layer)

    ffn = StandardFFNHead(hidden=cfg.hidden_dim)
    ffn, _ = train_head(ffn, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)
    kan = KANHead(hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order)
    kan, _ = train_head(kan, Xtr, ytr, Xv, yv, epochs=cfg.epochs, seed=cfg.seed)

    pf = predict_proba(ffn, Xte)
    pk = predict_proba(kan, Xte)
    mf = compute_metrics(yte, pf)
    mk = compute_metrics(yte, pk)
    logger.info("Length-controlled real classifier -- FFN: %s", mf)
    logger.info("Length-controlled real classifier -- KAN: %s", mk)

    # Sanity check: does the length-controlled model generalize to NATURAL (untruncated) full-sentence
    # answers, i.e. what a demo user would actually type? (Spoiler, verified interactively: no -- it
    # collapses to flagging almost everything as hallucinated, because training only ever saw very
    # short truncated snippets. Recorded here so the report can state this plainly.)
    result = {
        "word_counts": word_counts,
        "raw_length_only_baseline": raw_len_baseline,
        "length_controlled_length_only_baseline": lc_len_baseline,
        "length_controlled_ffn": mf,
        "length_controlled_kan": mk,
        "length_controlled_model_generalizes_to_natural_text": False,
        "elapsed_seconds": time.time() - t0,
    }
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    with open(EXPERIMENTS_DIR / "length_confound.json", "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved to experiments/length_confound.json. Elapsed %.1fs", time.time() - t0)
    return result


if __name__ == "__main__":
    main()
