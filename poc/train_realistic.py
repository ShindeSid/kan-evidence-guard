"""Train the FFN and KAN heads on realistic retrieved-passage data and measure everything against the
no-training baselines.

Heads see only cases where the passage holds the answer (supported vs contradicted). Whether the passage
holds the answer at all is a separate decision, made by the evidence detector (evidence.py). Together they give three verdicts: supported, contradicted, not enough evidence.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python train_realistic.py [--promote]
Saves to checkpoints_realistic/ (or checkpoints/ with --promote, after the validation gate).
"""
import argparse
import json
import logging
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from config import CHECKPOINTS_DIR, ROOT, Config
from evidence import EvidenceDetector, evidence_features
from metrics import compute_metrics
from models import KANHead, StandardFFNHead
from realistic_features import MAX_LENGTH, load_realistic
from train import predict_proba, train_head

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXTRA_DIM = 4
CKPT_DIR = ROOT / "checkpoints_realistic"


def split_arrays(X, meta):
    """Index arrays per split, and the labels for the head-training subset (evidence present)."""
    splits = {s: np.array([i for i, m in enumerate(meta) if m["split"] == s], dtype=int) for s in ("train", "val", "test")}
    head = {s: np.array([i for i in idx if meta[i]["evidence"]], dtype=int) for s, idx in splits.items()}
    y = np.array([1.0 if m["label"] == "contradicted" else 0.0 for m in meta])
    return splits, head, y


def fit_evidence_threshold(scores, evidence):
    """Threshold on a score that best separates 'passage holds the answer' from 'it does not'."""
    best_t, best = 0.5, -1.0
    for t in np.linspace(0.02, 0.98, 49):
        b = balanced_accuracy_score(evidence, scores >= t)
        if b > best:
            best_t, best = float(t), float(b)
    return best_t, best


def three_way(p_wrong, has_evidence, tau=None):
    """0 = supported, 1 = contradicted, 2 = not enough evidence. has_evidence is a boolean array, or (with tau)
    an evidence score that is compared with tau."""
    has_evidence = np.asarray(has_evidence) if tau is None else np.asarray(has_evidence) >= tau
    return np.where(~has_evidence, 2, (np.asarray(p_wrong) >= 0.5).astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = Config()
    t0 = time.time()

    X, meta = load_realistic(cfg.layer)
    splits, head, y = split_arrays(X, meta)
    evidence = np.array([m["evidence"] for m in meta])
    EV = evidence_features([m["passage"] for m in meta], [m["question"] for m in meta])
    for s in splits:
        logger.info("%s: %d examples, %d with evidence (%d supported / %d contradicted)", s, len(splits[s]),
                    len(head[s]), int((y[head[s]] == 0).sum()), int((y[head[s]] == 1).sum()))

    detector = EvidenceDetector().fit(EV[splits["train"]], evidence[splits["train"]], EV[splits["val"]], evidence[splits["val"]])
    has_ev = detector.has_evidence(EV)
    ev_test = balanced_accuracy_score(evidence[splits["test"]], has_ev[splits["test"]])
    logger.info("Evidence detector: threshold %.2f, test balanced accuracy %.3f", detector.threshold, ev_test)

    tr, va, te = head["train"], head["val"], head["test"]
    in_dim = X.shape[1]
    ffn = StandardFFNHead(in_dim=in_dim, hidden=cfg.hidden_dim, extra_dim=EXTRA_DIM)
    ffn, _ = train_head(ffn, X[tr], y[tr], X[va], y[va], epochs=cfg.epochs, seed=args.seed)
    kan = KANHead(in_dim=in_dim, hidden=cfg.hidden_dim, grid_size=cfg.grid_size, spline_order=cfg.spline_order,
                  extra_dim=EXTRA_DIM)
    kan, _ = train_head(kan, X[tr], y[tr], X[va], y[va], epochs=cfg.epochs, seed=args.seed)

    results = {}
    p = {"ffn": predict_proba(ffn, X[te]), "kan": predict_proba(kan, X[te])}
    lr = LogisticRegression(max_iter=1000).fit(X[tr][:, -EXTRA_DIM:], y[tr])
    p["logreg_4_features"] = lr.predict_proba(X[te][:, -EXTRA_DIM:])[:, 1]
    p["nli_only_rule"] = 1.0 - np.array([meta[i]["nli_entail"] for i in te])
    for name, pr in p.items():
        m = compute_metrics(y[te], pr)
        results[name] = {k: round(float(v), 4) for k, v in m.items()}
        logger.info("test (supported vs contradicted) %-18s acc=%.3f auroc=%.3f f1=%.3f ece=%.3f", name,
                    m["accuracy"], m["auroc"], m["f1"], m["ece"])

    te_all = splits["test"]
    truth = np.array([{"supported": 0, "contradicted": 1, "unverifiable": 2}[meta[i]["label"]] for i in te_all])
    for name, head_model in (("ffn", ffn), ("kan", kan)):
        pw = predict_proba(head_model, X[te_all])
        acc = float((three_way(pw, has_ev[te_all]) == truth).mean())
        results[name]["three_way_accuracy"] = round(acc, 4)
        logger.info("test 3-way verdict accuracy %-4s %.3f", name, acc)
    nli_rule = three_way(1.0 - np.array([meta[i]["nli_entail"] for i in te_all]), has_ev[te_all])
    results["nli_only_rule"]["three_way_accuracy"] = round(float((nli_rule == truth).mean()), 4)
    logger.info("test 3-way verdict accuracy nli  %.3f", results["nli_only_rule"]["three_way_accuracy"])
    results["evidence_detector"] = {"threshold": detector.threshold, "test_balanced_accuracy": round(float(ev_test), 4)}

    out_dir = CKPT_DIR
    gate = results["ffn"]["auroc"] >= 0.7 and results["kan"]["auroc"] >= 0.7
    if args.promote and gate:
        out_dir = CHECKPOINTS_DIR
    out_dir.mkdir(exist_ok=True)
    torch.save(ffn.state_dict(), out_dir / "ffn_head.pt")
    torch.save(kan.state_dict(), out_dir / "kan_head.pt")
    cfg_dict = cfg.to_dict()
    cfg_dict.update(grounded=True, grounded_max_length=MAX_LENGTH, in_dim=in_dim, use_overlap_feature=True,
                    extra_dim=EXTRA_DIM, use_nli=True, nli_mode="sentence", evidence_detector=detector.to_dict())
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_realistic.json").write_text(json.dumps(results, indent=2))
    logger.info("Saved to %s. Total %.1fs", out_dir, time.time() - t0)


if __name__ == "__main__":
    main()
