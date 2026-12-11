"""Calibrate the evidence detector's threshold for live retrieval.

train_realistic.py fits the threshold on training data, where the passage holds the answer for 58% of questions.
In live retrieval of detailed questions it holds the answer far less often (about 22% in the live benchmark), so
the same threshold under-abstains. The fix is a prior correction: choose the threshold at which the share of answers
flagged "no evidence" equals the true share of such answers in live retrieval. (Picking the threshold that maximises
accuracy was tried and is unstable: it moves by several points between halves of the data.) The rule is checked by
setting the threshold on one half of the ARTICLES and scoring the other half, both ways.

Writes results/kan_poc/evidence_calibration.json and updates the threshold in checkpoints_realistic/config.json
(the original, training-time threshold is kept alongside it).

Run:  python calibrate_evidence.py [wikipedia | arxiv]
"""
import json
import logging

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from cross_dataset_eval import load_heads
from eval_live import CKPT, live_features
from evidence import EvidenceDetector, evidence_features
from config import ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRID = np.linspace(0.2, 0.95, 76)
CODE = {"supported": 0, "contradicted": 1, "unverifiable": 2}


def three_way_accuracy(p_evidence, p_wrong, truth, threshold):
    pred = np.where(p_evidence < threshold, 2, (p_wrong >= 0.5).astype(int))
    return float((pred == truth).mean())


def tune(p_evidence, p_wrong, truth):
    """Prior-matched threshold: the quantile of P(evidence) equal to the true share of unverifiable cases."""
    return float(np.quantile(p_evidence, float((truth == CODE["unverifiable"]).mean())))


def cross_tuned(p_evidence, p_wrong, truth, groups, original, seeds=20):
    """Tune on half the groups, score on the other half (both ways), repeated over random halvings."""
    out = []
    uniq = np.array(sorted(set(groups)))
    for s in range(seeds):
        rng = np.random.default_rng(s)
        rng.shuffle(uniq)
        half = set(uniq[: len(uniq) // 2])
        a = np.array([g in half for g in groups])
        for tune_on, test_on in ((a, ~a), (~a, a)):
            t = tune(p_evidence[tune_on], p_wrong[tune_on], truth[tune_on])
            out.append({"threshold": t,
                        "tuned": three_way_accuracy(p_evidence[test_on], p_wrong[test_on], truth[test_on], t),
                        "original": three_way_accuracy(p_evidence[test_on], p_wrong[test_on], truth[test_on], original)})
    return out


def calibration_data(source: str):
    """(features, examples, groups) for the benchmark of the given retrieval source. For Wikipedia only the ORIGINAL live questions
    are used: the added questions stay a clean held-out test, untouched by any threshold."""
    if source == "wikipedia":
        X, meta = live_features()
        keep = np.array([m.get("batch", "original") == "original" for m in meta])
        return X[keep], [m for m, k in zip(meta, keep) if k], "title"
    from eval_arxiv import load_features
    X, meta = load_features()
    return X, meta, "category"        # hold out whole research fields, the most conservative grouping


def main(source: str = "wikipedia"):
    X, meta, group_key = calibration_data(source)
    cfg, _ffn, kan = load_heads(CKPT)
    det = EvidenceDetector.from_dict(cfg["evidence_detector"])
    p_ev = det.predict_proba(evidence_features([m["passage"] for m in meta], [m["question"] for m in meta]))
    with torch.no_grad():
        p_wrong = torch.sigmoid(kan(torch.tensor(X))).numpy()
    truth = np.array([CODE[m["label"]] for m in meta])
    groups = np.array([m[group_key] for m in meta])
    original = cfg["evidence_detector"].get("threshold_trained", cfg["evidence_detector"]["threshold"])

    cv = cross_tuned(p_ev, p_wrong, truth, groups, original)
    final = tune(p_ev, p_wrong, truth)
    result = {
        "source": source, "n_questions": int(len({m["qid"] for m in meta})), "grouped_by": group_key,
        "share_without_evidence": float((truth == CODE["unverifiable"]).mean()),
        "training_time_threshold": original, "calibrated_threshold": final,
        "cross_validated": {"mean_tuned_threshold": float(np.mean([c["threshold"] for c in cv])),
                            "sd_tuned_threshold": float(np.std([c["threshold"] for c in cv])),
                            "held_out_three_way_accuracy_tuned": float(np.mean([c["tuned"] for c in cv])),
                            "held_out_three_way_accuracy_original": float(np.mean([c["original"] for c in cv])),
                            "n_splits": len(cv)},
        "all_three_way_accuracy_at_final": three_way_accuracy(p_ev, p_wrong, truth, final),
    }
    name = "evidence_calibration.json" if source == "wikipedia" else f"evidence_calibration_{source}.json"
    if source == "wikipedia":
        result["live_calibrated_threshold"] = final          # name used by the report
    (ROOT / "results" / "kan_poc" / name).write_text(json.dumps(result, indent=2))

    cfg_path = CKPT / "config.json"
    full = json.loads(cfg_path.read_text())
    det_cfg = full["evidence_detector"]
    det_cfg.setdefault("threshold_trained", original)
    if source == "wikipedia":
        det_cfg["threshold"] = final
        det_cfg["threshold_source"] = "calibrated on the live Wikipedia benchmark (build_live_eval.py)"
    else:       # the share of passages that hold the answer differs by source, so each source gets its own threshold
        det_cfg.setdefault("thresholds_by_source", {})[source] = final
    cfg_path.write_text(json.dumps(full, indent=2))
    cvr = result["cross_validated"]
    logger.info("[%s] threshold %.2f (training) -> %.2f (calibrated)", source, original, final)
    logger.info("held-out 3-way accuracy over %d splits by %s: %.3f with the calibrated rule vs %.3f with the training threshold",
                cvr["n_splits"], group_key, cvr["held_out_three_way_accuracy_tuned"], cvr["held_out_three_way_accuracy_original"])
    logger.info("tuned threshold across splits: %.2f +/- %.2f", cvr["mean_tuned_threshold"], cvr["sd_tuned_threshold"])


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "wikipedia")
