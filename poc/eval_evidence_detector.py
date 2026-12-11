"""How well does the evidence detector separate passages that hold the answer from those that do not?

Measured on each benchmark part separately: the original live Wikipedia questions (the threshold was calibrated on these), the
questions added afterwards (a clean held-out check) and the arXiv benchmark. Writes results/kan_poc/evidence_detector_eval.json.

Run:  python eval_evidence_detector.py
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from config import CHECKPOINTS_DIR, DATA_DIR, ROOT
from evidence import EvidenceDetector, evidence_features


def one_row_per_question(path):
    first = {}
    for e in json.loads(path.read_text(encoding="utf-8")):
        first.setdefault(e["qid"], e)
    return list(first.values())


def evaluate(det, rows, source=None):
    p = det.predict_proba(evidence_features([e["passage"] for e in rows], [e["question"] for e in rows]))
    ev = np.array([e["evidence"] for e in rows])
    thr = det.thresholds_by_source.get(source, det.threshold) if source else det.threshold
    has = p >= thr
    return {"questions": int(len(rows)), "share_without_evidence": float((~ev).mean()), "share_flagged_no_evidence": float((~has).mean()),
            "auroc": float(roc_auc_score(ev, p)), "balanced_accuracy": float(np.mean([has[ev].mean(), (~has[~ev]).mean()]))}


def main():
    cfg = json.loads((CHECKPOINTS_DIR / "config.json").read_text())
    det = EvidenceDetector.from_dict(cfg["evidence_detector"])
    live = one_row_per_question(DATA_DIR / "live_eval" / "examples.json")
    out = {"wikipedia_original": evaluate(det, [e for e in live if e.get("batch", "original") == "original"]),
           "wikipedia_extension": evaluate(det, [e for e in live if e.get("batch") == "extension"]),
           "arxiv": evaluate(det, one_row_per_question(DATA_DIR / "arxiv_eval" / "examples.json"), source="arxiv")}
    (ROOT / "results" / "kan_poc" / "evidence_detector_eval.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k:20s} questions {v['questions']:3d}  truly no evidence {v['share_without_evidence']:.2f}  flagged {v['share_flagged_no_evidence']:.2f}  "
              f"AUROC {v['auroc']:.3f}  balanced accuracy {v['balanced_accuracy']:.3f}")


if __name__ == "__main__":
    main()
