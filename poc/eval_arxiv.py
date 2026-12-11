"""Score the classifier on the arXiv benchmark (build_arxiv_eval.py).

Reports, for retrieval from arXiv with the application's own search:
  * how often the paper a question came from is among the retrieved sources, and how often the retrieved passage states the answer
  * on the cases where the passage does state the answer: AUROC and accuracy of the KAN and FFN heads and of the no-training entailment rule,
    with intervals bootstrapped over questions
  * the evidence detector: how well it separates passages that hold the answer from those that do not, and the three-way verdict accuracy

The heads were trained on Wikipedia-style text only, so this also measures transfer to a different domain (technical abstracts).

Run:  python eval_arxiv.py        (after build_arxiv_eval.py all)
"""
import json
import logging

import numpy as np
import torch

from config import DATA_DIR, ROOT
from cross_dataset_eval import load_heads
from eval_live import CKPT, bootstrap
from evidence import EvidenceDetector, evidence_features
from kan_tools import scaled_to_prob
from realistic_features import featurize_items

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SRC = DATA_DIR / "arxiv_eval"
OUT = ROOT / "results" / "kan_poc" / "arxiv_eval.json"
CODE = {"supported": 0, "contradicted": 1, "unverifiable": 2}


def load_features():
    meta = json.loads((SRC / "examples.json").read_text(encoding="utf-8"))
    path = SRC / "features.npz"
    if not path.exists() or len(np.load(path)["extra"]) != len(meta):
        np.savez_compressed(path, **featurize_items(meta))
    z = np.load(path)
    return np.concatenate([z["emb"][:, 6].astype(np.float32), z["extra"]], axis=1), meta


def main():
    X, meta = load_features()
    cfg, ffn, kan = load_heads(CKPT)
    qid = np.array([m["qid"] for m in meta])
    ev = np.array([m["evidence"] for m in meta])
    hit = np.array([m["source_hit"] for m in meta])
    y = np.array([1.0 if m["label"] == "contradicted" else 0.0 for m in meta])
    first = {q: i for i, q in reversed(list(enumerate(qid)))}          # one row per question
    rows = np.array(sorted(first.values()))
    cats = sorted({m["category"] for m in meta})
    res = {"n_questions": int(len(rows)), "n_categories": len(cats), "n_examples": len(meta),
           "source_hit_rate": float(hit[rows].mean()), "evidence_rate": float(ev[rows].mean()),
           "evidence_rate_when_source_found": float(ev[rows][hit[rows]].mean()) if hit[rows].any() else None,
           "evidence_rate_when_source_missed": float(ev[rows][~hit[rows]].mean()) if (~hit[rows]).any() else None,
           "by_category": {c: {"questions": int(sum(meta[i]["category"] == c for i in rows)),
                               "source_found": float(np.mean([hit[i] for i in rows if meta[i]["category"] == c])),
                               "answer_in_passage": float(np.mean([ev[i] for i in rows if meta[i]["category"] == c]))} for c in cats}}

    with torch.no_grad():
        scores = {"FFN (full)": torch.sigmoid(ffn(torch.tensor(X))).numpy(), "KAN (full)": torch.sigmoid(kan(torch.tensor(X))).numpy(),
                  "NLI rule": 1.0 - scaled_to_prob(X[:, -2])}
    res["n_evidence_cases"] = int(ev.sum())
    if ev.sum() >= 20 and len(np.unique(y[ev])) == 2:
        res["supported_vs_contradicted"] = bootstrap(qid[ev], y[ev], {m: s[ev] for m, s in scores.items()}, "FFN (full)")
        res["kan_auroc"] = res["supported_vs_contradicted"]["KAN (full)"]["auroc"]

    det = EvidenceDetector.from_dict(cfg["evidence_detector"])
    has_ev = det.has_evidence(evidence_features([m["passage"] for m in meta], [m["question"] for m in meta]), source="arxiv")
    truth = np.array([CODE[m["label"]] for m in meta])
    res["three_way_accuracy"] = {n: float((np.where(~has_ev, 2, (scores[n] >= 0.5).astype(int)) == truth).mean()) for n in scores}
    # With the Wikipedia threshold instead (a single threshold for every source): the share of passages that hold the answer differs.
    has_default = det.has_evidence(evidence_features([m["passage"] for m in meta], [m["question"] for m in meta]))
    res["three_way_accuracy_wikipedia_threshold"] = {n: float((np.where(~has_default, 2, (scores[n] >= 0.5).astype(int)) == truth).mean()) for n in scores}
    res["thresholds"] = {"arxiv": det.thresholds_by_source.get("arxiv"), "wikipedia": det.threshold}
    if ev.any() and (~ev).any():
        res["evidence_detector"] = {"balanced_accuracy": float(np.mean([has_ev[ev].mean(), (~has_ev[~ev]).mean()])),
                                    "flags_no_evidence": float((~has_ev).mean()), "truly_no_evidence": float((~ev).mean())}
    OUT.write_text(json.dumps(res, indent=2))
    logger.info("%d questions across %d fields: correct paper among sources for %.1f%%, passage states the answer for %.1f%%",
                res["n_questions"], res["n_categories"], 100 * res["source_hit_rate"], 100 * res["evidence_rate"])
    for m, r in res.get("supported_vs_contradicted", {}).items():
        logger.info("%-12s AUROC %.3f [%.3f, %.3f]  acc %.3f  (n=%d evidence cases)", m, r["auroc"], *r["auroc_ci"], r["accuracy"], res["n_evidence_cases"])
    logger.info("3-way accuracy: %s", {k: round(v, 3) for k, v in res["three_way_accuracy"].items()})
    logger.info("evidence detector: %s", res.get("evidence_detector"))


if __name__ == "__main__":
    main()
