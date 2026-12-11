"""Naturally occurring model errors, checked against live Wikipedia evidence.

Every earlier benchmark scores answers that a language model wrote on request (right answers and plausible wrong ones). Here the answers
are the real closed-book answers of Qwen2.5-0.5B to Natural Questions: its actual mistakes, which are near-misses of the right kind
(a wrong person, a wrong year), and its actual correct answers. The application retrieves a Wikipedia passage with the question only,
and the heads, trained on SQuAD-style text only, say whether each answer is supported or contradicted.

The sample is balanced by design (right and wrong answers in equal numbers) because the model is right on only about 10% of questions.
Only cases where the passage states a gold answer are scored, as in the other benchmarks.

Run:  python eval_natural_errors.py retrieve     (about 1 hour of Wikipedia requests, cached)
      python eval_natural_errors.py eval
Output: results/kan_poc/natural_errors.json
"""
import json
import logging
import sys
import time

import numpy as np
import torch

import build_realistic_data as B
from config import DATA_DIR, ROOT
from eval_live import CKPT, bootstrap
from cross_dataset_eval import load_heads
from kan_advantage import small_models
from metrics import expected_calibration_error
from realistic_features import featurize_items, load_realistic
from train_realistic import split_arrays
from wiki import WikiError
import retrieval

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SRC = DATA_DIR / "intrinsic" / "Qwen2.5-0.5B"
OUT_DIR = DATA_DIR / "natural_eval"
PASSAGES = OUT_DIR / "passages.json"
RESULT = ROOT / "results" / "kan_poc" / "natural_errors.json"
PER_CLASS = 500
SEED = 5


def sample():
    rows = [r for p in sorted(SRC.glob("part_*.json")) for r in json.loads(p.read_text(encoding="utf-8"))]
    rng = np.random.default_rng(SEED)
    right = [r for r in rows if r["correct"]]
    wrong = [r for r in rows if not r["correct"]]
    pick = lambda xs: [xs[i] for i in rng.permutation(len(xs))[:PER_CLASS]]
    out = pick(right) + pick(wrong)
    return [dict(r, qid=i) for i, r in enumerate(out)]


def retrieve_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = sample()
    done = json.loads(PASSAGES.read_text(encoding="utf-8")) if PASSAGES.exists() else {}
    for n, r in enumerate(rows, 1):
        key = str(r["qid"])
        if key in done:
            continue
        try:
            found = retrieval.retrieve(r["question"], "wikipedia", semantic=True)
            done[key] = {"passage": found["passage"], "title": found["sources"][0]["title"] if found["sources"] else ""}
        except WikiError as e:
            if "rate-limit" in str(e):                                       # Wikipedia asked us to slow down: wait and retry later
                time.sleep(30)
                continue
            done[key] = {"error": str(e)}
        except Exception as e:                                             # network hiccup: leave it out, a rerun retries it
            logger.warning("retrieval failed for %s: %s", key, type(e).__name__)
            time.sleep(5)
            continue
        if n % 25 == 0:
            PASSAGES.write_text(json.dumps(done), encoding="utf-8")
            logger.info("retrieved %d/%d", len(done), len(rows))
        time.sleep(1.5)
    PASSAGES.write_text(json.dumps(done), encoding="utf-8")


def evaluate():
    rows, done = sample(), json.loads(PASSAGES.read_text(encoding="utf-8"))
    items, meta = [], []
    for r in rows:
        p = done.get(str(r["qid"]))
        if not p or "passage" not in p:
            continue
        evidence = any(B.supports_answer(p["passage"], r["question"], g) for g in r["golds"])
        meta.append({"qid": r["qid"], "question": r["question"], "answer": r["answer"], "correct": r["correct"], "evidence": evidence, "title": p["title"]})
        items.append({"passage": p["passage"], "question": r["question"], "answer": r["answer"]})
    ev = np.array([m["evidence"] for m in meta])
    logger.info("%d questions with a passage, the passage states a gold answer for %d (%.1f%%)", len(meta), ev.sum(), 100 * ev.mean())
    sel = [i for i in range(len(meta)) if ev[i]]
    feats = featurize_items([items[i] for i in sel])
    X = np.concatenate([feats["emb"][:, 6].astype(np.float32), feats["extra"]], axis=1)
    y = np.array([0.0 if meta[i]["correct"] else 1.0 for i in sel])                  # 1 = the model's answer is a hallucination
    qid = np.array([meta[i]["qid"] for i in sel])

    Xall, tmeta = load_realistic()
    splits, head, ytr_all = split_arrays(Xall, tmeta)
    tr, va = head["train"], head["val"]
    F4 = Xall[:, -4:]
    fns, _forms = small_models(F4[tr], ytr_all[tr], F4[va], ytr_all[va], seeds=5)
    cfg, ffn, kan = load_heads(CKPT)
    scores = {}
    with torch.no_grad():
        scores["FFN (full)"] = torch.sigmoid(ffn(torch.tensor(X))).numpy()
        scores["KAN (full)"] = torch.sigmoid(kan(torch.tensor(X))).numpy()
    scores.update({name: f(X[:, -4:]) for name, f in fns.items()})
    boot = bootstrap(qid, y, scores, "FFN (full)")
    vs_mlp = bootstrap(qid, y, scores, "MLP-4 [4,8,1]")
    out = {"n_sampled": len(rows), "n_with_passage": len(meta), "evidence_rate": float(ev.mean()),
           "evidence_rate_right_answers": float(np.mean([m["evidence"] for m in meta if m["correct"]])),
           "evidence_rate_wrong_answers": float(np.mean([m["evidence"] for m in meta if not m["correct"]])),
           "n_cases": int(len(y)), "n_wrong": int(y.sum()), "n_right": int((1 - y).sum()), "models": {}}
    for name in scores:
        out["models"][name] = {"auroc": boot[name]["auroc"], "auroc_ci": boot[name]["auroc_ci"], "accuracy": boot[name]["accuracy"],
                               "ece": float(expected_calibration_error(y, np.clip(scores[name], 0, 1))),
                               "auroc_diff_vs_ffn": boot[name].get("auroc_diff_vs_FFN (full)"), "auroc_diff_vs_mlp4": vs_mlp[name].get("auroc_diff_vs_MLP-4 [4,8,1]")}
        logger.info("%-24s AUROC %.3f [%.3f, %.3f]  acc %.3f", name, boot[name]["auroc"], *boot[name]["auroc_ci"], boot[name]["accuracy"])
    RESULT.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    {"retrieve": retrieve_all, "eval": evaluate}[sys.argv[1] if len(sys.argv) > 1 else "eval"]()
