"""External evaluation of the grounded classifier on HaluEval QA.

The grounded classifier was trained only on the hand-written fact set in diverse_data.py. HaluEval QA
is a different distribution: multi-hop HotpotQA passages (the `knowledge` field), real questions, and
answers written by people and a language model. None of it was seen in training, so it measures how
well the classifier transfers.

HaluEval has a known length confound (right answers are short spans, hallucinated answers are full
sentences), so results are reported three ways: all rows, rows where the two answers have similar
length, and a length-only baseline for reference. The length-matched number is the honest one.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python cross_dataset_eval.py [--n 1500] [--seed 7]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from config import CHECKPOINTS_DIR, RESULTS_DIR
from data import scaled_overlap_feature, scaled_sentence_overlap_feature
from download_data import load_rows
from encode import embed_answer_pooled_all_layers, select_layer
from models import KANHead, StandardFFNHead
from nli import nli_features

BATCH = 32


def load_heads(ckpt_dir=CHECKPOINTS_DIR):
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    ffn = StandardFFNHead(in_dim=cfg["in_dim"], hidden=cfg["hidden_dim"], extra_dim=cfg["extra_dim"])
    ffn.load_state_dict(torch.load(ckpt_dir / "ffn_head.pt", map_location="cpu"))
    kan = KANHead(in_dim=cfg["in_dim"], hidden=cfg["hidden_dim"], grid_size=cfg["grid_size"],
                  spline_order=cfg["spline_order"], extra_dim=cfg["extra_dim"])
    kan.load_state_dict(torch.load(ckpt_dir / "kan_head.pt", map_location="cpu"))
    return cfg, ffn.eval(), kan.eval()


def build_items(rows):
    """Two items per row: the right answer (label 0) and the hallucinated answer (label 1)."""
    items = []
    for i, r in enumerate(rows):
        for ans, label in ((r["right_answer"], 0), (r["hallucinated_answer"], 1)):
            items.append({"row": i, "context": r["knowledge"], "question": r["question"], "answer": ans, "label": label})
    return items


def featurize(items, cfg):
    parts = []
    for s in range(0, len(items), BATCH):
        chunk = items[s:s + BATCH]
        prefixes = [f"Context: {c['context']}\nQuestion: {c['question']}\nAnswer: " for c in chunk]
        X_all = embed_answer_pooled_all_layers(prefixes, [c["answer"] for c in chunk], cfg["encoder_model"],
                                               max_length=cfg["grounded_max_length"])
        emb = select_layer(X_all, cfg["layer"])
        ov = np.array([[scaled_overlap_feature(c["context"], c["answer"]),
                        scaled_sentence_overlap_feature(c["context"], c["question"], c["answer"])] for c in chunk])
        cols = [emb, ov]
        if cfg.get("use_nli"):
            cols.append(nli_features([c["context"] for c in chunk], [c["question"] for c in chunk],
                                     [c["answer"] for c in chunk], cfg.get("nli_mode", "passage")))
        parts.append(np.concatenate(cols, axis=1))
    return torch.tensor(np.concatenate(parts), dtype=torch.float32)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"n": int(len(y)), "auroc": float(roc_auc_score(y, p)), "acc": float(accuracy_score(y, p >= 0.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500, help="number of HaluEval rows to sample")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ckpt-dir", default=str(CHECKPOINTS_DIR), help="checkpoint folder to evaluate")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. nli")
    args = ap.parse_args()

    cfg, ffn, kan = load_heads(Path(args.ckpt_dir))
    rows = load_rows()
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.n]
    items = build_items(rows)
    print(f"Scoring {len(items)} items from {len(rows)} HaluEval rows...")

    X = featurize(items, cfg)
    with torch.no_grad():
        p_ffn = torch.sigmoid(ffn(X)).numpy()
        p_kan = torch.sigmoid(kan(X)).numpy()
    y = np.array([it["label"] for it in items])
    words = np.array([len(it["answer"].split()) for it in items])

    # Rows whose two answers are within 3 words of each other: length cannot separate them.
    row_ids = np.array([it["row"] for it in items])
    matched_rows = {i for i in range(len(rows))
                    if abs(words[row_ids == i][0] - words[row_ids == i][1]) <= 3}
    mask = np.array([r in matched_rows for r in row_ids])

    # Length-only baseline, fit on one half of the rows and scored on the other.
    half = row_ids < len(rows) // 2
    lr = LogisticRegression().fit(words[half].reshape(-1, 1), y[half])
    len_auc = roc_auc_score(y[~half], lr.predict_proba(words[~half].reshape(-1, 1))[:, 1])

    report = {
        "rows": len(rows), "items": len(items), "length_matched_rows": len(matched_rows),
        "length_only_auroc": float(len_auc),
        "all": {"ffn": metrics(y, p_ffn), "kan": metrics(y, p_kan)},
        "length_matched": ({"ffn": metrics(y[mask], p_ffn[mask]), "kan": metrics(y[mask], p_kan[mask])}
                           if len(matched_rows) >= 20 else None),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (f"cross_dataset_eval_{args.tag}.json" if args.tag else "cross_dataset_eval.json")
    out.write_text(json.dumps(report, indent=2))

    print(f"\nLength-only baseline AUROC (words in answer): {len_auc:.4f}")
    for name in ("all", "length_matched"):
        if report[name] is None:
            print(f"{name}: too few rows")
            continue
        for head in ("ffn", "kan"):
            m = report[name][head]
            print(f"{name:15s} {head.upper():4s} n={m['n']:5d}  AUROC={m['auroc']:.4f}  acc={m['acc']:.4f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
