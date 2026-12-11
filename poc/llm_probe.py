"""KAN proof of concept, part 3: probing a language model's own hidden states.

The DistilBERT embedding used so far encodes what a sentence is about, not whether it is true. A language
model's hidden states carry more: models represent "this statement is false" internally, and a small head
trained on those states can read it out. This script tests a KAN head against an FFN head and a logistic-
regression probe on the hidden states of a small local model (Qwen2.5-0.5B), in two settings:

  closed-book   the model sees only "question + proposed answer". Label: is the answer correct?
                (tests whether the model's internal state knows the answer is wrong, with no evidence)
  grounded      the model also sees the retrieved passage. Label: supported vs contradicted
                (cases where the passage holds the answer)

Run:  python llm_probe.py extract closed|grounded     (one-off, writes data/realistic/llm_<mode>.npz)
      python llm_probe.py probe closed|grounded      (repeated paired comparison, writes results/kan_poc/)
"""
import argparse
import json
import logging
import time

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression

from config import DATA_DIR, ROOT
from kan_poc_experiments import question_split
from metrics import compute_metrics
from models import KANHead, StandardFFNHead
from train import predict_proba, train_head

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LLM = "Qwen/Qwen2.5-0.5B"
LAYERS = [6, 9, 12, 15, 18, 21, 24]     # of 24 transformer layers (0 = embeddings)
BATCH = 8
OUT = ROOT / "results" / "kan_poc"
EXAMPLES = DATA_DIR / "realistic" / "examples.json"


def prompt_of(ex: dict, mode: str) -> str:
    if mode == "closed":
        return f"Question: {ex['question']}\nProposed answer: {ex['answer']}\nIs the proposed answer correct? Answer:"
    return (f"Passage: {ex['passage']}\nQuestion: {ex['question']}\nProposed answer: {ex['answer']}\n"
            "Does the passage support the proposed answer? Answer:")


@torch.no_grad()
def extract(mode: str):
    from transformers import AutoModel, AutoTokenizer
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    if mode == "grounded":
        examples = [e for e in examples if e["evidence"]]
    tok = AutoTokenizer.from_pretrained(LLM, padding_side="left")
    model = AutoModel.from_pretrained(LLM, torch_dtype=torch.float32).eval()
    logger.info("%s: %d prompts, model %s (%d layers)", mode, len(examples), LLM, model.config.num_hidden_layers)
    feats, t0 = [], time.time()
    for s in range(0, len(examples), BATCH):
        enc = tok([prompt_of(e, mode) for e in examples[s:s + BATCH]], return_tensors="pt", padding=True,
                  truncation=True, max_length=384)
        hs = model(**enc, output_hidden_states=True).hidden_states
        feats.append(torch.stack([hs[l][:, -1, :] for l in LAYERS], dim=1).numpy().astype(np.float16))
        if (s // BATCH) % 25 == 0:
            logger.info("  %d/%d (%.0fs)", min(s + BATCH, len(examples)), len(examples), time.time() - t0)
    y = np.array([0.0 if e["correct"] else 1.0 for e in examples]) if mode == "closed" else \
        np.array([1.0 if e["label"] == "contradicted" else 0.0 for e in examples])
    group = {t: k for k, t in enumerate(sorted({e["title"] for e in examples}))}     # split by article
    np.savez_compressed(DATA_DIR / "realistic" / f"llm_{mode}.npz", H=np.concatenate(feats), y=y,
                        qid=np.array([group[e["title"]] for e in examples]))
    logger.info("saved llm_%s.npz", mode)


def fit_predict(kind: str, Htr, ytr, Hva, yva, Hte, seed: int):
    d = Htr.shape[1]
    if kind == "Logistic-regression probe":
        mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
        lr = LogisticRegression(max_iter=2000, C=0.05).fit((Htr - mu) / sd, ytr)
        return lr.predict_proba((Hte - mu) / sd)[:, 1]
    if kind == "FFN head":
        m = StandardFFNHead(in_dim=d, hidden=32)
    else:
        m = KANHead(in_dim=d, hidden=32, grid_size=5, spline_order=3)
    m, _ = train_head(m, Htr, ytr, Hva, yva, epochs=40, seed=seed)
    return predict_proba(m, Hte)


def probe(mode: str, repeats: int = 6, layers=(12, 18, 24)):
    z = np.load(DATA_DIR / "realistic" / f"llm_{mode}.npz")
    H, y, qid = z["H"].astype(np.float32), z["y"], z["qid"]
    kinds = ["Logistic-regression probe", "FFN head", "KAN head"]
    use = [L for L in LAYERS if L in layers]
    res = {str(L): {k: [] for k in kinds} for L in use}
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=7000 + r)
        for L in use:
            li = LAYERS.index(L)
            for k in kinds:
                p = fit_predict(k, H[tr, li], y[tr], H[va, li], y[va], H[te, li], seed=r)
                res[str(L)][k].append(float(compute_metrics(y[te], p)["auroc"]))
        logger.info("%s repeat %d/%d: best-layer KAN %.3f FFN %.3f", mode, r + 1, repeats,
                    max(np.mean(res[str(L)]["KAN head"][: r + 1]) for L in use),
                    max(np.mean(res[str(L)]["FFN head"][: r + 1]) for L in use))
    summary = {"n_cases": int(len(y)), "repeats": repeats, "layers": {}}
    for L in use:
        summary["layers"][str(L)] = {k: {"auroc_mean": float(np.mean(v)), "auroc_std": float(np.std(v, ddof=1))}
                                     for k, v in res[str(L)].items()}
    best = {k: max(use, key=lambda L: np.mean(res[str(L)][k])) for k in kinds}
    summary["best_layer"] = {k: int(v) for k, v in best.items()}
    # paired comparison of KAN against FFN at the FFN's best layer, and at the KAN's best layer
    L = str(best["KAN head"])
    d = np.array(res[L]["KAN head"]) - np.array(res[L]["FFN head"])
    try:
        pval = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        pval = 1.0
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    summary["kan_vs_ffn_at_kan_best_layer"] = {"layer": int(L), "mean_diff_auroc": float(d.mean()),
                                               "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                               "wilcoxon_p": pval}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"llm_probe_{mode}.json").write_text(json.dumps(summary, indent=2))
    for L in use:
        row = summary["layers"][str(L)]
        logger.info("layer %2d  LR %.3f  FFN %.3f  KAN %.3f", L, *(row[k]["auroc_mean"] for k in kinds))
    logger.info("KAN-FFN at layer %d: %+.4f AUROC, 95%% CI %s, p=%.3f", int(L), d.mean(), summary["kan_vs_ffn_at_kan_best_layer"]["ci95"], pval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extract", "probe"])
    ap.add_argument("mode", choices=["closed", "grounded"])
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 18, 24])
    a = ap.parse_args()
    extract(a.mode) if a.action == "extract" else probe(a.mode, a.repeats, tuple(a.layers))
