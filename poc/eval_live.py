"""Score every model on the live benchmark (build_live_eval.py): questions from unseen articles, passages fetched
live from Wikipedia by the app's own retrieval, answers from Gemini.

Models: the saved FFN and KAN heads (checkpoints_realistic), a KAN / MLP / logistic regression / spline GAM /
gradient boosting on the four named features (retrained here on the same training data, several seeds), and the
no-training NLI rule. Uncertainty comes from a bootstrap over QUESTIONS (all answers to one question stay
together), and differences between models are paired on the same resamples.

Run:  python eval_live.py        (after build_live_eval.py all)
"""
import json
import logging

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from config import CHECKPOINTS_DIR, DATA_DIR, ROOT
from evidence import EvidenceDetector, evidence_features
from kan_poc_experiments import MLP4, load_head_data, torch_logits
from kan_tools import FitConfig, SparseKAN, fit_sparse_kan, scaled_to_prob
from cross_dataset_eval import featurize, load_heads
from realistic_features import featurize_items, load_realistic
from train import train_head
from train_realistic import split_arrays

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LIVE = DATA_DIR / "live_eval"
CKPT = ROOT / "checkpoints_realistic"
OUT = ROOT / "results" / "kan_poc" / "live_eval.json"
N_BOOT = 1000
SEEDS = 5


def live_features():
    path = LIVE / "features.npz"
    meta = json.loads((LIVE / "examples.json").read_text(encoding="utf-8"))
    if not path.exists() or len(np.load(path)["extra"]) != len(meta):     # benchmark grew: rebuild the cache
        np.savez_compressed(path, **featurize_items(meta))
    z = np.load(path)
    X = np.concatenate([z["emb"][:, 6].astype(np.float32), z["extra"]], axis=1)
    for m, (e, c) in zip(meta, z["nli_raw"]):
        m["nli_entail"], m["nli_contra"] = float(e), float(c)
    return X, meta


def bootstrap(qids, y, scores: dict, reference: str, n_boot=N_BOOT, seed=0):
    """Question-level bootstrap: mean and 95% CI of AUROC and accuracy per model, plus paired differences to reference."""
    rng = np.random.default_rng(seed)
    uq = np.unique(qids)
    rows_of = {q: np.where(qids == q)[0] for q in uq}
    stats = {m: {"auroc": [], "accuracy": []} for m in scores}
    for _ in range(n_boot):
        pick = np.concatenate([rows_of[q] for q in rng.choice(uq, len(uq))])
        if len(np.unique(y[pick])) < 2:
            continue
        for m, s in scores.items():
            stats[m]["auroc"].append(roc_auc_score(y[pick], s[pick]))
            stats[m]["accuracy"].append(float(((s[pick] >= 0.5) == y[pick]).mean()))
    out = {}
    for m, d in stats.items():
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        res = {"auroc": float(roc_auc_score(y, scores[m])), "auroc_ci": ci(d["auroc"]),
               "accuracy": float(((scores[m] >= 0.5) == y).mean()), "accuracy_ci": ci(d["accuracy"])}
        if m != reference:
            for k in ("auroc", "accuracy"):
                diff = np.array(d[k]) - np.array(stats[reference][k])
                res[f"{k}_diff_vs_{reference}"] = {"mean": float(diff.mean()), "ci95": ci(diff)}
        out[m] = res
    return out


def main():
    Xl, live = live_features()
    ev = np.array([m["evidence"] for m in live])
    y_all = np.array([1.0 if m["label"] == "contradicted" else 0.0 for m in live])
    qid = np.array([m["qid"] for m in live])
    title = np.array([m["title"] for m in live])
    batch = np.array([m.get("batch", "original") for m in live])
    logger.info("live benchmark: %d examples, %d questions, passage states the answer for %.1f%% of questions",
                len(live), len(set(qid)), 100 * np.mean([live[i]["evidence"] for i in np.unique(qid, return_index=True)[1]]))

    # ---- models
    cfg, ffn, kan = load_heads(CKPT)
    Xtr_all, meta = load_realistic()
    splits, head, y = split_arrays(Xtr_all, meta)
    tr, va = head["train"], head["val"]
    scores = {}
    with torch.no_grad():
        scores["FFN (full)"] = torch.sigmoid(ffn(torch.tensor(Xl))).numpy()
        scores["KAN (full)"] = torch.sigmoid(kan(torch.tensor(Xl))).numpy()
    F4tr, F4va, F4l = Xtr_all[:, -4:], Xtr_all[:, -4:], Xl[:, -4:]
    small = {"KAN-4 [4,1]": [], "MLP-4 [4,8,1]": []}
    for seed in range(SEEDS):
        k, _ = fit_sparse_kan(SparseKAN([4, 1]), F4tr[tr], y[tr], F4va[va], y[va], FitConfig(lamb=1e-3), seed=seed)
        small["KAN-4 [4,1]"].append(torch.sigmoid(torch.tensor(torch_logits(k)(F4l))).numpy())
        m, _ = train_head(MLP4(8), F4tr[tr], y[tr], F4va[va], y[va], epochs=150, seed=seed)
        small["MLP-4 [4,8,1]"].append(torch.sigmoid(torch.tensor(torch_logits(m)(F4l))).numpy())
    for name, runs in small.items():
        scores[name] = np.mean(runs, axis=0)          # average over seeds
    lr = LogisticRegression(max_iter=1000).fit(F4tr[tr], y[tr])
    scores["Logistic regression-4"] = lr.predict_proba(F4l)[:, 1]
    gam = make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=2000)).fit(F4tr[tr], y[tr])
    scores["Spline GAM-4"] = gam.predict_proba(F4l)[:, 1]
    gb = HistGradientBoostingClassifier(max_depth=3, random_state=0).fit(F4tr[tr], y[tr])
    scores["Gradient boosting-4"] = gb.predict_proba(F4l)[:, 1]
    scores["NLI rule"] = 1.0 - scaled_to_prob(F4l[:, 2])

    # The classifier that was live before the realistic-data retraining (hand-written facts, whole-passage NLI).
    prev = ROOT / "checkpoints_previous"
    if (prev / "config.json").exists():
        cfg_p, ffn_p, kan_p = load_heads(prev)
        Xp = featurize([{"context": m["passage"], "question": m["question"], "answer": m["answer"]} for m in live], cfg_p)
        with torch.no_grad():
            scores["Previous FFN"] = torch.sigmoid(ffn_p(Xp)).numpy()
            scores["Previous KAN"] = torch.sigmoid(kan_p(Xp)).numpy()

    # ---- A: supported vs contradicted, on the live cases where the passage does state the answer
    res = {"n_examples": int(len(live)), "n_questions": int(len(set(qid))), "n_evidence_cases": int(ev.sum()),
           "supported_vs_contradicted": bootstrap(qid[ev], y_all[ev], {m: s[ev] for m, s in scores.items()}, "FFN (full)")}

    # Conservative intervals: resample whole ARTICLES (questions within an article are correlated).
    res["supported_vs_contradicted_article_bootstrap"] = bootstrap(title[ev], y_all[ev], {m: s[ev] for m, s in scores.items()}, "FFN (full)")
    # The threshold and the evidence detector were tuned on the original questions only, so the extension is a clean held-out test.
    for name in ("original", "extension"):
        sel = ev & (batch == name)
        if sel.sum() >= 20 and len(np.unique(y_all[sel])) == 2:
            res[f"{name}_only"] = {"n_questions": int(len(set(qid[batch == name]))), "n_evidence_cases": int(sel.sum()),
                                   "supported_vs_contradicted": bootstrap(qid[sel], y_all[sel], {m: s[sel] for m, s in scores.items()}, "FFN (full)")}

    # ---- B: three verdicts on ALL live cases, using the evidence detector
    det = EvidenceDetector.from_dict(cfg["evidence_detector"])
    has_ev = det.has_evidence(evidence_features([m["passage"] for m in live], [m["question"] for m in live]))
    truth = np.array([{"supported": 0, "contradicted": 1, "unverifiable": 2}[m["label"]] for m in live])
    three = {}
    for name in ("FFN (full)", "KAN (full)", "KAN-4 [4,1]", "NLI rule"):
        pred = np.where(~has_ev, 2, (scores[name] >= 0.5).astype(int))
        three[name] = float((pred == truth).mean())
    res["three_way_accuracy"] = three
    res["three_way_accuracy_by_batch"] = {
        b: {name: float(((np.where(~has_ev, 2, (scores[name] >= 0.5).astype(int)) == truth)[batch == b]).mean())
            for name in ("FFN (full)", "KAN (full)", "NLI rule")}
        for b in ("original", "extension") if (batch == b).any()}
    res["evidence_detector"] = {"balanced_accuracy": float(np.mean([(has_ev[ev]).mean(), (~has_ev[~ev]).mean()])),
                                "flags_no_evidence": float((~has_ev).mean()), "truly_no_evidence": float((~ev).mean())}
    OUT.write_text(json.dumps(res, indent=2))
    for m, r in res["supported_vs_contradicted"].items():
        extra = ""
        d = r.get("auroc_diff_vs_FFN (full)")
        if d:
            extra = f"  vs FFN {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
        logger.info("%-24s AUROC %.3f [%.3f, %.3f]  acc %.3f%s", m, r["auroc"], *r["auroc_ci"], r["accuracy"], extra)
    logger.info("3-way verdict accuracy: %s", {k: round(v, 3) for k, v in three.items()})
    logger.info("evidence detector: %s", res["evidence_detector"])


if __name__ == "__main__":
    main()
