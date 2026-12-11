"""A concrete, measurable advantage of the small KAN: it can be shipped as a closed-form rule.

The sparse KAN [4,1] learns one curve per named feature. Each curve is replaced by the simple formula fitted to it
(kan_tools.symbolic_fit), so the whole detector becomes
        logit = bias + f_overlap(p1) + f_sentence_overlap(p2) + f_entailment(p3) + f_contradiction(p4)
with about a dozen constants. Scoring it needs plain arithmetic: no neural network, no PyTorch, and no DistilBERT pass
(only the NLI scores and the word overlaps that every variant needs anyway).

Three questions are answered here, all on data and splits that already exist:
  A. paired splits   - does the closed form keep the AUROC of the neural KAN it was fitted from?
  B. domain shift    - trained on SQuAD-style Wikipedia text only, how do all models score on live Wikipedia and on arXiv,
                       in AUROC and in calibration (ECE)?
  C. cost            - constants, file size, scoring time, and the share of the feature pipeline that the DistilBERT pass takes.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python kan_advantage.py [--repeats 20] [--seeds 5]
Output: results/kan_poc/kan_advantage.json
"""
import argparse
import io
import json
import logging
import time

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from config import ROOT
from cross_dataset_eval import load_heads
from eval_arxiv import load_features as arxiv_features
from eval_live import CKPT, bootstrap, live_features
from kan_poc_experiments import KAN_LAMBDA, MLP4, load_head_data, question_split, torch_logits
from kan_tools import FitConfig, SparseKAN, eval_fit, fit_sparse_kan, scaled_to_prob, symbolic_fit
from metrics import expected_calibration_error
from realistic_features import load_realistic
from train import train_head
from train_realistic import split_arrays

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = ROOT / "results" / "kan_poc" / "kan_advantage.json"
FEATURES = ["overlap", "sentence_overlap", "entailment", "contradiction"]
XS = torch.linspace(-3, 3, 241)


# ------------------------------------------------------------------ the closed form
def closed_form(kan: SparseKAN, F4_train: np.ndarray) -> dict:
    """Replace each active edge curve of a trained [4,1] KAN with its fitted formula. Returns {"bias", "fits"}."""
    layer = kan.layers[0]
    p_grid = scaled_to_prob(XS.numpy())
    fits = {}
    for i, name in enumerate(FEATURES):
        if layer.mask[0, i] <= 0:
            continue                                                  # a pruned edge contributes nothing
        curve = layer.edge_curve(i, 0, XS).numpy()
        dens, edges = np.histogram(scaled_to_prob(F4_train[:, i]), bins=20, range=(0, 1))
        weights = np.interp(p_grid, (edges[:-1] + edges[1:]) / 2, dens / dens.sum())
        fits[name] = symbolic_fit(p_grid, curve, weights=weights)
    return {"bias": float(layer.bias[0]), "fits": fits}


def score_closed_form(form: dict, F4: np.ndarray) -> np.ndarray:
    """Logit of hallucination from the four scaled features; plain numpy, no neural network."""
    z = np.full(len(F4), form["bias"], dtype=np.float64)
    for i, name in enumerate(FEATURES):
        if name in form["fits"]:
            z += eval_fit(form["fits"][name], scaled_to_prob(F4[:, i].astype(np.float64)))
    return z


def n_constants(form: dict) -> int:
    return 1 + sum(len(f["params"]) for f in form["fits"].values())


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ A. paired splits
def part_pairs(repeats: int):
    X, y, qid = load_head_data()
    F4 = X[:, -4:]
    stored = json.loads((ROOT / "results" / "kan_poc" / "repeats.json").read_text())
    rows = []
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=1000 + r)
        kan, _ = fit_sparse_kan(SparseKAN([4, 1]), F4[tr], y[tr], F4[va], y[va], FitConfig(lamb=KAN_LAMBDA), seed=r)
        form = closed_form(kan, F4[tr])
        z_neural, z_form = torch_logits(kan)(F4[te]), score_closed_form(form, F4[te])
        rows.append({"auroc_kan4": float(roc_auc_score(y[te], z_neural)), "auroc_formula": float(roc_auc_score(y[te], z_form)),
                     "auroc_mlp4": stored[str(r)]["MLP-4 [4,8,1]"]["auroc"],
                     "auroc_kan4_stored": stored[str(r)]["KAN-4 [4,1]"]["auroc"],
                     "constants": n_constants(form), "logit_correlation": float(np.corrcoef(z_neural, z_form)[0, 1]),
                     "decision_agreement": float(((z_neural > 0) == (z_form > 0)).mean()),
                     "shapes": {k: v["name"] for k, v in form["fits"].items()}})
        logger.info("repeat %d/%d  KAN-4 %.4f  formula %.4f  constants %d", r + 1, repeats, rows[-1]["auroc_kan4"], rows[-1]["auroc_formula"], rows[-1]["constants"])
    rng = np.random.default_rng(0)

    def paired(a, b):
        d = np.array([r[a] - r[b] for r in rows])
        bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    return {"repeats": repeats, "mean_auroc": {k: mean("auroc_" + k) for k in ("kan4", "formula", "mlp4")},
            "formula_minus_kan4": paired("auroc_formula", "auroc_kan4"), "formula_minus_mlp4": paired("auroc_formula", "auroc_mlp4"),
            "kan4_retrain_max_abs_diff_to_stored": float(np.max(np.abs([r["auroc_kan4"] - r["auroc_kan4_stored"] for r in rows]))),   # run-to-run noise of training
            "constants_mean": mean("constants"), "constants_range": [min(r["constants"] for r in rows), max(r["constants"] for r in rows)],
            "logit_correlation_mean": mean("logit_correlation"), "decision_agreement_mean": mean("decision_agreement"), "rows": rows}


# ------------------------------------------------------------------ B. domain shift
def small_models(F4tr, ytr, F4va, yva, seeds):
    """Train the four-input models on SQuAD-style data; return {name: function(F4) -> probability}."""
    kans, mlps, forms = [], [], []
    for s in range(seeds):
        k, _ = fit_sparse_kan(SparseKAN([4, 1]), F4tr, ytr, F4va, yva, FitConfig(lamb=KAN_LAMBDA), seed=s)
        m, _ = train_head(MLP4(8), F4tr, ytr, F4va, yva, epochs=150, seed=s)
        kans.append(torch_logits(k)), mlps.append(torch_logits(m)), forms.append(closed_form(k, F4tr))
    lr = LogisticRegression(max_iter=1000).fit(F4tr, ytr)
    gam = make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=2000)).fit(F4tr, ytr)
    gb = HistGradientBoostingClassifier(max_depth=3, random_state=0).fit(F4tr, ytr)
    return {
        "KAN-4 [4,1]": lambda F: np.mean([sigmoid(f(F)) for f in kans], axis=0),
        "KAN-4 closed form": lambda F: np.mean([sigmoid(score_closed_form(f, F)) for f in forms], axis=0),
        "MLP-4 [4,8,1]": lambda F: np.mean([sigmoid(f(F)) for f in mlps], axis=0),
        "Logistic regression-4": lambda F: lr.predict_proba(F)[:, 1],
        "Spline GAM-4": lambda F: gam.predict_proba(F)[:, 1],
        "Gradient boosting-4": lambda F: gb.predict_proba(F)[:, 1],
        "NLI rule": lambda F: 1.0 - scaled_to_prob(F[:, 2]),
    }, forms


def part_shift(seeds: int):
    Xall, meta = load_realistic()
    splits, head, y = split_arrays(Xall, meta)
    tr, va, te = head["train"], head["val"], head["test"]
    F4 = Xall[:, -4:]
    fns, forms = small_models(F4[tr], y[tr], F4[va], y[va], seeds)
    cfg, ffn, kan = load_heads(CKPT)
    full = {"FFN (full)": ffn, "KAN (full)": kan}

    def scores_for(X):
        out = {name: torch.sigmoid(m(torch.tensor(X))).detach().numpy() for name, m in full.items()}
        out.update({name: f(X[:, -4:]) for name, f in fns.items()})
        return out

    sets = {}
    titles = np.array([meta[i]["title"] for i in te])
    sets["Wikipedia, held-out articles"] = (scores_for(Xall[te]), y[te], titles)
    Xl, live = live_features()
    ev = np.array([m["evidence"] for m in live])
    yl = np.array([1.0 if m["label"] == "contradicted" else 0.0 for m in live])
    sets["Wikipedia, live retrieval"] = (scores_for(Xl[ev]), yl[ev], np.array([m["title"] for m in live])[ev])
    Xa, arx = arxiv_features()
    eva = np.array([m["evidence"] for m in arx])
    ya = np.array([1.0 if m["label"] == "contradicted" else 0.0 for m in arx])
    sets["arXiv, live retrieval"] = (scores_for(Xa[eva]), ya[eva], np.array([m["qid"] for m in arx])[eva])
    out = {"seeds": seeds, "datasets": {}}
    for name, (sc, yy, groups) in sets.items():
        boot = bootstrap(groups, yy, sc, "FFN (full)")
        vs_mlp = bootstrap(groups, yy, sc, "MLP-4 [4,8,1]")             # paired differences to the small MLP
        out["datasets"][name] = {"n": int(len(yy)),
                                 "models": {m: {"auroc": boot[m]["auroc"], "auroc_ci": boot[m]["auroc_ci"], "accuracy": boot[m]["accuracy"],
                                                "ece": float(expected_calibration_error(yy, np.clip(sc[m], 0, 1))),
                                                "auroc_diff_vs_ffn": boot[m].get("auroc_diff_vs_FFN (full)"),
                                                "auroc_diff_vs_mlp4": vs_mlp[m].get("auroc_diff_vs_MLP-4 [4,8,1]")} for m in sc}}
        logger.info("%-30s n=%d  %s", name, len(yy), "  ".join(f"{m.split(' (')[0][:9]}={boot[m]['auroc']:.3f}" for m in sc))
    return out, forms, (ffn, kan, fns)


# ------------------------------------------------------------------ C. cost
def timed(fn, repeat=20):
    fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def file_bytes(module) -> int:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.tell()


def part_cost(forms, ffn, kan):
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(1000, 772)).astype(np.float32)
    F4 = X[:, -4:]
    form = forms[0]
    k4, _ = fit_sparse_kan(SparseKAN([4, 1]), F4, (F4[:, 2] > 0).astype(np.float32), F4, (F4[:, 2] > 0).astype(np.float32), FitConfig(epochs=5), seed=0)
    mlp = MLP4(8)
    torch.set_grad_enabled(False)
    res = {"score_ms_per_1000": {
        "KAN-4 closed form (numpy)": timed(lambda: score_closed_form(form, F4)),
        "KAN-4 neural (torch)": timed(lambda: k4(torch.tensor(F4))),
        "MLP-4 (torch)": timed(lambda: mlp(torch.tensor(F4))),
        "FFN full (torch)": timed(lambda: ffn(torch.tensor(X))),
        "KAN full (torch)": timed(lambda: kan(torch.tensor(X)))},
        "constants_or_params": {"KAN-4 closed form": n_constants(form), "KAN-4 neural": k4.param_count(), "MLP-4": sum(p.numel() for p in mlp.parameters()),
                                "FFN full": sum(p.numel() for p in ffn.parameters()), "KAN full": sum(p.numel() for p in kan.parameters())},
        "model_bytes": {"KAN-4 closed form": len(json.dumps({"bias": form["bias"], "fits": {k: v["params"] for k, v in form["fits"].items()}}).encode()),
                        "MLP-4": file_bytes(mlp), "FFN full": file_bytes(ffn), "KAN full": file_bytes(kan)}}
    torch.set_grad_enabled(True)
    # feature pipeline: what the DistilBERT pass costs next to the NLI scores and overlaps that every variant needs
    from data import scaled_overlap_feature, scaled_sentence_overlap_feature
    from encode import embed_answer_pooled_all_layers
    from nli import nli_probs_sentence
    from realistic_features import ENCODER, MAX_LENGTH
    _, live = live_features()
    items = live[:96]
    ctx, qs, ans = [m["passage"] for m in items], [m["question"] for m in items], [m["answer"] for m in items]
    prefixes = [f"Context: {c}\nQuestion: {q}\nAnswer: " for c, q in zip(ctx, qs)]
    embed = lambda: embed_answer_pooled_all_layers(prefixes[:16], ans[:16], ENCODER, max_length=MAX_LENGTH)
    nli = lambda: nli_probs_sentence(ctx[:16], qs[:16], ans[:16])
    overlap = lambda: [(scaled_overlap_feature(c, a), scaled_sentence_overlap_feature(c, q, a)) for c, q, a in zip(ctx[:16], qs[:16], ans[:16])]
    res["feature_ms_per_answer"] = {"DistilBERT pass (full heads only)": timed(embed, 5) / 16, "sentence-level NLI (all variants)": timed(nli, 5) / 16,
                                    "word overlaps (all variants)": timed(overlap, 5) / 16}
    f = res["feature_ms_per_answer"]
    full = sum(f.values())
    small = full - f["DistilBERT pass (full heads only)"]
    res["pipeline_ms_per_answer"] = {"full heads": full, "four-input models": small, "saving": 1 - small / full}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    pairs = part_pairs(a.repeats)
    shift, forms, (ffn, kan, _) = part_shift(a.seeds)
    cost = part_cost(forms, ffn, kan)
    OUT.write_text(json.dumps({"paired_splits": pairs, "domain_shift": shift, "cost": cost}, indent=2))
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
