"""KAN proof of concept, part 2: a controlled, statistically honest comparison.

Questions answered, each with the same data and paired runs:
  A. accuracy      Does a KAN head beat an FFN head? (20 random question-level splits, paired tests)
  B. efficiency    Does a KAN need less data? (accuracy as the training set shrinks)
  C. calibration   Are KAN probabilities better calibrated, before and after temperature scaling?
  D. robustness    How much does each model lose when its inputs are noisy?
  E. faithfulness  How exactly does each model's explanation match what the model does?
  F. stability     Do different runs learn the same explanation?
  G. cost          Parameters, training time, inference time.

Splits hold out whole articles. Every model sees the same cases (passage holds the answer; supported vs contradicted). Full models read the
768-d embedding plus the four named features; "-4" models read only the four named features.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python kan_poc_experiments.py [--repeats 20] [--part all]
"""
import argparse
import json
import logging
import time

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from config import ROOT, Config
from kan_tools import FitConfig, SparseKAN, fit_sparse_kan, scaled_to_prob
from metrics import compute_metrics
from models import KANHead, StandardFFNHead, param_count
from realistic_features import load_realistic
from train import predict_proba, train_head

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = ROOT / "results" / "kan_poc"
CFG = Config()
KAN_LAMBDA = 1e-3
REFERENCE = "FFN (full)"


# ------------------------------------------------------------------ data
def load_head_data():
    X, meta = load_realistic(CFG.layer)
    keep = [i for i, m in enumerate(meta) if m["evidence"]]
    X = X[keep]
    y = np.array([1.0 if meta[i]["label"] == "contradicted" else 0.0 for i in keep])
    # group = article. Questions from one article share a topic, so whole articles are held out together.
    titles = {t: k for k, t in enumerate(sorted({meta[i]["title"] for i in keep}))}
    qid = np.array([titles[meta[i]["title"]] for i in keep])
    return X, y, qid


def question_split(qid, seed, fracs=(0.6, 0.2)):
    """Random split by group (an article), so no group appears in two parts."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(qid))
    n1, n2 = int(len(ids) * fracs[0]), int(len(ids) * (fracs[0] + fracs[1]))
    part = {q: 0 for q in ids[:n1]} | {q: 1 for q in ids[n1:n2]} | {q: 2 for q in ids[n2:]}
    code = np.array([part[q] for q in qid])
    return [np.where(code == k)[0] for k in range(3)]


# ------------------------------------------------------------------ models (each returns a predict-logit function)
class MLP4(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def torch_logits(model):
    def f(X):
        model.eval()
        with torch.no_grad():
            return model(torch.tensor(X, dtype=torch.float32)).numpy()
    return f


def matched_ffn_hidden(target_params: int) -> int:
    h = 32
    while param_count(StandardFFNHead(in_dim=772, hidden=h, extra_dim=4)) < target_params:
        h += 8
    return h


def build_and_train(name, Xtr, ytr, Xva, yva, seed):
    """Train one named model; returns (logit_fn, n_params, train_seconds)."""
    t0 = time.time()
    F4 = lambda X: X[:, -4:]
    if name == "FFN (full)":
        m = StandardFFNHead(in_dim=772, hidden=CFG.hidden_dim, extra_dim=4)
        m, _ = train_head(m, Xtr, ytr, Xva, yva, epochs=CFG.epochs, seed=seed)
        fn, n = torch_logits(m), param_count(m)
    elif name == "KAN (full)":
        m = KANHead(in_dim=772, hidden=CFG.hidden_dim, grid_size=CFG.grid_size, spline_order=CFG.spline_order, extra_dim=4)
        m, _ = train_head(m, Xtr, ytr, Xva, yva, epochs=CFG.epochs, seed=seed)
        fn, n = torch_logits(m), param_count(m)
    elif name == "FFN (full, param-matched to KAN)":
        kan_params = param_count(KANHead(in_dim=772, hidden=CFG.hidden_dim, extra_dim=4))
        m = StandardFFNHead(in_dim=772, hidden=matched_ffn_hidden(kan_params), extra_dim=4)
        m, _ = train_head(m, Xtr, ytr, Xva, yva, epochs=CFG.epochs, seed=seed)
        fn, n = torch_logits(m), param_count(m)
    elif name == "KAN-4 [4,1]":
        m, _ = fit_sparse_kan(SparseKAN([4, 1]), F4(Xtr), ytr, F4(Xva), yva, FitConfig(lamb=KAN_LAMBDA), seed=seed)
        f = torch_logits(m)
        fn, n = (lambda X: f(F4(X))), m.param_count()
    elif name == "KAN-4 [4,3,1]":
        m, _ = fit_sparse_kan(SparseKAN([4, 3, 1]), F4(Xtr), ytr, F4(Xva), yva, FitConfig(lamb=KAN_LAMBDA), seed=seed)
        f = torch_logits(m)
        fn, n = (lambda X: f(F4(X))), m.param_count()
    elif name == "MLP-4 [4,8,1]":
        m, _ = train_head(MLP4(8), F4(Xtr), ytr, F4(Xva), yva, epochs=150, seed=seed)
        f = torch_logits(m)
        fn, n = (lambda X: f(F4(X))), param_count(m)
    elif name == "Logistic regression-4":
        m = LogisticRegression(max_iter=1000).fit(F4(Xtr), ytr)
        fn, n = (lambda X: m.decision_function(F4(X))), 5
    elif name == "Spline GAM-4":
        m = make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=2000)).fit(F4(Xtr), ytr)
        fn, n = (lambda X: m.decision_function(F4(X))), 4 * 8 + 1
    elif name == "Gradient boosting-4":
        m = HistGradientBoostingClassifier(max_depth=3, random_state=seed).fit(F4(Xtr), ytr)
        fn, n = (lambda X: logit(m.predict_proba(F4(X))[:, 1])), 100 * 7
    elif name == "NLI rule":
        fn, n = (lambda X: logit(1.0 - scaled_to_prob(X[:, -2]))), 0
    else:
        raise ValueError(name)
    return fn, n, time.time() - t0


ALL_MODELS = ["FFN (full)", "KAN (full)", "FFN (full, param-matched to KAN)", "KAN-4 [4,1]", "KAN-4 [4,3,1]",
              "MLP-4 [4,8,1]", "Logistic regression-4", "Spline GAM-4", "Gradient boosting-4", "NLI rule"]


def temperature_scale(val_logits, yva, test_logits):
    """Fit one temperature T on validation data and apply it to the test logits."""
    best_T, best = 1.0, float("inf")
    for T in np.exp(np.linspace(np.log(0.2), np.log(5.0), 60)):
        z = val_logits / T
        nll = float(np.mean(np.logaddexp(0, z) - yva * z))
        if nll < best:
            best_T, best = float(T), nll
    return test_logits / best_T


def evaluate(fn, Xva, yva, Xte, yte):
    zte = fn(Xte)
    m = compute_metrics(yte, 1 / (1 + np.exp(-zte)))
    ts = compute_metrics(yte, 1 / (1 + np.exp(-temperature_scale(fn(Xva), yva, zte))))
    return {"auroc": float(m["auroc"]), "accuracy": float(m["accuracy"]), "f1": float(m["f1"]),
            "brier": float(m["brier"]), "ece": float(m["ece"]), "ece_after_temp": float(ts["ece"])}


# ------------------------------------------------------------------ A, C, G: repeated paired comparison
def part_accuracy(X, y, qid, repeats):
    path = OUT / "repeats.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for r in range(repeats):
        if str(r) in done:
            continue
        tr, va, te = question_split(qid, seed=1000 + r)
        row = {}
        for name in ALL_MODELS:
            fn, n, secs = build_and_train(name, X[tr], y[tr], X[va], y[va], seed=r)
            t0 = time.time()
            res = evaluate(fn, X[va], y[va], X[te], y[te])
            res.update(params=n, train_seconds=secs, infer_ms_per_1000=(time.time() - t0) * 1000 / max(len(te), 1) * 1000 / 2)
            row[name] = res
        done[str(r)] = row
        path.write_text(json.dumps(done))
        logger.info("repeat %d/%d: " % (r + 1, repeats) + "  ".join(
            f"{k.split(' (')[0].split(' [')[0][:10]}={v['auroc']:.3f}" for k, v in row.items()))
    return done


def paired_summary(done):
    names = list(next(iter(done.values())))
    out = {}
    for metric in ("auroc", "accuracy", "ece", "ece_after_temp", "brier"):
        ref = np.array([done[r][REFERENCE][metric] for r in done])
        out[metric] = {}
        for n in names:
            v = np.array([done[r][n][metric] for r in done])
            d = v - ref
            rng = np.random.default_rng(0)
            boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            try:
                p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            out[metric][n] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "diff_vs_ffn": float(d.mean()),
                              "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                              "wilcoxon_p": p}
    out["cost"] = {n: {"params": int(np.mean([done[r][n]["params"] for r in done])),
                       "train_seconds": float(np.mean([done[r][n]["train_seconds"] for r in done])),
                       "infer_ms_per_1000": float(np.mean([done[r][n]["infer_ms_per_1000"] for r in done]))}
                   for n in names}
    return out


# ------------------------------------------------------------------ B: data efficiency
def part_efficiency(X, y, qid, repeats=8, sizes=(5, 10, 20, 40, 80, 160, None)):
    models = ["FFN (full)", "KAN (full)", "KAN-4 [4,1]", "MLP-4 [4,8,1]", "Logistic regression-4"]
    curve = {m: {} for m in models}
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=2000 + r)
        order = np.random.default_rng(r).permutation(np.unique(qid[tr]))
        for size in sizes:
            keep = np.isin(qid[tr], order[:size] if size else order)
            sub = tr[keep]
            if len(np.unique(y[sub])) < 2:
                continue
            for m in models:
                fn, _, _ = build_and_train(m, X[sub], y[sub], X[va], y[va], seed=r)
                curve[m].setdefault(str(size or "all"), []).append(evaluate(fn, X[va], y[va], X[te], y[te])["auroc"])
        logger.info("efficiency repeat %d/%d", r + 1, repeats)
    return {m: {s: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
                for s, v in d.items()} for m, d in curve.items()}


# ------------------------------------------------------------------ D: noise robustness
def part_robustness(X, y, qid, repeats=10, sigmas=(0.0, 0.25, 0.5, 1.0)):
    models = ["KAN-4 [4,1]", "KAN-4 [4,3,1]", "MLP-4 [4,8,1]", "Logistic regression-4", "Gradient boosting-4"]
    res = {m: {str(s): [] for s in sigmas} for m in models}
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=3000 + r)
        rng = np.random.default_rng(r)
        for m in models:
            fn, _, _ = build_and_train(m, X[tr], y[tr], X[va], y[va], seed=r)
            for s in sigmas:
                Xn = X[te].copy()
                Xn[:, -4:] = np.clip(Xn[:, -4:] + rng.normal(0, s, Xn[:, -4:].shape), -3, 3)
                res[m][str(s)].append(evaluate(fn, X[va], y[va], Xn, y[te])["auroc"])
    return {m: {s: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for s, v in d.items()} for m, d in res.items()}


# ------------------------------------------------------------------ E, F: faithfulness and stability
def kan_attributions(model: SparseKAN, F4):
    """Exact per-feature contributions of an additive KAN, relative to the neutral input 0:
    attribution_i = phi_i(x_i) - phi_i(0). They add up to logit(x) - logit(0) exactly."""
    x = torch.tensor(F4, dtype=torch.float32)
    with torch.no_grad():
        _, e = model(x, return_edges=True)
        _, e0 = model(torch.zeros_like(x), return_edges=True)
    return (e[0][:, 0, :] - e0[0][:, 0, :]).numpy()


def integrated_gradients(model, F4, steps=50):
    x = torch.tensor(F4, dtype=torch.float32)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (x * k / steps).requires_grad_(True)
        model(xi).sum().backward()
        total += xi.grad
    return (x * total / steps).detach().numpy()


def grad_times_input(model, F4):
    x = torch.tensor(F4, dtype=torch.float32).requires_grad_(True)
    model(x).sum().backward()
    return (x * x.grad).detach().numpy()


def ablation_effects(logit_fn, F4):
    """Change in the model's logit when feature i is replaced by the neutral value 0."""
    base = logit_fn(F4)
    eff = np.zeros_like(F4)
    for i in range(4):
        Z = F4.copy()
        Z[:, i] = 0.0
        eff[:, i] = base - logit_fn(Z)
    return eff


def part_faithfulness(X, y, qid, repeats=10):
    rows = {"KAN-4 [4,1] (built-in)": [], "MLP-4 integrated gradients": [], "MLP-4 gradient x input": []}
    comp = {k: [] for k in rows}
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=4000 + r)
        F4tr, F4va, F4te = X[tr][:, -4:], X[va][:, -4:], X[te][:, -4:]
        kan, _ = fit_sparse_kan(SparseKAN([4, 1]), F4tr, y[tr], F4va, y[va], FitConfig(lamb=KAN_LAMBDA), seed=r)
        mlp, _ = train_head(MLP4(8), F4tr, y[tr], F4va, y[va], epochs=150, seed=r)
        kfn, mfn = torch_logits(kan), torch_logits(mlp)
        k_eff, m_eff = ablation_effects(kfn, F4te), ablation_effects(mfn, F4te)
        cases = {"KAN-4 [4,1] (built-in)": (kan_attributions(kan, F4te), k_eff, kfn),
                 "MLP-4 integrated gradients": (integrated_gradients(mlp, F4te), m_eff, mfn),
                 "MLP-4 gradient x input": (grad_times_input(mlp, F4te), m_eff, mfn)}
        for name, (attr, eff, fn) in cases.items():
            rows[name].append(float(np.corrcoef(attr.ravel(), eff.ravel())[0, 1]))
            full = fn(F4te) - fn(np.zeros_like(F4te))
            comp[name].append(float(np.mean(np.abs(attr.sum(1) - full)) / (np.mean(np.abs(full)) + 1e-9)))
    return {n: {"agreement_with_ablation": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                "completeness_error": float(np.mean(comp[n]))} for n, v in rows.items()}


def part_stability(X, y, qid, repeats=10):
    grid = np.linspace(-3, 3, 61)
    kan_curves = {i: [] for i in range(4)}
    mlp_curves = {i: [] for i in range(4)}
    for r in range(repeats):
        tr, va, te = question_split(qid, seed=5000 + r)
        F4tr, F4va = X[tr][:, -4:], X[va][:, -4:]
        kan, _ = fit_sparse_kan(SparseKAN([4, 1]), F4tr, y[tr], F4va, y[va], FitConfig(lamb=KAN_LAMBDA), seed=r)
        mlp, _ = train_head(MLP4(8), F4tr, y[tr], F4va, y[va], epochs=150, seed=r)
        mfn = torch_logits(mlp)
        for i in range(4):
            c = kan.layers[0].edge_curve(i, 0, torch.tensor(grid, dtype=torch.float32)).numpy()
            kan_curves[i].append(c - c.mean())
            pd = []
            for g in grid:                       # partial dependence of the MLP on feature i
                Z = F4tr.copy()
                Z[:, i] = g
                pd.append(mfn(Z).mean())
            pd = np.array(pd)
            mlp_curves[i].append(pd - pd.mean())

    def mean_pairwise_corr(curves):
        C = np.corrcoef(np.array(curves))
        return float(C[np.triu_indices(len(curves), 1)].mean())
    names = ["overlap", "sentence_overlap", "entailment", "contradiction"]
    return {"KAN-4 [4,1] learned curves": {n: mean_pairwise_corr(kan_curves[i]) for i, n in enumerate(names)},
            "MLP-4 partial dependence": {n: mean_pairwise_corr(mlp_curves[i]) for i, n in enumerate(names)}}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--part", default="all", choices=["all", "accuracy", "efficiency", "robustness", "faithfulness", "stability"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, qid = load_head_data()
    logger.info("%d cases from %d articles (%.0f%% contradicted)", len(y), len(np.unique(qid)), 100 * y.mean())
    summary_path = OUT / ("experiments.json" if args.part == "all" else f"experiments_{args.part}.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    def save():
        summary_path.write_text(json.dumps(summary, indent=2))

    if args.part in ("all", "accuracy"):
        summary["accuracy"] = paired_summary(part_accuracy(X, y, qid, args.repeats)); save()
    if args.part in ("all", "efficiency"):
        summary["efficiency"] = part_efficiency(X, y, qid); save()
    if args.part in ("all", "robustness"):
        summary["robustness"] = part_robustness(X, y, qid); save()
    if args.part in ("all", "faithfulness"):
        summary["faithfulness"] = part_faithfulness(X, y, qid); save()
    if args.part in ("all", "stability"):
        summary["stability"] = part_stability(X, y, qid); save()
    logger.info("saved %s", summary_path)


if __name__ == "__main__":
    main()
