"""KAN proof of concept, part 1: a hallucination detector small enough to read.

The full classifier feeds a 768-number embedding plus four named features into a KAN. The four named
features carry most of the signal (see train_realistic.py), so a KAN on just those four can be shown in
full: one learned curve per feature, no hidden layers, and a short formula.

  detector(p) = bias + f_overlap + f_sentence_overlap + f_entailment + f_contradiction

Each f is the KAN's learned edge function, pruned if it does nothing and then fitted to a simple formula.
The script reports accuracy next to standard baselines on the same data, and checks whether a deeper KAN
([4,3,1]) buys anything over the additive one ([4,1]) - if it does not, the plain additive model is the honest
description of what the data supports.

Run:  python readable_kan.py        (after realistic_features.py)
"""
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from config import ROOT
from kan_tools import (FitConfig, SparseKAN, edge_importance, eval_fit, fit_sparse_kan, prune, scaled_to_prob,
                       symbolic_fit)
from metrics import compute_metrics
from realistic_features import FEATURE_NAMES, load_realistic
from train_realistic import split_arrays

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT = ROOT / "results" / "kan_poc"
NICE = {"overlap": "Word overlap with passage", "sentence_overlap": "Overlap with best-matching sentence",
        "entailment": "NLI: passage supports answer", "contradiction": "NLI: passage contradicts answer"}


def head_data():
    X, meta = load_realistic()
    splits, head, y = split_arrays(X, meta)
    F4 = X[:, -4:]
    return {s: (F4[head[s]], y[head[s]]) for s in head}


def report(name, y, p):
    m = compute_metrics(y, p)
    return {k: round(float(v), 4) for k, v in m.items() if k in ("accuracy", "auroc", "f1", "ece", "brier")}


def train_kan(widths, data, lamb, seed=0, grid_size=5):
    (Xtr, ytr), (Xva, yva) = data["train"], data["val"]
    m = SparseKAN(widths, grid_size=grid_size)
    return fit_sparse_kan(m, Xtr, ytr, Xva, yva, FitConfig(lamb=lamb), seed=seed)


@torch.no_grad()
def kan_prob(model, X):
    return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = head_data()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["val"], data["test"]
    logger.info("head data: train %d, val %d, test %d", len(ytr), len(yva), len(yte))
    results = {"n": {"train": len(ytr), "val": len(yva), "test": len(yte)}, "models": {}}

    # 1) additive KAN [4,1]: choose the SIMPLEST setting (coarser grid, stronger sparsity) whose validation loss is
    #    within noise of the best, so the curves are no more wiggly than the data demands
    trials = []
    for grid in (3, 5):
        for lamb in (1e-2, 3e-3, 1e-3, 0.0):
            m, v = train_kan([4, 1], data, lamb, grid_size=grid)
            logger.info("KAN [4,1] grid=%d lambda=%g val loss %.4f", grid, lamb, v)
            trials.append((grid, lamb, v, m))
    best_loss = min(t[2] for t in trials)
    grid, lamb, _, kan = next(t for t in trials if t[2] <= best_loss + 0.003)     # trials are ordered simplest first
    results["chosen"] = {"grid_size": grid, "lambda": lamb}
    logger.info("chosen: grid=%d lambda=%g", grid, lamb)
    results["models"]["KAN [4,1] (additive)"] = report("kan", yte, kan_prob(kan, Xte))

    # 2) prune unused edges, then fine-tune
    kan = prune(kan, Xtr, threshold=0.10)
    kan, _ = fit_sparse_kan(kan, Xtr, ytr, Xva, yva, FitConfig(epochs=200, lr=0.005, lamb=0.0))
    results["models"]["KAN [4,1] pruned"] = report("kan_pruned", yte, kan_prob(kan, Xte))
    active = [FEATURE_NAMES[i] for i in range(4) if kan.layers[0].mask[0, i] > 0]
    results["active_features"] = active
    logger.info("features kept after pruning: %s", active)

    # 3) deeper KAN: does hidden structure add anything?
    deep, v = train_kan([4, 3, 1], data, 1e-3, grid_size=grid)
    results["models"]["KAN [4,3,1] (deeper)"] = report("kan_deep", yte, kan_prob(deep, Xte))

    # 4) standard baselines on the same four features
    base = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Spline GAM (additive, standard)": make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=2000)),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, random_state=0),
        "MLP [4,8,1]": MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=0),
    }
    for name, mdl in base.items():
        mdl.fit(Xtr, ytr)
        results["models"][name] = report(name, yte, mdl.predict_proba(Xte)[:, 1])
    results["models"]["NLI rule (entailment < 0.5)"] = report("rule", yte, 1.0 - scaled_to_prob(Xte[:, 2]))
    for name, r in results["models"].items():
        logger.info("%-34s acc=%.3f auroc=%.3f ece=%.3f", name, r["accuracy"], r["auroc"], r["ece"])

    # 5) read the learned curves, fit formulas, and draw them
    xs = torch.linspace(-3, 3, 241)
    p_grid = scaled_to_prob(xs.numpy())
    layer = kan.layers[0]
    curves, formulas = {}, {}
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
    for i, (ax, feat) in enumerate(zip(axes, FEATURE_NAMES)):
        c = layer.edge_curve(i, 0, xs).numpy()
        curves[feat] = c
        on = layer.mask[0, i] > 0
        ax.hist(scaled_to_prob(Xtr[:, i]), bins=20, range=(0, 1), weights=np.full(len(Xtr), 1.0 / len(Xtr)) * 4,
                color="#cfd8e3", alpha=0.7, label="share of training data")
        dens, edges_ = np.histogram(scaled_to_prob(Xtr[:, i]), bins=20, range=(0, 1))
        w_grid = np.interp(p_grid, (edges_[:-1] + edges_[1:]) / 2, dens / dens.sum())
        ax.plot(p_grid, c, color="#1f5fbf" if on else "#999", lw=2.2, label="learned KAN curve")
        if on:
            f = symbolic_fit(p_grid, c, weights=w_grid)
            formulas[feat] = {k: f[k] for k in ("name", "r2", "formula", "all_r2")}
            ax.plot(p_grid, eval_fit(f, p_grid), color="#e8590c", lw=1.4, ls="--", label="fitted formula")
            ax.set_title(f"{NICE[feat]}\n{f['name']} fit, R²={f['r2']:.3f} (weighted by data)", fontsize=9)
        else:
            ax.set_title(f"{NICE[feat]}\n(pruned: no effect)", fontsize=9, color="#888")
        ax.axhline(0, color="#bbb", lw=0.6)
        ax.set_xlabel("feature value (0 to 1)", fontsize=8)
    axes[0].set_ylabel("effect on hallucination logit", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("What the additive KAN learned: one curve per feature", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "readable_kan.png", dpi=150)
    plt.close(fig)

    bias = float(layer.bias[0])
    importance = dict(zip(FEATURE_NAMES, edge_importance(kan, Xte)[0][0].round(4).tolist()))
    results.update({"bias": round(bias, 4), "formulas": formulas, "feature_importance": importance,
                    "chosen_lambda": lamb, "chosen_grid_size": grid,
                    "equation": "logit(hallucination) = " + f"{bias:+.2f} " + " ".join(
                        f"+ [{formulas[f]['formula']}]({f})" for f in formulas)})
    (OUT / "readable_kan.json").write_text(json.dumps(results, indent=2))
    logger.info("EQUATION: %s", results["equation"])


if __name__ == "__main__":
    main()
