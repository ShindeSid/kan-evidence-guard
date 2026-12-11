"""Tools for small, readable KANs: sparsity regularisation, edge pruning, and symbolic fitting.

A KAN edge carries a learnable 1-D function. On a handful of named inputs those functions can be plotted,
pruned when they do nothing, and fitted to simple formulas, which turns the trained model into a short
equation a person can read (the "symbolic" use of KANs from Liu et al., 2024).

  SparseKAN        a stack of KANLinear layers with a per-edge on/off mask
  fit_sparse_kan   full-batch training with L1 + entropy sparsity penalties, best-validation selection
  prune            switch off edges whose mean |output| is small, then fine-tune
  symbolic_fit     fit a learned edge curve to the best simple formula (linear, quadratic, tanh, relu)
"""
import copy
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit

from kan import KANLinear


class MaskedKANLayer(KANLinear):
    """KANLinear whose edges can be switched off. Output j = bias_j + sum_i mask[j,i] * phi_ji(x_i)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", torch.ones(self.out_features, self.in_features))

    def edge_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, out, in): what every edge contributes for each example."""
        bases = self.b_splines(x.clamp(self.grid_min, self.grid_max - 1e-4))
        spline = torch.einsum("bik,oik->boi", bases, self.spline_weight)
        base = F.silu(x).unsqueeze(1) * self.base_weight.unsqueeze(0)
        return (base + spline) * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.edge_outputs(x).sum(-1) + self.bias

    @torch.no_grad()
    def edge_curve(self, in_idx: int, out_idx: int, x_vals: torch.Tensor) -> torch.Tensor:
        bases = self.b_splines(x_vals.clamp(self.grid_min, self.grid_max - 1e-4))
        spline = (bases * self.spline_weight[out_idx, in_idx]).sum(-1)
        return (F.silu(x_vals) * self.base_weight[out_idx, in_idx] + spline) * self.mask[out_idx, in_idx]


class SparseKAN(nn.Module):
    def __init__(self, widths, grid_size: int = 5, spline_order: int = 3):
        super().__init__()
        self.widths = list(widths)
        self.layers = nn.ModuleList(
            [MaskedKANLayer(a, b, grid_size=grid_size, spline_order=spline_order) for a, b in zip(widths[:-1], widths[1:])]
        )

    def forward(self, x: torch.Tensor, return_edges: bool = False):
        edges = []
        for layer in self.layers:
            if return_edges:
                edges.append(layer.edge_outputs(x))
            x = layer(x)
        out = x.squeeze(-1)
        return (out, edges) if return_edges else out

    def sparsity_penalty(self, x: torch.Tensor):
        """L1 and entropy of the per-edge activation magnitudes (as in the KAN paper): pushes unneeded
        edges to zero and concentrates the model on a few edges."""
        _, edges = self.forward(x, return_edges=True)
        l1 = x.new_zeros(())
        ent = x.new_zeros(())
        for e in edges:
            mag = e.abs().mean(0)                      # (out, in)
            l1 = l1 + mag.sum()
            p = mag / (mag.sum() + 1e-9)
            ent = ent - (p * torch.log(p + 1e-9)).sum()
        return l1, ent

    def n_active_edges(self) -> int:
        return int(sum(layer.mask.sum().item() for layer in self.layers))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@dataclass
class FitConfig:
    epochs: int = 400
    lr: float = 0.02
    weight_decay: float = 0.0
    lamb: float = 0.0          # overall sparsity strength
    mu_l1: float = 1.0
    mu_entropy: float = 0.1


def fit_sparse_kan(model: SparseKAN, X_tr, y_tr, X_va, y_va, cfg: FitConfig = FitConfig(), seed: int = 0):
    """Full-batch Adam on BCE + lamb * (mu_l1 * L1 + mu_entropy * entropy); keeps the best-validation state."""
    torch.manual_seed(seed)
    Xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    Xv, yv = torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state = float("inf"), None
    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(Xt), yt)
        if cfg.lamb > 0:
            l1, ent = model.sparsity_penalty(Xt)
            loss = loss + cfg.lamb * (cfg.mu_l1 * l1 + cfg.mu_entropy * ent)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = F.binary_cross_entropy_with_logits(model(Xv), yv).item()
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def edge_importance(model: SparseKAN, X) -> list:
    """Mean |output| of every edge over the data, per layer: array (out, in)."""
    _, edges = model(torch.tensor(X, dtype=torch.float32), return_edges=True)
    return [e.abs().mean(0).numpy() for e in edges]


@torch.no_grad()
def prune(model: SparseKAN, X, threshold: float = 0.05):
    """Switch off edges whose mean |output| is below threshold times the largest edge in the same layer."""
    for layer, imp in zip(model.layers, edge_importance(model, X)):
        layer.mask.copy_(torch.tensor(imp >= threshold * imp.max(), dtype=torch.float32) * layer.mask)
    return model


# ------------------------------------------------------------------ symbolic fitting
def _lin(x, a, b):
    return a * x + b


def _quad(x, a, b, c):
    return a * x ** 2 + b * x + c


def _tanh(x, a, b, c, d):
    return a * np.tanh(b * (x - c)) + d


def _relu(x, a, b, c):
    return a * np.maximum(0.0, x - b) + c


# name, function, initial guesses to try, readable template
CANDIDATES = [
    ("linear", _lin, [(1.0, 0.0)], "{a:+.2f}*p {b:+.2f}"),
    ("quadratic", _quad, [(1.0, 0.0, 0.0)], "{a:+.2f}*p^2 {b:+.2f}*p {c:+.2f}"),
    ("sigmoid-like", _tanh, [(1.0, 8.0, 0.5, 0.0), (-1.0, 8.0, 0.5, 0.0), (1.0, 20.0, 0.3, 0.0), (-1.0, 20.0, 0.7, 0.0),
                             (1.0, 4.0, 0.5, 0.0), (-1.0, 4.0, 0.5, 0.0)],
     "{a:+.2f}*tanh({b:.1f}*(p-{c:.2f})) {d:+.2f}"),
    ("ramp", _relu, [(1.0, 0.3, 0.0), (-1.0, 0.3, 0.0), (1.0, 0.6, 0.0), (-1.0, 0.6, 0.0)],
     "{a:+.2f}*max(0, p-{b:.2f}) {c:+.2f}"),
]


def symbolic_fit(p_grid: np.ndarray, y: np.ndarray, simple_margin: float = 0.01, weights: np.ndarray = None) -> dict:
    """Fit a learned curve y(p) (p in [0,1]) with each candidate formula; return the best by R^2, preferring
    the earlier (simpler) candidate unless a later one beats it by more than simple_margin. With weights (e.g.
    how much training data lies near each p) the fit and the R^2 count the curve where the data is, not in
    empty stretches where the learned curve is unconstrained."""
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float) + 1e-3
    w = w / w.sum()
    mu = float((w * y).sum())
    ss_tot = float((w * (y - mu) ** 2).sum()) or 1e-12
    sigma = 1.0 / np.sqrt(w * len(w))
    fits = []
    for name, fn, inits, template in CANDIDATES:
        best = None
        for p0 in inits:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt, _ = curve_fit(fn, p_grid, y, p0=p0, sigma=sigma, maxfev=20000)
            except Exception:
                continue
            r2 = 1.0 - float((w * (y - fn(p_grid, *popt)) ** 2).sum()) / ss_tot
            if best is None or r2 > best["r2"]:
                best = {"name": name, "r2": r2, "params": [float(v) for v in popt], "template": template}
        if best:
            fits.append(best)
    top = max(f["r2"] for f in fits)
    chosen = next(f for f in fits if f["r2"] >= top - simple_margin)
    names = "abcd"
    chosen["formula"] = chosen["template"].format(**dict(zip(names, chosen["params"])))
    return {**chosen, "all_r2": {f["name"]: round(f["r2"], 4) for f in fits}}


def eval_fit(fit: dict, p: np.ndarray) -> np.ndarray:
    """Evaluate a symbolic_fit result at p."""
    fn = {name: f for name, f, _i, _t in CANDIDATES}[fit["name"]]
    return fn(p, *fit["params"])


def scaled_to_prob(x: np.ndarray) -> np.ndarray:
    """Features are stored as (p - 0.5) * 6; this maps them back to p in [0, 1]."""
    return x / 6.0 + 0.5


def prob_to_scaled(p: np.ndarray) -> np.ndarray:
    return (p - 0.5) * 6.0
