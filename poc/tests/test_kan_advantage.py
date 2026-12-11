"""CPU tests for the closed-form deployment of the small KAN (kan_advantage.py). No data files or model downloads are needed."""
import numpy as np
import torch

import kan_advantage as ka
from kan_tools import FitConfig, SparseKAN, fit_sparse_kan


def toy(n=1200, seed=0):
    """Four scaled features in [-3, 3]; the label depends on features 2 and 3 only (as entailment and contradiction do)."""
    rng = np.random.default_rng(seed)
    F = rng.uniform(-3, 3, size=(n, 4)).astype(np.float32)
    z = -1.5 * F[:, 2] + 0.8 * F[:, 3]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(np.float32)
    return F, y


def fitted_kan():
    F, y = toy()
    kan, _ = fit_sparse_kan(SparseKAN([4, 1]), F[:900], y[:900], F[900:], y[900:], FitConfig(epochs=150, lamb=1e-3), seed=0)
    return kan, F, y


def test_the_closed_form_follows_the_kan_it_was_fitted_from():
    kan, F, y = fitted_kan()
    form = ka.closed_form(kan, F[:900])
    with torch.no_grad():
        z_neural = kan(torch.tensor(F[900:])).squeeze(-1).numpy()
    z_form = ka.score_closed_form(form, F[900:])
    assert z_form.shape == z_neural.shape
    assert np.corrcoef(z_neural, z_form)[0, 1] > 0.95
    assert ((z_neural > 0) == (z_form > 0)).mean() > 0.9


def test_a_pruned_edge_adds_nothing_to_the_formula():
    kan, F, y = fitted_kan()
    kan.layers[0].mask[0, 0] = 0.0
    form = ka.closed_form(kan, F[:900])
    assert "overlap" not in form["fits"]
    base = ka.score_closed_form(form, F[900:])
    changed = F[900:].copy()
    changed[:, 0] = 3.0                                              # the pruned feature is ignored, whatever its value
    assert np.allclose(ka.score_closed_form(form, changed), base)


def test_constants_are_the_bias_plus_the_formula_parameters():
    form = {"bias": 0.5, "fits": {"entailment": {"name": "linear", "params": [-4.0, 0.5]},
                                  "contradiction": {"name": "quadratic", "params": [-0.5, 2.0, -0.6]}}}
    assert ka.n_constants(form) == 1 + 2 + 3


def test_scoring_a_hand_written_formula_is_plain_arithmetic():
    form = {"bias": 1.0, "fits": {"entailment": {"name": "linear", "params": [-2.0, 0.5]}}}
    F = np.zeros((3, 4), dtype=np.float32)                           # scaled 0 means p = 0.5
    z = ka.score_closed_form(form, F)
    assert np.allclose(z, 1.0 + (-2.0 * 0.5 + 0.5))


def test_sigmoid_is_stable_and_monotone():
    z = np.array([-50.0, 0.0, 50.0])
    p = ka.sigmoid(z)
    assert np.all(np.diff(p) > 0) and p[1] == 0.5 and p[0] < 1e-10 and p[2] > 1 - 1e-10
