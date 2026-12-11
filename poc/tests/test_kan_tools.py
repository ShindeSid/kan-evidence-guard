import numpy as np
import torch

from kan_tools import (FitConfig, SparseKAN, edge_importance, eval_fit, fit_sparse_kan, prob_to_scaled, prune,
                       scaled_to_prob, symbolic_fit)


def planted_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 4)).astype(np.float32)
    logit = 3 * np.tanh(2 * X[:, 2]) - 2 * (X[:, 3] > 0.5)      # only features 2 and 3 matter
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.float32)
    return X, y


def test_scaling_round_trip():
    p = np.linspace(0, 1, 11)
    assert np.allclose(scaled_to_prob(prob_to_scaled(p)), p)
    assert prob_to_scaled(np.array([0.0, 0.5, 1.0])).tolist() == [-3.0, 0.0, 3.0]


def test_masked_edge_contributes_nothing():
    m = SparseKAN([4, 1])
    x = torch.randn(5, 4)
    before = m(x)
    m.layers[0].mask[0, 1] = 0.0
    _, edges = m(x, return_edges=True)
    assert torch.all(edges[0][:, 0, 1] == 0)
    assert not torch.allclose(before, m(x))


def test_additive_kan_output_equals_sum_of_edges_plus_bias():
    m = SparseKAN([4, 1])
    x = torch.randn(6, 4)
    out, edges = m(x, return_edges=True)
    assert torch.allclose(out, edges[0][:, 0, :].sum(-1) + m.layers[0].bias[0], atol=1e-5)


def test_training_recovers_planted_structure_and_pruning_removes_noise_features():
    X, y = planted_data()
    m, val = fit_sparse_kan(SparseKAN([4, 1]), X[:1000], y[:1000], X[1000:], y[1000:], FitConfig(lamb=2e-3))
    imp = edge_importance(m, X)[0][0]
    assert imp[2] > 5 * imp[0] and imp[2] > 5 * imp[1]
    assert imp[3] > 2 * imp[0]
    m = prune(m, X, threshold=0.1)
    assert m.layers[0].mask[0, 2] == 1 and m.layers[0].mask[0, 3] == 1
    assert m.layers[0].mask[0, 0] == 0 and m.layers[0].mask[0, 1] == 0
    assert m.n_active_edges() == 2


def test_symbolic_fit_identifies_simple_shapes():
    p = np.linspace(0, 1, 120)
    lin = symbolic_fit(p, 2.0 * p - 0.5)
    assert lin["name"] == "linear" and lin["r2"] > 0.999
    sig = symbolic_fit(p, 1.5 * np.tanh(10 * (p - 0.4)) + 0.2)
    assert sig["name"] == "sigmoid-like" and sig["r2"] > 0.99
    assert np.allclose(eval_fit(sig, p), 1.5 * np.tanh(10 * (p - 0.4)) + 0.2, atol=0.1)
    assert "tanh" in sig["formula"]


def test_sparsity_penalty_is_nonnegative_and_shrinks_with_zero_weights():
    m = SparseKAN([4, 1])
    X = torch.randn(50, 4)
    l1, ent = m.sparsity_penalty(X)
    assert l1 > 0 and ent >= 0
    for layer in m.layers:
        layer.mask.zero_()
    assert m.sparsity_penalty(X)[0] == 0
