"""CPU tests for the language-model experiments (intrinsic_probe.py and joint_kan_lm.py). No GPU, model download or network is needed."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import intrinsic_probe as ip
import joint_kan_lm as jk

D = 896


def test_adapters_start_as_an_exact_identity():
    """Inserted into a pretrained model, an adapter must not change anything until it has been trained."""
    h = torch.randn(2, 7, D)
    for adapter in (jk.FFNAdapter(D), jk.KANAdapter(D)):
        assert torch.count_nonzero(adapter(h)) == 0
        assert adapter(h).shape == h.shape


def test_gradients_reach_the_adapters():
    h = torch.randn(4, 5, D)
    for adapter in (jk.FFNAdapter(D), jk.KANAdapter(D)):
        (adapter(h) * torch.randn(4, 5, D)).sum().backward()
        last = adapter.up if isinstance(adapter, jk.FFNAdapter) else adapter.k2
        assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in last.parameters())


def test_the_two_adapters_have_about_the_same_number_of_parameters():
    ffn, kan = jk.n_params(jk.FFNAdapter(D)), jk.n_params(jk.KANAdapter(D))
    assert abs(ffn - kan) / ffn < 0.2, (ffn, kan)


def test_kan_adapter_can_learn_a_nonzero_function_after_one_step():
    torch.manual_seed(0)
    adapter = jk.KANAdapter(64, r=4)
    h = torch.randn(32, 64)
    target = torch.randn(32, 64)
    opt = torch.optim.Adam(adapter.parameters(), lr=0.05)
    for _ in range(30):
        opt.zero_grad()
        loss = ((adapter(h) - target) ** 2).mean()
        loss.backward()
        opt.step()
    assert torch.count_nonzero(adapter(h)) > 0 and loss.item() < ((0 - target) ** 2).mean().item()


def test_linear_probe_separates_a_linearly_separable_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 20)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)
    p = ip.linear_probe(X[:400], y[:400], X[400:])
    assert roc_auc_score(y[400:], p) > 0.95 and p.shape == (200,)


def test_paired_reports_an_interval_around_the_mean_difference():
    out = ip.paired([0.80, 0.82, 0.81, 0.83], [0.78, 0.80, 0.80, 0.81])
    assert abs(out["mean_diff_auroc"] - 0.0175) < 1e-9
    assert out["ci95"][0] <= out["mean_diff_auroc"] <= out["ci95"][1]
    assert ip.paired([0.5, 0.5], [0.5, 0.5])["wilcoxon_p"] == 1.0          # identical scores: no difference to test


def test_auroc_helper_returns_nan_when_only_one_class_is_present():
    assert np.isnan(jk.auroc(np.zeros(5), np.arange(5)))
    assert jk.auroc(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])) == 1.0


def test_train_head_runs_on_the_default_device_and_returns_a_cpu_model():
    from models import KANHead
    from train import predict_proba, train_head
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 16)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)
    m, _ = train_head(KANHead(16, 8, extra_dim=0), X[:200], y[:200], X[200:250], y[200:250], epochs=5, batch_size=64)
    assert next(m.parameters()).device.type == "cpu"
    assert predict_proba(m, X[250:]).shape == (50,)
