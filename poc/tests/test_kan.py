import torch

from kan import KANLinear


def test_forward_shape():
    layer = KANLinear(in_features=10, out_features=4)
    x = torch.randn(8, 10)
    y = layer(x)
    assert y.shape == (8, 4)


def test_gradients_flow():
    layer = KANLinear(in_features=6, out_features=3)
    x = torch.randn(5, 6, requires_grad=True)
    y = layer(x).sum()
    y.backward()
    assert layer.base_weight.grad is not None
    assert layer.spline_weight.grad is not None
    assert torch.isfinite(layer.base_weight.grad).all()
    assert torch.isfinite(layer.spline_weight.grad).all()


def test_output_finite_within_and_beyond_grid_range():
    layer = KANLinear(in_features=4, out_features=2, grid_min=-3, grid_max=3)
    x = torch.tensor([[-10.0, 0.0, 2.9, 10.0]] * 3)
    y = layer(x)
    assert torch.isfinite(y).all()


def test_edge_function_matches_manual_forward_for_single_edge():
    # A layer with in_features=1 so the full forward IS the single edge function.
    layer = KANLinear(in_features=1, out_features=1)
    x_vals = torch.linspace(-2.5, 2.5, 20)
    via_edge_function = layer.edge_function(in_idx=0, out_idx=0, x_vals=x_vals)
    via_forward = layer(x_vals.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(via_edge_function, via_forward, atol=1e-5)


def test_top_edges_returns_k_indices():
    layer = KANLinear(in_features=20, out_features=3)
    idx = layer.top_edges(out_idx=0, k=5)
    assert len(idx) == 5
    assert len(set(idx)) == 5
    assert all(0 <= i < 20 for i in idx)


def test_stacked_kan_layers_train_without_nan():
    torch.manual_seed(0)
    l1 = KANLinear(8, 16)
    l2 = KANLinear(16, 1)
    x = torch.randn(32, 8)
    y = torch.randint(0, 2, (32,)).float()
    opt = torch.optim.Adam(list(l1.parameters()) + list(l2.parameters()), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(10):
        opt.zero_grad()
        logits = l2(l1(x)).squeeze(-1)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
