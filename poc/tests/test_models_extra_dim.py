import torch

from models import KANHead, StandardFFNHead


def test_ffn_extra_dim_zero_matches_original_behavior():
    head = StandardFFNHead(in_dim=768, hidden=16, extra_dim=0)
    assert head.norm.normalized_shape == (768,)
    x = torch.randn(4, 768)
    y = head(x)
    assert y.shape == (4,)
    assert torch.isfinite(y).all()


def test_kan_extra_dim_zero_matches_original_behavior():
    head = KANHead(in_dim=768, hidden=16, extra_dim=0)
    assert head.norm.normalized_shape == (768,)
    x = torch.randn(4, 768)
    y = head(x)
    assert y.shape == (4,)
    assert torch.isfinite(y).all()


def test_ffn_extra_dim_excludes_extras_from_layernorm():
    # The whole point of extra_dim: the LayerNorm should only ever see the embedding portion, not the
    # extra (e.g. overlap) features -- otherwise a single extra scalar gets diluted by 768 embedding
    # dims (see models.py docstring on why this was added).
    head = StandardFFNHead(in_dim=770, hidden=16, extra_dim=2)
    assert head.norm.normalized_shape == (768,)


def test_kan_extra_dim_excludes_extras_from_layernorm():
    head = KANHead(in_dim=770, hidden=16, extra_dim=2)
    assert head.norm.normalized_shape == (768,)


def test_ffn_forward_with_extra_dim_runs_and_is_finite():
    head = StandardFFNHead(in_dim=770, hidden=16, extra_dim=2)
    x = torch.randn(5, 770)
    y = head(x)
    assert y.shape == (5,)
    assert torch.isfinite(y).all()


def test_kan_forward_with_extra_dim_runs_and_is_finite():
    head = KANHead(in_dim=770, hidden=16, extra_dim=2)
    x = torch.randn(5, 770)
    y = head(x)
    assert y.shape == (5,)
    assert torch.isfinite(y).all()


def test_extra_dim_features_still_affect_output():
    # Changing only the extra (non-normalized) features should change the output -- they must not be
    # silently dropped or zeroed by the forward pass.
    head = StandardFFNHead(in_dim=770, hidden=16, extra_dim=2)
    torch.manual_seed(0)
    x1 = torch.randn(1, 770)
    x2 = x1.clone()
    x2[0, -2:] = x1[0, -2:] + 5.0
    with torch.no_grad():
        y1 = head(x1)
        y2 = head(x2)
    assert not torch.allclose(y1, y2)


def test_gradients_flow_with_extra_dim():
    head = KANHead(in_dim=770, hidden=16, extra_dim=2)
    x = torch.randn(3, 770, requires_grad=True)
    y = head(x).sum()
    y.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
