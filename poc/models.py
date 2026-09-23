"""The two hallucination-head architectures under comparison: standard FFN vs KAN."""
import torch
import torch.nn as nn

from kan import KANLinear

EMBED_DIM = 768
HIDDEN_DIM = 32


class StandardFFNHead(nn.Module):
    """Transformer-FFN-style head: Linear -> GELU -> Linear, same shape as the KAN head."""

    def __init__(self, in_dim: int = EMBED_DIM, hidden: int = HIDDEN_DIM, extra_dim: int = 0):
        super().__init__()
        # extra_dim (e.g. the explicit context-answer overlap feature) is kept OUT of the embedding's
        # LayerNorm: normalizing it jointly with 768 embedding dims let the embedding dominate and
        # diluted the one feature that reliably signals truth vs. false (see data.overlap_feature) --
        # a hard-to-diagnose case where a near-verbatim, overlap=1.0 answer still scored ~99%
        # hallucinated because the embedding half outvoted it.
        self.extra_dim = extra_dim
        self.norm = nn.LayerNorm(in_dim - extra_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.extra_dim > 0:
            embed, extra = x[..., : -self.extra_dim], x[..., -self.extra_dim :]
            x = torch.cat([self.norm(embed), extra], dim=-1)
        else:
            x = self.norm(x)
        x = self.act(self.fc1(x))
        return self.fc2(x).squeeze(-1)


class KANHead(nn.Module):
    """Same depth/width as StandardFFNHead, but each layer is a KANLinear (learnable edge functions)."""

    def __init__(
        self,
        in_dim: int = EMBED_DIM,
        hidden: int = HIDDEN_DIM,
        grid_size: int = 5,
        spline_order: int = 3,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.extra_dim = extra_dim
        self.norm = nn.LayerNorm(in_dim - extra_dim)
        self.kan1 = KANLinear(in_dim, hidden, grid_size=grid_size, spline_order=spline_order)
        self.kan2 = KANLinear(hidden, 1, grid_size=grid_size, spline_order=spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.extra_dim > 0:
            embed, extra = x[..., : -self.extra_dim], x[..., -self.extra_dim :]
            x = torch.cat([self.norm(embed), extra], dim=-1)
        else:
            x = self.norm(x)
        x = self.kan1(x)
        x = self.kan2(x)
        return x.squeeze(-1)


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
