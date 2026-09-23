"""A from-scratch Kolmogorov-Arnold Network (KAN) linear layer.

Each input-output edge carries a learnable function phi(x) = base(x) + spline(x):
  - base(x)   = SiLU(x) scaled by a learned weight (residual path, like a normal Linear)
  - spline(x) = a learned linear combination of B-spline basis functions of x

This is the standard KAN formulation (Liu et al., 2024) evaluated with a
vectorized Cox-de Boor recursion so it runs as plain PyTorch ops.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def b_spline_basis(x: torch.Tensor, grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """Evaluate all B-spline basis functions of a given order at x.

    x: arbitrary shape (...,)
    grid: 1D knot vector, shape (G,)
    returns: (..., G - spline_order - 1) basis values
    """
    x = x.unsqueeze(-1)
    bases = ((x >= grid[:-1]) & (x < grid[1:])).to(x.dtype)
    for k in range(1, spline_order + 1):
        left_num = x - grid[: -(k + 1)]
        left_den = grid[k:-1] - grid[: -(k + 1)]
        right_num = grid[k + 1 :] - x
        right_den = grid[k + 1 :] - grid[1:-k]
        bases = (left_num / left_den) * bases[..., :-1] + (right_num / right_den) * bases[..., 1:]
    return bases


class KANLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_min: float = -3.0,
        grid_max: float = 3.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_min = grid_min
        self.grid_max = grid_max

        h = (grid_max - grid_min) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + grid_min
        self.register_buffer("grid", grid)  # (grid_size + 2*spline_order + 1,)

        num_basis = grid_size + spline_order
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, num_basis))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.1)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_features) -> (batch, in_features, grid_size + spline_order)
        return b_spline_basis(x, self.grid, self.spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clamped = x.clamp(self.grid_min, self.grid_max - 1e-4)
        base_out = F.linear(F.silu(x), self.base_weight)
        bases = self.b_splines(x_clamped)
        spline_out = torch.einsum("bik,oik->bo", bases, self.spline_weight)
        return base_out + spline_out + self.bias

    @torch.no_grad()
    def edge_function(self, in_idx: int, out_idx: int, x_vals: torch.Tensor) -> torch.Tensor:
        """Evaluate the learned phi(x) for a single (in_idx -> out_idx) edge, for plotting."""
        x_clamped = x_vals.clamp(self.grid_min, self.grid_max - 1e-4)
        bases = self.b_splines(x_clamped)  # (n, grid_size + spline_order)
        spline_part = (bases * self.spline_weight[out_idx, in_idx]).sum(-1)
        base_part = F.silu(x_vals) * self.base_weight[out_idx, in_idx]
        return base_part + spline_part + self.bias[out_idx] / self.in_features

    @torch.no_grad()
    def top_edges(self, out_idx: int, k: int = 4):
        """Return the k input indices with the largest-magnitude learned function for out_idx."""
        strength = self.spline_weight[out_idx].abs().sum(-1) + self.base_weight[out_idx].abs()
        return torch.topk(strength, k=min(k, self.in_features)).indices.tolist()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
