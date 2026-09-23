"""Per-prediction KAN explanation: which hidden unit's learned function drove THIS specific score.

This goes one step past the static function-visualization plot in visualize.py -- instead of
showing the strongest edges on average, it decomposes one live prediction into its per-edge
contributions and identifies exactly where on the learned curve this example landed.
"""
import numpy as np
import torch
import torch.nn.functional as F

from models import KANHead


@torch.no_grad()
def explain_kan(kan_head: KANHead, x: torch.Tensor) -> dict:
    """x: (in_dim,) raw embedding (pre-norm), plus any extra_dim features appended at the end (kept
    out of the embedding LayerNorm -- see KANHead.forward). Returns per-hidden-unit contribution to
    the final logit."""
    x = x.unsqueeze(0)
    if kan_head.extra_dim > 0:
        embed, extra = x[..., : -kan_head.extra_dim], x[..., -kan_head.extra_dim :]
        xn = torch.cat([kan_head.norm(embed), extra], dim=-1)
    else:
        xn = kan_head.norm(x)
    h = kan_head.kan1(xn)  # (1, hidden)

    layer2 = kan_head.kan2
    h_clamped = h.clamp(layer2.grid_min, layer2.grid_max - 1e-4)
    bases = layer2.b_splines(h_clamped)[0]  # (hidden, K)
    spline_contrib = (bases * layer2.spline_weight[0]).sum(-1)  # (hidden,)
    base_contrib = F.silu(h[0]) * layer2.base_weight[0]  # (hidden,)
    contributions = (spline_contrib + base_contrib).numpy()
    hidden_values = h[0].numpy()

    top_idx = int(np.argmax(np.abs(contributions)))
    ranked = np.argsort(-np.abs(contributions))[:5].tolist()

    return {
        "hidden_values": hidden_values,
        "contributions": contributions,
        "top_idx": top_idx,
        "top_contribution": float(contributions[top_idx]),
        "top5_idx": ranked,
        "logit_from_kan2": float(contributions.sum() + layer2.bias[0].item()),
    }
