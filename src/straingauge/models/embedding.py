"""Embedding network (BLUEPRINT.md section 9).

Whitened complex data [B, D, F] -> per-detector trainable linear projection,
initialised with a per-detector signal SVD basis (:func:`basis_weight`) -> residual MLP
(LayerNorm, GELU) -> context vector.
"""

from __future__ import annotations

import torch
from torch import nn


def basis_weight(vh: torch.Tensor) -> torch.Tensor:
    """Real weights [D, 2r, 2F] equal to projecting onto ``vh`` [D, r, F].

    With ``x = xr + i xi`` and coefficients ``c = x @ vh^H``::

        Re c = xr @ Re(vh)^T + xi @ Im(vh)^T
        Im c = xi @ Re(vh)^T - xr @ Im(vh)^T

    so on the real input ``[xr, xi]`` the rows are ``[Re vh, Im vh]`` (real parts)
    and ``[-Im vh, Re vh]`` (imaginary parts).
    """
    vr, vi = vh.real, vh.imag
    top = torch.cat([vr, vi], dim=-1)
    bottom = torch.cat([-vi, vr], dim=-1)
    return torch.cat([top, bottom], dim=-2)


class DetectorProjection(nn.Module):
    """Per-detector linear map ``[B, D, F]`` complex -> ``[B, D * 2r]`` real."""

    def __init__(self, n_detectors: int, n_freq: int, rank: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_detectors, 2 * rank, 2 * n_freq))
        self.bias = nn.Parameter(torch.zeros(n_detectors, 2 * rank))
        nn.init.normal_(self.weight, std=(2 * n_freq) ** -0.5)

    @torch.no_grad()
    def init_from_basis(self, vh: torch.Tensor) -> None:
        """Set the weights to the projection onto ``vh`` [D, r, F] (orthonormal rows)."""
        self.weight.copy_(basis_weight(vh).to(self.weight.dtype))
        self.bias.zero_()

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        x = torch.cat([data.real, data.imag], dim=-1).to(self.weight.dtype)  # [B, D, 2F]
        y = torch.einsum("bdf,dof->bdo", x, self.weight) + self.bias
        return y.flatten(1)


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block: ``x + W2 GELU(W1 LayerNorm(x))``."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Embedding(nn.Module):
    """Whitened data [B, D, F] complex -> context [B, out_features].

    Parameters
    ----------
    n_detectors, n_freq : int
    rank : int
        Projection rank per detector (the SVD initialisation).
    width : int
        Residual MLP width.
    blocks : int
        Number of residual blocks.
    out_features : int
        Context size.
    """

    def __init__(
        self,
        n_detectors: int,
        n_freq: int,
        rank: int,
        width: int,
        blocks: int,
        out_features: int,
    ) -> None:
        super().__init__()
        self.projection = DetectorProjection(n_detectors, n_freq, rank)
        self.inp = nn.Linear(n_detectors * 2 * rank, width)
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out_features))

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(self.projection(data))))
