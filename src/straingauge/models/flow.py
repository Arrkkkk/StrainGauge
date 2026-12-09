"""Posterior model: embedding + conditional neural spline flow (BLUEPRINT.md section 9).

``log_prob`` and ``sample`` work in physical units. The flow models standardised logit
parameters ``z`` (:class:`ParameterMap`); densities include the map's log-Jacobian, so
``log q(theta | d) = log q_z(z | d) + log|dz/dtheta|``.

Stage A conditions on the known sky position through the features
``(cos ra, sin ra, sin dec)`` concatenated to the embedding output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import zuko
from torch import nn

from .embedding import Embedding
from .transforms import ParameterMap

SKY_FEATURES = 3


def sky_features(sky: torch.Tensor) -> torch.Tensor:
    """``(cos ra, sin ra, sin dec)`` [B, 3] from ``(ra, dec)`` [B, 2] (rad)."""
    ra, dec = sky[..., 0], sky[..., 1]
    return torch.stack([torch.cos(ra), torch.sin(ra), torch.sin(dec)], dim=-1)


class PosteriorModel(nn.Module):
    """Neural posterior ``q(theta | d, sky)``.

    Parameters
    ----------
    bounds : sequence of (lo, hi)
        Prior support per inferred parameter (physical units).
    n_detectors, n_freq : int
    embedding : mapping
        ``rank``, ``width``, ``blocks``, ``out_features`` for :class:`Embedding`.
    flow : mapping
        ``transforms``, ``bins``, ``hidden`` (list of int) for ``zuko.flows.NSF``.
    periodic : sequence of bool, optional
    """

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        n_detectors: int,
        n_freq: int,
        embedding: Mapping[str, Any],
        flow: Mapping[str, Any],
        periodic: Sequence[bool] = (),
    ) -> None:
        super().__init__()
        self.params = ParameterMap(bounds, periodic)
        self.embedding = Embedding(
            n_detectors,
            n_freq,
            int(embedding["rank"]),
            int(embedding["width"]),
            int(embedding["blocks"]),
            int(embedding["out_features"]),
        )
        self.flow = zuko.flows.NSF(
            features=len(bounds),
            context=int(embedding["out_features"]) + SKY_FEATURES,
            transforms=int(flow["transforms"]),
            bins=int(flow["bins"]),
            hidden_features=tuple(int(h) for h in flow["hidden"]),
        )

    def context(self, data: torch.Tensor, sky: torch.Tensor, *, amp: bool = False) -> torch.Tensor:
        """Context [B, out_features + 3] from whitened data [B, D, F] and sky
        [B, 2]. ``amp`` runs the embedding under float16 autocast (optional) and returns
        the context in float32, the flow's precision."""
        with torch.autocast(data.device.type, dtype=torch.float16, enabled=amp):
            e = self.embedding(data)
        if amp:
            e = e.float()
        return torch.cat([e, sky_features(sky).to(e.dtype)], dim=-1)

    def log_prob(
        self, theta: torch.Tensor, data: torch.Tensor, sky: torch.Tensor, *, amp: bool = False
    ) -> torch.Tensor:
        """``log q(theta | d)`` [B] in physical units (float32)."""
        z, logdet = self.params(theta)
        ctx = self.context(data, sky, amp=amp)
        return self.flow(ctx).log_prob(z.to(ctx.dtype)) + logdet.to(ctx.dtype)

    @torch.no_grad()
    def log_prob_shared(
        self, theta: torch.Tensor, data: torch.Tensor, sky: torch.Tensor, *, batch: int = 65536
    ) -> torch.Tensor:
        """``log q(theta_i | d)`` [N] (float64) for many ``theta`` [N, P] (physical units)
        and one observation ``data`` [1, D, F], ``sky`` [1, 2].

        Same density as :meth:`log_prob` (including the log-Jacobian of the parameter
        map, so it is a density in physical units), but the embedding runs once.
        """
        ctx = self.context(data, sky)  # [1, C]
        dist = self.flow(ctx)
        out = []
        for i in range(0, len(theta), batch):
            z, logdet = self.params(theta[i : i + batch])
            out.append(dist.log_prob(z.to(ctx.dtype)).double() + logdet)
        return torch.cat(out)

    @torch.no_grad()
    def sample_and_log_prob(
        self, n: int, data: torch.Tensor, sky: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` samples [n, P] (float64, physical units) for one observation and their
        ``log q`` [n] (float64, physical-space density)."""
        ctx = self.context(data, sky)
        dist = self.flow(ctx)
        z = dist.sample((n,))  # [n, 1, P]
        lq = dist.log_prob(z)[:, 0].double()
        theta = self.params.inverse(z[:, 0])
        _, logdet = self.params(theta)
        return theta, lq + logdet

    @torch.no_grad()
    def sample(self, n: int, data: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
        """Posterior samples [B, n, P] (float64, physical units)."""
        ctx = self.context(data, sky)
        z = self.flow(ctx).sample((n,))  # [n, B, P]
        return self.params.inverse(z).transpose(0, 1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
