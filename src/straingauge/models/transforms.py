"""Maps between physical parameters and the flow's unbounded, standardised space.

BLUEPRINT.md section 9: "parameters are mapped to unbounded or standardised space using
statistics stored with the checkpoint". Each parameter ``x`` with prior support
``(lo, hi)`` is mapped as::

    u = (x - lo) / (hi - lo)            in (0, 1)
    y = log(u / (1 - u))                logit, unbounded
    z = (y - mean) / std                standardised (mean, std stored as buffers)

so every flow sample maps back inside the prior box. A periodic parameter (stage B:
``ra``, ``polarization``, ``phase``) is first wrapped into ``[lo, lo + period)``; the
logit then treats it as bounded (the flow does not model the wrap-around).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def wrap_periodic(x: torch.Tensor, lo: float, period: float) -> torch.Tensor:
    """Wrap ``x`` into ``[lo, lo + period)``."""
    return lo + torch.remainder(x - lo, period)


class ParameterMap(nn.Module):
    """Bounded-logit and standardisation map for ``P`` parameters.

    Parameters
    ----------
    bounds : sequence of (lo, hi)
        Prior support of each parameter (physical units).
    periodic : sequence of bool, optional
        Wrap the parameter into ``[lo, hi)`` before the logit.

    Buffers ``lo``, ``hi``, ``mean`` and ``std`` (float64, [P]) are saved with the
    model state; ``mean`` and ``std`` are set by :meth:`fit`.
    """

    def __init__(self, bounds: Sequence[tuple[float, float]], periodic: Sequence[bool] = ()):
        super().__init__()
        b = torch.tensor(bounds, dtype=torch.float64)
        self.register_buffer("lo", b[:, 0].clone())
        self.register_buffer("hi", b[:, 1].clone())
        self.register_buffer("mean", torch.zeros(len(b), dtype=torch.float64))
        self.register_buffer("std", torch.ones(len(b), dtype=torch.float64))
        per = list(periodic) or [False] * len(b)
        self.register_buffer("periodic", torch.tensor(per, dtype=torch.bool))

    def _unit(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float64)
        wrapped = wrap_periodic(x, self.lo, self.hi - self.lo)
        x = torch.where(self.periodic, wrapped, x)
        return (x - self.lo) / (self.hi - self.lo)

    def logit(self, x: torch.Tensor) -> torch.Tensor:
        """Unstandardised logit ``y`` [..., P] (float64)."""
        u = self._unit(x)
        return torch.log(u) - torch.log1p(-u)

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        """Set ``mean`` and ``std`` from prior samples ``x`` [N, P]."""
        y = self.logit(x)
        self.mean.copy_(y.mean(0))
        self.std.copy_(y.std(0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(z, log|dz/dx|)``: z [..., P] float64, log-Jacobian [...] float64."""
        u = self._unit(x)
        z = (torch.log(u) - torch.log1p(-u) - self.mean) / self.std
        logdet = -(
            torch.log(self.std) + torch.log(self.hi - self.lo) + torch.log(u) + torch.log1p(-u)
        )
        return z, logdet.sum(-1)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Physical parameters [..., P] (float64) from standardised ``z``."""
        y = z.to(torch.float64) * self.std + self.mean
        return self.lo + (self.hi - self.lo) * torch.sigmoid(y)
