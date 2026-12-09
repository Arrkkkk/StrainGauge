"""Stage-A prior density and the spin draw used by the reference posteriors (Phase 4b).

Stage A infers ``theta_A = (Mc, q, chi_eff, d_L, cos iota)``. The simulator's prior
(:mod:`straingauge.sim.priors`, BLUEPRINT.md section 8.1) is uniform in
``(Mc, q, chi1z, chi2z)`` on the allowed mass region, ``p(d_L) ∝ d_L^2`` and uniform in
``cos iota``. Its density on ``theta_A`` is

    p_A = p(Mc, q) p(chi_eff | q) p(d_L) p(cos iota),

with ``p(Mc, q) = 1 / A`` on the allowed region (:class:`IntrinsicPrior`, including the
component-mass truncation) and ``p(chi_eff | q)`` the trapezoid below.

Spins
-----
With ``chi1z, chi2z ~ U(lo, hi)`` independently and ``s = (1 + q) chi_eff =
chi1z + q chi2z``, the density of ``s`` is the convolution of ``U(lo, hi)`` with
``U(q lo, q hi)``: the length of the feasible ``chi1z`` segment
``[max(lo, s - q hi), min(hi, s - q lo)]`` divided by ``q (hi - lo)^2``. Then
``p(chi_eff | q) = (1 + q) p_s((1 + q) chi_eff)``.

Conditional draw (Jacobian argument): change variables ``(chi1z, chi2z) ->
(chi1z, chi_eff)`` with ``chi2z = ((1 + q) chi_eff - chi1z) / q``. The Jacobian
``|d chi2z / d chi_eff| = (1 + q) / q`` does not depend on ``chi1z``, and the joint
density of ``(chi1z, chi2z)`` is constant on the square, so ``p(chi1z | q, chi_eff)``
is uniform on the feasible segment. Drawing ``chi1z`` uniformly there and solving for
``chi2z`` therefore samples the prior's conditional exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .priors import PowerLaw, priors_from_config


def chi1_segment(
    q: np.ndarray, chi_eff: np.ndarray, chi: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Feasible ``chi1z`` interval ``(lo, hi)`` given ``q`` and ``chi_eff``; empty when
    ``lo > hi``."""
    lo, hi = chi
    s = (1.0 + np.asarray(q)) * np.asarray(chi_eff)
    return np.maximum(lo, s - q * hi), np.minimum(hi, s - q * lo)


def chi_eff_pdf(chi_eff: np.ndarray, q: np.ndarray, chi: tuple[float, float]) -> np.ndarray:
    """``p(chi_eff | q)`` for independent uniform aligned spins on ``chi``."""
    lo, hi = chi
    a, b = chi1_segment(q, chi_eff, chi)
    return (1.0 + q) * np.maximum(b - a, 0.0) / (q * (hi - lo) ** 2)


def draw_spins(
    q: np.ndarray, chi_eff: np.ndarray, chi: tuple[float, float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``(chi1z, chi2z)`` from the prior conditional on ``(q, chi_eff)`` (module docstring).

    Rows with an empty feasible segment (``chi_eff`` outside its support for that ``q``)
    give NaN.
    """
    q, chi_eff = np.asarray(q, dtype=float), np.asarray(chi_eff, dtype=float)
    a, b = chi1_segment(q, chi_eff, chi)
    ok = b >= a
    chi1 = np.where(ok, a + (b - a) * rng.random(q.shape), np.nan)
    chi2 = ((1.0 + q) * chi_eff - chi1) / q
    return chi1, chi2


class StageAPrior:
    """Density of the simulator prior on ``(Mc, q, chi_eff, d_L, cos iota)``.

    Parameters
    ----------
    sim_cfg : mapping
        Phase 2 config (``priors`` block).
    """

    def __init__(self, sim_cfg: Mapping[str, Any]) -> None:
        self.intrinsic, _ = priors_from_config(sim_cfg)
        p = sim_cfg["priors"]
        self.chi = tuple(float(v) for v in p["chi"])
        self.distance = PowerLaw(2.0, *p["luminosity_distance"])

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        """``log p_A`` [N] for ``theta`` [N, 5] (Msun, -, -, Mpc, -); ``-inf`` outside."""
        theta = np.asarray(theta, dtype=float)
        mc, q, ce, dl, ci = theta.T
        ok = self.intrinsic.allowed(mc, q)
        lp = np.where(ok, -np.log(self.intrinsic.area), -np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = lp + np.log(chi_eff_pdf(ce, np.where(ok, q, 1.0), self.chi))
            lp = lp + self.distance.log_prob(dl)
            lp = lp + np.where(np.abs(ci) <= 1.0, np.log(0.5), -np.inf)
        return np.where(np.isnan(lp), -np.inf, lp)
