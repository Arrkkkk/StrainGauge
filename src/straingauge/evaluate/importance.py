"""Importance-sampled reference posteriors for stage A (Phase 4b).

Target: the simulator's posterior over ``(Mc, q, chi1z, chi2z, d_L, cos iota, psi)``
given the data and the known sky, with ``phi_c`` and ``delta_tc`` marginalised
analytically (:class:`straingauge.likelihood.WhitenedLikelihood`).

Proposal: ``theta_A = (Mc, q, chi_eff, d_L, cos iota)`` from the trained flow, then
``chi1z`` from the prior conditional on ``(q, chi_eff)`` (``chi2z`` solved;
:func:`straingauge.sim.stage_a_prior.draw_spins`) and ``psi`` from its uniform prior.
The conditional factors are the prior's own, so they cancel in the weight::

    w = L_marg(theta) p_A(theta_A) / q_flow(theta_A)

with ``p_A`` the stage-A prior density (:class:`~straingauge.sim.stage_a_prior.
StageAPrior`). With ``psi_points = K > 1`` the likelihood is averaged over the periodic
grid ``psi_0 + k pi / K`` (random ``psi_0``), an unbiased estimate of the average over
the uniform ``psi`` prior with lower variance.

The weights give the effective sample size ``ESS = (sum w)^2 / sum w^2``, the
efficiency ``ESS / N`` and the log Bayes factor against the noise-only model
``log mean w`` (the likelihood is ``L / L_noise``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..likelihood import WhitenedLikelihood, logmeanexp
from ..sim.stage_a_prior import StageAPrior, draw_spins


def normalised_weights(log_w: np.ndarray) -> np.ndarray:
    """Weights summing to one (zero where ``log_w = -inf``)."""
    log_w = np.asarray(log_w, dtype=float)
    m = np.max(log_w)
    w = np.exp(log_w - m)
    return w / w.sum()


def effective_sample_size(log_w: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""
    w = normalised_weights(log_w)
    return float(1.0 / np.sum(w**2))


def log_evidence(log_w: np.ndarray) -> float:
    """``log mean w`` over all proposals, including zero weights."""
    return float(logmeanexp(np.asarray(log_w, dtype=float)))


def resample(log_w: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """``m`` indices drawn with replacement with probability ``w``."""
    return rng.choice(len(log_w), size=m, replace=True, p=normalised_weights(log_w))


def summarise_weights(log_w: np.ndarray) -> dict[str, float]:
    """ESS, efficiency, log evidence and the largest normalised weight."""
    ess = effective_sample_size(log_w)
    return {
        "n": int(len(log_w)),
        "ess": ess,
        "efficiency": ess / len(log_w),
        "log_evidence": log_evidence(log_w),
        "max_weight": float(normalised_weights(log_w).max()),
        "n_zero_weight": int(np.sum(~np.isfinite(log_w))),
    }


def reference_posterior(
    model: Any,
    likelihood: WhitenedLikelihood,
    prior: StageAPrior,
    waveform: Callable[[np.ndarray], np.ndarray],
    data: torch.Tensor,
    sky: np.ndarray,
    *,
    n: int,
    psi_points: int = 1,
    rng: np.random.Generator,
    torch_seed: int,
    n_resample: int = 5000,
    batch: int = 2000,
) -> dict[str, Any]:
    """Importance-sampled reference posterior for one injection.

    Parameters
    ----------
    model : PosteriorModel
    likelihood : WhitenedLikelihood
        Built on the same whitened data.
    prior : StageAPrior
    waveform : callable
        ``h0 [B, F] = waveform(intrinsic [B, 4])`` (``Mc, q, chi1z, chi2z``).
    data : complex tensor [1, D, F]
        Whitened data for the network.
    sky : ndarray [2]
        ``(ra, dec)``, rad.
    n : int
        Proposals.
    psi_points : int
        ``K``, polarisation grid points per proposal.
    rng : numpy Generator
        Spins, ``psi`` and resampling.
    torch_seed : int
        Seed of the flow samples.

    Returns
    -------
    dict
        ``theta`` [n, 5] proposals (``theta_A``), ``spins`` [n, 2], ``psi`` [n]
        (``psi_0``), ``log_q``, ``log_prior``, ``log_like`` and ``log_w`` [n],
        ``samples`` [n_resample, 5] (reweighted ``theta_A``), the
        :func:`summarise_weights` entries, ``psi_points`` and ``seconds``.
    """
    t0 = time.monotonic()
    torch.manual_seed(torch_seed)
    sky_t = torch.as_tensor(np.asarray(sky, dtype=np.float32))[None]
    theta_t, log_q_t = model.sample_and_log_prob(n, data, sky_t)
    theta, log_q = theta_t.numpy(), log_q_t.numpy()
    log_prior = prior.log_prob(theta)
    chi1, chi2 = draw_spins(theta[:, 1], theta[:, 2], prior.chi, rng)
    psi0 = rng.uniform(0.0, np.pi, n)
    log_like = np.full(n, -np.inf)
    ok = np.isfinite(log_prior) & np.isfinite(log_q) & np.isfinite(chi1)
    idx = np.flatnonzero(ok)
    for i in range(0, len(idx), batch):
        r = idx[i : i + batch]
        intr = np.stack([theta[r, 0], theta[r, 1], chi1[r], chi2[r]], axis=1)
        h0 = waveform(intr)
        ext = {
            "luminosity_distance": theta[r, 3],
            "inclination": np.arccos(np.clip(theta[r, 4], -1.0, 1.0)),
            "ra": np.full(len(r), sky[0]),
            "dec": np.full(len(r), sky[1]),
            "phase": np.zeros(len(r)),
            "delta_tc": np.zeros(len(r)),
        }
        per_psi = []
        for k in range(psi_points):
            ext["polarization"] = np.remainder(psi0[r] + k * np.pi / psi_points, np.pi)
            per_psi.append(likelihood.log_likelihood_marginalised(h0, ext))
        log_like[r] = logmeanexp(np.stack(per_psi, axis=-1), axis=-1)
    log_w = np.where(ok, log_like + log_prior - log_q, -np.inf)
    out: dict[str, Any] = {
        "theta": theta,
        "spins": np.stack([chi1, chi2], axis=1),
        "psi": psi0,
        "log_q": log_q,
        "log_prior": log_prior,
        "log_like": log_like,
        "log_w": log_w,
        "psi_points": int(psi_points),
    }
    out.update(summarise_weights(log_w))
    out["samples"] = theta[resample(log_w, n_resample, rng)]
    out["seconds"] = time.monotonic() - t0
    return out
