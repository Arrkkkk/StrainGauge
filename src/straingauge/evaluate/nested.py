"""Nested-sampling cross-check of the stage-A reference posteriors (optional dynesty).

Seven sampled parameters ``x = (Mc, q, chi1z, chi2z, d_L, cos iota, psi)``; ``phi_c`` and
``delta_tc`` are marginalised analytically by
:meth:`straingauge.likelihood.WhitenedLikelihood.log_likelihood_marginalised`; the sky is
known. The prior transform reproduces the simulator's prior (BLUEPRINT.md section 8.1):
uniform ``Mc``, ``q``, ``chi1z``, ``chi2z`` and ``cos iota``, ``p(d_L) ∝ d_L^2`` by its
inverse CDF, uniform ``psi`` on ``[0, pi)``. The component-mass limits are imposed as
``log L = -inf``, so dynesty's evidence is relative to the bounding box of
``(Mc, q)``; :func:`run_dynesty` adds ``log(box area / allowed area)`` to give the
evidence under the simulator's prior.

dynesty is imported lazily; it is not a core dependency (pinned ``dynesty==3.2.0`` in
the Phase 4b notebook).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..likelihood import WhitenedLikelihood
from ..sim.priors import priors_from_config

log = logging.getLogger(__name__)

NAMES = (
    "chirp_mass",
    "mass_ratio",
    "chi1z",
    "chi2z",
    "luminosity_distance",
    "cos_inclination",
    "polarization",
)


class PriorTransform:
    """Unit cube ``u`` [..., 7] to ``x`` [..., 7] (module docstring)."""

    def __init__(self, sim_cfg: Mapping[str, Any]) -> None:
        p = sim_cfg["priors"]
        self.intrinsic, _ = priors_from_config(sim_cfg)
        self.mc, self.q, self.chi = (
            tuple(map(float, p[k])) for k in ("chirp_mass", "mass_ratio", "chi")
        )
        self.dl = tuple(map(float, p["luminosity_distance"]))

    def __call__(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        x = np.empty_like(u)
        x[..., 0] = self.mc[0] + (self.mc[1] - self.mc[0]) * u[..., 0]
        x[..., 1] = self.q[0] + (self.q[1] - self.q[0]) * u[..., 1]
        x[..., 2] = self.chi[0] + (self.chi[1] - self.chi[0]) * u[..., 2]
        x[..., 3] = self.chi[0] + (self.chi[1] - self.chi[0]) * u[..., 3]
        lo3, hi3 = self.dl[0] ** 3, self.dl[1] ** 3
        x[..., 4] = (lo3 + (hi3 - lo3) * u[..., 4]) ** (1.0 / 3.0)
        x[..., 5] = -1.0 + 2.0 * u[..., 5]
        x[..., 6] = np.pi * u[..., 6]
        return x

    def allowed(self, x: np.ndarray) -> np.ndarray:
        """Component-mass limits on ``x`` [..., 7]."""
        return self.intrinsic.allowed(x[..., 0], x[..., 1])

    @property
    def log_box_over_allowed(self) -> float:
        box = (self.mc[1] - self.mc[0]) * (self.q[1] - self.q[0])
        return float(np.log(box / self.intrinsic.area))


def to_stage_a(x: np.ndarray) -> np.ndarray:
    """``(Mc, q, chi_eff, d_L, cos iota)`` [N, 5] from ``x`` [N, 7]."""
    q = x[:, 1]
    chi_eff = (x[:, 2] + q * x[:, 3]) / (1.0 + q)
    return np.stack([x[:, 0], q, chi_eff, x[:, 4], x[:, 5]], axis=1)


def make_log_likelihood(
    likelihood: WhitenedLikelihood,
    transform: PriorTransform,
    waveform: Callable[[np.ndarray], np.ndarray],
    sky: np.ndarray,
) -> Callable[[np.ndarray], float]:
    """``log L / L_noise`` of one point ``x`` [7], ``-inf`` outside the mass limits."""

    def log_l(x: np.ndarray) -> float:
        if not transform.allowed(x):
            return -np.inf
        h0 = waveform(x[None, :4])
        ext = {
            "luminosity_distance": x[None, 4],
            "inclination": np.arccos(x[None, 5]),
            "ra": np.array([sky[0]]),
            "dec": np.array([sky[1]]),
            "polarization": x[None, 6],
            "phase": np.zeros(1),
            "delta_tc": np.zeros(1),
        }
        return float(likelihood.log_likelihood_marginalised(h0, ext)[0])

    return log_l


_LOG_L: Callable[[np.ndarray], float] | None = None


def _log_l(x: np.ndarray) -> float:
    """Module-level indirection to the active log-likelihood, so that dynesty can pickle
    it by reference (worker pool and checkpoint files)."""
    assert _LOG_L is not None
    return _LOG_L(x)


def sample(
    log_l: Callable[[np.ndarray], float],
    transform: Callable[[np.ndarray], np.ndarray],
    ndim: int,
    *,
    seed: int,
    nlive: int,
    dlogz: float,
    workers: int = 1,
    checkpoint_file: str | Path | None = None,
    checkpoint_every: float = 60.0,
) -> Any:
    """Static nested sampling of ``log_l`` [ndim] -> float; returns dynesty's results.

    ``workers > 1`` evaluates the likelihood in a ``fork`` multiprocessing pool (POSIX
    only; workers inherit the likelihood). Proposals are then batched (queue size
    ``workers``), so the chain differs from a serial run with the same ``seed``.
    With ``checkpoint_file``, the sampler state is saved every ``checkpoint_every`` s and
    an existing file is restored and continued (the transform must be picklable).
    """
    import multiprocessing

    import dynesty

    global _LOG_L
    _LOG_L = log_l
    pool = multiprocessing.get_context("fork").Pool(workers) if workers > 1 else None
    ckpt = (
        {}
        if checkpoint_file is None
        else {"checkpoint_file": str(checkpoint_file), "checkpoint_every": checkpoint_every}
    )
    try:
        if checkpoint_file is not None and Path(checkpoint_file).exists():
            sampler = dynesty.NestedSampler.restore(str(checkpoint_file), pool=pool)
            log.info(
                "restored %s at iteration %d (%d calls)", checkpoint_file, sampler.it, sampler.ncall
            )
            sampler.run_nested(dlogz=dlogz, print_progress=False, resume=True, **ckpt)
        else:
            sampler = dynesty.NestedSampler(
                _log_l,
                transform,
                ndim=ndim,
                nlive=nlive,
                rstate=np.random.default_rng(seed),
                pool=pool,
                queue_size=workers if pool is not None else None,
            )
            sampler.run_nested(dlogz=dlogz, print_progress=False, **ckpt)
        return sampler.results
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _LOG_L = None


def run_dynesty(
    likelihood: WhitenedLikelihood,
    sim_cfg: Mapping[str, Any],
    waveform: Callable[[np.ndarray], np.ndarray],
    sky: np.ndarray,
    *,
    seed: int,
    nlive: int = 1000,
    dlogz: float = 0.1,
    n_samples: int = 5000,
    workers: int = 1,
    checkpoint_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run dynesty's static nested sampler (:func:`sample`); return equal-weight samples
    of ``x`` and ``theta_A``, the log evidence (simulator prior, against noise) and run
    statistics. ``seconds`` counts this call only (not time before a restored checkpoint)."""
    import time

    t0 = time.monotonic()
    tr = PriorTransform(sim_cfg)
    res = sample(
        make_log_likelihood(likelihood, tr, waveform, sky),
        tr,
        7,
        seed=seed,
        nlive=nlive,
        dlogz=dlogz,
        workers=workers,
        checkpoint_file=checkpoint_file,
    )
    rng = np.random.default_rng(seed + 1)
    w = np.exp(res.logwt - res.logz[-1])
    idx = rng.choice(len(w), size=n_samples, replace=True, p=w / w.sum())
    x = res.samples[idx]
    return {
        "x": x,
        "samples": to_stage_a(x),
        "log_evidence": float(res.logz[-1]) + tr.log_box_over_allowed,
        "log_evidence_err": float(res.logzerr[-1]),
        "n_calls": int(np.sum(res.ncall)),
        "nlive": nlive,
        "dlogz": dlogz,
        "workers": workers,
        "seconds": time.monotonic() - t0,
    }
