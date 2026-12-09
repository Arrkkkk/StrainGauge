"""Calibration diagnostics: P-P plots, rank statistics and simultaneous ECDF bands.

For each injection ``i`` and parameter ``j`` the credible level of the truth is the
fraction of posterior samples below it, ``u_ij = mean(samples_ij < truth_ij)``. For a
calibrated posterior the ``u_.j`` are uniform on [0, 1]; the P-P curve is their ECDF.

The ECDF-difference band is *simultaneous*: under uniformity, the whole curve
``ECDF(z) - z`` stays inside it with probability ``1 - alpha`` (Säilynoja, Bürkner and
Vehtari 2022, "Graphical test for discrete uniformity and its applications in
goodness-of-fit evaluation and multiple sample comparison"). The pointwise binomial
level is adjusted by simulation so that the joint coverage is ``1 - alpha``.

Fisher's combination of the per-parameter KS p-values assumes independent tests. The
parameters' credible levels are correlated (e.g. distance and inclination), so the
combined value is descriptive only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def credible_levels(samples: np.ndarray, truths: np.ndarray) -> np.ndarray:
    """Fraction of posterior samples below the truth, shape [N, P].

    Parameters
    ----------
    samples : ndarray [N, L, P]
        ``L`` posterior samples per injection.
    truths : ndarray [N, P]
    """
    return np.mean(samples < truths[:, None, :], axis=1)


def rank_statistics(samples: np.ndarray, truths: np.ndarray) -> np.ndarray:
    """SBC ranks ``sum(samples < truth)`` in ``0..L``, shape [N, P] (int)."""
    return np.sum(samples < truths[:, None, :], axis=1)


def simultaneous_band(
    n: int,
    alpha: float = 0.01,
    *,
    n_eval: int = 100,
    n_sim: int = 5000,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | float]:
    """Simultaneous ``1 - alpha`` band for the ECDF of ``n`` uniform values.

    Returns ``z`` [n_eval] (evaluation points), ``lower`` and ``upper`` [n_eval]
    (bounds on the ECDF at ``z``) and the adjusted pointwise level ``gamma``.
    """
    z = np.arange(1, n_eval + 1) / (n_eval + 1)
    u = rng.random((n_sim, n))
    counts = np.stack([np.sum(u <= zk, axis=1) for zk in z], axis=1)  # [n_sim, n_eval]
    cdf = stats.binom.cdf(counts, n, z)
    sf = stats.binom.sf(counts - 1, n, z)
    p_point = np.minimum(1.0, 2.0 * np.minimum(cdf, sf))
    gamma = float(np.quantile(p_point.min(axis=1), alpha))
    lower = stats.binom.ppf(gamma / 2, n, z) / n
    upper = stats.binom.ppf(1 - gamma / 2, n, z) / n
    return {"z": z, "lower": lower, "upper": upper, "gamma": gamma, "alpha": alpha}


def ecdf(levels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """ECDF of ``levels`` [N] at ``z``."""
    return np.mean(levels[:, None] <= z[None, :], axis=0)


def pp_summary(
    levels: np.ndarray,
    names: Sequence[str],
    band: dict[str, Any],
) -> dict[str, Any]:
    """Per-parameter uniformity statistics of credible levels [N, P].

    Returns, per parameter, the KS p-value, the maximum ``|ECDF(z) - z|`` and whether
    the ECDF stays inside the simultaneous band; plus Fisher's combined p-value
    (descriptive: the parameters' levels are correlated).
    """
    out: dict[str, Any] = {"n": int(len(levels)), "alpha": band["alpha"], "parameters": {}}
    pvals = []
    for j, name in enumerate(names):
        e = ecdf(levels[:, j], band["z"])
        p = float(stats.kstest(levels[:, j], "uniform").pvalue)
        pvals.append(max(p, 1e-300))
        out["parameters"][name] = {
            "ks_pvalue": p,
            "max_abs_deviation": float(np.max(np.abs(e - band["z"]))),
            "inside_band": bool(np.all((e >= band["lower"]) & (e <= band["upper"]))),
        }
    chi2 = -2.0 * np.sum(np.log(pvals))
    out["fisher_pvalue_descriptive"] = float(stats.chi2.sf(chi2, 2 * len(pvals)))
    out["all_inside_band"] = all(v["inside_band"] for v in out["parameters"].values())
    return out


def stratified_summary(
    levels: np.ndarray,
    snr: np.ndarray,
    edges: Sequence[float],
    names: Sequence[str],
) -> list[dict[str, Any]]:
    """KS p-value and max ECDF deviation per parameter in each SNR bin."""
    out = []
    z = np.linspace(0, 1, 101)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (snr >= lo) & (snr < hi)
        rec: dict[str, Any] = {"snr": [float(lo), float(hi)], "n": int(m.sum())}
        if m.sum() >= 5:
            rec["parameters"] = {
                name: {
                    "ks_pvalue": float(stats.kstest(levels[m, j], "uniform").pvalue),
                    "max_abs_deviation": float(np.max(np.abs(ecdf(levels[m, j], z) - z))),
                }
                for j, name in enumerate(names)
            }
        out.append(rec)
    return out


def out_of_prior_per_injection(
    samples: np.ndarray, component_mass: tuple[float, float]
) -> np.ndarray:
    """Per-injection fraction [N] of stage-A samples ``(Mc, q, ...)`` [N, L, P] whose
    component masses fall outside ``component_mass`` (Msun). The logit map keeps every
    sample inside the parameter box, so the mass constraint is the only way out of the
    prior."""
    from ..sim.priors import component_masses

    m1, m2 = component_masses(samples[..., 0], samples[..., 1])
    lo, hi = component_mass
    bad = (m1 < lo) | (m1 > hi) | (m2 < lo) | (m2 > hi)
    return bad.mean(axis=1)


def out_of_prior_fraction(
    samples: np.ndarray, component_mass: tuple[float, float]
) -> dict[str, float]:
    """Overall, median and maximum of :func:`out_of_prior_per_injection` (equal sample
    counts per injection, so the overall fraction is the mean of the per-injection ones)."""
    per = out_of_prior_per_injection(samples, component_mass)
    return {
        "overall": float(per.mean()),
        "median_per_injection": float(np.median(per)),
        "max_per_injection": float(per.max()),
    }
