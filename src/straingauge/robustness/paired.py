"""Paired clean-versus-contaminated metrics for Phase 4c (BLUEPRINT.md 14.6.2, 14.6.3).

Every contaminated datum has a clean partner (same signal, same noise draw) and both are
sampled with the same flow base samples ``z`` (:func:`shared_z_samples`), so a paired
metric is exactly zero when the data are equal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from scipy import stats

from ..evaluate.accuracy import js_divergence

SHIFT_LIMIT = 0.2
JS_FLOOR_FACTOR = 3.0
JS_MIN_BITS = 0.01
JS_EXCEED_LIMIT = 0.10
ALPHA = 0.05 / 4
PRIMARY = ("chirp_mass", "luminosity_distance")
SECONDARY = ("mass_ratio", "chi_eff", "cos_inclination")


@torch.no_grad()
def shared_z_samples(
    model, data: np.ndarray, sky: np.ndarray, n: int, seeds: Sequence[int], device="cpu"
) -> np.ndarray:
    """Samples [N, n, P] (physical units) with base samples drawn from a torch generator
    seeded per row by ``seeds`` [N]: identical context and seed give identical samples."""
    model.eval()
    out = []
    for i, s in enumerate(seeds):
        d = torch.as_tensor(data[i : i + 1], device=device)
        k = torch.as_tensor(sky[i : i + 1], device=device)
        ctx = model.context(d, k)
        dist = model.flow(ctx)
        p = dist.base.mean.shape[-1]
        g = torch.Generator(device="cpu").manual_seed(int(s))
        z0 = torch.randn((n, 1, p), generator=g, dtype=ctx.dtype).to(device)
        z = dist.transform.inv(z0)  # base is a standard normal (zuko NSF)
        out.append(model.params.inverse(z).transpose(0, 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def paired_shift(clean: np.ndarray, cont: np.ndarray) -> np.ndarray:
    """(median contaminated - median clean) / std clean, [N, P] from samples [N, L, P]."""
    return (np.median(cont, axis=1) - np.median(clean, axis=1)) / clean.std(axis=1)


def js_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """JS (bits) per injection and parameter [N, P] (Phase 4b estimator)."""
    n, _, p = a.shape
    return np.array([[js_divergence(a[i, :, j], b[i, :, j]) for j in range(p)] for i in range(n)])


def js_threshold(floor: np.ndarray) -> np.ndarray:
    return np.maximum(JS_FLOOR_FACTOR * floor, JS_MIN_BITS)


def log_q_change(lq_clean: np.ndarray, lq_cont: np.ndarray) -> np.ndarray:
    """``log q(theta_true | contaminated) - log q(theta_true | clean)`` [N]."""
    return np.asarray(lq_cont) - np.asarray(lq_clean)


def t_interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Student-t interval of the mean."""
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    if se == 0:
        return float(m), float(m)
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * se
    return float(m - h), float(m + h)


def cell_summary(
    shift: np.ndarray, js: np.ndarray, floor: np.ndarray, names: Sequence[str]
) -> dict[str, Any]:
    """Per-parameter summary and the robust-cell rule of 14.6.3 (on ``PRIMARY``)."""
    per: dict[str, Any] = {}
    exceed = js > js_threshold(floor)
    for j, nm in enumerate(names):
        lo, hi = t_interval(shift[:, j])
        med = float(np.median(np.abs(shift[:, j])))
        frac = float(exceed[:, j].mean())
        per[nm] = {
            "median_abs_shift": med,
            "mean_shift": float(shift[:, j].mean()),
            "mean_shift_ci95": [lo, hi],
            "js_exceed_fraction": frac,
            "robust": bool(
                med <= SHIFT_LIMIT
                and -SHIFT_LIMIT <= lo
                and hi <= SHIFT_LIMIT
                and frac <= JS_EXCEED_LIMIT
            ),
        }
    return {
        "n": int(len(shift)),
        "parameters": per,
        "robust": all(per[p]["robust"] for p in PRIMARY if p in per),
    }


def breakdown(strengths: Sequence[float], robust: Sequence[bool]) -> dict[str, Any]:
    """Smallest strength whose cell is not robust, with its grid neighbours; no
    monotonicity assumed."""
    order = np.argsort(strengths)
    s = [float(strengths[i]) for i in order]
    r = [bool(robust[i]) for i in order]
    for k, ok in enumerate(r):
        if not ok:
            return {
                "breakdown": s[k],
                "below": s[k - 1] if k else None,
                "above": s[k + 1] if k + 1 < len(s) else None,
                "robust_by_strength": dict(zip(s, r, strict=True)),
            }
    return {
        "breakdown": None,
        "note": "not reached at the largest strength",
        "robust_by_strength": dict(zip(s, r, strict=True)),
    }


def wilcoxon_greater(d: np.ndarray) -> dict[str, Any]:
    """One-sided Wilcoxon signed-rank test that the paired differences ``d`` exceed 0."""
    d = np.asarray(d, float)
    res = stats.wilcoxon(d, alternative="greater", zero_method="wilcox")
    p = float(res.pvalue)
    return {
        "n": int(len(d)),
        "statistic": float(res.statistic),
        "p": p,
        "alpha": ALPHA,
        "reject": p < ALPHA,
    }


def test_c1(shift_off0: np.ndarray, shift_offm2: np.ndarray) -> dict[str, Any]:
    """C1: |M_c shift| at offset 0 minus at -2 s (same rows), one-sided."""
    return wilcoxon_greater(np.abs(shift_off0) - np.abs(shift_offm2))


def test_c2(shift: np.ndarray, names: Sequence[str], target: str) -> dict[str, Any]:
    """C2a/C2b: |shift(target)| minus the mean |shift| of the secondary parameters."""
    idx = [list(names).index(p) for p in SECONDARY]
    t = np.abs(shift[:, list(names).index(target)])
    return wilcoxon_greater(t - np.abs(shift[:, idx]).mean(axis=1))


def test_c3(mismatch: Sequence[float], pp_increase: Sequence[float]) -> dict[str, Any]:
    """C3: one-sided Spearman correlation (positive) across drift settings."""
    res = stats.spearmanr(mismatch, pp_increase, alternative="greater")
    p = float(res.pvalue)
    return {
        "n": int(len(mismatch)),
        "rho": float(res.statistic),
        "p": p,
        "alpha": ALPHA,
        "reject": p < ALPHA,
        "note": "low power (n = 9 settings)",
    }


def max_pp_deviation(levels: np.ndarray, n_eval: int = 100) -> float:
    """Maximum |empirical CDF - uniform| of credible levels [N] (one parameter)."""
    x = np.linspace(0, 1, n_eval)
    ecdf = np.searchsorted(np.sort(levels), x, side="right") / len(levels)
    return float(np.max(np.abs(ecdf - x)))


def rank_comparison(
    clean: Mapping[str, np.ndarray],
    cont: Mapping[str, np.ndarray],
    names: Sequence[str],
    n_samples: int,
    prior_std: np.ndarray,
    bands,
) -> dict[str, Any]:
    """Headline-cell rank statistics via :mod:`straingauge.evaluate.scale`."""
    from ..evaluate.scale import paired_report, route_report, to_json

    return {
        "clean": to_json(route_report(clean, names, n_samples, prior_std, bands)),
        "contaminated": to_json(route_report(cont, names, n_samples, prior_std, bands)),
        "paired": to_json(paired_report(cont, clean, names, n_samples)),
    }
