"""Per-parameter accuracy of a posterior against a reference (Phase 4b; NumPy/SciPy only).

For each parameter, comparing flow samples with a (possibly weighted) reference:

``js``
    Jensen-Shannon divergence in bits, histogram estimator: 50 equal-width bins over the
    pooled 0.5-99.5 percentile range of the two samples (values outside are clipped into
    the edge bins), base-2 logarithms, ``0 log 0 = 0``. Bounded by 1 bit.
``js_floor``
    Noise floor of that estimator: the mean JS between two independent equal-weight
    resamples of the reference, each the size of the flow sample, over ``n_boot`` splits.
``median_shift``
    ``(median_flow - median_ref) / std_ref``.
``std_ratio``
    ``std_flow / std_ref``.
``overlap_50``, ``overlap_90``
    Jaccard overlap ``|A ∩ B| / |A ∪ B|`` of the central 50% and 90% credible intervals.

The pre-registered agreement rule (BLUEPRINT.md section 14.4) is :func:`agrees`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

SHIFT_MAX = 0.2
STD_RATIO_RANGE = (0.8, 1.25)
JS_FLOOR_FACTOR = 3.0
JS_MIN = 0.01
N_BINS = 50


def weighted_quantile(x: np.ndarray, q: Sequence[float], w: np.ndarray | None = None) -> np.ndarray:
    """Quantiles of ``x`` with weights ``w`` (inverse of the weighted ECDF)."""
    x = np.asarray(x, dtype=float)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c = c / c[-1]
    return np.interp(np.asarray(q, dtype=float), c - 0.5 * w[o] / w.sum(), x[o])


def weighted_std(x: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    m = np.sum(w * x) / np.sum(w)
    return float(np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w)))


def js_divergence(a: np.ndarray, b: np.ndarray, bins: int = N_BINS) -> float:
    """Histogram Jensen-Shannon divergence of two equal-weight samples, bits."""
    pooled = np.concatenate([a, b])
    lo, hi = np.percentile(pooled, [0.5, 99.5])
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    p = np.histogram(np.clip(a, lo, hi), edges)[0].astype(float)
    q = np.histogram(np.clip(b, lo, hi), edges)[0].astype(float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(x, y):
        nz = x > 0
        return np.sum(x[nz] * np.log2(x[nz] / y[nz]))

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def js_floor(
    ref: np.ndarray,
    m: int,
    rng: np.random.Generator,
    w: np.ndarray | None = None,
    n_boot: int = 50,
) -> float:
    """Mean JS between two independent size-``m`` resamples of the reference."""
    p = None if w is None else w / w.sum()
    vals = [
        js_divergence(ref[rng.choice(len(ref), m, p=p)], ref[rng.choice(len(ref), m, p=p)])
        for _ in range(n_boot)
    ]
    return float(np.mean(vals))


def central_interval(x: np.ndarray, level: float, w: np.ndarray | None = None) -> np.ndarray:
    return weighted_quantile(x, [(1 - level) / 2, (1 + level) / 2], w)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap ``|A ∩ B| / |A ∪ B|`` of intervals ``a = (lo, hi)`` and ``b``."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 0 else 1.0


def agrees(rec: dict[str, float]) -> bool:
    """Pre-registered agreement of one injection-parameter pair (descriptive)."""
    return bool(
        abs(rec["median_shift"]) <= SHIFT_MAX
        and STD_RATIO_RANGE[0] <= rec["std_ratio"] <= STD_RATIO_RANGE[1]
        and rec["js"] <= max(JS_FLOOR_FACTOR * rec["js_floor"], JS_MIN)
    )


def compare(
    flow: np.ndarray,
    ref: np.ndarray,
    names: Sequence[str],
    rng: np.random.Generator,
    ref_weights: np.ndarray | None = None,
    n_boot: int = 50,
) -> dict[str, dict[str, Any]]:
    """Per-parameter metrics of ``flow`` [n, P] against ``ref`` [m, P] (module docstring)."""
    out = {}
    w = None if ref_weights is None else np.asarray(ref_weights, dtype=float)
    p = None if w is None else w / w.sum()
    ref_eq = ref if w is None else ref[rng.choice(len(ref), max(len(ref), len(flow)), p=p)]
    for j, name in enumerate(names):
        f, r = flow[:, j], ref[:, j]
        sd_r = weighted_std(r, w)
        rec = {
            "js": js_divergence(f, ref_eq[:, j]),
            "js_floor": js_floor(r, len(f), rng, w, n_boot),
            "median_shift": float((np.median(f) - weighted_quantile(r, [0.5], w)[0]) / sd_r),
            "std_ratio": float(np.std(f) / sd_r),
            "overlap_50": jaccard(central_interval(f, 0.5), central_interval(r, 0.5, w)),
            "overlap_90": jaccard(central_interval(f, 0.9), central_interval(r, 0.9, w)),
        }
        rec["agrees"] = agrees(rec)
        out[name] = rec
    return out
