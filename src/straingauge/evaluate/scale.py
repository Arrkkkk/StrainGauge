"""Calibration-at-scale statistics (Phase 4a; NumPy and SciPy only, no torch).

Inputs are per-injection summaries, not raw posterior samples: the SBC rank of each
truth among ``L`` posterior samples, the TARP statistic, posterior moments and edge
fractions. Credible levels are ``rank / L``, the same quantity as
:func:`straingauge.evaluate.calibration.credible_levels`.

Statistics
----------
P-P curves
    ECDF of the credible levels with the simultaneous ECDF-difference band of
    :func:`~straingauge.evaluate.calibration.simultaneous_band`, overall and per SNR bin,
    each with the band for its own ``n``.
SBC rank histograms
    ``n_bins`` bins over the ranks ``0..L`` with the exact binomial interval per bin.
TARP
    Expected coverage probability curve (Lemos et al. 2023). Parameters are scaled to
    the unit prior box ``(theta - lo) / (hi - lo)``; one reference point per injection
    is drawn uniformly in that box; the statistic is the fraction of posterior samples
    closer (Euclidean) to the reference than the truth. Under calibration it is uniform
    and the ECP curve is its ECDF, so the same simultaneous band applies.
Coverage
    Fraction of truths inside the central credible interval of probability ``p``
    (``(1 - p) / 2 <= u <= (1 + p) / 2``), with Clopper-Pearson intervals.

Multiple testing: every band and interval here is per curve (or per bin, or per
coverage level). With five parameters, six SNR panels, two noise routes and several
statistics, many curves are drawn, and nothing is corrected across them; at
``alpha = 0.01`` about one curve in a hundred leaves its band by chance. KS and other
p-values are descriptive only; pass/fail uses the bands.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

from .calibration import ecdf, pp_summary, simultaneous_band

SNR_EDGES: tuple[float, ...] = (0.0, 8.0, 12.0, 20.0, 40.0, np.inf)
COVERAGE_LEVELS: tuple[float, ...] = (0.5, 0.68, 0.9, 0.95)


# --------------------------------------------------------------------------- per injection


def unit_box(x: np.ndarray, bounds: Sequence[Sequence[float]]) -> np.ndarray:
    """Scale ``x`` [..., P] to the unit prior box with ``bounds`` [(lo, hi)] * P."""
    b = np.asarray(bounds, dtype=float)
    return (x - b[:, 0]) / (b[:, 1] - b[:, 0])


def tarp_references(n: int, n_params: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` reference points uniform in the unit box, [n, n_params]."""
    return rng.random((n, n_params))


def tarp_statistic(samples: np.ndarray, truths: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Fraction of samples closer to the reference than the truth, [N].

    All arguments are in unit-box coordinates: ``samples`` [N, L, P], ``truths`` and
    ``references`` [N, P].
    """
    d_s = np.linalg.norm(samples - references[:, None, :], axis=-1)
    d_t = np.linalg.norm(truths - references, axis=-1)
    return np.mean(d_s < d_t[:, None], axis=1)


def edge_fraction(
    samples: np.ndarray, bounds: Sequence[Sequence[float]], width: float = 0.05
) -> np.ndarray:
    """Fraction of samples within ``width`` of either prior edge (in unit-box units),
    per injection and parameter, [N, P]."""
    u = unit_box(samples, bounds)
    return np.mean((u < width) | (u > 1.0 - width), axis=1)


# --------------------------------------------------------------------------- statistics


def levels_from_ranks(ranks: np.ndarray, n_samples: int) -> np.ndarray:
    """Credible levels ``rank / L`` (fraction of samples below the truth)."""
    return np.asarray(ranks, dtype=float) / n_samples


class BandCache:
    """Simultaneous bands keyed by ``n`` (they depend only on ``n`` and ``alpha``)."""

    def __init__(self, alpha: float = 0.01, seed: int = 0, n_sim: int = 5000) -> None:
        self.alpha, self.seed, self.n_sim = alpha, seed, n_sim
        self._bands: dict[int, dict[str, Any]] = {}

    def __call__(self, n: int) -> dict[str, Any]:
        if n not in self._bands:
            rng = np.random.default_rng(self.seed + n)
            self._bands[n] = simultaneous_band(n, self.alpha, n_sim=self.n_sim, rng=rng)
        return self._bands[n]


def snr_bins(snr: np.ndarray, edges: Sequence[float] = SNR_EDGES) -> list[tuple[str, np.ndarray]]:
    """``[("all", mask), ("[lo, hi)", mask), ...]`` for the SNR bins."""
    out = [("all", np.ones(len(snr), dtype=bool))]
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        out.append((f"[{lo:g}, {hi:g})", (snr >= lo) & (snr < hi)))
    return out


def pp_panel(levels: np.ndarray, names: Sequence[str], band: Mapping[str, Any]) -> dict[str, Any]:
    """P-P statistics of one panel (:func:`pp_summary`) plus the ECDF curves on the
    band grid (``ecdf`` [P, n_eval]) and the number of curves outside the band."""
    rep = pp_summary(levels, names, dict(band))
    rep["ecdf"] = np.stack([ecdf(levels[:, j], band["z"]) for j in range(len(names))])
    rep["n_outside"] = sum(not v["inside_band"] for v in rep["parameters"].values())
    return rep


def ecp_curve(tarp: np.ndarray, band: Mapping[str, Any]) -> dict[str, Any]:
    """TARP expected coverage ``ECP(a) = mean(tarp <= a)`` on the band grid, with
    whether it stays inside the simultaneous band and the KS p-value (descriptive)."""
    e = ecdf(tarp, band["z"])
    return {
        "n": int(len(tarp)),
        "ecp": e,
        "max_abs_deviation": float(np.max(np.abs(e - band["z"]))),
        "inside_band": bool(np.all((e >= band["lower"]) & (e <= band["upper"]))),
        "ks_pvalue": float(stats.kstest(tarp, "uniform").pvalue),
    }


def sbc_histogram(
    ranks: np.ndarray, n_samples: int, n_bins: int = 20, alpha: float = 0.01
) -> dict[str, Any]:
    """Rank histogram [n_bins, P] with the exact binomial ``1 - alpha`` interval per bin.

    Ranks take the ``L + 1`` values ``0..L``; value ``r`` goes to bin
    ``floor(r * n_bins / (L + 1))`` and the bin probability under calibration is the
    share of values it holds. The interval is per bin (not simultaneous).
    """
    ranks = np.asarray(ranks)
    n, n_par = ranks.shape
    values = np.arange(n_samples + 1)
    p_bin = np.bincount(values * n_bins // (n_samples + 1), minlength=n_bins) / (n_samples + 1)
    idx = ranks * n_bins // (n_samples + 1)
    counts = np.stack([np.bincount(idx[:, j], minlength=n_bins) for j in range(n_par)], axis=1)
    lower = stats.binom.ppf(alpha / 2, n, p_bin)
    upper = stats.binom.ppf(1 - alpha / 2, n, p_bin)
    inside = (counts >= lower[:, None]) & (counts <= upper[:, None])
    return {
        "n": int(n),
        "counts": counts,
        "lower": lower,
        "upper": upper,
        "expected": n * p_bin,
        "inside": inside,
        "fraction_bins_outside": float(1.0 - inside.mean()),
    }


def binomial_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for ``k`` successes in ``n``."""
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def coverage(
    levels: np.ndarray,
    names: Sequence[str],
    probs: Sequence[float] = COVERAGE_LEVELS,
    level: float = 0.95,
) -> dict[str, Any]:
    """Central-interval coverage per parameter and probability, with binomial intervals.

    ``nominal_inside`` says whether the nominal ``p`` lies in the interval.
    """
    n = len(levels)
    out: dict[str, Any] = {"n": int(n), "parameters": {}}
    for j, name in enumerate(names):
        rec = {}
        for p in probs:
            hit = (levels[:, j] >= (1 - p) / 2) & (levels[:, j] <= (1 + p) / 2)
            k = int(hit.sum())
            lo, hi = binomial_interval(k, n, level) if n else (0.0, 1.0)
            rec[f"{p:g}"] = {
                "coverage": k / n if n else float("nan"),
                "interval": [lo, hi],
                "nominal_inside": bool(lo <= p <= hi),
            }
        out["parameters"][name] = rec
    return out


def tail_fractions(
    levels: np.ndarray, names: Sequence[str], low: float = 0.01, high: float = 0.99
) -> dict[str, dict[str, float]]:
    """Fraction of truths with credible level below ``low`` or above ``high``
    (the truth outside essentially all samples); calibrated value ``low`` and
    ``1 - high``."""
    return {
        name: {
            f"below_{low:g}": float(np.mean(levels[:, j] < low)),
            f"above_{high:g}": float(np.mean(levels[:, j] > high)),
        }
        for j, name in enumerate(names)
    }


def paired_difference(
    levels_a: np.ndarray,
    levels_b: np.ndarray,
    names: Sequence[str],
    probs: Sequence[float] = COVERAGE_LEVELS,
    z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Paired comparison of two routes on the same injections: per parameter, the
    maximum ``|ECDF_a - ECDF_b|`` and the coverage difference ``a - b`` per ``p``."""
    z = np.linspace(0.0, 1.0, 201) if z is None else z
    out = {}
    for j, name in enumerate(names):
        ua, ub = levels_a[:, j], levels_b[:, j]
        cov = {
            f"{p:g}": float(
                np.mean((ua >= (1 - p) / 2) & (ua <= (1 + p) / 2))
                - np.mean((ub >= (1 - p) / 2) & (ub <= (1 + p) / 2))
            )
            for p in probs
        }
        out[name] = {
            "max_pp_difference": float(np.max(np.abs(ecdf(ua, z) - ecdf(ub, z)))),
            "coverage_difference": cov,
        }
    return out


# --------------------------------------------------------------------------- report


def route_report(
    route: Mapping[str, np.ndarray],
    names: Sequence[str],
    n_samples: int,
    prior_std: np.ndarray,
    bands: BandCache,
    *,
    edges: Sequence[float] = SNR_EDGES,
    n_bins: int = 20,
    min_n: int = 5,
) -> dict[str, Any]:
    """All statistics for one noise route, overall and per SNR bin.

    ``route`` holds ``ranks`` [N, P], ``snr`` [N], ``tarp`` [N], ``out_of_prior`` [N],
    ``post_std`` [N, P] and ``edge_fraction`` [N, P]. Bins with fewer than ``min_n``
    injections are reported with ``n`` only. Array-valued entries (curves) are kept for
    plotting; :func:`to_json` drops them.
    """
    levels = levels_from_ranks(route["ranks"], n_samples)
    panels = []
    n_curves = n_out = 0
    for label, m in snr_bins(route["snr"], edges):
        n = int(m.sum())
        rec: dict[str, Any] = {"snr": label, "n": n}
        if n >= min_n:
            band = bands(n)
            rec["pp"] = pp_panel(levels[m], names, band)
            rec["band"] = band
            rec["sbc"] = sbc_histogram(route["ranks"][m], n_samples, n_bins, bands.alpha)
            rec["tarp"] = ecp_curve(route["tarp"][m], band)
            rec["coverage"] = coverage(levels[m], names)
            rec["tails"] = tail_fractions(levels[m], names)
            rec["std_ratio"] = dict(
                zip(names, (route["post_std"][m] / prior_std).mean(0).tolist(), strict=True)
            )
            rec["edge_fraction"] = dict(
                zip(names, route["edge_fraction"][m].mean(0).tolist(), strict=True)
            )
            rec["out_of_prior"] = float(route["out_of_prior"][m].mean())
            n_curves += len(names)
            n_out += rec["pp"]["n_outside"]
        panels.append(rec)
    return {
        "n": int(len(levels)),
        "panels": panels,
        "fraction_pp_curves_outside": n_out / n_curves if n_curves else float("nan"),
    }


def paired_report(
    a: Mapping[str, np.ndarray],
    b: Mapping[str, np.ndarray],
    names: Sequence[str],
    n_samples: int,
    *,
    edges: Sequence[float] = SNR_EDGES,
    min_n: int = 5,
) -> list[dict[str, Any]]:
    """:func:`paired_difference` of routes ``a`` minus ``b`` per SNR bin (shared SNR)."""
    la, lb = levels_from_ranks(a["ranks"], n_samples), levels_from_ranks(b["ranks"], n_samples)
    out = []
    for label, m in snr_bins(a["snr"], edges):
        rec: dict[str, Any] = {"snr": label, "n": int(m.sum())}
        if m.sum() >= min_n:
            rec["parameters"] = paired_difference(la[m], lb[m], names)
        out.append(rec)
    return out


def to_json(x: Any) -> Any:
    """Drop arrays (curves) and make floats JSON-safe, recursively."""
    if isinstance(x, Mapping):
        return {k: to_json(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
    if isinstance(x, list | tuple):
        return [to_json(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x
