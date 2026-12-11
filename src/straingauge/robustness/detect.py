"""Phase 4d detection scores, thresholds and gating (BLUEPRINT 14.8).

Pure functions, no I/O. Conventions:

- Training-frame whitened bins ``r_w`` [..., F] are as produced by
  ``evaluate.injections.to_training_frame`` (band 20-512 Hz, ramp removed); unit-variance
  whitened noise has ``E|r_w|**2 = 2`` per bin (BLUEPRINT 6.3, the window factor ``c``
  is inside ``sigma``).
- Time series are in the segment frame, ``n_t`` samples at ``fs``, t = 0 at the segment
  start (``t_trigger - before``).
- The time-domain scale and the usable interval come from
  ``docs/results/phase4d/constants.json`` and are passed in by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

WINDOWS_S = (0.05, 0.1, 0.25)  # 14.8.2 item 3
N_BANDS = 8  # 14.8.2 item 5
PERCENTILES = {"S_A": 99.5, "S_B": 99.5, "S_C": 99.0}  # 14.8.4
GATE_EXTENSION_S = 0.05  # 14.8.6 item 2
GATE_TAPER_S = 0.05
ORACLE_TAIL = 0.005  # 14.8.6 item 3: 0.5% of the energy from each end


def _grid(seg: Mapping[str, Any]) -> tuple[int, float, np.ndarray, np.ndarray]:
    fs = float(seg["sample_rate"])
    n_t = int(seg["duration"] * fs)
    f = np.fft.rfftfreq(n_t, 1.0 / fs)
    return n_t, fs, f, (f >= seg["f_min"]) & (f <= seg["f_max"])


def residual_to_time(r_w: np.ndarray, seg: Mapping[str, Any], scale: float) -> np.ndarray:
    """Training-frame whitened bins [..., F] to a segment-frame series [..., n_t].

    Restores the ramp ``exp(-2 pi i f before)``, puts the band bins on the full rfft grid
    (zeros elsewhere) and returns ``scale * irfft``. With the committed ``scale``
    (``n_t sqrt(c) / (2 sqrt(F))``) whitened noise has unit variance per sample on the
    Tukey plateau.
    """
    n_t, _, f, m = _grid(seg)
    full = np.zeros((*r_w.shape[:-1], f.size), dtype=complex)
    full[..., m] = r_w * np.exp(-2j * np.pi * f[m] * seg["before"])
    return scale * np.fft.irfft(full, n=n_t, axis=-1)


def time_to_training_frame(x_t: np.ndarray, seg: Mapping[str, Any], scale: float) -> np.ndarray:
    """Inverse of :func:`residual_to_time`: ``rfft(x_t / scale)`` on the band, ramp removed.

    This is the path a (gated) whitened series takes back to the flow's frequency-domain
    input [..., F]; for a band-limited series it is the exact inverse.
    """
    _, _, f, m = _grid(seg)
    full = np.fft.rfft(np.asarray(x_t) / scale, axis=-1)
    return full[..., m] * np.exp(2j * np.pi * f[m] * seg["before"])


def band_acf(seg: Mapping[str, Any], max_lag: int) -> np.ndarray:
    """Autocorrelation ``rho(m)``, m = 0..max_lag, of unit-variance noise with a flat
    spectrum on the band bins (the whitened band, 14.8.2 item 3).

    ``rho(m) = (1 / F) sum_{k in band} cos(2 pi k m / n_t)``. On the Tukey plateau the
    window is 1, so the window factor enters only through the unit-variance scale.
    """
    n_t, _, _, m = _grid(seg)
    k = np.nonzero(m)[0]
    lags = np.arange(max_lag + 1)
    return np.cos(2.0 * np.pi * np.outer(lags, k) / n_t).mean(axis=1)


def window_variance(rho: np.ndarray, n: int) -> float:
    """Exact ``Var(sum_{i<n} r_i**2) = 2 sum_ij rho(i - j)**2`` for Gaussian r."""
    if len(rho) < n:
        raise ValueError("rho is shorter than the window")
    m = np.arange(1, n)
    return float(2.0 * (n * rho[0] ** 2 + 2.0 * np.sum((n - m) * rho[1:n] ** 2)))


def window_starts(n: int, fs: float, interval: Sequence[float]) -> np.ndarray:
    """Start indices of windows of ``n`` samples, stride ``n // 2``, lying entirely in
    ``[lo, hi]`` s (sample times ``i / fs``)."""
    lo = int(np.ceil(interval[0] * fs))
    hi = int(np.floor(interval[1] * fs))  # last usable sample
    return np.arange(lo, hi - n + 2, max(n // 2, 1))


def window_statistics(
    r_t: np.ndarray, n: int, fs: float, interval: Sequence[float], var: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window ``(sum r**2 - n) / sqrt(var)`` for every window; returns ``(stats
    [..., W], starts [W])``."""
    starts = window_starts(n, fs, interval)
    c = np.concatenate([np.zeros((*r_t.shape[:-1], 1)), np.cumsum(r_t**2, axis=-1)], axis=-1)
    power = c[..., starts + n] - c[..., starts]
    return (power - n) / np.sqrt(var), starts


def s_a(
    r_t: np.ndarray, seg: Mapping[str, Any], interval: Sequence[float]
) -> tuple[float, dict[str, Any]]:
    """S_A of one row: maximum per-window statistic over windows, window lengths and
    detectors. ``r_t`` [D, n_t] unit-variance time-domain residual.

    Returns S_A and the maximising ``detector`` index, window ``start`` and ``end`` (s).
    """
    _, fs, _, _ = _grid(seg)
    best = (-np.inf, None)
    for w in WINDOWS_S:
        n = int(round(w * fs))
        var = window_variance(band_acf(seg, n), n)
        stats, starts = window_statistics(r_t, n, fs, interval, var)
        d, j = np.unravel_index(int(np.argmax(stats)), stats.shape)
        if stats[d, j] > best[0]:
            best = (float(stats[d, j]), (int(d), starts[j] / fs, (starts[j] + n) / fs))
    d, a, b = best[1]
    return best[0], {"detector": d, "start": a, "end": b}


def band_edges(seg: Mapping[str, Any]) -> np.ndarray:
    """``N_BANDS + 1`` log-spaced edges between ``f_min`` and ``f_max`` (Hz)."""
    return np.geomspace(seg["f_min"], seg["f_max"], N_BANDS + 1)


def band_ratios(r_w: np.ndarray, seg: Mapping[str, Any]) -> np.ndarray:
    """Band power of ``r_w`` [..., F] over its expectation ``2 n_bins`` under unit-variance
    whitened noise, per band [..., N_BANDS]. Bin ``f`` is in band i if
    ``e_i <= f < e_{i+1}``; the last band includes ``f_max``."""
    _, _, f, m = _grid(seg)
    fb = f[m]
    e = band_edges(seg)
    idx = np.clip(np.searchsorted(e, fb, side="right") - 1, 0, N_BANDS - 1)
    p = np.abs(r_w) ** 2
    out = np.stack([p[..., idx == i].sum(axis=-1) for i in range(N_BANDS)], axis=-1)
    return out / (2.0 * np.bincount(idx, minlength=N_BANDS))


def s_b(r_w: np.ndarray, seg: Mapping[str, Any]) -> float:
    """S_B of one row: max over bands and detectors of ``|log(ratio)|``; ``r_w`` [D, F]."""
    return float(np.max(np.abs(np.log(band_ratios(r_w, seg)))))


def s_c(log_q: np.ndarray) -> float:
    """S_C of one row: ``-mean(log q)`` over the flow samples (z-space, 14.8.2 item 6)."""
    return float(-np.mean(log_q))


def threshold(calibration_scores: np.ndarray, score: str) -> float:
    """Global threshold: the 14.8.4 percentile of the calibration scores (numpy's
    default linear interpolation). A row is flagged if its score is above it."""
    return float(np.percentile(np.asarray(calibration_scores, dtype=float), PERCENTILES[score]))


def gate_weights(
    n_t: int,
    fs: float,
    window: tuple[float, float],
    extension: float = GATE_EXTENSION_S,
    taper: float = GATE_TAPER_S,
) -> np.ndarray:
    """Multiplicative gate [n_t]: 0 on ``[start - extension, end + extension]``, a
    ``taper``-long cosine ramp on each side, 1 elsewhere. A zero-width window
    (``end <= start``) is the identity (all ones)."""
    start, end = window
    g = np.ones(n_t)
    if end <= start:
        return g
    t = np.arange(n_t) / fs
    a, b = start - extension, end + extension
    g[(t >= a) & (t <= b)] = 0.0
    if taper > 0:
        left = (t > a - taper) & (t < a)
        right = (t > b) & (t < b + taper)
        g[left] = 0.5 * (1.0 + np.cos(np.pi * (t[left] - (a - taper)) / taper))
        g[right] = 0.5 * (1.0 - np.cos(np.pi * (t[right] - b) / taper))
    return g


def gate_whitened_series(
    x_t: np.ndarray,
    window: tuple[float, float],
    fs: float,
    extension: float = GATE_EXTENSION_S,
    taper: float = GATE_TAPER_S,
) -> np.ndarray:
    """Apply :func:`gate_weights` to a whitened series [n_t] (one detector)."""
    return np.asarray(x_t) * gate_weights(len(x_t), fs, window, extension, taper)


def oracle_window(g_t: np.ndarray, fs: float, tail: float = ORACLE_TAIL) -> tuple[float, float]:
    """Equal-tail window (s) of a whitened glitch series [n_t] in the glitched detector:
    the single interval left after cutting ``tail`` of the energy from each end. For
    several arches it is one interval covering all of them."""
    e = np.asarray(g_t, dtype=float) ** 2
    cum = np.cumsum(e) / e.sum()
    i0 = int(np.searchsorted(cum, tail, side="left"))
    i1 = int(np.searchsorted(cum, 1.0 - tail, side="left"))
    return i0 / fs, (i1 + 1) / fs
