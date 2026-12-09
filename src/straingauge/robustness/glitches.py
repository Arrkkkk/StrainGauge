"""Simulated glitches for Phase 4c (BLUEPRINT.md section 14.6.1).

A glitch is a real time series added, in the glitched detector only, to the segment
strain (signal plus coloured noise) of the full noise route, before the Tukey window and
whitening (:func:`straingauge.evaluate.injections.to_training_frame`).

Families
--------
- ``blip``: one sine-Gaussian ``exp(-(t - t0)^2 / (2 sigma_t^2)) cos(2 pi f0 (t - t0) + phi)``
  with ``sigma_t = Q / (2 pi f0)``; (f0, Q) drawn uniformly from {60, 150, 300} Hz x {3, 10};
  phase uniform on [0, 2 pi).
- ``scatter``: 2 or 3 sine-Gaussian arches (equal probability), ``sigma_t = 0.4 s``; one f0
  per group, uniform on [15, f_max] Hz with f_max drawn from {25, 40, 60}; an independent
  spacing per gap, uniform on [0.7, 1.2] s; relative amplitudes uniform on [0.5, 1] and
  phases uniform per arch. The group centre (the glitch time) is the midpoint between the
  first and the last arch.

The shape is drawn from :func:`straingauge.robustness.design.shape_rngs` (family,
glitched detector, row) only, so it is shared across strengths and offsets.

Timing: the glitch centre is ``t_arrival + offset``, where ``t_arrival = t_trigger +
delta_tc + dt_det`` is the merger arrival time in the glitched detector, with
``dt_det`` from :meth:`DetectorNetwork.time_delays` at ``t_c = t_trigger + delta_tc`` (the
convention of :func:`straingauge.sim.dataset.project_whitened`).

Strength: ``rho_g`` is the norm of the in-segment, Tukey-windowed, whitened glitch,
``sqrt(<g_w, g_w>)`` with :func:`straingauge.data.whiten.inner_product` (the optimal-SNR
convention), ``g_w = to_training_frame(g, sigma_det, seg)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..data.whiten import inner_product
from ..evaluate.injections import to_training_frame
from .design import shape_rngs

BLIP_F0 = (60.0, 150.0, 300.0)
BLIP_Q = (3.0, 10.0)
SCATTER_SIGMA_T = 0.4
SCATTER_F_MAX = (25.0, 40.0, 60.0)
SCATTER_F_MIN = 15.0
SCATTER_ARCHES = (2, 3)
SCATTER_SPACING = (0.7, 1.2)
SCATTER_AMPLITUDE = (0.5, 1.0)
FULL_SPAN_PAD = 8.0  # s either side of the glitch for the unwindowed energy


def draw_shape(family: str, detector: str, row: int) -> dict[str, Any]:
    """Glitch shape of (family, glitched detector, row): arch centres relative to the
    glitch time (s), and per-arch f0 (Hz), sigma_t (s), phase (rad) and amplitude."""
    g = shape_rngs(family, detector, row)
    if family == "blip":
        k = int(g["morphology"].integers(len(BLIP_F0) * len(BLIP_Q)))
        f0, q = BLIP_F0[k // len(BLIP_Q)], BLIP_Q[k % len(BLIP_Q)]
        return {
            "family": family,
            "centres": np.zeros(1),
            "f0": np.array([f0]),
            "sigma_t": np.array([q / (2 * np.pi * f0)]),
            "q": np.array([q]),
            "phase": g["phase"].uniform(0, 2 * np.pi, 1),
            "amplitude": np.ones(1),
        }
    if family == "scatter":
        n = int(SCATTER_ARCHES[g["morphology"].integers(len(SCATTER_ARCHES))])
        f_max = SCATTER_F_MAX[g["morphology"].integers(len(SCATTER_F_MAX))]
        f0 = g["morphology"].uniform(SCATTER_F_MIN, f_max)
        gaps = g["spacing"].uniform(*SCATTER_SPACING, n - 1)
        pos = np.concatenate([[0.0], np.cumsum(gaps)])
        return {
            "family": family,
            "centres": pos - (pos[0] + pos[-1]) / 2,
            "f0": np.full(n, f0),
            "sigma_t": np.full(n, SCATTER_SIGMA_T),
            "f_max": f_max,
            "phase": g["phase"].uniform(0, 2 * np.pi, n),
            "amplitude": g["amplitude"].uniform(*SCATTER_AMPLITUDE, n),
        }
    raise ValueError(f"unknown glitch family {family!r}")


def shape_series(shape: Mapping[str, Any], t: np.ndarray, t_glitch: float) -> np.ndarray:
    """Unscaled glitch on times ``t`` [n] (GPS s) centred on ``t_glitch``."""
    out = np.zeros_like(t, dtype=float)
    for c, f0, s, ph, a in zip(
        shape["centres"],
        shape["f0"],
        shape["sigma_t"],
        shape["phase"],
        shape["amplitude"],
        strict=True,
    ):
        u = t - (t_glitch + c)
        out += a * np.exp(-(u**2) / (2 * s**2)) * np.cos(2 * np.pi * f0 * u + ph)
    return out


def segment_times(seg: Mapping[str, Any], t_trigger: float) -> np.ndarray:
    """GPS times [n_t] of the analysis segment samples."""
    fs, n_t = seg["sample_rate"], int(seg["duration"] * seg["sample_rate"])
    return t_trigger - seg["before"] + np.arange(n_t) / fs


def arrival_times(
    network, ra: np.ndarray, dec: np.ndarray, t_trigger: float, delta_tc: np.ndarray
) -> np.ndarray:
    """Merger arrival time in each detector [N, D] (GPS s), as in ``project_whitened``."""
    import torch

    t_c = torch.as_tensor(t_trigger + np.asarray(delta_tc, float), dtype=torch.float64)
    dt = network.time_delays(
        torch.as_tensor(ra, dtype=torch.float64), torch.as_tensor(dec, dtype=torch.float64), t_c
    )
    return t_c.numpy()[:, None] + dt.numpy()


def whitened(g: np.ndarray, sigma_det: np.ndarray, seg: Mapping[str, Any]) -> np.ndarray:
    """In-segment, Tukey-windowed, whitened glitch [F] in the training frame."""
    return to_training_frame(np.asarray(g, float)[None], sigma_det, seg)[0]


def glitch_norm(g: np.ndarray, sigma_det: np.ndarray, seg: Mapping[str, Any]) -> float:
    """``rho`` of a time-domain glitch: ``sqrt(<g_w, g_w>)``."""
    gw = whitened(g, sigma_det, seg)
    return float(np.sqrt(inner_product(gw, gw)))


def make_glitch(
    shape: Mapping[str, Any],
    seg: Mapping[str, Any],
    t_trigger: float,
    t_arrival: float,
    offset: float,
    rho: float,
    sigma_det: np.ndarray,
) -> np.ndarray:
    """Time-domain glitch [n_t] for the segment, centred on ``t_arrival + offset`` and
    scaled so that its in-segment whitened norm is ``rho`` (zeros for ``rho = 0``)."""
    t = segment_times(seg, t_trigger)
    if rho == 0:
        return np.zeros_like(t)
    raw = shape_series(shape, t, t_arrival + offset)
    norm = glitch_norm(raw, sigma_det, seg)
    if norm == 0:
        raise ValueError("glitch has no in-band energy inside the segment")
    return raw * (rho / norm)


def in_segment_fraction(
    shape: Mapping[str, Any],
    seg: Mapping[str, Any],
    t_trigger: float,
    t_arrival: float,
    offset: float,
) -> float:
    """Fraction of the unwindowed glitch energy (integral of g^2) inside the segment."""
    fs = seg["sample_rate"]
    tg = t_arrival + offset
    ext = float(np.max(np.abs(shape["centres"]) + 8 * np.asarray(shape["sigma_t"])))
    lo, hi = tg - ext - FULL_SPAN_PAD, tg + ext + FULL_SPAN_PAD
    t = lo + np.arange(int(np.ceil((hi - lo) * fs))) / fs
    e = shape_series(shape, t, tg) ** 2
    t0 = t_trigger - seg["before"]
    inside = (t >= t0) & (t < t0 + seg["duration"])
    return float(e[inside].sum() / e.sum())


def projection_summary(
    g_w: np.ndarray, h_w: np.ndarray, basis: np.ndarray, weight: np.ndarray
) -> dict[str, float]:
    """Descriptive projections of a whitened glitch ``g_w`` [F] in one detector:
    ``eta = |P g_w|^2 / |g_w|^2`` (``basis``: orthonormal [2F, k] of the first-layer row
    space, section 14.5.1), the gain-weighted ratio ``(|W g_w|^2 / |g_w|^2) /
    (|W h_w|^2 / |h_w|^2)`` with the row's true signal ``h_w`` [F] and the first-layer
    weights ``weight`` [k, 2F], and the effective glitch SNR ``rho sqrt(eta)``."""

    def split(v):
        return np.concatenate([v.real, v.imag])

    x, y = split(g_w), split(h_w)
    g2, h2 = x @ x, y @ y
    eta = float(np.sum((x @ basis) ** 2) / g2)
    gain = float((np.sum((weight @ x) ** 2) / g2) / (np.sum((weight @ y) ** 2) / h2))
    return {
        "eta": eta,
        "gain_ratio": gain,
        "rho": float(np.sqrt(g2)),
        "effective_rho": float(np.sqrt(g2 * eta)),
    }


def row_space_basis(weight: np.ndarray) -> np.ndarray:
    """Orthonormal basis [2F, k] of the row space of ``weight`` [k, 2F]."""
    return np.linalg.qr(np.asarray(weight, float).T)[0]


def detector_index(detectors: Sequence[str], detector: str) -> int:
    return list(detectors).index(detector)
