"""Phase 5 stage A datum from real strain (BLUEPRINT.md 14.10 item 5; amendments 1, 2).

The injection is the 4c segment-frame signal: ``segment_signals(hw * sigma)`` from the
row's whitened signal ``hw`` [D, F], generated at the reference time t_ref (amendment 1:
reference-time detector response, original ra and dec). Its merger reaches H1 at
``t_ref + delta_tc + dt_H1`` (:func:`straingauge.robustness.glitches.arrival_times`, the
4c placement of 14.6 note A), i.e. at ``before + delta_tc + dt_H1`` seconds after the
segment start. Time-shifting it to a real target time ``t*`` (glitch ``peak_time`` for
R2, window centre for R1) therefore means taking the real segment that starts at
``t* - (before + delta_tc + dt_H1)``, rounded to the strain's sample grid; the
segment-frame injection is unchanged. The datum is then built by
:func:`straingauge.robustness.contamination.row_datum` (Tukey window, ``dt * rfft``,
band mask, whitening with the training ``sigma`` and removal of the segment ramp), the
same code path as the simulator's full-noise route, with the real strain in place of
the coloured noise. R0 uses that route with coloured noise from the reference PSD,
seeded ``SeedSequence([20261701, 9000, row])`` (detectors in order).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..robustness.contamination import row_datum
from ..robustness.glitches import arrival_times

BASE_SEED = 20261701
SEED_R0 = 9000


def h1_offset(network: Any, ra: float, dec: float, delta_tc: float, t_ref: float, h1: int) -> float:
    """H1 merger arrival minus t_ref (s), with the reference-time geometry (amendment 1)."""
    t = arrival_times(network, np.array([ra]), np.array([dec]), t_ref, np.array([delta_tc]))
    return float(t[0, h1] - t_ref)


def segment_start(
    target: float, offset: float, seg: Mapping[str, Any], t0: float
) -> tuple[int, float]:
    """Index of the first segment sample in a strain array starting at ``t0`` and the
    segment start GPS, so that the H1 arrival is at ``target`` to within half a sample."""
    fs = seg["sample_rate"]
    i = int(np.round((target - offset - seg["before"] - t0) * fs))
    return i, t0 + i / fs


def cut_segment(
    strain: np.ndarray, t0: float, start_index: int, seg: Mapping[str, Any]
) -> np.ndarray:
    """Segment [D, n_t] from strain [D, n] (float64); raises on NaN or a short array."""
    n_t = int(seg["duration"] * seg["sample_rate"])
    if start_index < 0 or start_index + n_t > strain.shape[-1]:
        raise ValueError("segment outside the strain array")
    x = np.asarray(strain[:, start_index : start_index + n_t], float)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite strain in the segment")
    return x


def real_datum(
    hw_row: np.ndarray,
    sigma: np.ndarray,
    band: np.ndarray,
    seg: Mapping[str, Any],
    strain: np.ndarray,
    t0: float,
    target: float,
    offset: float,
) -> dict[str, Any]:
    """Datum [D, F] complex64 of a row injected into real strain [D, n] (start ``t0``).

    ``offset`` is :func:`h1_offset`. Returns the datum, the segment start GPS and the
    achieved H1 arrival (GPS s).
    """
    i, start = segment_start(target, offset, seg, t0)
    x = cut_segment(strain, t0, i, seg)
    return {
        "data": row_datum(hw_row, sigma, band, seg, x),
        "segment_start": start,
        "h1_arrival": start + seg["before"] + offset,
    }


def r0_noise(
    psd_freqs: np.ndarray,
    psd: Mapping[str, np.ndarray],
    detectors: Sequence[str],
    seg: Mapping[str, Any],
    row: int,
    base_seed: int = BASE_SEED,
) -> np.ndarray:
    """R0 coloured noise [D, n_t] from the reference PSD, SeedSequence([base_seed, 9000, row])
    (base_seed 20261701 in Phase 5, 20261801 in Phase 6)."""
    from ..sim.noise import coloured_noise

    fs, n_t = seg["sample_rate"], int(seg["duration"] * seg["sample_rate"])
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, SEED_R0, int(row)]))
    return np.stack([coloured_noise(psd_freqs, psd[d], n_t, fs, rng) for d in detectors])


def r0_datum(
    hw_row: np.ndarray,
    sigma: np.ndarray,
    band: np.ndarray,
    seg: Mapping[str, Any],
    psd_freqs: np.ndarray,
    psd: Mapping[str, np.ndarray],
    detectors: Sequence[str],
    row: int,
    base_seed: int = BASE_SEED,
) -> np.ndarray:
    """R0 datum [D, F]: the simulator's full route with :func:`r0_noise`."""
    noise = r0_noise(psd_freqs, psd, detectors, seg, row, base_seed)
    return row_datum(hw_row, sigma, band, seg, noise)
