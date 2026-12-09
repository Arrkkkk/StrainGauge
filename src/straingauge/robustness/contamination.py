"""Clean full-route partners and contaminated data for Phase 4c (BLUEPRINT.md 14.6.1).

The Phase 4a full route (:func:`straingauge.evaluate.injections.add_noise` with
``"full"``) draws coloured noise for rows and detectors in order from one generator per
shard. :func:`noise_states` replays that order once and records the generator state
before each row, so any row's noise can be redrawn exactly and alone. :func:`row_datum`
then rebuilds the datum as ``to_training_frame(signal + glitch + noise)``, with the
glitch added in the time domain to one detector and the noise optionally recoloured by
PSD drift; with no contamination it is the clean partner, computed by the same code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..evaluate.injections import segment_signals, to_training_frame
from .drift import apply_drift


def noise_states(signals: Mapping[str, Any], seed: int) -> list[dict]:
    """Generator state before each row's full-route noise (row order of ``signals``)."""
    from ..sim.noise import coloured_noise

    s = signals["segment"]
    fs, n_t = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(len(signals["hw"])):
        states.append(rng.bit_generator.state)
        for d in signals["detectors"]:
            coloured_noise(signals["psd_freqs"], signals["psd"][d], n_t, fs, rng)
    return states


def row_noise(signals: Mapping[str, Any], state: dict) -> np.ndarray:
    """Full-route coloured noise [D, n_t] of one row from its generator state."""
    from ..sim.noise import coloured_noise

    s = signals["segment"]
    fs, n_t = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    return np.stack(
        [
            coloured_noise(signals["psd_freqs"], signals["psd"][d], n_t, fs, rng)
            for d in signals["detectors"]
        ]
    )


def row_datum(
    hw_row: np.ndarray,
    sigma: np.ndarray,
    band: np.ndarray,
    seg: Mapping[str, Any],
    noise: np.ndarray,
    *,
    glitch: np.ndarray | None = None,
    glitch_detector: int | None = None,
    drift: tuple[str, float] | None = None,
) -> np.ndarray:
    """Datum [D, F] complex64 of one row: signal ``hw_row`` [D, F] (whitened), noise
    [D, n_t], an optional time-domain glitch [n_t] in detector ``glitch_detector`` and an
    optional drift ``(family, value)`` of the noise. Whitened with the training ``sigma``."""
    x = segment_signals(np.asarray(hw_row) * sigma, band, seg)
    if glitch is not None:
        x[glitch_detector] += glitch
    n = noise if drift is None else apply_drift(noise, seg["sample_rate"], *drift)
    return to_training_frame(x + n, sigma, seg).astype(np.complex64)
