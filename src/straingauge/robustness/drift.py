"""PSD drift for Phase 4c (BLUEPRINT.md section 14.6.1, family 3).

The drifted noise is the clean partner's coloured-noise realisation recoloured by the
frequency-domain filter ``sqrt(S_true / S_train)``: ``irfft(rfft(n) * sqrt(r))``. The
Phase 4a noise is circular (``straingauge.sim.noise.coloured_noise``), so this equals
drawing the same random numbers with ``S_true``. Signals are unchanged and the data are
whitened with the training PSD. The DC bin is left unchanged (it is zero, and the tilt is
undefined at f = 0). For ``A = 1`` or ``beta = 0`` the noise is returned unchanged.

Mismatch (C3, section 14.6.3): ``sum_f w(f) |log r(f)| / sum_f w(f)`` over 20-512 Hz with
``w(f)`` the injection-averaged signal SNR^2 density ``|h_w(f)|^2`` (first 1,000 Phase 4a
rows, both detectors).
"""

from __future__ import annotations

import numpy as np

TILT_PIVOT = 100.0  # Hz


def psd_ratio(freqs: np.ndarray, family: str, value: float) -> np.ndarray:
    """``S_true / S_train`` at ``freqs`` (Hz) for ``amplitude`` (A) or ``tilt`` (beta)."""
    f = np.asarray(freqs, float)
    if family == "amplitude":
        return np.full_like(f, float(value))
    if family == "tilt":
        out = np.ones_like(f)
        pos = f > 0
        out[pos] = (f[pos] / TILT_PIVOT) ** float(value)
        return out
    raise ValueError(f"unknown drift family {family!r}")


def is_identity(family: str, value: float) -> bool:
    return (family == "amplitude" and value == 1.0) or (family == "tilt" and value == 0.0)


def apply_drift(noise: np.ndarray, sample_rate: float, family: str, value: float) -> np.ndarray:
    """Recolour time-domain noise [..., n_t] by ``sqrt(S_true / S_train)``."""
    if is_identity(family, value):
        return noise
    n = noise.shape[-1]
    f = np.fft.rfftfreq(n, 1.0 / sample_rate)
    r = np.sqrt(psd_ratio(f, family, value))
    return np.fft.irfft(np.fft.rfft(noise, axis=-1) * r, n=n, axis=-1)


def mismatch(band: np.ndarray, weights: np.ndarray, family: str, value: float) -> float:
    """SNR-weighted absolute log ratio over the band (``weights`` [F] on ``band``)."""
    lr = np.abs(np.log(psd_ratio(band, family, value)))
    return float(np.sum(weights * lr) / np.sum(weights))
