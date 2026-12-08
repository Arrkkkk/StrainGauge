"""Segment extraction, windowing, FFT and band selection.

Fourier convention (BLUEPRINT.md section 6): ``d_f = dt * np.fft.rfft(d)``, ``df = 1 / T``.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def extract_segment(
    strain: np.ndarray,
    t0: float,
    sample_rate: float,
    t_trigger: float,
    *,
    before: float = 3.0,
    after: float = 1.0,
) -> np.ndarray:
    """Cut the analysis segment ``[t_trigger - before, t_trigger + after]``.

    Parameters
    ----------
    strain : ndarray, shape (n_samples,)
        Strain time series.
    t0 : float
        GPS time of ``strain[0]``, s.
    sample_rate : float
        Hz.
    t_trigger : float
        GPS trigger time, s.
    before, after : float
        Seconds before and after the trigger.

    Returns
    -------
    ndarray, shape (round((before + after) * sample_rate),)
        The segment; its first sample is at the GPS time
        ``t0 + round((t_trigger - before - t0) * sample_rate) / sample_rate``.
    """
    i0 = int(round((t_trigger - before - t0) * sample_rate))
    n = int(round((before + after) * sample_rate))
    if i0 < 0 or i0 + n > len(strain):
        raise ValueError("Requested segment lies outside the strain data.")
    return np.asarray(strain[i0 : i0 + n], dtype=float)


def rfft_frequencies(n: int, sample_rate: float) -> np.ndarray:
    """Frequencies (Hz) of ``np.fft.rfft`` for ``n`` samples; ``df = sample_rate / n``."""
    return np.fft.rfftfreq(n, d=1.0 / sample_rate)


def to_frequency_domain(
    segment: np.ndarray, sample_rate: float, *, tukey_alpha: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Tukey-window a segment and transform it: ``d_f = dt * rfft(w * d)``.

    Parameters
    ----------
    segment : ndarray, shape (n,)
        Time-domain strain.
    sample_rate : float
        Hz.
    tukey_alpha : float
        Tukey taper fraction; 0 disables windowing.

    Returns
    -------
    freqs : ndarray, shape (n // 2 + 1,)
        Hz.
    d_f : ndarray of complex, shape (n // 2 + 1,)
        Strain per Hz (1/Hz).
    """
    n = len(segment)
    w = signal.windows.tukey(n, tukey_alpha) if tukey_alpha > 0 else 1.0
    d_f = np.fft.rfft(w * np.asarray(segment, dtype=float)) / sample_rate
    return rfft_frequencies(n, sample_rate), d_f


def band_mask(freqs: np.ndarray, f_min: float = 20.0, f_max: float = 512.0) -> np.ndarray:
    """Boolean mask for ``f_min <= f <= f_max`` (1,969 bins at df = 0.25 Hz)."""
    return (freqs >= f_min) & (freqs <= f_max)
