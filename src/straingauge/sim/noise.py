"""Coloured Gaussian noise (BLUEPRINT.md section 8.4, stage A).

Noise is generated in the time domain so it can be passed through the same
Tukey-window, FFT and whitening pipeline as real data.
"""

from __future__ import annotations

import numpy as np


def coloured_noise(
    psd_freqs: np.ndarray,
    psd: np.ndarray,
    n: int,
    sample_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stationary Gaussian time series of ``n`` samples with one-sided PSD ``psd``.

    Frequency components are drawn with variance ``S / (4 df)`` per real/imaginary
    part (BLUEPRINT.md section 6 convention) and transformed with
    ``x = irfft(d_f) / dt``. The series is circular (periodic in ``n / sample_rate``);
    the DC and Nyquist bins are set to zero / real.

    Parameters
    ----------
    psd_freqs, psd : ndarray
        PSD (1/Hz) on a frequency grid (Hz); linearly interpolated, edge values held.
    n : int
        Number of samples.
    sample_rate : float
        Hz.
    rng : numpy.random.Generator

    Returns
    -------
    ndarray, shape (n,)
        Dimensionless strain.
    """
    dt = 1.0 / sample_rate
    df = 1.0 / (n * dt)
    f = np.fft.rfftfreq(n, dt)
    sd = np.sqrt(np.interp(f, psd_freqs, psd) / (4.0 * df))
    d_f = sd * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    d_f[0] = 0.0
    if n % 2 == 0:
        d_f[-1] = d_f[-1].real
    return np.fft.irfft(d_f, n=n) / dt
