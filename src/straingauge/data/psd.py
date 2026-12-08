"""One-sided PSD estimation (Welch, median average) and window power correction.

Conventions follow BLUEPRINT.md section 6: one-sided PSD from off-source data,
4 s segments with 50% overlap and median averaging, using the same Tukey(alpha = 0.1)
window as the analysis segment. A lower-leakage Welch window (e.g. Hann) lets strong
spectral lines leak into neighbouring bins of the segment spectrum without appearing in
the PSD.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def estimate_psd(
    strain: np.ndarray,
    sample_rate: float,
    *,
    seg_len: float = 4.0,
    overlap: float = 0.5,
    window: str | tuple = ("tukey", 0.1),
    average: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the one-sided noise PSD with Welch's method.

    ``scipy.signal.welch`` normalises for the window power and, for median
    averaging, applies the median-to-mean bias correction for chi^2_2 periodograms.

    Parameters
    ----------
    strain : ndarray, shape (n_samples,)
        Off-source strain (dimensionless).
    sample_rate : float
        Hz.
    seg_len : float
        Welch segment length, s. Sets the frequency resolution 1/seg_len.
    overlap : float
        Fractional overlap of Welch segments.
    window : str or tuple
        Window applied to each Welch segment (any ``scipy.signal.get_window`` spec).
        Must match the analysis-segment window; default Tukey(0.1).
    average : {"median", "mean"}
        Periodogram averaging.

    Returns
    -------
    freqs : ndarray, shape (seg_len * sample_rate // 2 + 1,)
        Hz.
    psd : ndarray, same shape
        One-sided PSD, 1/Hz.
    """
    nperseg = int(round(seg_len * sample_rate))
    freqs, psd = signal.welch(
        np.asarray(strain, dtype=float),
        fs=sample_rate,
        window=window,
        nperseg=nperseg,
        noverlap=int(round(overlap * nperseg)),
        detrend="constant",
        return_onesided=True,
        scaling="density",
        average=average,
    )
    return freqs, psd


def tukey_power_correction(n: int, alpha: float = 0.1) -> float:
    """Mean-square of a Tukey window, ``mean(w**2)``.

    Windowing stationary noise with ``w`` scales its expected periodogram by this
    factor (about ``1 - 5 * alpha / 8``). Multiply the PSD by it before whitening a
    Tukey-windowed segment so that whitened noise has unit variance.

    Parameters
    ----------
    n : int
        Window length in samples.
    alpha : float
        Tukey taper fraction.
    """
    w = signal.windows.tukey(n, alpha)
    return float(np.mean(w**2))


def interpolate_psd(psd_freqs: np.ndarray, psd: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Linearly interpolate a PSD onto a new frequency grid.

    Parameters
    ----------
    psd_freqs, psd : ndarray
        Input grid (Hz) and PSD (1/Hz).
    freqs : ndarray
        Target grid, Hz. Values outside ``psd_freqs`` take the edge values.

    Returns
    -------
    ndarray
        PSD on ``freqs``, 1/Hz.
    """
    return np.interp(freqs, psd_freqs, psd)
