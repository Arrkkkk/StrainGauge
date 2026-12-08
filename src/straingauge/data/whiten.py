"""Whitening, noise-weighted inner product, optimal SNR and normality statistics.

Conventions (BLUEPRINT.md section 6):

- ``d_w = d_f / sqrt(psd / (4 * df))``: whitened Gaussian noise has unit variance in
  each real and imaginary component;
- ``<a, b> = sum(Re(conj(a_w) * b_w))``;
- ``rho_opt = sqrt(<h, h>)``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

# Anderson-Darling 5% critical value for a normal with estimated mean and variance
# (Stephens 1974, large-n limit 0.752; scipy's tables give 0.752 for n > ~1000).
AD_CRIT_5 = 0.752


def whiten(d_f: np.ndarray, psd: np.ndarray, df: float) -> np.ndarray:
    """Whiten frequency-domain data: ``d_f / sqrt(psd / (4 df))``.

    Parameters
    ----------
    d_f : ndarray of complex, shape (..., n_freq)
        Frequency-domain strain, 1/Hz (``dt * rfft`` convention).
    psd : ndarray, shape (n_freq,)
        One-sided PSD on the same grid, 1/Hz.
    df : float
        Frequency resolution, Hz.

    Returns
    -------
    ndarray of complex, shape (..., n_freq)
        Dimensionless whitened data.
    """
    return d_f / np.sqrt(psd / (4.0 * df))


def inner_product(a_w: np.ndarray, b_w: np.ndarray) -> float:
    """Noise-weighted inner product of whitened series: ``sum(Re(conj(a_w) * b_w))``."""
    return float(np.sum(np.real(np.conj(a_w) * b_w)))


def optimal_snr(
    h_f: np.ndarray, psd: np.ndarray, df: float, mask: np.ndarray | None = None
) -> float:
    """Optimal SNR ``sqrt(<h, h>)`` of a frequency-domain signal.

    Parameters
    ----------
    h_f : ndarray of complex, shape (n_freq,)
        Signal, 1/Hz.
    psd : ndarray, shape (n_freq,)
        One-sided PSD, 1/Hz.
    df : float
        Hz.
    mask : ndarray of bool, optional
        Frequency bins to include (e.g. the 20-512 Hz band).
    """
    h_w = whiten(h_f, psd, df)
    if mask is not None:
        h_w = h_w[mask]
    return float(np.sqrt(inner_product(h_w, h_w)))


def whitened_components(d_w: np.ndarray) -> np.ndarray:
    """Concatenate real and imaginary parts of whitened data into one real array."""
    d_w = np.ravel(d_w)
    return np.concatenate([d_w.real, d_w.imag])


def normality_statistics(d_w: np.ndarray) -> dict[str, float]:
    """Summary statistics and an Anderson-Darling test for N(0, 1) whitened noise.

    The Anderson-Darling test is against a normal with estimated mean and
    variance; mean and variance are reported separately so departures from
    unit variance are visible.

    Parameters
    ----------
    d_w : ndarray of complex
        Whitened in-band data (any shape).

    Returns
    -------
    dict
        ``n`` (number of real components), ``mean``, ``var``, ``ad_stat``,
        ``ad_crit_5`` (5% critical value) and ``ad_pvalue`` (NaN on SciPy < 1.17).
    """
    x = whitened_components(d_w)
    try:  # SciPy >= 1.17: p-value interpolated from tables
        ad = stats.anderson(x, dist="norm", method="interpolate")
        pvalue = float(ad.pvalue)
    except TypeError:  # older SciPy: critical values only
        ad = stats.anderson(x, dist="norm")
        pvalue = float("nan")
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "var": float(np.var(x)),
        "ad_stat": float(ad.statistic),
        "ad_crit_5": AD_CRIT_5,
        "ad_pvalue": pvalue,
    }
