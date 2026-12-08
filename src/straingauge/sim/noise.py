"""Coloured Gaussian noise (BLUEPRINT.md section 8.4, stage A).

``coloured_noise`` works in the time domain so it can be passed through the same
Tukey-window, FFT and whitening pipeline as real data. ``whitened_noise`` draws the
result of that pipeline directly (independent bins), for on-the-fly training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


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


def whitened_noise(
    shape: tuple[int, ...],
    generator: torch.Generator,
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Stationary Gaussian noise drawn directly in the whitened frequency domain.

    Variance convention (BLUEPRINT.md 6.3): each real and each imaginary part is
    independent N(0, 1), so a complex bin has ``E|n|^2 = 2``. This is the variance of
    real noise after ``d_w = d_f / sqrt(c * S / (4 df))`` with the Tukey power
    correction ``c``. Bins are independent; the windowed real-data pipeline adds a
    small correlation between neighbouring bins that this sampler omits (measured in
    ``tests/test_dataset.py``).

    Parameters
    ----------
    shape : tuple of int
        Output shape, e.g. ``[batch, detector, freq]``.
    generator : torch.Generator
        Source of randomness (on ``device``).
    dtype : torch.dtype, optional
        Complex dtype; default complex64.
    device : str or torch.device, optional
        Default the generator's device.

    Returns
    -------
    torch.Tensor of complex, shape ``shape``
    """
    import torch

    dtype = dtype or torch.complex64
    real = torch.float64 if dtype == torch.complex128 else torch.float32
    device = device or generator.device
    x = torch.randn((*shape, 2), generator=generator, dtype=real, device=device)
    return torch.complex(x[..., 0], x[..., 1]).to(dtype)
