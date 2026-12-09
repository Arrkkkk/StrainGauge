"""Whitened Gaussian likelihood for stage-A reference posteriors (Phase 4b).

Data and model live in the training frame of :func:`straingauge.sim.dataset.
project_whitened`: whitened strain ``d_w = d_f / sqrt(c S / (4 df))`` on the analysis
band, with the constant segment ramp removed. In that frame the noise is unit-variance
per real and imaginary part, so (BLUEPRINT.md section 6)::

    log L(theta) = -1/2 sum |d_w - h_w(theta)|^2
                 = log L_noise + <d, h> - 1/2 <h, h>,   log L_noise = -1/2 <d, d>

with ``<a, b> = sum Re(conj(a) b)`` (:func:`straingauge.data.whiten.inner_product`),
summed over detectors and frequencies. The model signal is built by
``project_whitened`` (antenna patterns, polarisation, inclination, distance, phase and
time shift); nothing here re-implements the projection.

Marginalisations (aligned spins, (2, 2) mode only)
---------------------------------------------------
Phase
    ``phi_c`` enters as the common factor ``exp(2 i phi_c)``. With
    ``c = sum conj(d) h(phi_c = 0)`` the phase-dependent term is
    ``Re(c exp(2 i phi_c))``; averaging ``exp`` of it over the uniform prior on
    ``[0, 2 pi)`` gives ``I0(|c|)``, evaluated stably as ``log i0e(x) + x``.
Coalescence time
    ``delta_tc`` enters as ``exp(-2 pi i f delta_tc)`` on every detector (the sky, and
    so the detector delays, are fixed). On a grid ``t_j = j / (N df)`` the overlap
    ``c(t_j)`` is, up to a unit-modulus factor, the length-``N`` FFT of
    ``conj(d) h(delta_tc = 0)`` summed over detectors. The marginal is the mean of
    ``I0(|c(t_j)|)`` over the grid points inside the prior range (log-sum-exp). ``N`` is
    chosen per sample so that the grid spacing is at most ``1 / (2 pi sigma_f
    sqrt(|c|max))``, the width of the time peak (``sigma_f`` is the signal's spectral
    bandwidth); the Riemann sum of a peak sampled at that spacing has a relative error
    near ``exp(-2 pi^2)``.

Approximation: the antenna patterns and detector delays are evaluated at
``t_c = t_trigger`` for every ``delta_tc``. Over ``|delta_tc| <= 0.1 s`` the Earth
rotates by 7e-6 rad, which changes the delays by under a microsecond.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from scipy import special

from .data.whiten import inner_product
from .sim.dataset import project_whitened


def log_i0(x: np.ndarray) -> np.ndarray:
    """``log I0(x)`` for ``x >= 0`` without overflow."""
    x = np.asarray(x, dtype=float)
    return np.log(special.i0e(x)) + x


def logmeanexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """``log mean exp(a)`` along ``axis`` (stable)."""
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.mean(np.exp(a - m), axis=axis))


class WhitenedLikelihood:
    """Stage-A likelihood for one injection.

    Parameters
    ----------
    data : complex ndarray [D, F]
        Whitened data in the training frame.
    band : ndarray [F]
        Frequencies, Hz (uniform spacing ``df``).
    sigma : ndarray [D, F]
        Whitening scale ``sqrt(c S / (4 df))``.
    network : DetectorNetwork (float64)
    t_trigger : float
        GPS reference time, s.
    delta_tc : (float, float)
        Prior range of the coalescence-time offset, s.
    reference_distance : float
        Mpc, of the waveform ``h0``.
    min_fft : int
        Smallest FFT length for the time marginalisation.
    max_fft : int
        Largest FFT length; rows needing more are evaluated at ``max_fft``.
    """

    def __init__(
        self,
        data: np.ndarray,
        band: np.ndarray,
        sigma: np.ndarray,
        network: Any,
        t_trigger: float,
        delta_tc: tuple[float, float],
        *,
        reference_distance: float = 1.0,
        min_fft: int = 2**13,
        max_fft: int = 2**18,
    ) -> None:
        self.data = np.asarray(data, dtype=np.complex128)
        self.band = np.asarray(band, dtype=float)
        self.df = float(self.band[1] - self.band[0])
        self.sigma = np.asarray(sigma, dtype=float)
        self.network = network
        self.t_trigger = float(t_trigger)
        self.delta_tc = (float(delta_tc[0]), float(delta_tc[1]))
        self.reference_distance = float(reference_distance)
        self.min_fft, self.max_fft = int(min_fft), int(max_fft)
        self.log_noise = -0.5 * inner_product(self.data, self.data)

    # ---------------------------------------------------------------- model

    def signal(self, h0: np.ndarray, ext: Mapping[str, Any]) -> np.ndarray:
        """Whitened model [B, D, F] (complex128) for waveforms ``h0`` [B, F] (strain at
        ``reference_distance``, bank convention) and extrinsics ``ext`` (dict of [B]
        arrays: ``luminosity_distance``, ``inclination``, ``ra``, ``dec``,
        ``polarization``, ``phase``, ``delta_tc``)."""
        e = {k: torch.as_tensor(np.asarray(v, dtype=float)) for k, v in ext.items()}
        hw = project_whitened(
            torch.as_tensor(np.asarray(h0, dtype=np.complex128)),
            torch.as_tensor(1.0 / self.sigma),
            torch.as_tensor(self.band),
            e,
            self.network,
            self.t_trigger,
            reference_distance=self.reference_distance,
        )
        return hw.numpy()

    def _base(self, h0: np.ndarray, ext: Mapping[str, Any]) -> np.ndarray:
        """Model with ``phase = 0`` and ``delta_tc = 0`` (geometry at ``t_trigger``)."""
        n = len(h0)
        e = dict(ext)
        e["phase"] = np.zeros(n)
        e["delta_tc"] = np.zeros(n)
        return self.signal(h0, e)

    # ---------------------------------------------------------------- likelihoods

    def log_likelihood(self, h0: np.ndarray, ext: Mapping[str, Any]) -> np.ndarray:
        """Exact ``log L`` [B] at fully specified parameters (no marginalisation)."""
        hw = self.signal(h0, ext)
        return -0.5 * np.sum(np.abs(self.data - hw) ** 2, axis=(-2, -1))

    def log_likelihood_ratio(self, h0: np.ndarray, ext: Mapping[str, Any]) -> np.ndarray:
        """``log L - log L_noise`` [B] at fully specified parameters."""
        return self.log_likelihood(h0, ext) - self.log_noise

    def overlap_series(self, hb: np.ndarray, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
        """``|c(t_j)|`` [B, J] and ``t_j`` [J] on the grid ``j / (n_fft df)`` inside the
        ``delta_tc`` prior, for base models ``hb`` [B, D, F]."""
        x = np.sum(np.conj(self.data) * hb, axis=1)  # [B, F]
        c = np.fft.fft(x, n=n_fft, axis=-1)
        dt = 1.0 / (n_fft * self.df)
        j = np.arange(int(np.ceil(self.delta_tc[0] / dt)), int(np.floor(self.delta_tc[1] / dt)) + 1)
        return np.abs(c[:, j % n_fft]), j * dt

    def required_fft(self, hb: np.ndarray, peak: np.ndarray) -> np.ndarray:
        """FFT length per row [B] so that the time grid resolves the marginal's peak."""
        p = np.sum(np.abs(hb) ** 2, axis=1)  # [B, F]
        w = p / np.maximum(p.sum(-1, keepdims=True), 1e-300)
        mean = np.sum(w * self.band, -1)
        sig_f = np.sqrt(np.maximum(np.sum(w * self.band**2, -1) - mean**2, 1.0))
        width = 1.0 / (2.0 * np.pi * sig_f * np.sqrt(np.maximum(peak, 1.0)))
        need = 1.0 / (self.df * width)
        n = 2 ** np.ceil(np.log2(np.maximum(need, self.min_fft))).astype(int)
        return np.minimum(n, self.max_fft)

    def log_likelihood_marginalised(
        self, h0: np.ndarray, ext: Mapping[str, Any], *, chunk_elements: int = 2**22
    ) -> np.ndarray:
        """``log L - log L_noise`` [B] marginalised over ``phi_c`` (uniform on [0, 2 pi))
        and ``delta_tc`` (uniform on the prior range). ``ext`` values of ``phase`` and
        ``delta_tc`` are ignored."""
        hb = self._base(h0, ext)
        hh = np.sum(np.abs(hb) ** 2, axis=(-2, -1))
        coarse, _ = self.overlap_series(hb, self.min_fft)
        n_fft = self.required_fft(hb, coarse.max(-1))
        out = np.empty(len(hb))
        for n in np.unique(n_fft):
            rows = np.flatnonzero(n_fft == n)
            step = max(1, chunk_elements // int(n))
            for i in range(0, len(rows), step):
                r = rows[i : i + step]
                mag, _ = self.overlap_series(hb[r], int(n))
                out[r] = logmeanexp(log_i0(mag), axis=-1)
        return out - 0.5 * hh
