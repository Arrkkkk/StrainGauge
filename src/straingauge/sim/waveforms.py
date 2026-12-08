"""IMRPhenomD waveform generation, waveform bank and SVD compression (BLUEPRINT.md 8.2).

Merger-time convention
----------------------
Waveforms come from PyCBC's frequency-domain ``get_fd_waveform`` (IMRPhenomD,
aligned spins, (2,2) mode only). In that convention the coalescence time is t = 0:
the peak of the analytic-signal envelope of the inverse transform lies within a few
ms of t = 0 (measured -2 to -3 ms for the lowest-mass corner of the prior). The
waveform is therefore "anchored" at t = 0, and a time shift t0 is applied in the
frequency domain as ``h(f) exp(-2 pi i f t0)``.
"""

from __future__ import annotations

import numpy as np


def fd_waveform(
    chirp_mass: float,
    mass_ratio: float,
    chi1z: float,
    chi2z: float,
    *,
    delta_f: float,
    f_lower: float,
    distance: float = 1.0,
    inclination: float = 0.0,
    phase: float = 0.0,
    approximant: str = "IMRPhenomD",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plus and cross polarisations from PyCBC on a grid starting at f = 0.

    Parameters
    ----------
    chirp_mass : float
        Detector-frame chirp mass, Msun.
    mass_ratio : float
        ``q = m2 / m1 <= 1``.
    chi1z, chi2z : float
        Aligned dimensionless spins.
    delta_f, f_lower : float
        Frequency resolution and starting frequency, Hz.
    distance : float
        Luminosity distance, Mpc.
    inclination, phase : float
        Inclination and coalescence phase, rad.
    approximant : str
        LAL approximant; only IMRPhenomD is in scope.

    Returns
    -------
    freqs, hp, hc : ndarray
        Frequencies (Hz) and complex polarisations (1/Hz), shape (n_freq,).
    """
    from pycbc.waveform import get_fd_waveform

    from .priors import component_masses

    m1, m2 = component_masses(chirp_mass, mass_ratio)
    hp, hc = get_fd_waveform(
        approximant=approximant,
        mass1=float(m1),
        mass2=float(m2),
        spin1z=float(chi1z),
        spin2z=float(chi2z),
        delta_f=delta_f,
        f_lower=f_lower,
        distance=distance,
        inclination=inclination,
        coa_phase=phase,
    )
    return hp.sample_frequencies.numpy(), hp.numpy(), hc.numpy()


def group_delay(freqs: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Time-frequency relation ``t(f) = -(1 / 2 pi) d(arg h) / df`` in s.

    For ``h(f) = A(f) exp(i Psi(f))`` the stationary-phase time at which frequency
    ``f`` is emitted is ``-Psi'(f) / (2 pi)`` relative to the waveform's t = 0.
    Bins with ``h = 0`` return NaN.
    """
    nz = np.abs(h) > 0
    t = np.full(len(freqs), np.nan)
    psi = np.unwrap(np.angle(h[nz]))
    t[nz] = -np.gradient(psi, freqs[nz]) / (2 * np.pi)
    return t


def envelope_peak_time(h: np.ndarray, delta_f: float) -> float:
    """Time (s, in ``[-T/2, T/2)``, ``T = 1/delta_f``) of the peak of ``|h(t)|``.

    Uses the analytic signal, i.e. the complex inverse FFT of the one-sided series.
    """
    n = 2 * (len(h) - 1)
    full = np.zeros(n, dtype=complex)
    full[: len(h)] = h
    k = int(np.argmax(np.abs(np.fft.ifft(full))))
    t = k / (n * delta_f)
    period = 1.0 / delta_f
    return t - period if t >= period / 2 else t


def duration_from(
    chirp_mass: float,
    mass_ratio: float,
    chi1z: float,
    chi2z: float,
    *,
    f_start: float,
    delta_f: float = 1.0 / 256.0,
    approximant: str = "IMRPhenomD",
) -> float:
    """Time from frequency ``f_start`` to the envelope peak, s, from the actual phase.

    The waveform is generated from below ``f_start`` with fine ``delta_f`` so the
    group delay at ``f_start`` is well resolved and not affected by tapering.
    """
    f, hp, _ = fd_waveform(
        chirp_mass,
        mass_ratio,
        chi1z,
        chi2z,
        delta_f=delta_f,
        f_lower=0.75 * f_start,
        approximant=approximant,
    )
    t_start = float(np.interp(f_start, f, group_delay(f, hp)))
    return envelope_peak_time(hp, delta_f) - t_start
