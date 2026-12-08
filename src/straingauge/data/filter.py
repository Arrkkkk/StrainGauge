"""Chirp-mass template grid and frequency-domain matched filtering.

All quantities follow BLUEPRINT.md section 6. Filtering works on whitened data
``d_w`` and whitened templates ``h_w`` restricted to the analysis band.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d

from .psd import estimate_psd, interpolate_psd, tukey_power_correction
from .segments import band_mask, extract_segment, to_frequency_domain
from .whiten import whiten

logger = logging.getLogger(__name__)


def component_masses(chirp_mass: float, q: float) -> tuple[float, float]:
    """Detector-frame component masses (Msun) from chirp mass (Msun) and q = m2/m1 <= 1."""
    m1 = chirp_mass * (1.0 + q) ** 0.2 * q ** (-0.6)
    return m1, q * m1


def chirp_mass_template_bank(
    mc_grid: Sequence[float],
    freqs: np.ndarray,
    *,
    q: float = 0.8,
    spin1z: float = 0.0,
    spin2z: float = 0.0,
    f_lower: float = 20.0,
    approximant: str = "IMRPhenomD",
) -> np.ndarray:
    """Plus-polarisation templates on a chirp-mass grid, generated with PyCBC.

    Templates are produced at 1 Mpc, zero inclination and zero coalescence phase,
    with ``df = freqs[1] - freqs[0]``. PyCBC's frequency-domain IMRPhenomD places
    the coalescence (peak of the (2,2) amplitude) at t = 0 of the template.

    Parameters
    ----------
    mc_grid : sequence of float
        Chirp masses, detector-frame Msun.
    freqs : ndarray, shape (n_freq,)
        Target ``rfft`` frequency grid, Hz, starting at 0.
    q, spin1z, spin2z : float
        Mass ratio m2/m1 and aligned spins, shared by all templates.
    f_lower : float
        Waveform starting frequency, Hz.
    approximant : str
        LAL approximant.

    Returns
    -------
    ndarray of complex128, shape (len(mc_grid), n_freq)
        Templates, 1/Hz (zero below ``f_lower`` and above the waveform cutoff).
    """
    from pycbc.waveform import get_fd_waveform

    df = float(freqs[1] - freqs[0])
    n_freq = len(freqs)
    bank = np.zeros((len(mc_grid), n_freq), dtype=complex)
    for i, mc in enumerate(mc_grid):
        m1, m2 = component_masses(float(mc), q)
        hp, _ = get_fd_waveform(
            approximant=approximant,
            mass1=m1,
            mass2=m2,
            spin1z=spin1z,
            spin2z=spin2z,
            delta_f=df,
            f_lower=f_lower,
            distance=1.0,
        )
        h = np.asarray(hp.numpy())
        k = min(len(h), n_freq)
        bank[i, :k] = h[:k]
    return bank


def matched_filter(d_w: np.ndarray, h_w: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Complex matched-filter SNR time series of whitened data against one template.

    ``z(t_n) = sum_f d_w(f) conj(h_w(f)) exp(2 pi i f t_n) / sqrt(<h, h>)``, summed over
    positive frequencies in ``mask``. ``|z|`` maximises over the template's
    coalescence phase; in Gaussian noise ``Re z`` and ``Im z`` each have unit variance.

    Time alignment: the template has its coalescence at t = 0 (PyCBC frequency-domain
    convention). Sample ``n`` of the output (``n = 0 .. N-1``, ``N = 2 (n_freq - 1)``)
    is the SNR for a coalescence arriving at the detector at time
    ``segment_start + n / sample_rate``, where ``segment_start`` is the GPS time of the
    first sample of the segment that produced ``d_w``. Times wrap cyclically.

    Parameters
    ----------
    d_w : ndarray of complex, shape (n_freq,)
        Whitened data.
    h_w : ndarray of complex, shape (n_freq,)
        Whitened template (same PSD).
    mask : ndarray of bool, optional
        Frequency bins to use; default all.

    Returns
    -------
    ndarray of complex, shape (2 * (n_freq - 1),)
        Complex SNR time series.
    """
    if mask is None:
        mask = np.ones(len(d_w), dtype=bool)
    n_freq = len(d_w)
    n_time = 2 * (n_freq - 1)
    hm = np.where(mask, h_w, 0.0)
    sigma = np.sqrt(np.sum(np.abs(hm) ** 2))
    full = np.zeros(n_time, dtype=complex)
    full[:n_freq] = np.where(mask, d_w * np.conj(h_w), 0.0)
    return np.fft.ifft(full) * n_time / sigma


def network_snr(snr_by_detector: Mapping[str, np.ndarray]) -> np.ndarray:
    """Root-sum-square of |SNR| series sampled at identical times."""
    return np.sqrt(sum(np.abs(z) ** 2 for z in snr_by_detector.values()))


def whiten_detector_segment(
    on_source: np.ndarray,
    on_t0: float,
    off_source: np.ndarray,
    sample_rate: float,
    t_trigger: float,
    *,
    before: float = 3.0,
    after: float = 1.0,
    tukey_alpha: float = 0.1,
    psd_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate the off-source PSD and whiten the analysis segment for one detector.

    The Welch PSD uses the same Tukey(``tukey_alpha``) window as the segment (BLUEPRINT.md
    section 6.2) and is multiplied by the power correction ``c = mean(w**2)`` so that
    whitened, windowed noise has unit variance per component.

    Parameters
    ----------
    on_source : ndarray
        Strain containing the analysis segment.
    on_t0 : float
        GPS time of ``on_source[0]``.
    off_source : ndarray
        Off-source strain for the PSD.
    sample_rate : float
        Hz.
    t_trigger : float
        GPS trigger time.
    before, after, tukey_alpha : float
        Segment layout and window.
    psd_kwargs : mapping, optional
        Passed to :func:`estimate_psd` (``seg_len``, ``overlap``, ``average``). The
        window is always ``("tukey", tukey_alpha)``; passing ``window`` raises.

    Returns
    -------
    dict
        ``freqs`` (Hz), ``d_w`` (whitened data), ``psd`` (window-corrected PSD on
        ``freqs``), ``psd_raw`` (uncorrected), ``df``, ``segment_start`` (GPS s).
    """
    seg = extract_segment(on_source, on_t0, sample_rate, t_trigger, before=before, after=after)
    i0 = int(round((t_trigger - before - on_t0) * sample_rate))
    freqs, d_f = to_frequency_domain(seg, sample_rate, tukey_alpha=tukey_alpha)
    psd_kwargs = dict(psd_kwargs or {})
    if "window" in psd_kwargs:
        raise ValueError("The PSD window follows tukey_alpha; do not pass 'window'.")
    pf, p = estimate_psd(off_source, sample_rate, window=("tukey", tukey_alpha), **psd_kwargs)
    psd_raw = interpolate_psd(pf, p, freqs)
    psd = psd_raw * tukey_power_correction(len(seg), tukey_alpha)
    df = float(freqs[1] - freqs[0])
    return {
        "freqs": freqs,
        "d_w": whiten(d_f, psd, df),
        "psd": psd,
        "psd_raw": psd_raw,
        "df": df,
        "segment_start": on_t0 + i0 / sample_rate,
    }


def search_event(
    whitened: Mapping[str, Mapping[str, Any]],
    templates: np.ndarray,
    sample_rate: float,
    t_trigger: float,
    *,
    f_min: float = 20.0,
    f_max: float = 512.0,
    search_half_width: float = 0.1,
    max_delay: float = 0.010,
) -> dict[str, Any]:
    """Matched-filter search over a template bank around a trigger time.

    For each template, each detector's |SNR| is computed. The network SNR at an
    H1 time is the root-sum-square of the H1 |SNR| and the largest |SNR| of the
    other detector within ``max_delay`` (light-travel time). The template and time
    maximising the network SNR within ``t_trigger +/- search_half_width`` are reported.

    Parameters
    ----------
    whitened : mapping detector -> dict
        Output of :func:`whiten_detector_segment` for two detectors (first = reference).
    templates : ndarray of complex, shape (n_templates, n_freq)
        Unwhitened templates, 1/Hz.
    sample_rate : float
        Hz.
    t_trigger : float
        GPS s.
    f_min, f_max : float
        Band, Hz.
    search_half_width : float
        Half-width of the search window around ``t_trigger``, s.
    max_delay : float
        Maximum inter-detector arrival-time difference, s.

    Returns
    -------
    dict
        ``template_index``, ``network_snr`` (peak), ``times`` (GPS, shape (N,)),
        ``snr`` (detector -> complex SNR series for the best template),
        ``network_series`` (shape (N,)), ``peak_time`` (detector -> GPS s),
        ``peak_snr`` (detector -> |SNR| at its peak time), ``bank_network_snr``
        (peak network SNR per template), ``network_snr_uncorrected`` and
        ``peak_snr_uncorrected``.

    Notes
    -----
    All SNRs except the ``*_uncorrected`` entries use the PSD in ``whitened[d]["psd"]``,
    i.e. the Welch PSD multiplied by the Tukey power correction ``c = mean(w**2)``. That
    is the correct normalisation for whitened noise, but the signal sits in the flat
    part of the window, so it raises signal SNRs by ``1 / sqrt(c)`` (about 3% for
    alpha = 0.1). The ``*_uncorrected`` entries use ``whitened[d]["psd_raw"]`` instead;
    since data, template and template norm each scale as ``c**-0.5``, they equal the
    corrected values times ``sqrt(c)`` exactly.
    """
    dets = list(whitened)
    if len(dets) != 2:
        raise ValueError("search_event expects exactly two detectors.")
    ref, other = dets
    w_ref, w_oth = whitened[ref], whitened[other]
    freqs = w_ref["freqs"]
    mask = band_mask(freqs, f_min, f_max)
    n_time = 2 * (len(freqs) - 1)
    times = w_ref["segment_start"] + np.arange(n_time) / sample_rate
    if not np.isclose(w_ref["segment_start"], w_oth["segment_start"]):
        raise ValueError("Detectors must share the segment start time.")
    in_window = np.abs(times - t_trigger) <= search_half_width
    half = int(round(max_delay * sample_rate))

    best: dict[str, Any] = {"network_snr": -np.inf}
    bank_net = np.zeros(len(templates))
    for k, h in enumerate(templates):
        z = {
            d: matched_filter(
                whitened[d]["d_w"], whiten(h, whitened[d]["psd"], whitened[d]["df"]), mask
            )
            for d in dets
        }
        oth_max = maximum_filter1d(np.abs(z[other]), size=2 * half + 1, mode="wrap")
        net = np.sqrt(np.abs(z[ref]) ** 2 + oth_max**2)
        net_win = np.where(in_window, net, -np.inf)
        i = int(np.argmax(net_win))
        bank_net[k] = net_win[i]
        if net_win[i] > best["network_snr"]:
            lo, hi = i - half, i + half + 1
            j = lo + int(np.argmax(np.abs(z[other])[lo:hi]))
            best = {
                "template_index": k,
                "network_snr": float(net_win[i]),
                "snr": z,
                "network_series": net,
                "peak_index": {ref: i, other: j},
            }
    best["times"] = times
    best["peak_time"] = {d: float(times[best["peak_index"][d]]) for d in dets}
    best["peak_snr"] = {d: float(np.abs(best["snr"][d][best["peak_index"][d]])) for d in dets}
    best["bank_network_snr"] = bank_net
    corr = {d: float(np.median(whitened[d]["psd"] / whitened[d]["psd_raw"])) for d in dets}
    best["peak_snr_uncorrected"] = {d: best["peak_snr"][d] * np.sqrt(corr[d]) for d in dets}
    best["network_snr_uncorrected"] = float(
        np.sqrt(sum(v**2 for v in best["peak_snr_uncorrected"].values()))
    )
    logger.info("Peak network SNR %.2f (template %d)", best["network_snr"], best["template_index"])
    return best
