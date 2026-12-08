"""Stage-A calibration test sets from fresh intrinsic draws (no bank rows).

Intrinsic parameters come from :class:`straingauge.sim.priors.IntrinsicPrior` with a
separate seed and the waveforms are generated uncompressed with
:func:`straingauge.sim.waveforms.band_waveform` (float64), so the test also covers the
SVD compression end to end. Extrinsics come from the same torch prior as training.

Two noise routes give two test sets from the same signals:

``direct``
    Whitened signal plus :func:`straingauge.sim.noise.whitened_noise`, as in training.
``full``
    The Phase 1 pipeline: the signal is put in the analysis-segment frame
    (``exp(-2 pi i f * before)``), transformed to a 4 s time series, added to
    time-domain coloured noise from the reference PSD, Tukey-windowed, transformed with
    ``dt * rfft``, restricted to the band, whitened with ``c * S`` and finally the
    segment ramp is removed (``exp(+2 pi i f * before)``) to match the training frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from ..sim.dataset import chi_eff, project_whitened, sample_extrinsic


def to_training_frame(x: np.ndarray, sigma: np.ndarray, seg: Mapping[str, Any]) -> np.ndarray:
    """Phase 1 pipeline from a segment time series to the training frame.

    Tukey window, ``dt * rfft``, band selection, whitening by ``sigma`` and removal
    of the segment ramp ``exp(-2 pi i f * before)``.

    Parameters
    ----------
    x : ndarray [..., n_t]
        Segment strain starting at ``t_trigger - before``.
    sigma : ndarray [..., F]
        ``sqrt(c S / (4 df))`` on the band.
    seg : mapping
        The ``segment`` config block.
    """
    from ..data import band_mask, to_frequency_domain

    flat = x.reshape(-1, x.shape[-1])
    f = None
    out = []
    for row in flat:
        f, d_f = to_frequency_domain(row, seg["sample_rate"], tukey_alpha=seg["tukey_alpha"])
        out.append(d_f)
    m = band_mask(f, seg["f_min"], seg["f_max"])
    d_f = np.array(out)[:, m].reshape(*x.shape[:-1], int(m.sum()))
    return d_f / sigma * np.exp(2j * np.pi * f[m] * seg["before"])


def segment_signals(h: np.ndarray, band: np.ndarray, seg: Mapping[str, Any]) -> np.ndarray:
    """Segment-frame time series [..., n_t] from training-frame strain ``h`` [..., F].

    Applies the segment ramp ``exp(-2 pi i f * before)`` and inverts ``dt * rfft``
    with zeros outside the band.
    """
    fs, n_t = seg["sample_rate"], int(seg["duration"] * seg["sample_rate"])
    fgrid = np.fft.rfftfreq(n_t, 1.0 / fs)
    full = np.zeros((*h.shape[:-1], len(fgrid)), dtype=complex)
    full[..., np.searchsorted(fgrid, band)] = h * np.exp(-2j * np.pi * band * seg["before"])
    return np.fft.irfft(full, n=n_t, axis=-1) * fs


def fresh_intrinsics(sim_cfg: Mapping[str, Any], n: int, seed: int) -> np.ndarray:
    """``(Mc, q, chi1z, chi2z)`` [n, 4] from the intrinsic prior with ``seed``."""
    from ..sim.priors import INTRINSIC_KEYS, priors_from_config

    intr, _ = priors_from_config(sim_cfg)
    draw = intr.sample(n, np.random.default_rng(seed))
    return np.stack([draw[k] for k in INTRINSIC_KEYS], axis=1)


def make_injections(
    sim_cfg: Mapping[str, Any],
    psd_freqs: np.ndarray,
    psd: Mapping[str, np.ndarray],
    detectors: Sequence[str],
    t_trigger: float,
    n: int,
    seed: int,
    *,
    noise: str = "direct",
) -> dict[str, Any]:
    """Build ``n`` stage-A injections.

    Parameters
    ----------
    sim_cfg : mapping
        Phase 2 config (priors, waveform, segment).
    psd_freqs, psd : ndarray, mapping of ndarray
        Reference PSDs (1/Hz) per detector on ``psd_freqs`` (Hz).
    detectors : sequence of str
    t_trigger : float
        GPS time, s.
    n : int
    seed : int
        Intrinsic draws use ``seed``; extrinsics ``seed + 1``; noise ``seed + 2``.
    noise : {"direct", "full", "none"}

    Returns
    -------
    dict
        ``theta`` [n, 5] float64 (stage-A parameters), ``sky`` [n, 2], ``data``
        [n, D, F] complex64, ``snr`` [n] (optimal network SNR with ``c``),
        ``intrinsic`` [n, 4].
    """
    from ..data import tukey_power_correction
    from ..sim.noise import coloured_noise, whitened_noise
    from ..sim.projection import DetectorNetwork
    from ..sim.waveforms import band_frequencies, band_waveform

    s, w, p = sim_cfg["segment"], sim_cfg["waveform"], sim_cfg["priors"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    fs, n_t = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    c = tukey_power_correction(n_t, s["tukey_alpha"])
    S = np.stack([np.interp(band, psd_freqs, psd[d]) for d in detectors])
    sigma = np.sqrt(c * S / (4.0 * w["delta_f"]))
    intr = fresh_intrinsics(sim_cfg, n, seed)
    h0 = np.stack([band_waveform(t, w, band) for t in intr]).astype(complex)
    ext = sample_extrinsic(
        n,
        tuple(p["luminosity_distance"]),
        tuple(p["delta_tc"]),
        torch.Generator().manual_seed(seed + 1),
    )
    net = DetectorNetwork(tuple(detectors), t_trigger)
    hw = project_whitened(
        torch.tensor(h0),
        torch.tensor(1.0 / sigma),
        torch.tensor(band),
        ext,
        net,
        t_trigger,
        reference_distance=w["reference_distance"],
    )  # complex128 [n, D, F]
    snr = torch.sqrt(torch.sum(torch.abs(hw) ** 2, dim=(-2, -1))).numpy()
    if noise == "direct":
        gen = torch.Generator().manual_seed(seed + 2)
        data = (hw + whitened_noise(tuple(hw.shape), gen, dtype=torch.complex128)).numpy()
    elif noise == "full":
        rng = np.random.default_rng(seed + 2)
        x = segment_signals(hw.numpy() * sigma, band, s)  # [n, D, n_t]
        for i in range(n):
            for k, d in enumerate(detectors):
                x[i, k] += coloured_noise(psd_freqs, psd[d], n_t, fs, rng)
        data = to_training_frame(x, sigma, s)
    elif noise == "none":
        data = hw.numpy()
    else:
        raise ValueError(f"unknown noise route {noise!r}")
    theta = np.stack(
        [
            intr[:, 0],
            intr[:, 1],
            chi_eff(*(torch.tensor(intr[:, j]) for j in (1, 2, 3))).numpy(),
            ext["luminosity_distance"].numpy(),
            np.cos(ext["inclination"].numpy()),
        ],
        axis=1,
    )
    sky = np.stack([ext["ra"].numpy(), ext["dec"].numpy()], axis=1)
    return {
        "theta": theta,
        "sky": sky,
        "data": data.astype(np.complex64),
        "snr": snr,
        "intrinsic": intr,
    }
