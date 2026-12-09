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


def prior_theta(sim_cfg: Mapping[str, Any], n: int, seed: int) -> np.ndarray:
    """``n`` stage-A parameter vectors [n, 5] from the prior (``seed``: intrinsics,
    ``seed + 1``: extrinsics). Used for the prior widths in calibration diagnostics."""
    intr = fresh_intrinsics(sim_cfg, n, seed)
    p = sim_cfg["priors"]
    ext = sample_extrinsic(
        n,
        tuple(p["luminosity_distance"]),
        tuple(p["delta_tc"]),
        torch.Generator().manual_seed(seed + 1),
    )
    return _stage_a_theta(intr, ext)


def _stage_a_theta(intr: np.ndarray, ext: Mapping[str, torch.Tensor]) -> np.ndarray:
    return np.stack(
        [
            intr[:, 0],
            intr[:, 1],
            chi_eff(*(torch.tensor(intr[:, j]) for j in (1, 2, 3))).numpy(),
            ext["luminosity_distance"].numpy(),
            np.cos(ext["inclination"].numpy()),
        ],
        axis=1,
    )


def injection_signals(
    sim_cfg: Mapping[str, Any],
    psd_freqs: np.ndarray,
    psd: Mapping[str, np.ndarray],
    detectors: Sequence[str],
    t_trigger: float,
    intrinsic: np.ndarray,
    extrinsic_seed: int,
) -> dict[str, Any]:
    """Noise-free whitened stage-A signals for given intrinsic parameters.

    Waveforms are generated uncompressed (:func:`band_waveform`, float64) and projected
    with extrinsics drawn from ``extrinsic_seed``. Add noise with :func:`add_noise`;
    calling it once per route on the same signals gives paired test sets with identical
    truths.

    Parameters
    ----------
    intrinsic : ndarray [n, 4]
        ``(Mc, q, chi1z, chi2z)`` (detector-frame Msun).

    Returns
    -------
    dict
        ``hw`` complex128 tensor [n, D, F] (whitened signal), ``sigma`` [D, F]
        (``sqrt(c S / (4 df))``), ``band`` [F] (Hz), ``theta`` [n, 5], ``sky`` [n, 2]
        (ra, dec in rad), ``snr`` [n] (optimal network SNR with ``c``), ``intrinsic``,
        ``h0`` [n, F] (bank-convention waveforms), ``extrinsic`` (dict of [n] float64
        arrays, all seven extrinsic parameters), plus the configs needed by
        :func:`add_noise`.
    """
    from ..data import tukey_power_correction
    from ..sim.projection import DetectorNetwork
    from ..sim.waveforms import band_frequencies, band_waveform

    s, w, p = sim_cfg["segment"], sim_cfg["waveform"], sim_cfg["priors"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    n_t = int(s["duration"] * s["sample_rate"])
    c = tukey_power_correction(n_t, s["tukey_alpha"])
    S = np.stack([np.interp(band, psd_freqs, psd[d]) for d in detectors])
    sigma = np.sqrt(c * S / (4.0 * w["delta_f"]))
    n = len(intrinsic)
    h0 = np.stack([band_waveform(t, w, band) for t in intrinsic]).astype(complex)
    ext = sample_extrinsic(
        n,
        tuple(p["luminosity_distance"]),
        tuple(p["delta_tc"]),
        torch.Generator().manual_seed(extrinsic_seed),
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
    return {
        "hw": hw,
        "sigma": sigma,
        "band": band,
        "theta": _stage_a_theta(intrinsic, ext),
        "sky": np.stack([ext["ra"].numpy(), ext["dec"].numpy()], axis=1),
        "snr": snr,
        "intrinsic": intrinsic,
        "h0": h0,
        "extrinsic": {k: v.numpy() for k, v in ext.items()},
        "segment": s,
        "psd_freqs": psd_freqs,
        "psd": psd,
        "detectors": tuple(detectors),
    }


def add_noise(signals: Mapping[str, Any], noise: str, seed: int) -> np.ndarray:
    """Data [n, D, F] complex64 from :func:`injection_signals` output and a noise route.

    ``noise`` is ``"direct"`` (torch whitened noise from ``seed``), ``"full"`` (numpy
    coloured noise from ``seed`` through the full pipeline) or ``"none"``.
    """
    from ..sim.noise import coloured_noise, whitened_noise

    hw, sigma, s = signals["hw"], signals["sigma"], signals["segment"]
    if noise == "direct":
        gen = torch.Generator().manual_seed(seed)
        data = (hw + whitened_noise(tuple(hw.shape), gen, dtype=torch.complex128)).numpy()
    elif noise == "full":
        rng = np.random.default_rng(seed)
        fs, n_t = s["sample_rate"], int(s["duration"] * s["sample_rate"])
        x = segment_signals(hw.numpy() * sigma, signals["band"], s)  # [n, D, n_t]
        for i in range(len(x)):
            for k, d in enumerate(signals["detectors"]):
                x[i, k] += coloured_noise(signals["psd_freqs"], signals["psd"][d], n_t, fs, rng)
        data = to_training_frame(x, sigma, s)
    elif noise == "none":
        data = hw.numpy()
    else:
        raise ValueError(f"unknown noise route {noise!r}")
    return data.astype(np.complex64)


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
    """Build ``n`` stage-A injections from fresh intrinsic draws.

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
    intr = fresh_intrinsics(sim_cfg, n, seed)
    sig = injection_signals(sim_cfg, psd_freqs, psd, detectors, t_trigger, intr, seed + 1)
    return {
        "theta": sig["theta"],
        "sky": sig["sky"],
        "data": add_noise(sig, noise, seed + 2),
        "snr": sig["snr"],
        "intrinsic": intr,
    }


def shard_seed(seed: int, shard: int) -> int:
    """Base seed of Phase 4a shard ``shard`` (``scripts/calibrate_stage_a.py``):
    extrinsics ``s``, direct noise ``s + 1``, full noise ``s + 2``."""
    return int(seed) + 10 * int(shard)


def replay_shard(
    sim_cfg: Mapping[str, Any],
    psd_freqs: np.ndarray,
    psd: Mapping[str, np.ndarray],
    detectors: Sequence[str],
    t_trigger: float,
    bank: Any,
    *,
    seed: int,
    shard: int,
    shard_size: int,
    n: int,
    first_row: int,
) -> dict[str, Any]:
    """Rebuild the signals of one Phase 4a shard exactly (truths, extrinsics, SNR).

    The shard holds bank rows ``first_row + shard * shard_size`` up to (not including)
    ``first_row + min((shard + 1) * shard_size, n)``; its extrinsics were drawn as one
    batch from :func:`shard_seed`, so a single row can only be rebuilt with its shard.
    Returns :func:`injection_signals` output plus ``rows`` and ``seed``. Add the direct
    noise of the run with ``add_noise(out, "direct", out["seed"] + 1)``.
    """
    from ..sim.waveforms import load_compressed_coefficients

    a = first_row + shard * shard_size
    b = first_row + min((shard + 1) * shard_size, n)
    params = load_compressed_coefficients(bank, [(a, b)])[0]
    s = shard_seed(seed, shard)
    out = injection_signals(sim_cfg, psd_freqs, psd, detectors, t_trigger, params, s)
    out["rows"] = np.arange(a, b)
    out["seed"] = s
    return out
