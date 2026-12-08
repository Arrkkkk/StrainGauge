"""Tests for the simulator: waveform bank, SVD and projection (BLUEPRINT.md section 8)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from straingauge.data import load_config
from straingauge.sim.waveforms import (
    band_frequencies,
    band_waveform,
    config_hash,
    envelope_peak_time,
    fd_waveform,
    generate_bank,
    load_bank,
)

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "phase2.yaml")


@pytest.fixture(scope="module")
def band(cfg):
    s, w = cfg["segment"], cfg["waveform"]
    return band_frequencies(s["f_min"], s["f_max"], w["delta_f"])


# --------------------------------------------------------------------------- bank


def test_band_grid(band):
    assert len(band) == 1969
    assert band[0] == 20.0 and band[-1] == 512.0


def test_cross_is_minus_i_plus_at_zero_inclination():
    f, hp, hc = fd_waveform(30.0, 0.7, 0.3, -0.2, delta_f=0.25, f_lower=20.0)
    m = np.abs(hp) > 0
    assert np.allclose(hc[m], -1j * hp[m], rtol=1e-12, atol=0)


def test_bank_row_matches_pycbc_slice(cfg, band):
    theta = np.array([28.0, 0.6, 0.5, -0.3])
    row = band_waveform(theta, cfg["waveform"], band)
    f, hp, _ = fd_waveform(*theta, delta_f=0.25, f_lower=20.0)
    k0 = int(round(20.0 / 0.25))
    assert np.allclose(row, hp[k0 : k0 + len(band)], rtol=0, atol=0)


@pytest.mark.parametrize(
    "theta", [(15.0, 0.32, 0.9, 0.9), (30.0, 0.8, 0.0, 0.0), (60.0, 1.0, -0.9, -0.9)]
)
def test_bank_merger_time_convention(cfg, band, theta):
    """Bank rows have coalescence at t = 0; shifted by t0 the envelope peaks at t0.

    The row is placed on the full rfft grid of a 4 s, 4096 Hz segment and its analytic
    signal computed. The 20-512 Hz band limit and the IMRPhenomD peak definition move
    the envelope peak by a few ms from t = 0; 10 ms bounds that.
    """
    fs, T = cfg["segment"]["sample_rate"], cfg["segment"]["duration"]
    n_freq = int(T * fs) // 2 + 1
    k0 = int(round(band[0] * T))
    full = np.zeros(n_freq, dtype=complex)
    full[k0 : k0 + len(band)] = band_waveform(np.array(theta), cfg["waveform"], band)
    t_peak = envelope_peak_time(full, 1 / T)
    t0 = cfg["segment"]["before"]
    f = np.arange(n_freq) / T
    t_shift = envelope_peak_time(full * np.exp(-2j * np.pi * f * t0), 1 / T)
    t_shift = t_shift % T
    log.info("theta %s: envelope peak %.4f s, shifted %.4f s", theta, t_peak, t_shift)
    assert abs(t_peak) < 0.010
    assert abs(t_shift - (t0 + t_peak)) <= 1.0 / fs


def test_bank_reproducible_resumable(cfg, tmp_path):
    small = {**cfg, "bank": {**cfg["bank"], "shard_size": 20}}
    m1 = generate_bank(small, n=50, out_dir=tmp_path / "a", workers=1)
    generate_bank(small, n=50, out_dir=tmp_path / "b", workers=2)
    pa, ha = load_bank(tmp_path / "a")
    pb, hb = load_bank(tmp_path / "b")
    assert pa.shape == (50, 4) and ha.shape == (50, 1969) and ha.dtype == np.complex64
    assert np.array_equal(pa, pb) and np.array_equal(ha, hb)
    # Resume: delete a shard and regenerate; result is identical.
    (tmp_path / "a" / "shard_00001.h5").unlink()
    generate_bank(small, n=50, out_dir=tmp_path / "a", workers=1)
    pc, hc = load_bank(tmp_path / "a")
    assert np.array_equal(pa, pc) and np.array_equal(ha, hc)
    man = json.loads(m1.read_text())
    assert man["n"] == 50 and len(man["shards"]) == 3
    assert man["config_sha256"] == config_hash(small)
    assert {"numpy", "pycbc", "lalsuite", "python"} <= set(man["versions"])


# --------------------------------------------------------------------------- SVD


@pytest.fixture(scope="module")
def small_bank(cfg, band):
    """300 bank-convention waveforms from the prior (fixed seed) and analytic weights."""
    from straingauge.sim.priors import INTRINSIC_KEYS, priors_from_config
    from straingauge.sim.waveforms import whitening_weights

    intr, _ = priors_from_config(cfg)
    draw = intr.sample(300, np.random.default_rng(cfg["seeds"]["tests"]))
    theta = np.stack([draw[k] for k in INTRINSIC_KEYS], axis=1)
    h = np.stack([band_waveform(t, cfg["waveform"], band) for t in theta])
    psd = 1e-47 * ((band / 30.0) ** -8 + 2.0 + 2.0 * (band / 300.0) ** 2)
    return h, whitening_weights(psd, cfg["waveform"]["delta_f"])


def test_svd_full_rank_is_exact_and_restores_amplitude(small_bank):
    from straingauge.sim.waveforms import SVDBasis

    h, w = small_bank
    basis = SVDBasis.fit(h, w, max_rank=300)
    c, norms = basis.compress(h)
    rec = basis.decompress(c, norms)
    # 300 waveforms span at most 300 dimensions: reconstruction is exact to
    # float rounding of complex64 inputs (~1e-7 relative).
    assert np.allclose(rec, h, rtol=0, atol=1e-6 * np.abs(h).max())
    # The stored norm restores amplitude: whitened norms agree to rounding.
    assert np.allclose(np.linalg.norm(rec * w, axis=1), norms, rtol=1e-10)
    basis.rank = 20
    c, norms = basis.compress(h)
    rec = basis.decompress(c, norms)
    # Truncated: the norm of the projection is |c| * norm <= norm.
    ratio = np.linalg.norm(rec * w, axis=1) / norms
    assert np.all(ratio <= 1 + 1e-12)
    assert np.allclose(ratio, np.linalg.norm(c, axis=1), rtol=1e-10)


def test_svd_fitting_curve_matches_explicit_mismatch(small_bank):
    from straingauge.sim.waveforms import SVDBasis, mismatch

    h, w = small_bank
    basis = SVDBasis.fit(h[:200], w, max_rank=60)
    ranks = np.array([10, 30, 60])
    fast = basis.fitting_mismatch_curve(h[200:], ranks)
    slow = basis.mismatch_curve(h[200:], ranks, w)
    assert np.allclose(fast, slow, rtol=1e-6, atol=1e-12)
    assert np.all(np.diff(np.median(fast, axis=1)) < 0)  # more rank, less mismatch
    plain, phase_max = mismatch(h[200:].astype(complex), h[200:].astype(complex), w)
    assert np.allclose(plain, 0, atol=1e-12) and np.allclose(phase_max, 0, atol=1e-12)


def test_select_rank():
    from straingauge.sim.waveforms import select_rank

    ranks = np.array([10, 20, 30])
    curve = np.array([[1e-2] * 100, [5e-5] * 98 + [2e-3] * 2, [5e-5] * 100])
    # rank 20: median ok but two 2e-3 outliers put the p99 at 2e-3 -> fails; 30 passes
    assert select_rank(curve, ranks, 1e-4, 1e-3) == 30
    assert select_rank(curve[:1], ranks[:1], 1e-4, 1e-3) is None


# --------------------------------------------------------------------------- projection

T_TRIGGER = 1126259462.4  # GW150914 catalogue GPS (any GPS time would do)


def analytic_psd(f):
    """Smooth aLIGO-like one-sided PSD (1/Hz), as in the Phase 1 tests."""
    f = np.maximum(f, 5.0)
    return 1e-47 * ((f / 30.0) ** -8 + 2.0 + 2.0 * (f / 300.0) ** 2)


@pytest.fixture(scope="module")
def network():
    from straingauge.sim.projection import DetectorNetwork

    return DetectorNetwork(("H1", "L1"), T_TRIGGER)


def _draw(cfg, n, seed):
    import torch

    from straingauge.sim.priors import INTRINSIC_KEYS, priors_from_config

    intr, extr = priors_from_config(cfg)
    rng = np.random.default_rng(seed)
    i, e = intr.sample(n, rng), extr.sample(n, rng)
    theta_in = np.stack([i[k] for k in INTRINSIC_KEYS], axis=1)
    return theta_in, {k: torch.tensor(v, dtype=torch.float64) for k, v in e.items()}


def _pycbc_dets(network=None):
    """PyCBC detectors. With ``network``, PyCBC uses our GMST reference (LAL GMST at
    t_ref) and sidereal day, so only the response and delay formulas are compared.
    Without it, PyCBC uses its own default GMST (see test_gmst_definition_vs_pycbc).
    """
    from pycbc.detector import Detector

    from straingauge.sim.projection import SIDEREAL_DAY

    dets = []
    for n in ("H1", "L1"):
        d = Detector(n, reference_time=T_TRIGGER)
        if network is not None:
            d.gmst_reference, d.sday = network.gmst_ref, SIDEREAL_DAY
        dets.append(d)
    return dets


def test_antenna_patterns_and_delays_match_pycbc(cfg, network):
    import torch

    _, th = _draw(cfg, 200, cfg["seeds"]["tests"])
    t_c = T_TRIGGER + th["delta_tc"]
    fp, fc = network.antenna_patterns(th["ra"], th["dec"], th["polarization"], t_c)
    dt = network.time_delays(th["ra"], th["dec"], t_c)
    err = {"fp": 0.0, "fc": 0.0, "dt": 0.0}
    for j, det in enumerate(_pycbc_dets(network)):
        for b in range(200):
            args = (float(th["ra"][b]), float(th["dec"][b]))
            rp, rc = det.antenna_pattern(*args, float(th["polarization"][b]), float(t_c[b]))
            rd = det.time_delay_from_earth_center(*args, float(t_c[b]))
            err["fp"] = max(err["fp"], abs(float(fp[b, j]) - rp))
            err["fc"] = max(err["fc"], abs(float(fc[b, j]) - rc))
            err["dt"] = max(err["dt"], abs(float(dt[b, j]) - rd))
    log.warning(
        "max |error| vs PyCBC (same GMST) over 200 draws: F+ %.2e, Fx %.2e, dt %.2e s",
        err["fp"],
        err["fc"],
        err["dt"],
    )
    assert isinstance(fp, torch.Tensor) and fp.dtype == torch.float64
    # Same GMST on both sides, so only the formulas are compared. Observed ~6e-12 in F
    # and ~8e-14 s in dt (float64 rounding with GPS times ~1e9 s and LAL's float32
    # response tensor). Bounds: 1e-10 and 1e-12 s.
    assert err["fp"] < 1e-10 and err["fc"] < 1e-10
    assert err["dt"] < 1e-12


def test_gmst_definition_vs_pycbc(cfg, network):
    """Our GMST (LAL GreenwichMeanSiderealTime at t_ref, advanced at the sidereal rate)
    vs PyCBC's default GMST. They differ by a definition, not a formula: the observed
    offset matches UT1 - UTC, which LAL's GMST neglects. Leap seconds keep
    |UT1 - UTC| <= 0.9 s, i.e. <= 0.9 s * 7.29e-5 rad/s = 6.6e-5 rad. The resulting
    antenna-pattern and delay differences are logged, not asserted.
    """
    import torch

    pyc = _pycbc_dets()[0]
    d_gmst = pyc.gmst_estimate(T_TRIGGER) - float(
        network.gmst(torch.tensor(T_TRIGGER, dtype=torch.float64))
    )
    d_gmst = (d_gmst + np.pi) % (2 * np.pi) - np.pi
    _, th = _draw(cfg, 200, cfg["seeds"]["tests"])
    t_c = T_TRIGGER + th["delta_tc"]
    fp, _ = network.antenna_patterns(th["ra"], th["dec"], th["polarization"], t_c)
    dt = network.time_delays(th["ra"], th["dec"], t_c)
    e_f, e_dt = 0.0, 0.0
    for j, det in enumerate(_pycbc_dets()):
        for b in range(200):
            args = (float(th["ra"][b]), float(th["dec"][b]))
            rp, _ = det.antenna_pattern(*args, float(th["polarization"][b]), float(t_c[b]))
            rd = det.time_delay_from_earth_center(*args, float(t_c[b]))
            e_f = max(e_f, abs(float(fp[b, j]) - rp))
            e_dt = max(e_dt, abs(float(dt[b, j]) - rd))
    log.warning(
        "GMST definition: PyCBC - ours = %.3e rad (%.3f s); max |dF+| %.2e, max |ddt| %.2e s",
        d_gmst,
        d_gmst / 7.2921159e-5,
        e_f,
        e_dt,
    )
    assert abs(d_gmst) < 6.6e-5


def test_gmst_accepts_float32_times(network):
    """float32 GPS times are cast to float64 before subtracting t_ref."""
    import torch

    t64 = torch.tensor([T_TRIGGER + 0.05], dtype=torch.float64)
    # float32 cannot represent T_TRIGGER + 0.05; compare the cast value of that input.
    t32 = t64.to(torch.float32)
    expected = network.gmst(t32.to(torch.float64))
    assert torch.equal(network.gmst(t32), expected)


def _band_mismatch(a, b, w):
    from straingauge.sim.waveforms import mismatch

    plain, _ = mismatch(a[None], b[None], w)
    return float(plain[0])


def test_projection_matches_pycbc_fd_route(cfg, network, band):
    """Our projection vs PyCBC get_fd_waveform (full iota, phi_c, d_L) + antenna_pattern
    + time_delay_from_earth_center + frequency-domain time shift. 50 prior draws."""
    import torch

    from straingauge.sim.projection import project
    from straingauge.sim.waveforms import whitening_weights

    before = cfg["segment"]["before"]
    theta_in, th = _draw(cfg, 50, cfg["seeds"]["tests"] + 1)
    h0 = torch.tensor(np.stack([band_waveform(t, cfg["waveform"], band) for t in theta_in]))
    ours = project(h0, torch.tensor(band), th, network, T_TRIGGER, before=before).numpy()
    w = whitening_weights(analytic_psd(band), 0.25)
    k0 = int(round(band[0] / 0.25))
    worst = 0.0
    for b in range(50):
        e = {k: float(v[b]) for k, v in th.items()}
        _, hp, hc = fd_waveform(
            *theta_in[b],
            delta_f=0.25,
            f_lower=20.0,
            distance=e["luminosity_distance"],
            inclination=e["inclination"],
            phase=e["phase"],
        )
        hp, hc = hp[k0 : k0 + len(band)], hc[k0 : k0 + len(band)]
        t_c = T_TRIGGER + e["delta_tc"]
        for j, det in enumerate(_pycbc_dets(network)):
            fp, fc = det.antenna_pattern(e["ra"], e["dec"], e["polarization"], t_c)
            dt = det.time_delay_from_earth_center(e["ra"], e["dec"], t_c)
            ref = (fp * hp + fc * hc) * np.exp(-2j * np.pi * band * (before + e["delta_tc"] + dt))
            worst = max(worst, _band_mismatch(ref, ours[b, j], w))
            # amplitude too, not only shape
            assert np.allclose(np.linalg.norm(ours[b, j] * w), np.linalg.norm(ref * w), rtol=1e-9)
    log.warning("FD route: worst mismatch over 50 draws x 2 detectors %.2e", worst)
    assert worst < 1e-4


def test_projection_matches_pycbc_time_domain(cfg, network, band):
    """get_td_waveform -> Detector.project_wave -> dt * rfft; mismatch maximised over
    time (sub-sample, 16x oversampled) must be < 1e-3."""
    import torch
    from pycbc.waveform import get_td_waveform

    from straingauge.sim.priors import component_masses
    from straingauge.sim.projection import project
    from straingauge.sim.waveforms import whitening_weights

    fs, T, before = 4096, 4.0, cfg["segment"]["before"]
    seg_start = T_TRIGGER - before
    theta_in = np.array([30.0, 0.7, 0.4, -0.3])
    e = {
        "luminosity_distance": 500.0,
        "inclination": 1.0,
        "ra": 1.2,
        "dec": -0.4,
        "polarization": 0.6,
        "phase": 2.1,
        "delta_tc": 0.03,
    }
    th = {k: torch.tensor([v], dtype=torch.float64) for k, v in e.items()}
    h0 = torch.tensor(band_waveform(theta_in, cfg["waveform"], band)[None])
    ours = project(h0, torch.tensor(band), th, network, T_TRIGGER, before=before).numpy()[0]

    m1, m2 = component_masses(theta_in[0], theta_in[1])
    hp, hc = get_td_waveform(
        approximant="IMRPhenomD",
        mass1=float(m1),
        mass2=float(m2),
        spin1z=theta_in[2],
        spin2z=theta_in[3],
        delta_t=1 / fs,
        f_lower=20.0,
        distance=e["luminosity_distance"],
        inclination=e["inclination"],
        coa_phase=e["phase"],
    )
    t_c = T_TRIGGER + e["delta_tc"]
    hp.start_time += t_c
    hc.start_time += t_c
    w = whitening_weights(analytic_psd(band), 0.25)
    n = int(T * fs)
    f_full = np.fft.rfftfreq(n, 1 / fs)
    k0 = int(round(band[0] * T))
    worst = 0.0
    for j, det in enumerate(_pycbc_dets(network)):
        ts = det.project_wave(
            hp, hc, e["ra"], e["dec"], e["polarization"], method="constant", reference_time=t_c
        )
        # PyCBC's TD waveform starts below 20 Hz (with a taper), so it is longer than
        # the segment: keep the samples inside [seg_start, seg_start + T). The
        # sub-sample offset of its time grid is applied exactly in the frequency domain.
        i0 = int(np.ceil((seg_start - float(ts.start_time)) * fs))
        t_first = float(ts.start_time) + i0 / fs
        x = np.zeros(n)
        chunk = ts.numpy()[i0 : i0 + n]
        x[: len(chunk)] = chunk
        ref = np.fft.rfft(x) / fs * np.exp(-2j * np.pi * f_full * (t_first - seg_start))
        ref = ref[k0 : k0 + len(band)]
        # overlap vs time lag, oversampled 16x: z(tau) = sum conj(a) b exp(2 pi i f tau)
        a, b = ref * w, ours[j] * w
        m = 16 * n
        full = np.zeros(m, dtype=complex)
        full[k0 : k0 + len(band)] = np.conj(a) * b
        z = np.fft.ifft(full) * m
        mm_time = 1 - np.max(z.real) / (np.linalg.norm(a) * np.linalg.norm(b))
        mm_phase_time = 1 - np.max(np.abs(z)) / (np.linalg.norm(a) * np.linalg.norm(b))
        lag = np.argmax(z.real) / (m / T)
        lag = lag - T if lag > T / 2 else lag
        log.warning(
            "TD route %s: mismatch time-max %.2e, phase+time-max %.2e, lag %.2e s",
            det.name,
            mm_time,
            mm_phase_time,
            lag,
        )
        worst = max(worst, mm_time)
    assert worst < 1e-3


def test_snr_scales_as_inverse_distance(cfg, network, band):
    import torch

    from straingauge.sim.projection import optimal_snr, project, whiten

    theta_in, th = _draw(cfg, 8, 7)
    h0 = torch.tensor(np.stack([band_waveform(t, cfg["waveform"], band) for t in theta_in]))
    psd = torch.tensor(np.stack([analytic_psd(band)] * 2))
    snrs = []
    for scale in (1.0, 2.0, 3.7):
        t2 = {**th, "luminosity_distance": th["luminosity_distance"] * scale}
        h = project(h0, torch.tensor(band), t2, network, T_TRIGGER, before=3.0)
        snrs.append(optimal_snr(whiten(h, psd, 0.25, 0.9375), 0.9375)["network"])
    assert torch.allclose(snrs[0] / snrs[1], torch.full((8,), 2.0, dtype=torch.float64), rtol=1e-13)
    assert torch.allclose(snrs[0] / snrs[2], torch.full((8,), 3.7, dtype=torch.float64), rtol=1e-13)


def test_snr_helpers_follow_reporting_rule(cfg, network, band):
    """Corrected = uncorrected / sqrt(c); matched filter of noiseless data = optimal."""
    import torch

    from straingauge.sim.projection import matched_filter_snr, optimal_snr, project, whiten

    theta_in, th = _draw(cfg, 4, 11)
    h0 = torch.tensor(np.stack([band_waveform(t, cfg["waveform"], band) for t in theta_in]))
    psd = torch.tensor(np.stack([analytic_psd(band)] * 2))
    h = project(h0, torch.tensor(band), th, network, T_TRIGGER, before=3.0)
    c = 0.9375
    opt = optimal_snr(whiten(h, psd, 0.25, c), c)
    raw = optimal_snr(whiten(h, psd, 0.25, 1.0), 1.0)
    assert torch.allclose(opt["network_uncorrected"], raw["network"], rtol=1e-13)
    assert torch.allclose(opt["network"], raw["network"] / np.sqrt(c), rtol=1e-13)
    hw = whiten(h, psd, 0.25, c)
    mf = matched_filter_snr(hw, hw, c)
    assert torch.allclose(mf["network"], opt["network"], rtol=1e-13)


def test_whitened_simulated_noise_meets_criteria(cfg):
    """Time-domain coloured noise -> Tukey -> dt*rfft -> Phase 1 whitening (with c)
    -> BLUEPRINT.md 6.1 criteria. 16 independent 4 s segments."""
    from straingauge.data import (
        band_mask,
        to_frequency_domain,
        tukey_power_correction,
        whiten,
        whitening_diagnostics,
    )
    from straingauge.sim.noise import coloured_noise

    s = cfg["segment"]
    fs, n = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    rng = np.random.default_rng(cfg["seeds"]["tests"])
    fgrid = np.fft.rfftfreq(n, 1 / fs)
    c = tukey_power_correction(n, s["tukey_alpha"])
    segs = []
    for _ in range(16):
        x = coloured_noise(fgrid, analytic_psd(fgrid), n, fs, rng)
        f, d_f = to_frequency_domain(x, fs, tukey_alpha=s["tukey_alpha"])
        m = band_mask(f, s["f_min"], s["f_max"])
        segs.append(whiten(d_f, c * analytic_psd(f), f[1] - f[0])[m])
    d = whitening_diagnostics(np.array(segs), f[m])
    log.warning(
        "simulated noise: var %.4f, line bins %d, tail ratio %.2f, AD %.2f",
        d["var"],
        len(d["line_freqs"]),
        d["tail_ratio"],
        d["ad_stat"],
    )
    assert 0.95 <= d["var"] <= 1.05
    assert d["line_fraction"] < 0.005
    assert 0.5 <= d["tail_ratio"] <= 2.0


def test_end_to_end_phase1_recovers_arrival_times(cfg, network, band):
    """Inject a projected signal into simulated noise; Phase 1 search_event recovers
    t_c + dt_det within one sample in each detector, and the H1-L1 delay sign.

    The sky position is chosen so that dt_H1 - dt_L1 is about +7.08 ms, the delay
    measured for GW150914 in Phase 1 (H1 after L1).
    """
    import torch

    from straingauge.data import search_event, whiten_detector_segment
    from straingauge.sim.noise import coloured_noise
    from straingauge.sim.projection import project

    fs, T, before = 4096, 4.0, cfg["segment"]["before"]
    n = int(T * fs)
    rng = np.random.default_rng(cfg["seeds"]["tests"] + 2)
    # find a sky position with H1 - L1 = +7.08 ms (+/- 0.05 ms)
    ra, dec = rng.uniform(0, 2 * np.pi, 20000), np.arcsin(rng.uniform(-1, 1, 20000))
    tt = torch.full((20000,), T_TRIGGER, dtype=torch.float64)
    dts = network.time_delays(torch.tensor(ra), torch.tensor(dec), tt).numpy()
    k = int(np.argmin(np.abs((dts[:, 0] - dts[:, 1]) - 7.08e-3)))
    e = {
        "luminosity_distance": 400.0,
        "inclination": 0.4,
        "ra": ra[k],
        "dec": dec[k],
        "polarization": 1.0,
        "phase": 0.7,
        "delta_tc": 0.0437,
    }
    th = {kk: torch.tensor([v], dtype=torch.float64) for kk, v in e.items()}
    theta_in = np.array([30.0, 0.8, 0.0, 0.0])
    h0 = torch.tensor(band_waveform(theta_in, cfg["waveform"], band)[None])
    hs = project(h0, torch.tensor(band), th, network, T_TRIGGER, before=before).numpy()[0]
    t_c = T_TRIGGER + e["delta_tc"]
    dt = network.time_delays(th["ra"], th["dec"], th["delta_tc"] + T_TRIGGER).numpy()[0]

    k0 = int(round(band[0] * T))
    fgrid = np.fft.rfftfreq(n, 1 / fs)
    seg_start = T_TRIGGER - before
    white = {}
    for j, det in enumerate(("H1", "L1")):
        full = np.zeros(len(fgrid), dtype=complex)
        full[k0 : k0 + len(band)] = hs[j]
        sig = np.fft.irfft(full, n=n) * fs
        off = coloured_noise(fgrid, analytic_psd(fgrid), 256 * fs, fs, rng)
        on = coloured_noise(fgrid, analytic_psd(fgrid), n, fs, rng) + sig
        white[det] = whiten_detector_segment(
            on, seg_start, off, fs, T_TRIGGER, before=before, after=T - before
        )
    bank = band_to_full = np.zeros((1, len(fgrid)), dtype=complex)
    band_to_full[0, k0 : k0 + len(band)] = h0.numpy()[0]
    res = search_event(white, bank, fs, T_TRIGGER, search_half_width=0.15)
    for j, det in enumerate(("H1", "L1")):
        expected = t_c + dt[j]
        log.warning(
            "%s: recovered %.6f expected %.6f (diff %.2f samples)",
            det,
            res["peak_time"][det],
            expected,
            (res["peak_time"][det] - expected) * fs,
        )
        assert abs(res["peak_time"][det] - expected) <= 1.0 / fs
    meas = res["peak_time"]["H1"] - res["peak_time"]["L1"]
    log.warning(
        "H1 - L1 delay: injected %.3f ms, recovered %.3f ms", 1e3 * (dt[0] - dt[1]), 1e3 * meas
    )
    assert abs(meas - (dt[0] - dt[1])) <= 1.0 / fs


# --------------------------------------------------------------------------- compressed bank


@pytest.fixture(scope="module")
def small_compressed(cfg, small_bank, tmp_path_factory):
    """A basis fitted on 300 prior waveforms, and a 50-waveform raw bank (shards of 20)."""
    from straingauge.sim.waveforms import SVDBasis

    h, w = small_bank
    tmp = tmp_path_factory.mktemp("cbank")
    basis = SVDBasis.fit(h, w, max_rank=40)
    basis.rank = 25
    basis.save(tmp / "basis.npz", store_rank=40)
    small = {
        **cfg,
        "bank": {**cfg["bank"], "shard_size": 20, "default_rank": 25},
        "svd": {**cfg["svd"], "store_rank": 40},
    }
    generate_bank(small, n=50, out_dir=tmp / "raw", workers=1)
    return small, tmp


def test_compressed_bank_round_trip(small_compressed):
    from straingauge.sim.waveforms import SVDBasis, load_compressed_bank, mismatch

    small, tmp = small_compressed
    man_path = generate_bank(small, n=50, out_dir=tmp / "c1", workers=1, compress=tmp / "basis.npz")
    basis = SVDBasis.load(tmp / "basis.npz")
    p_raw, h_raw = load_bank(tmp / "raw")
    man = json.loads(man_path.read_text())
    assert man["format"] == "svd" and man["rank_stored"] == 40
    assert man["default_rank"] == 25 and man["min_rank_meeting_targets"] == 25
    assert len(man["basis_sha256"]) == 64 and "svd_index_ranges" in man
    assert not list((tmp / "c1").glob("*.raw.tmp"))
    # Same parameters (same per-shard seeds) as the raw bank.
    p, rec = load_compressed_bank(tmp / "c1", basis, rank=40)
    assert np.array_equal(p, p_raw)
    # Reconstruction equals compressing the raw waveforms directly, up to complex64
    # rounding of the stored coefficients (~1e-7 relative).
    direct = basis.decompress(*basis.compress(h_raw, rank=40))
    assert np.allclose(rec, direct, rtol=0, atol=1e-6 * np.abs(direct).max())
    mm_40, _ = mismatch(h_raw.astype(complex), rec, basis.weights)
    _, rec25 = load_compressed_bank(tmp / "c1", basis)  # default rank 25
    mm_25, _ = mismatch(h_raw.astype(complex), rec25, basis.weights)
    assert np.median(mm_40) <= np.median(mm_25)
    # Amplitude restored: whitened norm of the rank-40 reconstruction ~ stored norm.
    _, norms = basis.compress(h_raw, rank=40)
    ratio = np.linalg.norm(rec * basis.weights, axis=1) / norms
    assert np.all(ratio <= 1 + 1e-6) and np.median(ratio) > 0.99
    # Slicing across a shard boundary returns the same rows.
    p_s, h_s = load_compressed_bank(tmp / "c1", basis, rank=40, indices=slice(15, 45))
    assert np.array_equal(p_s, p[15:45]) and np.allclose(h_s, rec[15:45])
    with pytest.raises(ValueError):
        load_compressed_bank(tmp / "c1", basis, rank=41)


def test_compressed_bank_resume_and_workers(small_compressed):
    import h5py

    small, tmp = small_compressed
    generate_bank(small, n=50, out_dir=tmp / "w1", workers=1, compress=tmp / "basis.npz")
    generate_bank(small, n=50, out_dir=tmp / "w2", workers=2, compress=tmp / "basis.npz")

    def read(d):
        out = []
        for k in range(3):
            with h5py.File(d / f"shard_{k:05d}.h5") as f:
                out += [f["params"][:], f["coeffs"][:], f["norms"][:]]
        return out

    a = read(tmp / "w1")
    assert all(np.array_equal(x, y) for x, y in zip(a, read(tmp / "w2"), strict=True))
    # Resume: remove one shard and leave a stale temporary raw file; rerun.
    (tmp / "w1" / "shard_00001.h5").unlink()
    (tmp / "w1" / "shard_00002.raw.tmp").write_bytes(b"partial")
    generate_bank(small, n=50, out_dir=tmp / "w1", workers=1, compress=tmp / "basis.npz")
    assert all(np.array_equal(x, y) for x, y in zip(a, read(tmp / "w1"), strict=True))
    assert not list((tmp / "w1").glob("*.raw.tmp"))


def test_disk_estimate():
    from straingauge.sim.waveforms import compressed_bytes_per_waveform, estimate_disk

    assert compressed_bytes_per_waveform(100) == 840
    # 500,000 waveforms at rank 100 + 4 workers x one raw complex64 shard of 10,000.
    need = estimate_disk(500_000, 10_000, 1969, 100, 4)
    assert need == 500_000 * 840 + 4 * 10_000 * 1969 * 8


def test_compressed_bank_cli(small_compressed, tmp_path):
    """Run the real command line (python -m) in a subprocess for a tiny bank."""
    import subprocess
    import sys

    import yaml

    small, tmp = small_compressed
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(small))
    out = tmp_path / "cli"
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "straingauge.sim.waveforms",
            "--config",
            str(cfg_path),
            "--n",
            "25",
            "--out",
            str(out),
            "--workers",
            "1",
            "--compress",
            str(tmp / "basis.npz"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    man = json.loads((out / "manifest.json").read_text())
    assert man["n"] == 25 and man["format"] == "svd" and len(man["shards"]) == 2


def test_load_compressed_coefficients(small_compressed):
    from straingauge.sim.waveforms import (
        SVDBasis,
        load_compressed_bank,
        load_compressed_coefficients,
    )

    small, tmp = small_compressed
    out = tmp / "cc"
    generate_bank(small, n=50, out_dir=out, workers=1, compress=tmp / "basis.npz")
    basis = SVDBasis.load(tmp / "basis.npz")
    params, coeffs, norms = load_compressed_coefficients(out, [(5, 25), (40, 50)])
    assert coeffs.dtype == np.complex64 and coeffs.shape == (30, 25)  # default rank 25
    p_ref, h_ref = load_compressed_bank(out, basis, indices=slice(5, 25))
    assert np.array_equal(params[:20], p_ref)
    assert np.allclose(basis.decompress(coeffs[:20].astype(complex), norms[:20]), h_ref)
    p2, _ = load_compressed_bank(out, basis, indices=slice(40, 50))
    assert np.array_equal(params[20:], p2)
    with pytest.raises(ValueError):
        load_compressed_coefficients(out, [(45, 51)])
