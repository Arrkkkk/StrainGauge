"""Tests for straingauge.data against analytic results, gwpy and PyCBC."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from conftest import analytic_psd, coloured_noise

from straingauge.data import (
    band_mask,
    chirp_mass_template_bank,
    estimate_psd,
    interpolate_psd,
    normality_statistics,
    off_source_window,
    optimal_snr,
    rfft_frequencies,
    search_event,
    to_frequency_domain,
    tukey_power_correction,
    whiten,
    whiten_detector_segment,
    whitening_diagnostics,
)

log = logging.getLogger(__name__)
FS = 4096
SEG = 4.0


# --------------------------------------------------------------------------- conventions


def test_band_has_1969_bins():
    f = rfft_frequencies(int(SEG * FS), FS)
    assert f[1] - f[0] == 0.25
    assert band_mask(f, 20.0, 512.0).sum() == 1969


def test_fft_convention_parseval():
    """With d_f = dt * rfft(d): sum d^2 dt = df * (|d_0|^2 + 2 sum_k |d_k|^2 + |d_N/2|^2)."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1024)
    _, d_f = to_frequency_domain(x, FS, tukey_alpha=0.0)
    dt, df = 1 / FS, FS / len(x)
    p = np.abs(d_f) ** 2
    rhs = df * (p[0] + 2 * p[1:-1].sum() + p[-1])
    assert np.isclose(np.sum(x**2) * dt, rhs, rtol=1e-12)


def test_tukey_power_correction_analytic():
    # Continuous-limit result: mean(w^2) = 1 - 5 alpha / 8; discrete error is O(1/n).
    assert np.isclose(tukey_power_correction(16384, 0.1), 1 - 5 * 0.1 / 8, atol=1e-3)
    assert tukey_power_correction(100, 0.0) == 1.0


def test_off_source_window_layout(cfg):
    start, end = off_source_window(100.0, before=3.0, duration=256.0, gap=2.0)
    assert (start, end) == (-161.0, 95.0)
    assert cfg["band"] == {"f_min": 20.0, "f_max": 512.0}


def test_welch_psd_recovers_analytic():
    rng = np.random.default_rng(2)
    x = coloured_noise(256 * FS, FS, rng)
    f, p = estimate_psd(x, FS)
    m = band_mask(f)
    ratio = p[m] / analytic_psd(f[m])
    # Median Welch with 127 segments: per-bin scatter ~ 1/sqrt(127 * 0.7) ~ 10%;
    # averaged over 1,969 bins the mean ratio is good to well under 2%.
    assert abs(ratio.mean() - 1) < 0.02


# --------------------------------------------------------------------------- whitening


@pytest.fixture(scope="module")
def whitened_simulated():
    """16 independent Tukey-windowed 4 s segments whitened with an off-source Welch PSD."""
    rng = np.random.default_rng(20261208)
    off = coloured_noise(256 * FS, FS, rng)
    f_psd, p = estimate_psd(off, FS)
    n = int(SEG * FS)
    corr = tukey_power_correction(n, 0.1)
    out = []
    for _ in range(16):
        seg = coloured_noise(n, FS, rng)
        f, d_f = to_frequency_domain(seg, FS, tukey_alpha=0.1)
        d_w = whiten(d_f, interpolate_psd(f_psd, p, f) * corr, f[1] - f[0])
        out.append(d_w[band_mask(f)])
    return np.array(out)


def test_whitened_noise_unit_variance(whitened_simulated):
    s = normality_statistics(whitened_simulated)
    log.info("simulated whitened noise: %s", s)
    # n = 63,008 components. Mean: 5 sigma = 5 / sqrt(n) = 0.02.
    assert abs(s["mean"]) < 0.02
    # Variance: sampling error sqrt(2/n) ~ 0.006. Whitening by an *estimated* PSD adds a
    # known positive bias E[S / S_hat] ~ 1 + Var(S_hat / S): median-Welch scatter is ~13%
    # per bin, giving ~ +0.018 (verified: with the true PSD the variance is 1.005). The
    # bound 0.03 covers bias plus ~2 sigma sampling error.
    assert abs(s["var"] - 1) < 0.03
    for part in (whitened_simulated.real, whitened_simulated.imag):
        assert abs(np.var(part) - 1) < 0.03


def test_whitened_noise_anderson_darling(whitened_simulated):
    s = normality_statistics(whitened_simulated)
    assert s["ad_stat"] < s["ad_crit_5"], s


def test_whitening_without_window_correction_is_biased():
    """Omitting the Tukey power correction leaves variance ~ mean(w^2) = 0.9375."""
    rng = np.random.default_rng(3)
    off = coloured_noise(256 * FS, FS, rng)
    f_psd, p = estimate_psd(off, FS)
    vals = []
    for _ in range(16):
        f, d_f = to_frequency_domain(coloured_noise(int(SEG * FS), FS, rng), FS)
        vals.append(whiten(d_f, interpolate_psd(f_psd, p, f), 0.25)[band_mask(f)])
    v = np.var(np.concatenate([np.real(vals), np.imag(vals)]).ravel())
    assert abs(v - 0.9375) < 0.03


def test_whitening_matches_gwpy():
    """Our whitening agrees with ``gwpy.TimeSeries.whiten`` in 20-512 Hz.

    gwpy returns ``y = (x * FIR[1/ASD]) * sqrt(2 dt)`` in the time domain, normalised to
    unit variance. Ours is ``d_w = dt X / sqrt(S N dt / 4)`` per rfft bin (X = rfft(x)),
    normalised to unit variance per real/imag component. Mapping back to the time
    domain,

        sqrt(N/2) * irfft(d_w) = irfft(X / ASD) * dt * 2 / sqrt(N dt) * sqrt(N/2)
                               = irfft(X / ASD) * sqrt(2 dt),

    which is gwpy's expression. So ``y_ours = sqrt(N/2) irfft(d_w)`` should equal gwpy's
    output up to FIR truncation (gwpy smooths 1/ASD to ``fduration`` = 2 s) and edge
    effects. We compare the central half after band-limiting both to 20-512 Hz.
    """
    from gwpy.timeseries import TimeSeries

    rng = np.random.default_rng(4)
    n = 64 * FS
    x = coloured_noise(n, FS, rng)
    y_g = (
        TimeSeries(x, sample_rate=FS)
        .whiten(fftlength=4, overlap=2, method="median", window="hann")
        .value
    )

    # gwpy estimates its ASD with a Hann window and the series is not tapered, so the
    # comparison uses a Hann Welch PSD on both sides.
    f_psd, p = estimate_psd(x, FS, window="hann")
    f, d_f = to_frequency_domain(x, FS, tukey_alpha=0.0)
    m = band_mask(f)
    d_w = np.where(m, whiten(d_f, interpolate_psd(f_psd, p, f), f[1] - f[0]), 0)
    y_ours = np.sqrt(n / 2) * np.fft.irfft(d_w, n=n)
    y_g = np.fft.irfft(np.where(m, np.fft.rfft(y_g), 0), n=n)

    c = slice(n // 4, 3 * n // 4)
    corr = np.corrcoef(y_ours[c], y_g[c])[0, 1]
    ratio = np.std(y_g[c]) / np.std(y_ours[c])
    log.info("gwpy comparison: corr %.5f, std ratio %.5f", corr, ratio)
    # Residual differences come from gwpy's 2 s FIR truncation of 1/ASD; 0.99 and 2%
    # leave room for that while catching any factor-of-sqrt(2) or df normalisation error.
    assert corr > 0.99
    assert abs(ratio - 1) < 0.02


# --------------------------------------------------------------------------- SNR


def test_optimal_snr_matches_pycbc_sigma():
    from pycbc.filter import sigma
    from pycbc.types import FrequencySeries
    from pycbc.waveform import get_fd_waveform

    df = 0.25
    hp, _ = get_fd_waveform(
        approximant="IMRPhenomD",
        mass1=36.0,
        mass2=29.0,
        spin1z=0.3,
        spin2z=-0.2,
        distance=400.0,
        delta_f=df,
        f_lower=20.0,
    )
    f = hp.sample_frequencies.numpy()
    psd = analytic_psd(f)
    ref = sigma(
        hp,
        psd=FrequencySeries(psd, delta_f=df),
        low_frequency_cutoff=20.0,
        high_frequency_cutoff=512.0,
    )
    ours = optimal_snr(hp.numpy(), psd, df, mask=band_mask(f))
    log.info("optimal SNR ours %.4f pycbc %.4f", ours, ref)
    # pycbc excludes the 512 Hz bin; that one bin is far below 1%.
    assert np.isclose(ours, ref, rtol=0.01)


def test_injection_recovered_at_correct_time_and_snr():
    """Inject one bank template at a known arrival time and recover it."""
    rng = np.random.default_rng(5)
    n = int(SEG * FS)
    f = rfft_frequencies(n, FS)
    mc = np.arange(25.0, 32.0, 0.5)
    bank = chirp_mass_template_bank(mc, f, q=0.8)
    k_true, t0, t_merge = 6, 1000.0, 1003.0
    whitened, target = {}, {}
    for det, delay in (("H1", 0.0), ("L1", 0.005)):
        off = coloured_noise(256 * FS, FS, rng)
        noise = coloured_noise(n, FS, rng)
        h_f = bank[k_true] * np.exp(-2j * np.pi * f * (t_merge + delay - t0))
        rho = optimal_snr(bank[k_true], analytic_psd(f), 0.25, band_mask(f))
        h_f *= 15.0 / rho
        target[det] = t_merge + delay
        sig = np.fft.irfft(h_f, n=n) * FS
        whitened[det] = whiten_detector_segment(noise + sig, t0, off, FS, t_merge)
    res = search_event(whitened, bank, FS, t_merge)
    assert res["template_index"] == k_true
    for det in whitened:
        assert abs(res["peak_time"][det] - target[det]) <= 1.5 / FS
    # Expected network SNR sqrt(2) * 15 = 21.2, noise adds ~N(0, 1) per detector and the
    # window correction inflates by 1/sqrt(0.9375); allow +/- 2.
    assert abs(res["network_snr"] - 15 * np.sqrt(2 / 0.9375)) < 2.0


# --------------------------------------------------------------------------- real data


def _whiten_real(cfg, t, data, segment_trigger):
    """Whiten the segment around ``segment_trigger``; ``data`` maps det -> (array, t0)."""
    fs = cfg["sample_rate"]
    off_start, off_end = off_source_window(
        t,
        before=cfg["segment"]["before"],
        duration=cfg["off_source"]["duration"],
        gap=cfg["off_source"]["gap"],
    )
    out = {}
    for det, (x, t0) in data.items():
        i0, i1 = int(round((off_start - t0) * fs)), int(round((off_end - t0) * fs))
        out[det] = whiten_detector_segment(
            x,
            t0,
            x[i0:i1],
            fs,
            segment_trigger,
            before=cfg["segment"]["before"],
            after=cfg["segment"]["after"],
            tukey_alpha=cfg["segment"]["tukey_alpha"],
            psd_kwargs=cfg["psd"],
        )
    return out


def _arrays(data):
    return {d: (ts.value, float(ts.t0.value)) for d, ts in data.items()}


def _noise_diagnostics(cfg, t, data):
    """Section 6.1 diagnostics of eight noise-only 4 s segments after the event."""
    pooled = {d: [] for d in data}
    for k in range(8):
        trig = t + 4.0 + 4.0 * k + cfg["segment"]["before"]
        w = _whiten_real(cfg, t, data, trig)
        for d in w:
            m = band_mask(w[d]["freqs"], cfg["band"]["f_min"], cfg["band"]["f_max"])
            pooled[d].append(w[d]["d_w"][m])
    freqs = w[d]["freqs"][m]
    return {d: whitening_diagnostics(np.array(v), freqs) for d, v in pooled.items()}


def _simulated_twin(cfg, t, data, seed):
    """Stationary Gaussian noise with each detector's off-source PSD, same layout."""
    rng = np.random.default_rng(seed)
    w = _whiten_real(cfg, t, data, t)
    twin = {}
    for d, (x, t0) in data.items():
        f, psd_raw = w[d]["freqs"], w[d]["psd_raw"]
        twin[d] = (
            coloured_noise(
                len(x), cfg["sample_rate"], rng, lambda ff, f=f, p=psd_raw: np.interp(ff, f, p)
            ),
            t0,
        )
    return twin


@pytest.mark.network
@pytest.mark.parametrize("event", ["GW150914", "GW190521_074359"])
def test_real_offsource_noise_whitening(cfg, event_data, event):
    """BLUEPRINT.md section 6.1 criteria for whitened real off-source noise."""
    t, ts = event_data(event)
    data = _arrays(ts)
    real = _noise_diagnostics(cfg, t, data)
    sim = _noise_diagnostics(cfg, t, _simulated_twin(cfg, t, data, cfg["seeds"]["tests"]))
    for d, s in real.items():
        log.warning(
            "%s %s: var %.4f, lines %d (%.3f%%) at %s Hz, tail ratio %.2f, "
            "AD %.2f (simulated twin %.2f)",
            event,
            d,
            s["var"],
            len(s["line_freqs"]),
            100 * s["line_fraction"],
            s["line_freqs"].tolist(),
            s["tail_ratio"],
            s["ad_stat"],
            sim[d]["ad_stat"],
        )
        if s["ad_stat"] > 3 * sim[d]["ad_stat"]:
            log.warning(
                "%s %s: AD %.2f exceeds 3x the simulated value %.2f",
                event,
                d,
                s["ad_stat"],
                sim[d]["ad_stat"],
            )
        # Criteria and thresholds are fixed by BLUEPRINT.md section 6.1.
        assert 0.95 <= s["var"] <= 1.05, (event, d, s["var"])
        assert s["line_fraction"] < 0.005, (event, d, s["line_freqs"])
        assert 0.5 <= s["tail_ratio"] <= 2.0, (event, d, s["tail_ratio"])


@pytest.mark.network
def test_gw150914_recovered(cfg, event_data):
    t, ts = event_data("GW150914")
    w = _whiten_real(cfg, t, _arrays(ts), t)
    tc = cfg["templates"]
    mc = np.arange(tc["mc_min"], tc["mc_max"] + tc["mc_step"] / 2, tc["mc_step"])
    bank = chirp_mass_template_bank(
        mc,
        w["H1"]["freqs"],
        q=tc["q"],
        spin1z=tc["spin1z"],
        spin2z=tc["spin2z"],
        f_lower=tc["f_lower"],
        approximant=tc["approximant"],
    )
    res = search_event(
        w, bank, cfg["sample_rate"], t, f_min=cfg["band"]["f_min"], f_max=cfg["band"]["f_max"]
    )
    log.warning(
        "GW150914: network SNR %.3f (uncorrected %.3f), Mc %.1f, peak times %s, peak SNRs %s",
        res["network_snr"],
        res["network_snr_uncorrected"],
        mc[res["template_index"]],
        res["peak_time"],
        res["peak_snr"],
    )
    # Published pipeline matched-filter network SNRs for GW150914 are about 24. The
    # original [20, 24] range was an unjustified estimate; [22, 26] brackets the
    # published value with room for our coarse, non-spinning template grid and the
    # ~3% Tukey power correction (see search_event Notes).
    assert 22.0 <= res["network_snr"] <= 26.0
    # Catalogue GPS is geocentric and rounded to 0.1 s: +/- 50 ms.
    for det_t in res["peak_time"].values():
        assert abs(det_t - cfg["event"]["gps"]) <= 0.050


def test_fetch_strain_crops_covering_cache(tmp_path):
    """A cached file spanning the request is cropped instead of downloading."""
    from gwpy.timeseries import TimeSeries

    from straingauge.data import fetch_strain

    x = np.arange(64 * 16, dtype=float)
    ts = TimeSeries(x, t0=1000.0, sample_rate=16, name="H1:TEST")
    ts.write(tmp_path / "H1_1000.000_1064.000_16.hdf5", format="hdf5")
    out = fetch_strain("H1", 1010.5, 1020.5, sample_rate=16, cache_dir=tmp_path)
    assert len(out) == 160
    assert out.t0.value == 1010.5
    assert out.value[0] == x[int(10.5 * 16)]
