"""Phase 4d scores, thresholds and gating (BLUEPRINT 14.8; straingauge.robustness.detect)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from straingauge.data import load_config
from straingauge.robustness import detect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "phase4d"
PSD = ROOT / "data" / "kaggle_bank" / "reference_psd" / "GW190521_074359.npz"
MC_BASE = 20261601  # Monte Carlo seeds use their own keys, never row seeds


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def seg():
    return load_config(ROOT / "configs" / "phase2.yaml")["segment"]


@pytest.fixture(scope="module")
def consts():
    return json.loads((OUT / "constants.json").read_text())


def _band_noise(seg, consts, rng, shape=()):
    """Unit-variance whitened bins [..., F] (direct route: N(0, 1) real and imaginary)."""
    F = consts["n_band_bins"]
    return rng.standard_normal((*shape, F)) + 1j * rng.standard_normal((*shape, F))


# ---------------------------------------------------------------- Monte Carlo (14.8.2 item 7)


@pytest.fixture(scope="module")
def mc_smooth(seg, consts):
    """Full route on the smooth line-free PSD, N = 200 realisations (as committed)."""
    np_ = _script("null_profile_4d")
    f = np.fft.rfftfreq(consts["n_t"], 1.0 / consts["fs"])
    return np_.simulate(f, np_.smooth_psd(f), seg, consts, 200)


def _close(a, b):
    """Recursive equality, floats to 1e-9 relative (FFT rounding differs across platforms)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-12)
    return a == b


def test_mc_smooth_matches_committed_table(mc_smooth):
    committed = json.loads((OUT / "mc_smooth_psd.json").read_text())["H1"]
    assert _close(json.loads(json.dumps(mc_smooth)), committed)


@pytest.mark.parametrize("w", detect.WINDOWS_S)
def test_mc_s_a_window_null(mc_smooth, w):
    """Per-window S_A statistic inside the usable interval: mean 0 and sd 1.
    Tolerance: 4 realisation-level standard errors (N = 200)."""
    row = mc_smooth["s_a_per_window"][str(w)]["all"]
    assert abs(row["mean"]) < 4 * row["se"]
    assert abs(row["sd"] - 1.0) < 4 * row["sd_se"]


def test_mc_s_b_band_ratio_mean_one(mc_smooth):
    b = mc_smooth["band_ratio_all"]
    assert abs(b["mean"] - 1.0) < 4 * b["se"]


def test_mc_unit_variance_per_sample(mc_smooth):
    v = mc_smooth["per_sample_variance_in_interval"]
    assert abs(v["mean"] - 1.0) < 4 * v["se"]


@pytest.mark.skipif(not PSD.exists(), reason="reference PSD is git-ignored (local only)")
def test_reference_null_profile_reproduces(seg, consts):
    """Descriptive table: recomputing it gives the committed numbers (no pass or fail)."""
    np_ = _script("null_profile_4d")
    ref = np.load(PSD)
    again = np_.simulate(ref["freqs"], ref["H1"], seg, consts, 200)
    committed = json.loads((OUT / "null_profile_reference_psd.json").read_text())["H1"]
    assert _close(json.loads(json.dumps(again)), committed)


# ---------------------------------------------------------------- building blocks


def test_residual_round_trip(seg, consts):
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7002, 0]))
    r_w = _band_noise(seg, consts, rng, (2,))
    r_t = detect.residual_to_time(r_w, seg, consts["time_scale"])
    back = detect.time_to_training_frame(r_t, seg, consts["time_scale"])
    np.testing.assert_allclose(back, r_w, rtol=0, atol=1e-10)


def test_band_acf_and_window_variance_direct(seg, consts):
    """rho(0) = 1, and the analytic Var(sum r**2) matches direct-route noise (whose
    per-sample variance is c with the plateau scale, so r is divided by sqrt(c)).
    Tolerance: the sample variance of 2,000 draws has relative SE sqrt(2/1999) ~ 3.2%;
    4 SE = 13%."""
    rho = detect.band_acf(seg, 600)
    assert rho[0] == pytest.approx(1.0)
    n = 205  # 0.05 s
    var = detect.window_variance(rho, n)
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7003, 0]))
    r_t = detect.residual_to_time(
        _band_noise(seg, consts, rng, (2000,)), seg, consts["time_scale"]
    ) / np.sqrt(consts["window_factor_c"])
    s = np.sum(r_t[:, 8000 : 8000 + n] ** 2, axis=1)
    assert s.mean() == pytest.approx(n, rel=0.03)
    assert s.var(ddof=1) == pytest.approx(var, rel=0.13)
    # brute force double sum
    i = np.arange(n)
    assert var == pytest.approx(2 * np.sum(rho[np.abs(i[:, None] - i[None, :])] ** 2))


def test_window_starts_inside_interval(consts):
    fs = consts["fs"]
    lo, hi = consts["usable_interval_s"]
    for w in detect.WINDOWS_S:
        n = int(round(w * fs))
        st = detect.window_starts(n, fs, (lo, hi))
        assert st[0] / fs >= lo and (st[-1] + n - 1) / fs <= hi
        assert np.all(np.diff(st) == n // 2)


def test_s_c_and_threshold():
    assert detect.s_c(np.array([-1.0, -3.0])) == 2.0
    x = np.arange(1001, dtype=float)  # 0..1000
    assert detect.threshold(x, "S_A") == pytest.approx(995.0)
    assert detect.threshold(x, "S_B") == pytest.approx(995.0)
    assert detect.threshold(x, "S_C") == pytest.approx(990.0)


# ---------------------------------------------------------------- planted excess


def test_s_a_rises_for_a_burst(seg, consts):
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7004, 0]))
    r_t = detect.residual_to_time(
        _band_noise(seg, consts, rng, (2,)), seg, consts["time_scale"]
    ) / np.sqrt(consts["window_factor_c"])
    base, _ = detect.s_a(r_t, seg, consts["usable_interval_s"])
    fs = consts["fs"]
    t = np.arange(consts["n_t"]) / fs
    burst = 6.0 * np.exp(-(((t - 2.0) / 0.02) ** 2)) * np.sin(2 * np.pi * 150 * t)
    hit = r_t.copy()
    hit[1] += burst
    val, where = detect.s_a(hit, seg, consts["usable_interval_s"])
    assert val > base + 10
    assert where["detector"] == 1 and where["start"] <= 2.0 <= where["end"]


def test_s_b_rises_for_a_tilt(seg, consts):
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7005, 0]))
    r_w = _band_noise(seg, consts, rng, (2,))
    base = detect.s_b(r_w, seg)
    f = np.fft.rfftfreq(consts["n_t"], 1.0 / consts["fs"])
    fb = f[(f >= seg["f_min"]) & (f <= seg["f_max"])]
    tilted = r_w * np.sqrt((fb / 100.0) ** 0.5)
    assert detect.s_b(tilted, seg) > base + 0.3


# ---------------------------------------------------------------- gating and oracle window


def test_gate_zero_width_is_identity():
    x = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7006, 0])).standard_normal(16384)
    np.testing.assert_array_equal(detect.gate_whitened_series(x, (2.0, 2.0), 4096.0), x)


def test_gate_confined_to_window():
    fs, n = 4096.0, 16384
    x = np.ones(n)
    y = detect.gate_whitened_series(x, (2.0, 2.1), fs)
    t = np.arange(n) / fs
    zero = (t >= 1.95) & (t <= 2.15)
    ramp = ((t > 1.9) & (t < 1.95)) | ((t > 2.15) & (t < 2.2))
    assert np.all(y[zero] == 0.0)
    assert np.all(y[~(zero | ramp)] == 1.0)
    assert np.all((y[ramp] > 0) & (y[ramp] < 1))


def test_gated_series_round_trip_to_flow_input(seg, consts):
    """The gated series goes back to the flow input through the same normalisation; with
    a zero-width gate the flow input is unchanged."""
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7007, 0]))
    r_w = _band_noise(seg, consts, rng)
    x = detect.residual_to_time(r_w, seg, consts["time_scale"])
    same = detect.time_to_training_frame(
        detect.gate_whitened_series(x, (2.0, 2.0), consts["fs"]), seg, consts["time_scale"]
    )
    np.testing.assert_allclose(same, r_w, atol=1e-10)
    gated = detect.time_to_training_frame(
        detect.gate_whitened_series(x, (2.0, 2.1), consts["fs"]), seg, consts["time_scale"]
    )
    assert gated.shape == r_w.shape and not np.allclose(gated, r_w)


def test_oracle_window_gaussian_and_arches():
    fs, n = 4096.0, 16384
    t = np.arange(n) / fs
    s = 0.01
    g = np.exp(-(((t - 2.0) / s) ** 2) / 2)  # energy ~ N(2, s / sqrt(2))
    a, b = detect.oracle_window(g, fs)
    half = 2.5758 * s / np.sqrt(2)  # 99.5% quantile of a normal
    assert a == pytest.approx(2.0 - half, abs=2 / fs) and b == pytest.approx(2.0 + half, abs=2 / fs)
    arches = sum(np.exp(-(((t - c) / 0.05) ** 2) / 2) for c in (1.0, 2.0, 3.0))
    a, b = detect.oracle_window(arches, fs)
    assert a < 1.0 and b > 3.0 and b - a < 2.3  # one interval over all arches
