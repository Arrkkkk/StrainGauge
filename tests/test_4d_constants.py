"""Phase 4d constants (BLUEPRINT 14.8.2 items 2 and 4, amendment A1)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import analytic_psd

from straingauge.data import load_config, tukey_power_correction
from straingauge.evaluate.injections import to_training_frame
from straingauge.sim.noise import coloured_noise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "phase4d"
PSD = ROOT / "data" / "kaggle_bank" / "reference_psd" / "GW190521_074359.npz"
MC_BASE, MC_KEY = 20261601, 7001  # Monte Carlo seeds (14.8.0 item 3), not row seeds


def _script():
    path = ROOT / "scripts" / "compute_4d_constants.py"
    spec = importlib.util.spec_from_file_location("c4d", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def consts():
    return json.loads((OUT / "constants.json").read_text())


@pytest.fixture(scope="module")
def seg():
    return load_config(ROOT / "configs" / "phase2.yaml")["segment"]


def test_constants_match_config(consts, seg):
    c4d = _script()
    n_t, fs, _, m = c4d.grid(seg)
    c = tukey_power_correction(n_t, seg["tukey_alpha"])
    assert consts["n_t"] == n_t == 16384 and consts["fs"] == fs == 4096.0
    assert consts["n_band_bins"] == int(m.sum()) == 1969
    assert consts["window_factor_c"] == pytest.approx(c, rel=1e-12)
    assert consts["time_scale"] == pytest.approx(n_t * np.sqrt(c) / (2 * np.sqrt(1969)), rel=1e-12)
    assert consts["energy_fraction"] == 0.99


def test_frozen_stop_rules(consts):
    L = consts["filter_length_s"]
    lo, hi = consts["usable_interval_s"]
    assert consts["stop_rule_fired"] is False and L <= 0.7
    assert lo == pytest.approx(0.2 + L) and hi == pytest.approx(3.8 - L)
    assert lo <= 2.9 and hi >= 3.1  # merger at 3.0 s +- 0.1 s inside
    assert hi - lo >= 0.25  # the 0.25 s windows fit (L <= 1.675 s)
    stop = json.loads((OUT / "constants_stop_0.999.json").read_text())
    assert stop["energy_fraction"] == 0.999 and stop["stop_rule_fired"] is True


def test_filter_length_flat_band_is_short(seg):
    """A flat PSD leaves only the band-edge ringing: much shorter than 0.7 s at 99%."""
    c4d = _script()
    f = np.linspace(0.0, 2048.0, 8193)
    assert c4d.filter_length(f, np.ones_like(f), seg, 0.99) < 0.05


def test_unit_variance_smooth_psd(consts, seg):
    """Full route (coloured noise, Tukey window, whitening) on a smooth line-free PSD:
    the scaled time-domain residual has unit variance per sample inside the usable
    interval. Tolerance: 4 standard errors of the mean over N realisations (each
    realisation's in-interval mean square is one draw; SE from their spread)."""
    c4d = _script()
    n_t, fs, f, m = c4d.grid(seg)
    c = consts["window_factor_c"]
    sigma = np.sqrt(c * analytic_psd(f[m]) / (4.0 * fs / n_t))
    t = np.arange(n_t) / fs
    lo, hi = consts["usable_interval_s"]
    sel = (t >= lo) & (t <= hi)
    N = 200
    v = np.empty(N)
    for k in range(N):
        rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, MC_KEY, k]))
        x = coloured_noise(f, analytic_psd(f), n_t, fs, rng)
        d = to_training_frame(x[None], sigma[None], seg)[0]
        v[k] = np.mean(c4d.to_time(d, seg, consts["time_scale"])[sel] ** 2)
    se = v.std(ddof=1) / np.sqrt(N)
    assert abs(v.mean() - 1.0) < 4 * se, (v.mean(), se)


@pytest.mark.skipif(not PSD.exists(), reason="reference PSD is git-ignored (local only)")
def test_constants_reproduce_from_reference_psd(consts, seg):
    c4d = _script()
    sim = load_config(ROOT / "configs" / "phase2.yaml")
    again = c4d.compute(sim, PSD, 0.99)
    assert again["filter_length_s"] == consts["filter_length_s"]
    assert again["usable_interval_s"] == consts["usable_interval_s"]
    assert c4d.compute(sim, PSD, 0.999)["stop_rule_fired"] is True
