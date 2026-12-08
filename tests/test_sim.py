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
