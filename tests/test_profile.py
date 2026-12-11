"""A2 profiled residual (straingauge.robustness.profile; BLUEPRINT 14.8 amendment A2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from straingauge.likelihood import WhitenedLikelihood
from straingauge.robustness import detect
from straingauge.robustness.profile import N_PSI, profile_residual, spin_split
from straingauge.sim.projection import DetectorNetwork
from straingauge.sim.waveforms import band_frequencies

ROOT = Path(__file__).resolve().parents[1]
T = 1242459857.4
FS = 4096.0
CHI = (-0.9, 0.9)
BAND = band_frequencies(20.0, 512.0, 0.25)
SIGMA = np.ones((2, BAND.size))  # whitened units: the model is built directly in them
NET = DetectorNetwork(("H1", "L1"), T)
MC_BASE = 20261601


def h0_fn(intr):
    """Synthetic chirp-like waveform on the band (any smooth function will do)."""
    mc, q, c1, c2 = intr
    psi_f = mc * BAND / 30.0 + (BAND / 50.0) ** (-5 / 3) * mc / 30.0 + 0.3 * (c1 + q * c2)
    return 2e1 * (BAND / 100.0) ** (-7 / 6) * np.exp(1j * psi_f)


def kw():
    return {
        "h0_fn": h0_fn, "band": BAND, "sigma": SIGMA, "network": NET, "t_trigger": T,
        "delta_tc": (-0.1, 0.1), "chi": CHI, "fs": FS,
    }  # fmt: skip


def inject(rng, snr=None):
    th = np.array(
        [rng.uniform(20, 50), rng.uniform(0.3, 1), rng.uniform(-0.5, 0.5),
         rng.uniform(300, 1500), rng.uniform(-1, 1)]
    )  # fmt: skip
    c1, c2, _ = spin_split(th[1], th[2], CHI)
    ra, dec = rng.uniform(0, 2 * np.pi), float(np.arcsin(rng.uniform(-1, 1)))
    psi = rng.integers(N_PSI) * np.pi / N_PSI
    dt = rng.integers(-400, 400) / FS
    lik = WhitenedLikelihood(np.zeros((2, BAND.size)), BAND, SIGMA, NET, T, (-0.1, 0.1))

    def sig(dl):
        ext = {
            "luminosity_distance": [dl], "inclination": [np.arccos(th[4])], "ra": [ra],
            "dec": [dec], "polarization": [psi], "phase": [rng_phase], "delta_tc": [dt],
        }  # fmt: skip
        return lik.signal(h0_fn(np.array([th[0], th[1], c1, c2]))[None], ext)[0]

    rng_phase = rng.uniform(0, 2 * np.pi)
    h = sig(th[3])
    if snr is not None:  # rescale the distance to the target network SNR
        th[3] *= np.sqrt(np.sum(np.abs(h) ** 2)) / snr
        h = sig(th[3])
    return th, ra, dec, psi, dt, h


def test_spin_split_midpoint_and_fallback():
    c1, c2, fb = spin_split(0.5, 0.2, CHI)
    a, b = max(-0.9, 1.5 * 0.2 - 0.5 * 0.9), min(0.9, 1.5 * 0.2 + 0.5 * 0.9)
    assert not fb and c1 == pytest.approx((a + b) / 2)
    assert (c1 + 0.5 * c2) / 1.5 == pytest.approx(0.2)
    assert spin_split(0.2, 0.95, CHI) == (0.95, 0.95, True)  # empty segment


def test_noiseless_recovery():
    """With psi on the grid and delta_tc on the sample grid, the profiled template is the
    injected one; the only error is floating-point rounding, so |r|^2 / |h|^2 < 1e-10."""
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7101, 0]))
    for _ in range(20):
        th, ra, dec, _, _, h = inject(rng)
        r, _ = profile_residual(h, th, ra, dec, **kw())
        assert np.sum(np.abs(r) ** 2) / np.sum(np.abs(h) ** 2) < 1e-10


def test_profile_is_deterministic_and_row_free():
    """The profile depends only on its inputs (no row index, no randomness)."""
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7102, 0]))
    th, ra, dec, _, _, h = inject(rng)
    r1, i1 = profile_residual(h, th, ra, dec, **kw())
    r2, i2 = profile_residual(h.copy(), th.copy(), ra, dec, **kw())
    np.testing.assert_array_equal(r1, r2)
    assert i1 == i2


def test_noisy_recovery_counts(capsys):
    """Sanity check (not a gate): at network SNR 20 with unit whitened noise, count rows
    where the recovered psi (mod pi/2, the psi/phi_c degeneracy) and delta_tc equal the
    injected ones. Seeds SeedSequence([20261601, 7103, k])."""
    n, ok_psi, ok_dt = 20, 0, 0
    for k in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7103, k]))
        th, ra, dec, psi, dt, h = inject(rng, snr=20.0)
        noise = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
        _, info = profile_residual(h + noise, th, ra, dec, **kw())
        d = (info["psi"] - psi) % (np.pi / 2)
        ok_psi += min(d, np.pi / 2 - d) < 1e-9
        ok_dt += abs(info["delta_tc"] - dt) < 0.5 / FS
    with capsys.disabled():
        print(f"\nnoisy recovery (SNR 20): psi {ok_psi}/{n}, delta_tc {ok_dt}/{n}")


def test_glitch_raises_s_a_at_the_right_window():
    rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, 7104, 0]))
    th, ra, dec, _, _, h = inject(rng, snr=20.0)
    consts = json.loads((ROOT / "docs" / "results" / "phase4d" / "constants.json").read_text())
    seg = {"sample_rate": 4096, "duration": 4.0, "before": 3.0, "f_min": 20.0, "f_max": 512.0}
    scale = consts["time_scale"] / np.sqrt(consts["window_factor_c"])  # direct-route noise
    noise = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
    t = np.arange(16384) / FS
    g_t = np.zeros((2, 16384))
    g_t[1] = 8.0 * np.exp(-(((t - 1.5) / 0.02) ** 2)) * np.sin(2 * np.pi * 150 * t)
    glitch = detect.time_to_training_frame(g_t, seg, scale)
    clean_r, _ = profile_residual(h + noise, th, ra, dec, **kw())
    hit_r, _ = profile_residual(h + noise + glitch, th, ra, dec, **kw())
    interval = consts["usable_interval_s"]
    base, _ = detect.s_a(detect.residual_to_time(clean_r, seg, scale), seg, interval)
    val, where = detect.s_a(detect.residual_to_time(hit_r, seg, scale), seg, interval)
    assert val > base + 10
    assert where["detector"] == 1 and where["start"] <= 1.5 <= where["end"]
