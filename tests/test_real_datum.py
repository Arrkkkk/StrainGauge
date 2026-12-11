"""Phase 5 datum construction (straingauge.real.datum) on synthetic strain."""

from __future__ import annotations

import numpy as np
import pytest

from straingauge.evaluate.injections import segment_signals, to_training_frame
from straingauge.real import datum as R
from straingauge.robustness.contamination import row_datum
from straingauge.robustness.glitches import arrival_times
from straingauge.sim.noise import coloured_noise
from straingauge.sim.projection import DetectorNetwork

SEG = {
    "sample_rate": 4096,
    "duration": 4.0,
    "before": 3.0,
    "tukey_alpha": 0.1,
    "f_min": 20.0,
    "f_max": 512.0,
}
DETS = ("H1", "L1")
T_REF = 1242442967.4
FREQS = np.linspace(0, 2048, 8193)
PSD_A = 1e-47 * ((np.maximum(FREQS, 5) / 30.0) ** -8 + 2.0 + 2.0 * (FREQS / 300.0) ** 2)
PSD = {d: PSD_A for d in DETS}
BAND = np.arange(20.0, 512.0 + 0.25, 0.25)
SIGMA = np.sqrt(0.9375 * np.interp(BAND, FREQS, PSD_A) / (4 * 0.25))[None].repeat(2, 0)


def pulse_hw(t_peak: float) -> np.ndarray:
    """Whitened training-frame signal [D, F] of a band-limited pulse at segment time t_peak."""
    t = np.arange(16384) / 4096
    x = (
        1e-21
        * np.exp(-((t - t_peak) ** 2) / (2 * 0.004**2))
        * np.cos(2 * np.pi * 150 * (t - t_peak))
    )
    f = np.fft.rfftfreq(16384, 1 / 4096)
    m = (f >= 20) & (f <= 512)
    h = (np.fft.rfft(x) / 4096)[m] * np.exp(2j * np.pi * f[m] * 3.0)
    return np.stack([h, h]) / SIGMA


@pytest.fixture(scope="module")
def geometry():
    net = DetectorNetwork(DETS, T_REF)
    ra, dec, dtc = 1.3, -0.4, 0.037
    return net, ra, dec, dtc, R.h1_offset(net, ra, dec, dtc, T_REF, 0)


def test_offset_is_the_4c_arrival(geometry):
    net, ra, dec, dtc, off = geometry
    t = arrival_times(net, np.array([ra]), np.array([dec]), T_REF, np.array([dtc]))
    assert off == pytest.approx(t[0, 0] - T_REF, abs=1e-9)
    assert abs(off - dtc) < 0.011  # H1 delay from the geocentre is below 10.7 ms


def test_convention_equals_simulator_full_route(geometry):
    _, _, _, _, off = geometry
    rng = np.random.default_rng(1)
    t0, n = 1242440000.0, 4096 * 64
    strain = np.stack([coloured_noise(FREQS, PSD_A, n, 4096, rng) for _ in DETS])
    hw = pulse_hw(3.0 + off)
    target = t0 + 20.3
    out = R.real_datum(hw, SIGMA, BAND, SEG, strain, t0, target, off)
    i = int(round((out["segment_start"] - t0) * 4096))
    x = strain[:, i : i + 16384]
    ref = to_training_frame(segment_signals(hw * SIGMA, BAND, SEG) + x, SIGMA, SEG).astype(
        np.complex64
    )
    np.testing.assert_array_equal(out["data"], ref)
    np.testing.assert_array_equal(out["data"], row_datum(hw, SIGMA, BAND, SEG, x))


def test_arrival_placement_within_one_sample(geometry):
    _, _, _, _, off = geometry
    t0 = 1242440000.0
    for target in (t0 + 20.0, t0 + 20.0001, t0 + 33.123456):
        i, start = R.segment_start(target, off, SEG, t0)
        assert abs(start + 3.0 + off - target) <= 0.5 / 4096 + 1e-9
        assert start == t0 + i / 4096


def test_shifted_injection_is_the_4c_injection(geometry):
    _, _, _, _, off = geometry
    t0, n = 1242440000.0, 4096 * 64
    hw = pulse_hw(3.0 + off)
    target = t0 + 41.7
    out = R.real_datum(hw, SIGMA, BAND, SEG, np.zeros((2, n)), t0, target, off)
    np.testing.assert_array_equal(
        out["data"], row_datum(hw, SIGMA, BAND, SEG, np.zeros((2, 16384)))
    )
    # the injected time series peaks at the target GPS time (within one sample)
    x = segment_signals(hw * SIGMA, BAND, SEG)[0]
    t_peak = out["segment_start"] + np.argmax(np.abs(x)) / 4096
    assert abs(t_peak - target) <= 1.0 / 4096 + 1e-9


def test_r0_reproduces_the_simulator_datum():
    hw = pulse_hw(3.0)
    rng = np.random.default_rng(np.random.SeedSequence([20261701, 9000, 55123]))
    noise = np.stack([coloured_noise(FREQS, PSD[d], 16384, 4096, rng) for d in DETS])
    np.testing.assert_array_equal(
        R.r0_datum(hw, SIGMA, BAND, SEG, FREQS, PSD, DETS, 55123),
        row_datum(hw, SIGMA, BAND, SEG, noise),
    )
    assert not np.array_equal(
        R.r0_noise(FREQS, PSD, DETS, SEG, 1), R.r0_noise(FREQS, PSD, DETS, SEG, 2)
    )


def test_nan_and_short_strain_raise(geometry):
    _, _, _, _, off = geometry
    t0 = 0.0
    s = np.zeros((2, 4096 * 10))
    s[1, 4096 * 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        R.real_datum(pulse_hw(3.0), SIGMA, BAND, SEG, s, t0, 6.0, off)
    with pytest.raises(ValueError, match="outside"):
        R.real_datum(pulse_hw(3.0), SIGMA, BAND, SEG, s, t0, 1.0, off)
