"""Calibration-at-scale statistics on synthetic posteriors (no model, no torch)."""

from __future__ import annotations

import numpy as np
import pytest

from straingauge.evaluate import scale

NAMES = ("a", "b", "c")
L = 200  # posterior samples per injection


def _gaussian_case(n: int, seed: int, shift: float = 0.0, width: float = 1.0):
    """Conjugate Gaussian model: truth ~ N(0, 1), datum x = truth + N(0, 1), exact
    posterior N(x / 2, 1 / 2). ``shift`` (in posterior sd) and ``width`` mis-specify it.
    Returns samples [n, L, P], truths [n, P] and bounds covering +-6."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(n, len(NAMES)))
    x = truth + rng.normal(size=truth.shape)
    sd = np.sqrt(0.5)
    mean = x / 2 + shift * sd
    samples = mean[:, None, :] + width * sd * rng.normal(size=(n, L, len(NAMES)))
    return samples, truth, [(-6.0, 6.0)] * len(NAMES)


def _route(samples, truth, bounds, seed):
    rng = np.random.default_rng(seed)
    ref = scale.tarp_references(len(truth), truth.shape[1], rng)
    return {
        "ranks": np.sum(samples < truth[:, None, :], axis=1),
        "snr": rng.uniform(0, 30, len(truth)),
        "tarp": scale.tarp_statistic(
            scale.unit_box(samples, bounds), scale.unit_box(truth, bounds), ref
        ),
        "out_of_prior": np.zeros(len(truth)),
        "post_std": samples.std(axis=1),
        "edge_fraction": scale.edge_fraction(samples, bounds),
    }


@pytest.fixture(scope="module")
def bands():
    return scale.BandCache(alpha=0.01, seed=1, n_sim=2000)


def test_calibrated_posterior_passes(bands):
    samples, truth, bounds = _gaussian_case(1500, seed=3)
    rep = scale.route_report(_route(samples, truth, bounds, 4), NAMES, L, np.ones(3), bands)
    overall = rep["panels"][0]
    assert overall["snr"] == "all" and overall["n"] == 1500
    assert overall["pp"]["all_inside_band"]
    assert overall["tarp"]["inside_band"]
    # per-bin intervals at alpha = 0.01: 60 bin-parameter cells, expect < 1 outside
    assert overall["sbc"]["fraction_bins_outside"] <= 2 / 60
    for par in overall["coverage"]["parameters"].values():
        assert sum(not v["nominal_inside"] for v in par.values()) <= 1  # 95% intervals
    for t in overall["tails"].values():
        assert t["below_0.01"] < 0.025 and t["above_0.99"] < 0.025
    # posterior sd sqrt(1/2) relative to prior sd 1
    assert all(abs(v - np.sqrt(0.5)) < 0.03 for v in overall["std_ratio"].values())
    assert rep["fraction_pp_curves_outside"] <= 1 / 15  # 15 curves with bins of >= 5


def test_biased_posterior_fails(bands):
    samples, truth, bounds = _gaussian_case(1500, seed=3, shift=0.5)
    rep = scale.route_report(_route(samples, truth, bounds, 4), NAMES, L, np.ones(3), bands)
    overall = rep["panels"][0]
    assert not overall["pp"]["all_inside_band"]
    assert overall["pp"]["n_outside"] == 3
    assert overall["sbc"]["fraction_bins_outside"] > 0.2


def test_overconfident_posterior_fails_coverage_and_tarp(bands):
    samples, truth, bounds = _gaussian_case(1500, seed=5, width=0.6)
    rep = scale.route_report(_route(samples, truth, bounds, 6), NAMES, L, np.ones(3), bands)
    overall = rep["panels"][0]
    assert not overall["tarp"]["inside_band"]
    cov = overall["coverage"]["parameters"]["a"]["0.9"]
    assert cov["interval"][1] < 0.9 and not cov["nominal_inside"]
    assert overall["tails"]["a"]["below_0.01"] > 0.03


def test_tarp_uniform_for_exact_and_shifted_for_biased(bands):
    s, t, b = _gaussian_case(2000, seed=7)
    rng = np.random.default_rng(8)
    ref = scale.tarp_references(len(t), 3, rng)
    good = scale.tarp_statistic(scale.unit_box(s, b), scale.unit_box(t, b), ref)
    assert scale.ecp_curve(good, bands(len(good)))["inside_band"]
    s2, t2, _ = _gaussian_case(2000, seed=7, shift=1.0)
    bad = scale.tarp_statistic(scale.unit_box(s2, b), scale.unit_box(t2, b), ref)
    assert not scale.ecp_curve(bad, bands(len(bad)))["inside_band"]


def test_sbc_bin_probabilities_and_binomial_interval():
    ranks = np.arange(1001)[:, None].repeat(2, axis=1)  # every rank value once
    h = scale.sbc_histogram(ranks, 1000, n_bins=20)
    assert h["counts"].sum(axis=0).tolist() == [1001, 1001]
    np.testing.assert_allclose(h["expected"], h["counts"][:, 0])  # exact by construction
    lo, hi = scale.binomial_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.2033, abs=2e-3)  # Clopper-Pearson


def test_paired_difference_zero_for_identical_routes_and_snr_bins():
    samples, truth, bounds = _gaussian_case(300, seed=9)
    r = _route(samples, truth, bounds, 10)
    pr = scale.paired_report(r, r, NAMES, L)
    assert pr[0]["snr"] == "all" and pr[0]["n"] == 300
    assert sum(p["n"] for p in pr[1:]) == 300
    for p in pr[0]["parameters"].values():
        assert p["max_pp_difference"] == 0.0
        assert all(v == 0.0 for v in p["coverage_difference"].values())
    shifted = {**r, "ranks": np.minimum(r["ranks"] + 40, L)}
    d = scale.paired_report(shifted, r, NAMES, L)[0]["parameters"]["a"]
    assert d["max_pp_difference"] > 0.1


def test_edge_fraction_and_json():
    s = np.array([[[0.01], [0.5], [0.99], [0.96]]])  # [1, 4, 1]
    assert scale.edge_fraction(s, [(0.0, 1.0)])[0, 0] == pytest.approx(0.75)
    out = scale.to_json({"x": np.arange(3), "y": [np.float64(1.5)], "z": {"w": 2}})
    assert out == {"y": [1.5], "z": {"w": 2}}
