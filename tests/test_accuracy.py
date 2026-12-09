"""Accuracy statistics against a reference posterior (synthetic samples)."""

from __future__ import annotations

import numpy as np
import pytest

from straingauge.evaluate import accuracy as acc


def test_identical_distributions_agree_and_shifted_or_wider_do_not():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(20_000, 3))
    same = rng.normal(size=(5000, 3))
    shifted = same + np.array([0.5, 0.0, 0.0])
    wider = same * np.array([1.0, 1.5, 1.0])
    names = ("a", "b", "c")
    m = acc.compare(same, ref, names, rng)
    assert all(v["agrees"] for v in m.values())
    assert all(v["js"] < 3 * v["js_floor"] + 1e-3 for v in m.values())
    s = acc.compare(shifted, ref, names, rng)["a"]
    assert s["median_shift"] == pytest.approx(0.5, abs=0.05) and not s["agrees"]
    w = acc.compare(wider, ref, names, rng)["b"]
    assert w["std_ratio"] == pytest.approx(1.5, abs=0.05) and not w["agrees"]
    assert w["overlap_90"] < 0.75


def test_weighted_reference_equals_resampled_reference():
    """A reference given as weighted samples (uniform proposal, Gaussian weights) gives
    the same metrics as an equal-weight Gaussian sample."""
    rng = np.random.default_rng(2)
    x = rng.uniform(-6, 6, size=(200_000, 1))
    w = np.exp(-0.5 * x[:, 0] ** 2)
    flow = rng.normal(size=(5000, 1))
    m = acc.compare(flow, x, ("a",), rng, ref_weights=w)["a"]
    assert abs(m["median_shift"]) < 0.05 and m["std_ratio"] == pytest.approx(1.0, abs=0.04)
    assert m["agrees"]


def test_js_bounds_quantiles_and_jaccard():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=10_000), rng.normal(size=10_000) + 50.0
    assert acc.js_divergence(a, b) == pytest.approx(1.0, abs=1e-9)  # disjoint: 1 bit
    assert acc.js_divergence(a, a) == 0.0
    x = np.arange(1, 101, dtype=float)
    assert acc.weighted_quantile(x, [0.5])[0] == pytest.approx(50.5)
    assert acc.jaccard(np.array([0, 2]), np.array([1, 3])) == pytest.approx(1 / 3)
    assert acc.jaccard(np.array([0, 1]), np.array([2, 3])) == 0.0
    rec = {"median_shift": 0.2, "std_ratio": 1.25, "js": 0.01, "js_floor": 0.001}
    assert acc.agrees(rec)  # all thresholds inclusive
    assert not acc.agrees({**rec, "js": 0.0101})
