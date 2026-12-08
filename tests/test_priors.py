"""Tests for straingauge.sim.priors against analytic marginals (BLUEPRINT.md 8.1)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from straingauge.data import load_config
from straingauge.sim.priors import (
    Cosine,
    PowerLaw,
    Sine,
    Uniform,
    component_masses,
    priors_from_config,
)
from straingauge.sim.waveforms import duration_from

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
N = 200_000


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "phase2.yaml")


@pytest.fixture(scope="module")
def priors(cfg):
    return priors_from_config(cfg)


@pytest.fixture(scope="module")
def samples(priors, cfg):
    rng = np.random.default_rng(cfg["seeds"]["tests"])
    intr, extr = priors
    return intr.sample(N, rng), extr.sample(N, rng)


ONE_D = [
    Uniform(-0.9, 0.9),
    PowerLaw(2.0, 100.0, 2000.0),
    Sine(),
    Cosine(),
    Uniform(0.0, np.pi),
]


@pytest.mark.parametrize("dist", ONE_D, ids=lambda d: type(d).__name__)
def test_one_d_log_prob_normalised(dist):
    lo, hi = {Sine: (0, np.pi), Cosine: (-np.pi / 2, np.pi / 2)}.get(
        type(dist), (getattr(dist, "low", 0), getattr(dist, "high", 1))
    )
    val, _ = integrate.quad(lambda x: np.exp(dist.log_prob(x)), lo, hi, epsrel=1e-12)
    assert abs(val - 1) < 1e-9


@pytest.mark.parametrize("dist", ONE_D, ids=lambda d: type(d).__name__)
def test_one_d_samples_match_cdf(dist):
    x = dist.sample(N, np.random.default_rng(1))
    # KS p-value with a fixed seed; 1e-3 is a 1-in-1000 false-alarm level.
    assert stats.kstest(x, dist.cdf).pvalue > 1e-3
    assert np.all(np.isfinite(dist.log_prob(x)))


def test_extrinsic_bounds_and_marginals(samples, cfg):
    _, e = samples
    p = cfg["priors"]
    assert e["luminosity_distance"].min() >= p["luminosity_distance"][0]
    assert e["luminosity_distance"].max() <= p["luminosity_distance"][1]
    assert np.all((e["ra"] >= 0) & (e["ra"] < 2 * np.pi))
    assert np.all((e["polarization"] >= 0) & (e["polarization"] < np.pi))
    assert np.all((e["phase"] >= 0) & (e["phase"] < 2 * np.pi))
    assert np.all(np.abs(e["delta_tc"]) <= p["delta_tc"][1])
    # Uniform on the sphere: E[cos iota] = E[sin dec] = 0, Var = 1/3. 5-sigma bounds.
    tol = 5 * np.sqrt(1 / 3 / N)
    assert abs(np.cos(e["inclination"]).mean()) < tol
    assert abs(np.sin(e["dec"]).mean()) < tol
    # E[d] for p ∝ d^2 on [a, b] is (3/4)(b^4 - a^4)/(b^3 - a^3).
    a, b = p["luminosity_distance"]
    mean = 0.75 * (b**4 - a**4) / (b**3 - a**3)
    sd = np.std(e["luminosity_distance"])
    assert abs(e["luminosity_distance"].mean() - mean) < 5 * sd / np.sqrt(N)


def test_intrinsic_constraint_and_bounds(samples, cfg):
    i, _ = samples
    p = cfg["priors"]
    m1, m2 = component_masses(i["chirp_mass"], i["mass_ratio"])
    assert m2.min() >= p["component_mass"][0] and m1.max() <= p["component_mass"][1]
    assert np.all(m2 <= m1)
    for key, rng in (("chirp_mass", "chirp_mass"), ("mass_ratio", "mass_ratio")):
        assert i[key].min() >= p[rng][0] and i[key].max() <= p[rng][1]
    for key in ("chi1z", "chi2z"):
        assert np.all(np.abs(i[key]) <= p["chi"][1])


def test_intrinsic_area_matches_grid_count(priors):
    """Quadrature area vs a dense deterministic midpoint grid of the indicator."""
    intr, _ = priors
    mc = np.linspace(15, 60, 4001)[:-1] + 45 / 8000
    q = np.linspace(0.125, 1, 4001)[:-1] + 0.875 / 8000
    mm, qq = np.meshgrid(mc, q)
    grid_area = intr.allowed(mm, qq).mean() * 45 * 0.875
    log.info("constrained (Mc, q) area: quad %.6f grid %.6f", intr.area, grid_area)
    # Midpoint rule on a 4000^2 grid: boundary error ~ perimeter * cell size ~ 1e-3 rel.
    assert abs(grid_area / intr.area - 1) < 2e-3


def test_intrinsic_joint_log_prob_normalised(priors):
    intr, _ = priors

    def inner(q):
        lo, hi = intr.mc_bounds(q)
        if hi <= lo:
            return 0.0
        mid = 0.5 * (lo + hi)
        th = {"chirp_mass": mid, "mass_ratio": q, "chi1z": 0.0, "chi2z": 0.0}
        # Density is constant in Mc on [lo, hi]; spins integrate to 1 separately.
        return float(np.exp(intr.log_prob(th) - 2 * np.log(1 / 1.8))) * (hi - lo)

    val, _ = integrate.quad(inner, 0.125, 1.0, limit=200, epsrel=1e-10)
    assert abs(val - 1) < 1e-8


def test_intrinsic_q_marginal_matches_samples(priors, samples):
    intr, _ = priors
    i, _ = samples
    qg = np.linspace(0.125, 1.0, 2001)
    cdf = integrate.cumulative_trapezoid(intr.q_marginal_pdf(qg), qg, initial=0.0)
    cdf /= cdf[-1]
    assert stats.kstest(i["mass_ratio"], lambda x: np.interp(x, qg, cdf)).pvalue > 1e-3


def test_lowest_chirp_mass_corner_fits_segment(priors, cfg):
    """Time from 20 Hz to merger at the lowest-Mc corner must fit in 2.7 s.

    2.7 s = 3 s of segment before the trigger - 0.1 s maximum |delta_tc| - 0.2 s Tukey
    taper (alpha = 0.1 on 4 s). The duration comes from the IMRPhenomD phase (group
    delay at 20 Hz to the envelope peak), scanning the q range allowed at Mc = 15 and
    the four aligned-spin corners.
    """
    intr, _ = priors
    mc = cfg["priors"]["chirp_mass"][0]
    qs = np.linspace(*cfg["priors"]["mass_ratio"], 176)
    lo, _ = intr.mc_bounds(qs)
    qs = qs[lo <= mc + 1e-12]
    chi = cfg["priors"]["chi"][1]
    worst = (0.0, None)
    for q in qs[:: max(1, len(qs) // 12)].tolist() + [qs[0]]:
        for c1, c2 in ((chi, chi), (chi, -chi), (-chi, chi), (-chi, -chi)):
            d = duration_from(mc, q, c1, c2, f_start=cfg["waveform"]["f_lower"])
            if d > worst[0]:
                worst = (d, (q, c1, c2))
    log.warning("lowest-Mc corner: max duration %.4f s at (q, chi1, chi2) = %s", worst[0], worst[1])
    assert worst[0] <= cfg["waveform"]["max_duration"]
