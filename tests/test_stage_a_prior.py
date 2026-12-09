"""Stage-A prior density and conditional spin draw against the simulator's prior draws."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import ROOT
from scipy import stats

pytest.importorskip("torch")
CHI = (-0.9, 0.9)


@pytest.fixture(scope="module")
def sim_cfg():
    from straingauge.data import load_config

    return load_config(ROOT / "configs" / "phase2.yaml")


@pytest.mark.parametrize("q", [0.2, 0.6, 1.0])
def test_chi_eff_density_matches_histogram(q):
    from straingauge.sim.stage_a_prior import chi_eff_pdf

    rng = np.random.default_rng(1)
    chi1, chi2 = rng.uniform(*CHI, (2, 400_000))
    ce = (chi1 + q * chi2) / (1 + q)
    counts, edges = np.histogram(ce, bins=60, range=(-0.9, 0.9))
    mid = 0.5 * (edges[1:] + edges[:-1])
    expect = len(ce) * np.diff(edges) * chi_eff_pdf(mid, q, CHI)
    # bins with >= 100 expected counts; Poisson sd sqrt(n), allow 5 sd
    m = expect >= 100
    assert np.all(np.abs(counts[m] - expect[m]) < 5 * np.sqrt(expect[m]))
    total = np.sum(np.diff(edges) * chi_eff_pdf(mid, q, CHI))
    assert total == pytest.approx(1.0, abs=2e-3)  # midpoint rule on a trapezoid


def test_conditional_spin_draw_recovers_uniform_spins():
    """Draw (q, chi_eff) from the prior, redraw (chi1z, chi2z) from the conditional:
    the result must again be independent U(-0.9, 0.9) spins with the same chi_eff."""
    from straingauge.sim.stage_a_prior import draw_spins

    rng = np.random.default_rng(2)
    n = 100_000
    q = rng.uniform(0.125, 1.0, n)
    chi1, chi2 = rng.uniform(*CHI, (2, n))
    ce = (chi1 + q * chi2) / (1 + q)
    c1, c2 = draw_spins(q, ce, CHI, rng)
    np.testing.assert_allclose((c1 + q * c2) / (1 + q), ce, atol=1e-12)
    assert np.all((c1 >= CHI[0] - 1e-12) & (c1 <= CHI[1] + 1e-12))
    assert np.all((c2 >= CHI[0] - 1e-12) & (c2 <= CHI[1] + 1e-12))
    unif = stats.uniform(CHI[0], CHI[1] - CHI[0]).cdf
    assert stats.kstest(c1, unif).pvalue > 0.01
    assert stats.kstest(c2, unif).pvalue > 0.01
    assert abs(np.corrcoef(c1, c2)[0, 1]) < 0.02  # independent, as in the prior


def test_joint_density_normalised_and_matches_simulator_draws(sim_cfg):
    """Box Monte Carlo: integral of p_A over its bounding box is 1, and E_p[g] by
    importance from the box equals the mean of g over the simulator's own prior draws."""
    from straingauge.evaluate.injections import prior_theta
    from straingauge.sim.stage_a_prior import StageAPrior

    prior = StageAPrior(sim_cfg)
    rng = np.random.default_rng(3)
    lo = np.array([15.0, 0.125, -0.9, 100.0, -1.0])
    hi = np.array([60.0, 1.0, 0.9, 2000.0, 1.0])
    n = 400_000
    u = lo + (hi - lo) * rng.random((n, 5))
    p = np.exp(prior.log_prob(u))
    vol = np.prod(hi - lo)
    integral = vol * p.mean()
    se = vol * p.std() / np.sqrt(n)
    assert abs(integral - 1.0) < 4 * se
    draws = prior_theta(sim_cfg, 100_000, 4)
    assert np.all(np.isfinite(prior.log_prob(draws)))
    for j in range(5):
        est = np.sum(p * u[:, j]) / np.sum(p)
        sd = draws[:, j].std() / np.sqrt(len(draws))
        assert abs(est - draws[:, j].mean()) < 5 * sd + 1e-3 * abs(draws[:, j].mean())


def test_density_is_zero_outside_component_mass_limits(sim_cfg):
    from straingauge.sim.stage_a_prior import StageAPrior

    prior = StageAPrior(sim_cfg)
    # Mc = 59, q = 0.125 gives m1 well above 80 Msun
    bad = np.array([[59.0, 0.125, 0.0, 500.0, 0.0], [30.0, 0.8, 0.95, 500.0, 0.0]])
    assert np.all(np.isneginf(prior.log_prob(bad)))
