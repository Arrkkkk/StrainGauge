"""Tests for calibration diagnostics and the stage-A injection sets (BLUEPRINT.md 11)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from straingauge.data import load_config

torch = pytest.importorskip("torch")
log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209


def test_simultaneous_band_has_nominal_joint_coverage():
    from straingauge.evaluate.calibration import ecdf, simultaneous_band

    n, alpha = 300, 0.05
    band = simultaneous_band(n, alpha, rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)  # independent of the calibration draws
    m = 2000
    out = sum(
        not np.all((e >= band["lower"]) & (e <= band["upper"]))
        for e in (ecdf(rng.random(n), band["z"]) for _ in range(m))
    )
    # Expected m * alpha = 100 exceedances, sd sqrt(m a (1-a)) ~ 9.7; allow 4 sd plus
    # the Monte Carlo error of gamma from 5,000 calibration datasets.
    log.warning("band gamma %.4f; %d / %d uniform datasets outside", band["gamma"], out, m)
    assert abs(out - m * alpha) < 50
    assert band["gamma"] < alpha  # simultaneous band is wider than pointwise


def test_levels_ranks_and_out_of_prior():
    from straingauge.evaluate.calibration import (
        credible_levels,
        out_of_prior_fraction,
        rank_statistics,
    )

    s = np.arange(10, dtype=float)[None, :, None].repeat(2, 0)  # [2, 10, 1]
    t = np.array([[3.5], [-1.0]])
    assert np.allclose(credible_levels(s, t), [[0.4], [0.0]])
    assert np.array_equal(rank_statistics(s, t), [[4], [0]])
    # Mc = 20, q = 1 -> m1 = m2 = 22.97 (inside 10-80); Mc = 15, q = 0.125 -> m2 ~ 7.4
    smp = np.array([[[20.0, 1.0], [15.0, 0.125]]])
    oop = out_of_prior_fraction(smp, (10.0, 80.0))
    assert oop["overall"] == 0.5 and oop["max_per_injection"] == 0.5


def _toy_flow(seed):
    """1-D NSF trained on theta | x ~ N(x, 0.5^2), x ~ N(0, 1), with a cosine learning
    rate decay (a constant rate leaves the final weights jittering and the posterior
    visibly miscalibrated at n = 400)."""
    import zuko

    torch.manual_seed(seed)
    flow = zuko.flows.NSF(features=1, context=1, transforms=2, hidden_features=(32, 32))
    opt = torch.optim.Adam(flow.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    g = torch.Generator().manual_seed(seed)
    for _ in range(800):
        x = torch.randn(256, 1, generator=g)
        th = x + 0.5 * torch.randn(256, 1, generator=g)
        loss = -flow(x).log_prob(th).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return flow


def test_pp_on_toy_flow_with_known_posterior():
    """A flow trained on a Gaussian conditional passes; the same truths against a
    posterior with half the correct width fail (the check has power)."""
    from straingauge.evaluate.calibration import credible_levels, pp_summary, simultaneous_band

    flow = _toy_flow(3)
    g = torch.Generator().manual_seed(4)
    n, L = 400, 500
    x = torch.randn(n, 1, generator=g)
    truth = x + 0.5 * torch.randn(n, 1, generator=g)
    with torch.no_grad():
        smp = flow(x).sample((L,)).transpose(0, 1).numpy()  # [n, L, 1]
    narrow = (x[:, None, :] + 0.25 * torch.randn(n, L, 1, generator=g)).numpy()
    band = simultaneous_band(n, 0.01, rng=np.random.default_rng(5))
    good = pp_summary(credible_levels(smp, truth.numpy()), ["theta"], band)
    bad = pp_summary(credible_levels(narrow, truth.numpy()), ["theta"], band)
    log.warning(
        "toy flow: KS p %.3f, max dev %.3f; half-width posterior: KS p %.1e, max dev %.3f",
        good["parameters"]["theta"]["ks_pvalue"],
        good["parameters"]["theta"]["max_abs_deviation"],
        bad["parameters"]["theta"]["ks_pvalue"],
        bad["parameters"]["theta"]["max_abs_deviation"],
    )
    # Fixed seeds; a calibrated posterior fails the 99% band with probability 1%.
    assert good["all_inside_band"]
    assert not bad["all_inside_band"] and bad["parameters"]["theta"]["ks_pvalue"] < 1e-6


@pytest.fixture(scope="module")
def sim_cfg():
    return load_config(ROOT / "configs" / "phase2.yaml")


def _psd(f):
    f = np.maximum(f, 5.0)
    return 1e-47 * ((f / 30.0) ** -8 + 2.0 + 2.0 * (f / 300.0) ** 2)


def test_full_pipeline_frame_matches_training_frame(sim_cfg):
    """Noise-free: segment time series -> Tukey/rfft/whiten/ramp removal reproduces the
    training-frame whitened signal, except for the window taper."""
    from straingauge.evaluate.injections import (
        make_injections,
        segment_signals,
        to_training_frame,
    )

    fgrid = np.fft.rfftfreq(16384, 1 / 4096)
    psd = {"H1": _psd(fgrid), "L1": 1.3 * _psd(fgrid * 1.05)}
    inj = make_injections(sim_cfg, fgrid, psd, ("H1", "L1"), 1242459857.4, 6, SEED, noise="none")
    s, w = sim_cfg["segment"], sim_cfg["waveform"]
    from straingauge.data import tukey_power_correction
    from straingauge.sim.waveforms import band_frequencies

    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    c = tukey_power_correction(16384, s["tukey_alpha"])
    sigma = np.sqrt(c * np.stack([np.interp(band, fgrid, psd[d]) for d in psd]) / (4 * 0.25))
    hw = inj["data"].astype(complex)
    back = to_training_frame(segment_signals(hw * sigma, band, s), sigma, s)
    mm = 1 - np.abs(np.sum(np.conj(hw) * back, -1)) / np.sqrt(
        np.sum(np.abs(hw) ** 2, -1) * np.sum(np.abs(back) ** 2, -1)
    )
    log.warning("window-only mismatch of the full route on signals: max %.1e", mm.max())
    # Signals sit where the Tukey window is 1 except the early inspiral of the longest
    # templates (<= 2.81 s before the segment's t = 3 s mark, taper is the first 0.2 s).
    assert mm.max() < 1e-3


def test_injection_routes_share_signals(sim_cfg):
    from straingauge.evaluate.injections import make_injections

    fgrid = np.fft.rfftfreq(16384, 1 / 4096)
    psd = {"H1": _psd(fgrid), "L1": 1.3 * _psd(fgrid * 1.05)}
    args = (sim_cfg, fgrid, psd, ("H1", "L1"), 1242459857.4, 4, SEED)
    a, b, c = (make_injections(*args, noise=k) for k in ("none", "direct", "full"))
    assert np.array_equal(a["theta"], b["theta"]) and np.array_equal(a["theta"], c["theta"])
    assert b["data"].shape == (4, 2, 1969) and b["data"].dtype == np.complex64
    for d in (b, c):
        r = d["data"] - a["data"]
        assert 0.85 < np.var(r.real) < 1.15  # 7,876 values: sd of var ~ 0.016
    th = a["theta"]
    assert np.all((th[:, 2] >= -0.9) & (th[:, 2] <= 0.9)) and np.all(np.abs(th[:, 4]) <= 1)
