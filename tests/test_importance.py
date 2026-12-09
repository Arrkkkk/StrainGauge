"""Flow density helpers and importance sampling (Phase 4b)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from conftest import ROOT, T_TRIGGER, analytic_psd  # noqa: E402
from test_train import SMALL_MODEL  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    """Untrained tiny model with the stage-A bounds and a default (identity-like)
    standardisation: a broad proposal, as for a low-SNR posterior."""
    from straingauge.data import load_config
    from straingauge.models.flow import PosteriorModel
    from straingauge.sim.waveforms import band_frequencies
    from straingauge.train import parameter_bounds

    sim_cfg = load_config(ROOT / "configs" / "phase2.yaml")
    s, w = sim_cfg["segment"], sim_cfg["waveform"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    torch.manual_seed(0)
    model = PosteriorModel(parameter_bounds(sim_cfg), 2, len(band), **SMALL_MODEL).eval()
    g = torch.Generator().manual_seed(1)
    data = torch.complex(
        torch.randn(1, 2, len(band), generator=g), torch.randn(1, 2, len(band), generator=g)
    )
    sky = torch.tensor([[1.0, 0.2]])
    return {
        "model": model,
        "data": data,
        "sky": sky,
        "cfg": sim_cfg,
        "band": band,
        "bounds": np.array(parameter_bounds(sim_cfg)),
    }


def test_shared_context_density_matches_log_prob(tiny):
    m, d, s = tiny["model"], tiny["data"], tiny["sky"]
    torch.manual_seed(2)
    theta, lq = m.sample_and_log_prob(300, d, s)
    shared = m.log_prob_shared(theta, d, s)
    direct = m.log_prob(theta, d.expand(300, -1, -1), s.expand(300, -1)).double().detach()
    np.testing.assert_allclose(shared.numpy(), direct.numpy(), rtol=0, atol=1e-4)
    np.testing.assert_allclose(lq.numpy(), shared.numpy(), rtol=0, atol=1e-3)  # float32 z


def test_flow_density_is_normalised_in_physical_space(tiny):
    """Box Monte Carlo of the integral of q(theta | d) over the prior box (q is zero
    outside it by construction of the logit map)."""
    m, d, s, b = tiny["model"], tiny["data"], tiny["sky"], tiny["bounds"]
    rng = np.random.default_rng(3)
    n = 200_000
    u = b[:, 0] + (b[:, 1] - b[:, 0]) * rng.random((n, 5))
    q = np.exp(m.log_prob_shared(torch.as_tensor(u), d, s).numpy())
    vol = np.prod(b[:, 1] - b[:, 0])
    integral, se = vol * q.mean(), vol * q.std() / np.sqrt(n)
    print(f"integral of q over the prior box: {integral:.4f} +- {se:.4f}")
    assert se < 0.05
    assert abs(integral - 1.0) < 4 * se


def test_toy_gaussian_ess_drops_for_narrow_and_broad_proposals():
    from straingauge.evaluate.importance import resample, summarise_weights

    rng = np.random.default_rng(4)
    n = 20_000
    log_z = 3.0  # target exp(log_z) N(0, 1): unnormalised posterior with evidence e^3

    def run(scale):
        x = scale * rng.normal(size=n)
        log_q = -0.5 * (x / scale) ** 2 - np.log(scale * np.sqrt(2 * np.pi))
        log_p = log_z - 0.5 * x**2 - 0.5 * np.log(2 * np.pi)
        return x, log_p - log_q

    x, lw = run(1.0)
    good = summarise_weights(lw)
    assert good["efficiency"] > 0.99 and abs(good["log_evidence"] - log_z) < 1e-6
    narrow, broad = summarise_weights(run(0.5)[1]), summarise_weights(run(3.0)[1])
    print(
        f"efficiency: exact {good['efficiency']:.3f}, too narrow {narrow['efficiency']:.3f}, "
        f"too broad {broad['efficiency']:.3f}"
    )
    assert narrow["efficiency"] < 0.5 and broad["efficiency"] < 0.5
    xb, lwb = run(3.0)
    smp = xb[resample(lwb, 20_000, rng)]
    assert abs(smp.mean()) < 0.05 and abs(smp.std() - 1.0) < 0.05
    assert abs(summarise_weights(lwb)["log_evidence"] - log_z) < 0.05


def test_reference_posterior_runs_on_tiny_model(tiny):
    from straingauge.evaluate.importance import reference_posterior
    from straingauge.likelihood import WhitenedLikelihood
    from straingauge.sim.projection import DetectorNetwork
    from straingauge.sim.stage_a_prior import StageAPrior
    from straingauge.sim.waveforms import band_waveform

    cfg, band = tiny["cfg"], tiny["band"]
    w = cfg["waveform"]
    sigma = np.stack([np.sqrt(analytic_psd(band) / (4 * 0.25))] * 2)
    lik = WhitenedLikelihood(
        tiny["data"].numpy()[0].astype(np.complex128),
        band,
        sigma,
        DetectorNetwork(("H1", "L1"), T_TRIGGER),
        T_TRIGGER,
        (-0.1, 0.1),
    )

    def waveform(intr):
        return np.stack([band_waveform(t, w, band) for t in intr]).astype(complex)

    out = reference_posterior(
        tiny["model"],
        lik,
        StageAPrior(cfg),
        waveform,
        tiny["data"],
        np.array([1.0, 0.2]),
        n=200,
        psi_points=2,
        rng=np.random.default_rng(5),
        torch_seed=6,
        n_resample=50,
    )
    assert out["theta"].shape == (200, 5) and out["samples"].shape == (50, 5)
    assert 1.0 <= out["ess"] <= 200 and np.isfinite(out["log_evidence"])
    ok = np.isfinite(out["log_w"])
    assert ok.sum() + out["n_zero_weight"] == 200
    assert np.all(np.isfinite(out["log_prior"][ok]))
    # spins reproduce chi_eff
    q, ce = out["theta"][ok, 1], out["theta"][ok, 2]
    c1, c2 = out["spins"][ok].T
    np.testing.assert_allclose((c1 + q * c2) / (1 + q), ce, atol=1e-12)
