"""Prior transform of the dynesty cross-check against the simulator's prior."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("torch")


def test_prior_transform_reproduces_simulator_prior():
    from conftest import ROOT

    from straingauge.data import load_config
    from straingauge.evaluate.nested import NAMES, PriorTransform, to_stage_a
    from straingauge.sim.priors import priors_from_config

    cfg = load_config(ROOT / "configs" / "phase2.yaml")
    tr = PriorTransform(cfg)
    rng = np.random.default_rng(7)
    x = tr(rng.random((200_000, 7)))
    x = x[tr.allowed(x)][:50_000]  # mass limits: log L = -inf outside
    intr, ext = priors_from_config(cfg)
    a, b = intr.sample(50_000, rng), ext.sample(50_000, rng)
    ref = np.stack(
        [
            a["chirp_mass"],
            a["mass_ratio"],
            a["chi1z"],
            a["chi2z"],
            b["luminosity_distance"],
            np.cos(b["inclination"]),
            b["polarization"],
        ],
        1,
    )
    for j, name in enumerate(NAMES):
        p = stats.ks_2samp(x[:, j], ref[:, j]).pvalue
        assert p > 0.01, f"{name}: KS p {p:.3g}"
    # box-to-allowed evidence offset is the log of an area ratio above 1
    assert tr.log_box_over_allowed > 0
    th = to_stage_a(x[:5])
    np.testing.assert_allclose(th[:, 2], (x[:5, 2] + x[:5, 1] * x[:5, 3]) / (1 + x[:5, 1]))


def test_dynesty_import_is_lazy():
    import sys

    import straingauge.evaluate.nested  # noqa: F401

    assert "dynesty" not in sys.modules  # imported only inside run_dynesty


def _toy_log_l(x):
    return -0.5 * float(np.sum(((x - 0.5) / 0.05) ** 2))


def _identity(u):
    return u


def test_pooled_sampler_resumes_from_checkpoint(tmp_path):
    """A 2-worker run, stopped and restored from its checkpoint, finishes with the same
    evidence as an uninterrupted run; both match the analytic Gaussian evidence."""
    pytest.importorskip("dynesty")
    from straingauge.evaluate.nested import sample

    kw = {"seed": 3, "nlive": 100, "dlogz": 0.1, "workers": 2}
    full = sample(_toy_log_l, _identity, 3, **kw)
    ck = tmp_path / "toy.ckpt"
    import dynesty

    s = dynesty.NestedSampler(_toy_log_l, _identity, 3, nlive=100, rstate=np.random.default_rng(3))
    s.run_nested(maxiter=200, print_progress=False, checkpoint_file=str(ck), checkpoint_every=0)
    assert ck.exists()
    resumed = sample(_toy_log_l, _identity, 3, checkpoint_file=ck, **kw)
    assert resumed.niter > 200
    analytic = 3 * np.log(0.05 * np.sqrt(2 * np.pi))
    # nested-sampling evidence error ~ sqrt(H / nlive) ~ 0.2 here; allow 4 sigma
    for r in (full, resumed):
        assert abs(r.logz[-1] - analytic) < 4 * max(r.logzerr[-1], 0.2)
