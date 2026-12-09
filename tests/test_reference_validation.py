"""End-to-end Phase 4b smoke test on the tiny model and the synthetic bank."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("zuko")

from test_calibration_scale import SIM_CONFIG, _script, setup  # noqa: E402, F401


def test_reference_validation_end_to_end_and_resume(setup):  # noqa: F811
    val = _script("validate_stage_a_reference")
    kw = {
        "phase4a_n": 40,
        "shard_size": 20,
        "snr_bins": (0.0, 1e6),
        "per_bin": 2,
        "flow_samples": 200,
        "schedule": ((300, 1), (300, 2)),
        "ess_floor": 1e9,
        "dynesty_mode": "off",
        "simulator_config": SIM_CONFIG,
    }
    out = setup["out"]
    rep = val.run(setup["weights"], setup["bank"], out, **kw)
    assert rep["n_injections"] == 2
    sel = json.loads((out / "selection.json").read_text())["selection"]
    assert all(55000 <= s["row"] < 55040 for s in sel)
    # the unreachable ESS floor forces the full schedule and flags both injections
    assert len(rep["unreliable"]) == 2
    for r in rep["injections"]:
        assert [a["psi_points"] for a in r["attempts"]] == [1, 2]
        assert set(r["flow_vs_reference"]) == set(val.NAMES)
        m = r["flow_vs_reference"]["chirp_mass"]
        assert 0.0 <= m["js"] <= 1.0 and 0.0 <= m["overlap_90"] <= 1.0
    f = np.load(out / f"inj_{sel[0]['row']}.npz")
    assert f["flow"].shape == (200, 5) and f["reference"].shape == (200, 5)
    stamp = (out / f"inj_{sel[0]['row']}.npz").stat().st_mtime_ns
    again = val.run(setup["weights"], setup["bank"], out, **kw)  # resumes: nothing rerun
    assert (out / f"inj_{sel[0]['row']}.npz").stat().st_mtime_ns == stamp
    assert again["injections"] == rep["injections"]
    assert "agreeing" in val.headline(again)
    with pytest.raises(ValueError, match="other settings"):
        val.run(setup["weights"], setup["bank"], out, **{**kw, "per_bin": 1})


def _fake_run_dynesty(
    lik, sim_cfg, waveform, sky, *, seed, nlive, dlogz, n_samples, workers, checkpoint_file
):
    rng = np.random.default_rng(seed)
    x = rng.random((n_samples, 7))
    return {
        "x": x,
        "samples": rng.normal(size=(n_samples, 5)),
        "log_evidence": 1.0,
        "log_evidence_err": 0.1,
        "n_calls": 123,
        "seconds": 0.0,
    }


@pytest.mark.parametrize(("mode", "runs"), [("on", True), ("auto", True), ("off", False)])
def test_dynesty_mode_with_importable_dynesty(setup, monkeypatch, mode, runs):  # noqa: F811
    """Regression: ``import dynesty`` inside run() used to rebind the mode argument, so the
    cross-check was skipped whenever dynesty was installed. Also checks that a missing
    dynesty file is filled in without rewriting the importance-sampling file."""
    import sys
    import types

    import straingauge.evaluate.nested as nested

    val = _script("validate_stage_a_reference")
    kw = {
        "phase4a_n": 40,
        "shard_size": 20,
        "snr_bins": (0.0, 1e6),
        "per_bin": 2,
        "flow_samples": 100,
        "schedule": ((200, 1),),
        "ess_floor": 1.0,
        "simulator_config": SIM_CONFIG,
    }
    out = setup["out"]
    val.run(setup["weights"], setup["bank"], out, dynesty_mode="off", **kw)
    sel = json.loads((out / "selection.json").read_text())["selection"]
    cross = [s["row"] for s in sel if s["cross_check"]]
    assert len(cross) == 1
    inj = out / f"inj_{cross[0]}.npz"
    stamp = inj.stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, "dynesty", types.ModuleType("dynesty"))
    monkeypatch.setattr(nested, "run_dynesty", _fake_run_dynesty)
    rep = val.run(setup["weights"], setup["bank"], out, dynesty_mode=mode, **kw)
    assert (out / f"dyn_{cross[0]}.npz").exists() is runs
    assert inj.stat().st_mtime_ns == stamp
    cc = rep["cross_check"]
    assert cc["dynesty_used"] is runs and cc["n"] == int(runs) and cc["n_expected"] == 1
    if runs:
        assert cc["reference_accepted"] in (True, False)
        d = rep["diagnostics"]["log_evidence"][0]
        assert d["dynesty"] == 1.0 and d["is_minus_dynesty"] == d["is"] - 1.0
        assert set(rep["diagnostics"]["flow_vs_dynesty"][str(cross[0])]) == set(val.NAMES)
    else:
        assert cc["reference_accepted"] is None
