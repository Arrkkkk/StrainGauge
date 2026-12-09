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
        "dynesty": "off",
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
