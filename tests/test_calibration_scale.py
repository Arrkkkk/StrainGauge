"""End-to-end Phase 4a smoke test: calibrate (with shard resume) then summarise.

Uses a tiny untrained model exported to the release format and a synthetic compressed
bank holding only rows 55,000-55,040 of the held-out test range, so it needs no GPU, no
real weights and no downloaded data.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")
pytest.importorskip("matplotlib")

from conftest import T_TRIGGER, analytic_psd  # noqa: E402
from test_train import SMALL_MODEL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM_CONFIG = ROOT / "configs" / "phase2.yaml"
BASIS_SHA = "f" * 64


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def setup(tmp_path):
    import h5py

    from straingauge.data import load_config
    from straingauge.evaluate.injections import fresh_intrinsics
    from straingauge.models.export import export_payload, save_export
    from straingauge.models.flow import PosteriorModel
    from straingauge.sim.waveforms import band_frequencies
    from straingauge.train import config_sha256, parameter_bounds

    sim_cfg = load_config(SIM_CONFIG)
    s, w = sim_cfg["segment"], sim_cfg["waveform"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    freqs = np.arange(0, 2049, 0.25)
    psd_path = tmp_path / "psd.npz"
    np.savez(psd_path, freqs=freqs, H1=analytic_psd(freqs), L1=1.2 * analytic_psd(freqs))

    bank = tmp_path / "bank"
    bank.mkdir()
    size = 1000
    shards = [f"shard_{k:05d}.h5" for k in range(65)]
    (bank / "manifest.json").write_text(
        json.dumps(
            {
                "n": 65 * size,
                "shard_size": size,
                "shards": shards,
                "rank_stored": 2,
                "default_rank": 2,
                "basis_sha256": BASIS_SHA,
            }
        )
    )
    params = np.zeros((size, 4))
    params[:40] = fresh_intrinsics(sim_cfg, 40, 5)
    with h5py.File(bank / shards[55], "w") as f:
        f["params"] = params
        f["coeffs"] = np.zeros((size, 2), dtype=np.complex64)
        f["norms"] = np.ones(size)

    cfg = {
        "simulator_config": str(SIM_CONFIG),
        "reference_psd": str(psd_path),
        "detectors": ["H1", "L1"],
        "t_trigger": T_TRIGGER,
        "splits": {"svd_test": [55000, 65000]},
        "model": SMALL_MODEL,
    }
    torch.manual_seed(0)
    model = PosteriorModel(parameter_bounds(sim_cfg), 2, len(band), **SMALL_MODEL)
    ck = {
        "model": model.state_dict(),
        "standardisation": {"mean": model.params.mean, "std": model.params.std},
        "meta": {
            "config_sha256": config_sha256(cfg, sim_cfg),
            "bank_manifest_sha256": "e" * 64,
            "basis_sha256": BASIS_SHA,
        },
        "history": [],
        "step": 0,
        "best": float("inf"),
    }
    weights = tmp_path / "weights.pt"
    payload = export_payload(ck, cfg, parameter_bounds(sim_cfg), 2, len(band), "0" * 40)
    save_export(payload, weights)
    return {"weights": weights, "bank": bank, "out": tmp_path / "phase4a"}


def test_calibrate_resume_and_summarise(setup):
    cal = _script("calibrate_stage_a")
    kw = {"n": 40, "shard_size": 20, "n_samples": 200, "simulator_config": SIM_CONFIG}
    first = cal.run(setup["weights"], setup["bank"], setup["out"], **kw)
    assert first == {"written": ["shard_0000.npz", "shard_0001.npz"], "skipped": []}
    stamp = (setup["out"] / "shard_0000.npz").stat().st_mtime_ns
    second = cal.run(setup["weights"], setup["bank"], setup["out"], **kw)
    assert second == {"written": [], "skipped": ["shard_0000.npz", "shard_0001.npz"]}
    assert (setup["out"] / "shard_0000.npz").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="different run"):
        cal.run(setup["weights"], setup["bank"], setup["out"], **{**kw, "seed": 1})

    sh = np.load(setup["out"] / "shard_0001.npz")
    assert sh["rows"].tolist() == list(range(55020, 55040))
    assert max(sh[k].ndim for k in sh.files) <= 2  # no raw samples [n, L, P]
    for route in ("direct", "full"):
        assert sh[f"{route}_ranks"].shape == (20, 5)
        assert sh[f"{route}_ranks"].max() <= 200
        assert np.all((sh[f"{route}_tarp"] >= 0) & (sh[f"{route}_tarp"] <= 1))
    # paired routes share the truths; the noise differs
    assert not np.array_equal(sh["direct_post_mean"], sh["full_post_mean"])

    summ = _script("summarise_calibration")
    meta, routes = summ.load_shards(setup["out"])
    assert len(routes["direct"]["snr"]) == 40
    rep = summ.summarise(meta, routes, n_sim=500)
    paths = summ.write_outputs(rep, setup["out"])
    assert [p.name for p in paths] == ["report.json", *summ.FIGURES]
    assert all(p.stat().st_size > 0 for p in paths)
    out = json.loads((setup["out"] / "report.json").read_text())
    assert set(out["routes"]) == {"direct", "full"}
    assert out["routes"]["direct"]["overall"]["n"] == 40
    assert len(out["routes"]["full"]["by_precision_quintile"]) == 5
    assert len(out["routes"]["full"]["by_true_snr_diagnostic"]) == 5
    assert len(out["full_minus_direct"]["by_true_snr_diagnostic"]) == 5
    assert "diagnostic" in summ.headline(rep)
    assert "direct" in summ.headline(rep)


def test_replay_rebuilds_calibration_shards(setup):
    from straingauge.data import load_config
    from straingauge.evaluate.injections import replay_shard

    cal = _script("calibrate_stage_a")
    kw = {"n": 30, "shard_size": 20, "n_samples": 50, "simulator_config": SIM_CONFIG}
    cal.run(setup["weights"], setup["bank"], setup["out"], **kw)
    ref = np.load(setup["bank"].parent / "psd.npz")
    for k, rows in ((0, 20), (1, 10)):
        rep = replay_shard(
            load_config(SIM_CONFIG),
            ref["freqs"],
            {d: ref[d] for d in ("H1", "L1")},
            ("H1", "L1"),
            T_TRIGGER,
            setup["bank"],
            seed=20261401,
            shard=k,
            shard_size=20,
            n=30,
            first_row=55000,
        )
        sh = np.load(setup["out"] / f"shard_{k:04d}.npz")
        assert len(rep["rows"]) == rows
        for key in ("rows", "theta", "snr", "sky"):
            np.testing.assert_array_equal(rep[key], sh[key])
