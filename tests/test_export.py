"""Weights-only export of a trained stage-A model (scripts/export_model.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from test_train import INIT_CFG, SMALL_MODEL, TRAIN_CFG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "export_model", ROOT / "scripts" / "export_model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_reloads_same_model_without_optimiser(stage_a_setup, tmp_path):
    from straingauge.data import load_config
    from straingauge.models.export import load_export
    from straingauge.models.flow import PosteriorModel
    from straingauge.train import Trainer, config_sha256, evaluate_nll, parameter_bounds

    st = stage_a_setup
    sim_path = ROOT / "configs" / "phase2.yaml"
    cfg = {
        "simulator_config": str(sim_path),
        "detectors": ["H1", "L1"],
        "model": SMALL_MODEL,
        "training": TRAIN_CFG,
    }
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    cfg = load_config(cfg_path)
    meta = {
        "config_sha256": config_sha256(cfg, load_config(sim_path)),
        "bank_manifest_sha256": "b" * 64,
        "basis_sha256": "c" * 64,
    }
    torch.manual_seed(0)
    model = PosteriorModel(parameter_bounds(st["cfg"]), 2, len(st["band"]), **SMALL_MODEL)
    sim_train, sim_val = st["make"](rows=slice(0, 9)), st["make"](rows=slice(9, 12))
    trainer = Trainer(TRAIN_CFG, model, sim_train, sim_val, tmp_path / "ck", meta)
    trainer.initialise(INIT_CFG)
    trainer.run(max_steps=8)

    script = _script()
    out = tmp_path / "weights.pt"
    info = script.export(tmp_path / "ck" / "best.pt", cfg_path, out, "0" * 40)
    assert info["bytes"] == out.stat().st_size and len(info["sha256"]) == 64

    raw = torch.load(out, weights_only=True)  # plain tensors and containers only
    assert not {"optimizer", "scheduler", "scaler", "generator", "torch_rng"} & set(raw)
    assert raw["config_sha256"] == meta["config_sha256"]
    assert raw["bank_basis_sha256"] == "c" * 64 and raw["git_commit"] == "0" * 40

    best = torch.load(tmp_path / "ck" / "best.pt", weights_only=False)
    trainer.model.load_state_dict(best["model"])
    reloaded, payload = load_export(out)
    assert torch.equal(payload["embedding_basis"], best["model"]["embedding.projection.weight"])
    assert torch.equal(payload["standardisation"]["std"], best["standardisation"]["std"])
    a = evaluate_nll(trainer.model, sim_val, 3, 5, 3, TRAIN_CFG["snr_bins"])
    b = evaluate_nll(reloaded, sim_val, 3, 5, 3, TRAIN_CFG["snr_bins"])
    assert a["nll"] == b["nll"]  # same weights, same seed: identical


def test_export_refuses_other_config(stage_a_setup, tmp_path):
    from straingauge.models.flow import PosteriorModel
    from straingauge.train import Trainer, parameter_bounds

    st = stage_a_setup
    model = PosteriorModel(parameter_bounds(st["cfg"]), 2, len(st["band"]), **SMALL_MODEL)
    meta = {"config_sha256": "a" * 64, "bank_manifest_sha256": "b" * 64, "basis_sha256": "c"}
    sim = st["make"](rows=slice(0, 3))
    Trainer(TRAIN_CFG, model, sim, sim, tmp_path, meta).save("best.pt")
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {"simulator_config": str(ROOT / "configs" / "phase2.yaml"), "model": SMALL_MODEL}
        )
    )
    with pytest.raises(ValueError, match="hashes to"):
        _script().export(tmp_path / "best.pt", cfg_path, tmp_path / "w.pt", "x")
