"""Tests for the training loop: split guard, exact resume, checkpoints (BLUEPRINT.md 10)."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

SMALL_MODEL = {
    "embedding": {"rank": 6, "width": 32, "blocks": 2, "out_features": 8},
    "flow": {"transforms": 2, "bins": 8, "hidden": [32, 32]},
}
TRAIN_CFG = {
    "batch_size": 16,
    "steps": 40,
    "steps_per_epoch": 4,
    "val_every": 4,
    "val_size": 6,
    "val_batch": 3,
    "log_every": 2,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "warmup_fraction": 0.1,
    "grad_clip": 1.0,
    "seed": 11,
    "val_seed": 12,
    "checkpoint_minutes": 1000,
    "session_hours": 10,
    "session_margin_minutes": 0,
    "snr_bins": [0, 8, 12, 20, 40, 1e9],
}
INIT_CFG = {
    "seed": 13,
    "n_standardisation": 2000,
    "spline_bound": 5.0,
    "n_basis": 9,
    "basis_batch": 9,
}
META = {"config_sha256": "a" * 64, "bank_manifest_sha256": "b" * 64, "basis_sha256": "c" * 64}


def test_split_guard():
    from straingauge.train import check_splits

    ok = {
        "train": [[0, 55000], [65000, 480000]],
        "validation": [[480000, 500000]],
        "svd_test": [55000, 65000],
    }
    check_splits(ok)
    for bad in (
        {**ok, "train": [[0, 56000]]},  # touches the SVD test range
        {**ok, "validation": [[60000, 61000]]},
        {**ok, "validation": [[479000, 500000]]},  # overlaps train
    ):
        with pytest.raises(ValueError):
            check_splits(bad)


def _trainer(st, tmp_path, cfg=TRAIN_CFG, seed=0):
    from straingauge.models.flow import PosteriorModel
    from straingauge.train import Trainer, parameter_bounds

    torch.manual_seed(seed)
    model = PosteriorModel(parameter_bounds(st["cfg"]), 2, len(st["band"]), **SMALL_MODEL)
    sim_train = st["make"](rows=slice(0, 9))
    sim_val = st["make"](rows=slice(9, 12))
    return Trainer(cfg, model, sim_train, sim_val, tmp_path, META)


def test_resume_gives_identical_next_step_loss(stage_a_setup, tmp_path):
    torch.use_deterministic_algorithms(True)
    try:
        a = _trainer(stage_a_setup, tmp_path)
        report = a.initialise(INIT_CFG)
        assert len(report["fraction_outside_bound"]) == 5
        first = [a.train_step()[0] for _ in range(3)]
        a.save("last.pt")
        cont = [a.train_step()[0] for _ in range(3)]
        b = _trainer(stage_a_setup, tmp_path, seed=99)  # different initial weights
        b.load(tmp_path / "last.pt")
        assert b.step == 3
        resumed = [b.train_step()[0] for _ in range(3)]
    finally:
        torch.use_deterministic_algorithms(False)
    assert all(map(lambda x: x == x, first))
    assert resumed == cont  # bit-identical continuation


def test_checkpoint_refuses_other_inputs(stage_a_setup, tmp_path):
    a = _trainer(stage_a_setup, tmp_path)
    a.save("last.pt")
    b = _trainer(stage_a_setup, tmp_path)
    b.meta = {**META, "bank_manifest_sha256": "d" * 64}
    with pytest.raises(ValueError, match="bank_manifest_sha256"):
        b.load(tmp_path / "last.pt")


def test_run_validates_checkpoints_and_stops_at_session_limit(stage_a_setup, tmp_path):
    a = _trainer(stage_a_setup, tmp_path)
    assert a.run(max_steps=8) == "max_steps"
    assert a.step == 8 and len(a.history) == 2  # validation at steps 4 and 8
    rec = a.history[-1]
    assert {"val_nll", "train_nll", "gap", "val_by_snr"} <= set(rec)
    assert rec["gap"] == pytest.approx(rec["train_nll"] - rec["val_nll"])
    assert sum(b["n"] for b in rec["val_by_snr"]) == 3  # 3 validation rows
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()
    # Validation is a fixed set: same model, same NLL.
    assert a.validate()["val_nll"] == rec["val_nll"]
    cfg = copy.deepcopy(TRAIN_CFG)
    cfg["session_hours"] = 0.0
    b = _trainer(stage_a_setup, tmp_path / "b", cfg=cfg)
    assert b.run() == "session_limit" and b.step == 1
    assert (tmp_path / "b" / "last.pt").exists()
