"""Run configurations: the O3a configuration reproduces the Phase 5 constants exactly
(BLUEPRINT 14.10), and the O3b configuration changes only data and seed (14.12 (c))."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from straingauge.real import datum, select
from straingauge.real.config import PHASE5_O3A, load_run_config

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = _script("phase5_run")
fetch = _script("phase5_fetch")


def test_o3a_config_is_exactly_phase5():
    cfg = load_run_config(ROOT / "configs" / "phase5_o3a.yaml")
    assert cfg == PHASE5_O3A
    assert cfg.base_seed == 20261701 == select.BASE_SEED == datum.BASE_SEED == run.BASE_SEED
    assert cfg.catalog_files == fetch.FILES == run.CATALOG_FILES == ("H1_O3a.csv", "L1_O3a.csv")
    assert cfg.gps == fetch.O3A
    assert (cfg.out, cfg.inputs) == ("phase5", "phase5_inputs")
    # the runner without --config uses exactly these values
    assert run.run_config(None) == PHASE5_O3A


def test_caps_and_stops_are_not_configurable():
    caps = (select.A20_BLIP_BLOCKS, select.A20_SCATTER_MIN_ROWS, select.A20_SCATTER_MAX_BLOCKS)
    assert caps == (150, 1100, 60)
    assert (select.A20_UNION_CAP, select.N_MIN, run.N_MIN) == (220, 300, 300)
    import yaml

    from straingauge.real.config import KEYS

    for name in ("phase5_o3a.yaml", "phase6_o3b.yaml"):
        assert set(yaml.safe_load((ROOT / "configs" / name).read_text())) == set(KEYS)
    assert not any("cap" in k or "min" in k or "block" in k for k in KEYS)


def test_o3b_config_values():
    cfg = load_run_config(ROOT / "configs" / "phase6_o3b.yaml")
    assert cfg.base_seed == 20261801
    assert cfg.catalog_files == ("H1_O3b.csv", "L1_O3b.csv")
    assert cfg.gwosc_dataset == "O3b_4KHZ_R1"
    assert cfg.gps == (1256655618, 1269363618)
    assert cfg.zenodo_record == PHASE5_O3A.zenodo_record == 5649212
    assert cfg.out == "phase6"


def test_unknown_or_missing_keys_refused(tmp_path):
    text = (ROOT / "configs" / "phase6_o3b.yaml").read_text()
    (tmp_path / "x.yaml").write_text(text + "n_min: 200\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_run_config(tmp_path / "x.yaml")
    (tmp_path / "y.yaml").write_text(text.replace("base_seed: 20261801\n", ""))
    with pytest.raises(ValueError, match="missing keys"):
        load_run_config(tmp_path / "y.yaml")


def test_default_seed_paths_unchanged():
    """Explicit Phase 5 seed == the old default call, for every seeded function."""
    peaks = np.linspace(0, 100, 37)
    assert np.array_equal(select.permute(peaks, 1), select.permute(peaks, 1, 20261701))
    assert not np.array_equal(select.permute(peaks, 1), select.permute(peaks, 1, 20261801))
    assert run.flow_seed(55000) == run.flow_seed(55000, 20261701) != run.flow_seed(55000, 20261801)
    blocks, dq = [0.0, 4096.0], {"H1": [[0.0, 8192.0]], "L1": [[0.0, 8192.0]]}
    nan = {"H1": [], "L1": []}
    a = select.draw_r1(blocks, np.array([50.0]), dq, nan, np.array([]), 20)
    b = select.draw_r1(blocks, np.array([50.0]), dq, nan, np.array([]), 20, 20261701)
    c = select.draw_r1(blocks, np.array([50.0]), dq, nan, np.array([]), 20, 20261801)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    assert not np.array_equal(a[0], c[0])
