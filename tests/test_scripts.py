"""Tests for helper scripts that do not need downloaded data."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from straingauge.data import load_config

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def card():
    stage = _load_script("stage_kaggle_bank")
    cfg = load_config(ROOT / "configs" / "phase2.yaml")
    stats = {"median": 1e-10, "p99": 1e-9, "max": 1e-8}
    names = ("reference_H1", "reference_L1", "compare_H1", "compare_L1")
    report = {
        "rank": 55,
        "test": {k: {"plain": stats} for k in names},
        "test_rank_100": {k: stats for k in names},
    }
    man = {
        "n": 500000,
        "shards": [f"shard_{i:05d}.h5" for i in range(50)],
        "shard_size": 10000,
        "seed": 20261209,
        "rank_stored": 100,
        "default_rank": 100,
        "min_rank_meeting_targets": 55,
        "svd_index_ranges": {
            "train": [0, 50000],
            "validation": [50000, 55000],
            "test": [55000, 65000],
        },
        "frequency_grid": {"n_bins": 1969},
        "config_sha256": "0" * 64,
        "versions": {
            "python": "3.12",
            "numpy": "2",
            "pycbc": "2",
            "lalsuite": "8",
            "h5py": "3",
            "straingauge": "0.1.0",
        },
    }
    return stage.dataset_card(man, report, cfg)


def test_dataset_card_contents(card):
    for needle in (
        "500,000",
        "IMRPhenomD",
        "1,969 bins",
        "complex64",
        "h_x = -i h+",
        "coalescence at t = 0",
        "exp(+2 i phi_c)",
        "0-49,999",
        "50,000-54,999",
        "55,000-64,999",
        "Default rank 100",
        "55",
        "load_compressed_bank",
        'd = "/kaggle/input/datasets/rajitagrawall/straingauge-bbh-waveform-bank-svd-compressed"',
        'SVDBasis.load(f"{d}/svd/basis.npz")',
        "load_compressed_bank(d, basis",
        "numpy",
        "PyCBC",
        "LALSuite",
        "CC BY 4.0",
        "GWOSC",
        "https://github.com/Arrkkkk/StrainGauge",
    ):
        assert needle in card, needle


def test_dataset_card_has_no_generation_notes(card):
    assert not re.search(r"generated with|ai-generated", card, re.I)
