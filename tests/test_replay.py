"""Replay of Phase 4a injections from the shard seeds (real data; skipped without it)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "phase4a"
BANK = ROOT / "data" / "kaggle_bank"


@pytest.mark.skipif(
    not (SHARDS / "run.json").exists() or not (BANK / "manifest.json").exists(),
    reason="needs the Phase 4a shards and the local bank copy",
)
@pytest.mark.parametrize("shard", [0, 4, 9])
def test_replay_matches_phase4a_shards(shard):
    from straingauge.data import load_config
    from straingauge.evaluate.injections import replay_shard

    run = json.loads((SHARDS / "run.json").read_text())
    sim_cfg = load_config(BANK / "phase2.yaml")
    ref = np.load(BANK / "reference_psd" / "GW190521_074359.npz")
    rep = replay_shard(
        sim_cfg,
        ref["freqs"],
        {d: ref[d] for d in ("H1", "L1")},
        ("H1", "L1"),
        1242459857.4,
        BANK,
        seed=run["seed"],
        shard=shard,
        shard_size=run["shard_size"],
        n=run["n"],
        first_row=run["rows"][0],
    )
    sh = np.load(SHARDS / f"shard_{shard:04d}.npz")
    np.testing.assert_array_equal(rep["rows"], sh["rows"])
    # The shards were written on Kaggle; libm and reduction order differ between
    # platforms at the last few ulps (cos(arccos(.)), the SNR sum), so compare to 1e-12
    # relative. Bit equality on one machine is tested in test_calibration_scale.py.
    for key in ("theta", "snr", "sky"):
        np.testing.assert_allclose(rep[key], sh[key], rtol=1e-12, atol=0)
