"""IS-efficiency script: rebuilds the runner's contaminated datum; tiny resumable run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from straingauge.robustness import design as D
from straingauge.robustness.paired import shared_z_samples

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "models" / "stage_a_weights.pt"
BANK = ROOT / "data" / "kaggle_bank"
PSD = BANK / "reference_psd" / "GW190521_074359.npz"
needs = pytest.mark.skipif(not (WEIGHTS.exists() and BANK.exists()), reason="needs local weights")
CELLS = ["scatter_H1_rho20_off+0.00_headline", "tilt_b+0.50_headline"]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    rc = _script("run_contamination")
    rc.main(
        [
            "--weights",
            str(WEIGHTS),
            "--bank",
            str(BANK),
            "--reference-psd",
            str(PSD),
            "--device",
            "cpu",
            "--n-limit",
            "2",
            "--samples",
            "20",
            "--cells",
            *CELLS,
            "--out",
            str(out),
        ]
    )
    return out


@needs
def test_cell_datum_matches_runner(runner_out):
    """Samples from the rebuilt datum (same flow seed) equal the runner's stored ones."""
    rc, ie = _script("run_contamination"), _script("contamination_is_efficiency")
    ctx = rc.Context(WEIGHTS, BANK, rc.SELECTION, str(BANK / "phase2.yaml"), str(PSD), "cpu")
    rec = rc.load_clean_records(runner_out / "clean" / "shard_0000.npz")
    sigma = rc._sigma(ctx)
    from straingauge.sim.waveforms import band_frequencies

    band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], ctx.sim_cfg["waveform"]["delta_f"])
    cells = {c.name: c for c in D.grid_cells()}
    for name in CELLS:
        with np.load(runner_out / "cells" / f"{name}.npz") as z:
            rows, stored = z["rows"], z["samples"]
        for i, r in enumerate(rows.tolist()):
            d = ie.cell_datum(ctx, cells[name], r, rec[r], sigma, band)
            smp = shared_z_samples(
                ctx.model, d[None], rec[r]["sky"][None], 20, [D.torch_seed(D.FLOW_CODE, r)], "cpu"
            )
            np.testing.assert_array_equal(smp[0].astype(np.float32), stored[i])


@needs
def test_is_efficiency_tiny_run_is_descriptive_and_resumable(runner_out, tmp_path):
    ie = _script("contamination_is_efficiency")
    kw = dict(
        simulator_config=str(BANK / "phase2.yaml"),
        reference_psd=str(PSD),
        n_rows=2,
        n_proposals=500,
        cells=[CELLS[1]],
    )
    res = ie.run(runner_out, WEIGHTS, BANK, tmp_path, **kw)
    assert res["written"] == [CELLS[1]] and "not a confirmatory test" in res["note"]
    with np.load(tmp_path / f"{CELLS[1]}.npz") as z:
        assert "not a confirmatory test" in str(z["note"])
        assert z["efficiency"].shape == (2,) and np.all(
            (z["efficiency"] > 0) & (z["efficiency"] <= 1)
        )
    assert "not a confirmatory test" in (tmp_path / "README.txt").read_text()
    assert ie.run(runner_out, WEIGHTS, BANK, tmp_path, **kw)["skipped"] == [CELLS[1]]


def test_is_efficiency_constants():
    ie = _script("contamination_is_efficiency")
    assert (ie.N_ROWS, ie.N_PROPOSALS, ie.PSI_POINTS) == (20, 100_000, 1)
