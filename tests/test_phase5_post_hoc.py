# ruff: noqa: E501
"""Phase 5 post hoc breakdown (scripts/phase5_post_hoc.py) on a synthetic fixture."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ph", ROOT / "scripts" / "phase5_post_hoc.py")
ph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ph)
TH = {"S_A": 1.0, "S_B": 1.0, "S_C": 9.0}
B = 4096.0


def _write(run, arm, gps, s_a, s_b, start=None, det=None):
    n = len(gps)
    theta = np.zeros((n, 5))
    med = np.full((n, 5), 2.0)
    std = np.ones((n, 5))
    flagged = np.asarray(s_a) > TH["S_A"]
    gmed = np.where(flagged[:, None], 1.0, np.nan) * np.ones((n, 5))
    rows = np.arange(55000, 55000 + n)
    (run / "scores").mkdir(parents=True, exist_ok=True)
    (run / "datums").mkdir(parents=True, exist_ok=True)
    np.savez(run / "scores" / f"{arm}_55000.npz", row=rows, s_a=np.asarray(s_a, float), s_b=np.asarray(s_b, float),
             s_a_start=np.full(n, 1.0) if start is None else np.asarray(start, float),
             s_a_detector=np.zeros(n, int) if det is None else np.asarray(det, int),
             theta=theta, ungated_median=med, ungated_std=std, gated_median=gmed, gated_std=std)  # fmt: skip
    np.savez(run / "datums" / f"{arm}_55000.npz", row=rows, target_gps=np.asarray(gps, float))


def fixture(tmp_path):
    run = tmp_path / "phase5"
    # R1: bin 10 all flagged (bad), bin 11 none (clean), bin 12 two of four (mixed), bin 13 two windows
    r1_gps = (
        [10 * B + k for k in range(5)]
        + [11 * B + k for k in range(5)]
        + [12 * B + k for k in range(4)]
        + [13 * B, 13 * B + 1]
    )
    r1_sa = [2.0] * 5 + [0.0] * 5 + [2.0, 2.0, 0.0, 0.0] + [2.0, 0.0]
    _write(run, "R1", r1_gps, r1_sa, [0.0] * 16, start=[0.2] * 5 + [1.0] * 11)
    _write(run, "R0", [np.nan] * 4, [0.0, 0.0, 0.0, 2.0], [0.0] * 4)
    # R2-blip: two in the bad bin, two in the clean bin (unflagged), one in a bin with no R1
    _write(
        run,
        "R2-blip",
        [10 * B + 9, 10 * B + 8, 11 * B + 9, 11 * B + 8, 20 * B],
        [2.0, 2.0, 0.0, 0.0, 2.0],
        [2.0, 0, 0, 0, 0],
        det=[1, 0, 0, 0, 1],
    )
    _write(run, "R2-scatter", [11 * B + 7, 12 * B + 7], [0.0, 0.0], [2.0, 2.0])
    summary = {"arms": {}}
    for a in ph.ARMS:
        sc = ph.load_arm(run, "scores", a)
        summary["arms"][a] = {"tpr_S_A": float(np.mean(sc["s_a"] > 1.0)), "tpr_S_B": float(np.mean(sc["s_b"] > 1.0)),
                              "ungated": {"median_abs_bias": {"chirp_mass": 2.0}}}  # fmt: skip
    return run, summary


def test_bins_statuses_and_groups(tmp_path):
    run, summary = fixture(tmp_path)
    res = ph.analyse(run, TH, summary)
    assert res["bins_by_status"] == {"clean": 1, "mixed": 1, "bad": 1, "R1_n<4": 1}
    blip = res["arms"]["R2-blip"]
    assert blip["bad"]["n"] == 2 and blip["bad"]["flag_rate_S_A"] == 1.0
    assert blip["clean"]["n"] == 2 and math.isnan(
        blip["clean"]["mc_bias_median_gated"]
    )  # no gated rows
    assert blip["no_R1"]["n"] == 1
    assert (
        blip["bad"]["mc_bias_median_ungated"] == 2.0 and blip["bad"]["mc_bias_median_gated"] == 1.0
    )
    assert set(res["arms"]["R0"]) == {"all", "no_gps"}
    r1 = res["arms"]["R1"]
    assert r1["bad"]["edge_share_all"] == 1.0 and r1["clean"]["edge_share_all"] == 0.0
    assert r1["R1_n<4"]["n"] == 2
    assert res["s_a_detector"]["R2-blip"] == {
        "all": {"0": 3, "1": 2},
        "S_A_flagged": {"0": 1, "1": 2},
    }
    p = res["permutation"]
    assert p["n_bins"] == 3 and p["n_rows"] == 14 and 0.0 <= p["p"] <= 1.0
    assert (
        ph.permutation(np.array([1.0] * 4 + [2.0] * 4), np.array([1, 1, 1, 1, 0, 0, 0, 0]))["p"]
        < 0.05
    )


def test_guards(tmp_path):
    run, summary = fixture(tmp_path)
    bad = {"arms": {**summary["arms"], "R1": {**summary["arms"]["R1"], "tpr_S_A": 0.4}}}
    with pytest.raises(ph.GuardError, match="flag rates"):
        ph.analyse(run, TH, bad)
    bad2 = {
        "arms": {
            **summary["arms"],
            "R0": {**summary["arms"]["R0"], "ungated": {"median_abs_bias": {"chirp_mass": 2.5}}},
        }
    }
    with pytest.raises(ph.GuardError, match="bias"):
        ph.analyse(run, TH, bad2)
    (run / "datums" / "R1_55000.npz").unlink()
    with pytest.raises(ph.GuardError, match="same rows"):
        ph.analyse(run, TH, summary)


def test_render_markers(tmp_path):
    run, summary = fixture(tmp_path)
    res = ph.analyse(run, TH, summary)
    bp = tmp_path / "bp.md"
    bp.write_text(f"x\n{ph.BEGIN}\nold\n{ph.END}\ny\n")
    ph.write_render(ph.render(res), bp)
    t = bp.read_text()
    assert (
        t.count(ph.BEGIN) == 1 and "old" not in t and "| R2-blip | bad | 2 |" in t and "— (0)" in t
    )
    nomark = tmp_path / "none.md"
    nomark.write_text("no markers")
    with pytest.raises(ph.GuardError, match="markers"):
        ph.write_render("z", nomark)


def test_perm_text():
    assert (
        ph.perm_text({"p": 0.0, "n_shuffles": 2000})
        == "none of 2000 shuffles reached the observed value"
    )
    assert ph.perm_text({"p": 0.25, "n_shuffles": 2000}) == "p = 0.25 over 2000 shuffles"
