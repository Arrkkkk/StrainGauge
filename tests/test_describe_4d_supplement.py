"""Post hoc descriptive supplement (scripts/describe_4d_supplement.py): planted populations."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sup", ROOT / "scripts" / "describe_4d_supplement.py")
sup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sup)


def test_m2_populations_share_one_population():
    fl = np.array([True, True, False, False, False])
    ungated = np.array([4.0, -6.0, 1.0, -1.0, 3.0])
    gated = np.array([1.0, -2.0, np.nan, np.nan, np.nan])
    control = np.array([0.5, 0.1, np.nan, np.nan, np.nan])
    r = sup.m2_populations(ungated, gated, control, fl)
    assert r["gated_rows"] == 2 and r["n_rows"] == 5
    assert r["median_abs_shift_ungated_gated_rows"] == 5.0
    assert r["median_abs_shift_ungated_unflagged_rows"] == 1.0
    assert r["median_abs_shift_ungated_all_rows"] == 3.0
    assert r["median_abs_shift_gated_gated_rows"] == 1.5
    assert r["median_abs_control_cost_gated_rows"] == pytest.approx(0.3)
    none = sup.m2_populations(ungated, gated * np.nan, control, np.zeros(5, bool))
    assert none["gated_rows"] == 0 and none["median_abs_shift_gated_gated_rows"] is None


def test_few_gated_rows_and_snr():
    snr = {1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}
    r = sup.few_gated({"a": [2, 1], "b": [1, 2], "big": list(range(40))}, snr, few=30)
    assert set(r["cells"]) == {"a", "b"} and r["same_rows_in_all"]
    assert r["cells"]["a"]["snr"] == {"n": 2, "min": 10.0, "median": 15.0, "max": 20.0}
    r2 = sup.few_gated({"a": [1, 2], "b": [2, 3]}, snr)
    assert (
        not r2["same_rows_in_all"] and r2["rows_in_all"] == [2] and r2["rows_in_any"] == [1, 2, 3]
    )


def test_fpr_group_and_strata():
    scores = {"s_a": np.array([5.0, 0, 0, 5.0]), "s_b": np.array([0, 5.0, 0, 5.0]),
              "s_c": np.array([0, 0, 5.0, 0])}  # fmt: skip
    th = {"S_A": 1.0, "S_B": 1.0, "S_C": 1.0}
    snr = np.array([9.0, 20.0, 30.0, 50.0])
    g = sup.fpr_group(scores, th, snr, np.ones(4, bool))
    assert g["S_A"] == {"k": 2, "n": 4, "fpr": 0.5}
    assert g["union_S_A_or_S_B"]["k"] == 3 and g["S_C"]["k"] == 1
    m = sup.stratum_masks(snr)
    assert m["snr8-12"].tolist() == [True, False, False, False]
    assert m["snr25-40"].tolist() == [False, False, True, False]  # 50 is outside every stratum
    empty = sup.fpr_group(scores, th, snr, np.zeros(4, bool))
    assert empty["n"] == 0 and empty["S_A"]["fpr"] is None and empty["snr_quantiles"] is None


def test_v1_clean_flags():
    r = sup.clean_flags([7, 9], [9, 8, 7], np.array([3.0, 0.0, 0.5]), 1.0)
    assert r == {"7": {"flagged_clean": False, "s_a_over_threshold": 0.5},
                 "9": {"flagged_clean": True, "s_a_over_threshold": 3.0}}  # fmt: skip


def test_v2_exact_ci():
    r = sup.exact_ci(24, 2586)
    assert r["low"] < 24 / 2586 < r["high"]
    assert r["low"] == pytest.approx(0.00596, abs=1e-5) and r["high"] == pytest.approx(
        0.01378, abs=1e-5
    )
    assert sup.exact_ci(0, 200)["low"] == 0.0
