"""Paper numbers renderer (scripts/render_paper_numbers.py)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rpn", ROOT / "scripts" / "render_paper_numbers.py")
rpn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpn)


def _mc(x):
    return {"median_abs_bias": {"chirp_mass": x}}


def _arm(ung, gat, rows):
    return {"ungated": _mc(ung), "m2": {"gated_rows": rows, "gated": _mc(gat)}}


SOURCES = {
    "summary": {
        "tests": {
            "E1": {"rate": 0.4964, "p0": 0.05, "p": 1.0},
            "E2": {"k": 7, "n": 7, "p": 3.3265e-111},
            "E3": {"k": 9, "n": 10, "rate": 0.9814, "p": 6.5866e-262},
            "E4": {"median_u": -0.11749, "W": 19521.0, "p": 1.2494e-12},
        },
        "arms": {
            "R0": _arm(0.65606, 1.0, 1),
            "R1": {**_arm(0.66114, 1.0, 1), "n": 1000},
            "R2-blip": _arm(2.36605, 0.86149, 7),
            "R2-scatter": _arm(1.29349, 1.23399, 9),
        },
    },
    "post_hoc": {
        "bins_by_status": {"clean": 5, "mixed": 2, "bad": 4, "R1_n<4": 3},
        "arms": {"R2-blip": {"clean": {"n": 3}}, "R2-scatter": {"clean": {"n": 4}}},
    },
    # The O3b and thresholds sources are the committed files; the pre-existing assertions
    # below were written from their values.
    "o3b": json.loads((ROOT / "docs" / "results" / "phase6" / "summary_o3b.json").read_text()),
    "thresholds": json.loads((ROOT / "docs/results/phase4d/thresholds.json").read_text()),
    "sim": json.loads((ROOT / "docs/results/phase4d/summary.json").read_text()),
    "calib": json.loads((ROOT / "docs/results/phase4d/calibration_summary.json").read_text()),
    "constants": json.loads((ROOT / "docs/results/phase4d/constants.json").read_text()),
    "posthoc_o3a": json.loads(
        (ROOT / "docs" / "results" / "phase6" / "posthoc_o3a.json").read_text()
    ),
}  # fmt: skip


def test_render_values_and_rounding():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    assert set(lines) == {m[0] for m in rpn.MACROS}
    assert lines["EoneRate"].startswith(r"\newcommand{\EoneRate}{0.496} % summary: tests.E1.rate")
    assert r"{\EoneLimit}{0.05}" in lines["EoneLimit"]
    assert r"{\EfourMedianU}{-0.117}" in lines["EfourMedianU"]
    assert r"{\EfourW}{19521}" in lines["EfourW"]
    assert r"{\EfourP}{\ensuremath{1.2\times 10^{-12}}}" in lines["EfourP"]
    assert r"{\BlipBiasUngated}{2.37}" in lines["BlipBiasUngated"]
    assert r"{\BlipBiasGated}{0.861}" in lines["BlipBiasGated"]
    assert r"{\BinsFewRone}{3} % post_hoc: bins_by_status.R1_n<4" in lines["BinsFewRone"]


def test_macro_names_are_letters_only():
    assert all(name.isalpha() and name.isascii() for name, *_ in rpn.MACROS)


def test_missing_key_fails():
    bad = copy.deepcopy(SOURCES)
    del bad["summary"]["arms"]["R2-blip"]["m2"]["gated_rows"]
    with pytest.raises(KeyError, match=r"summary.json has no key arms.R2-blip.m2.gated_rows"):
        rpn.render(bad)


def test_non_integer_count_fails():
    bad = copy.deepcopy(SOURCES)
    bad["post_hoc"]["bins_by_status"]["clean"] = 5.5
    with pytest.raises(ValueError, match="not an integer"):
        rpn.render(bad)


def test_committed_numbers_tex_is_current(tmp_path):
    out = tmp_path / "numbers.tex"
    assert rpn.main(["--out", str(out)]) == 0
    assert out.read_text() == (ROOT / "paper" / "numbers.tex").read_text()


def test_main_reads_given_files(tmp_path):
    s, p, out = tmp_path / "s.json", tmp_path / "p.json", tmp_path / "n.tex"
    s.write_text(json.dumps(SOURCES["summary"]))
    p.write_text(json.dumps(SOURCES["post_hoc"]))
    rpn.main(["--summary", str(s), "--post-hoc", str(p), "--out", str(out)])
    assert out.read_text() == rpn.render(SOURCES)


def test_o3b_macros():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    want = {"OthreeFoneK": "695", "OthreeFoneN": "1000", "OthreeFoneRate": "0.695",
            "OthreeFtwoBins": "125", "OthreeFtwoRows": "932", "OthreeFtwoShuffles": "2000",
            "OthreeFthreeK": "148", "OthreeFthreeN": "148", "OthreeFfourN": "0",
            "OthreeFfiveN": "458", "OthreeFfiveMedianU": "-0.078",
            "OthreeFfiveP": r"\ensuremath{2.7\times 10^{-7}}",
            "OthreeRoneCleanSA": "0.0055", "OthreeRoneCleanSB": "0.385",
            "OthreeScatterLineRows": "507"}  # fmt: skip
    for k, v in want.items():
        assert f"{{\\{k}}}{{{v}}}" in lines[k], lines[k]


def test_p_underflow_renders_as_bound():
    assert rpn.fmt(0.0, "p") == r"\ensuremath{<10^{-300}}"
    assert rpn.fmt(1.2494e-12, "p") == rpn.fmt(1.2494e-12, "sci2")
    lines = rpn.render(SOURCES)
    assert r"\newcommand{\OthreeFoneP}{\ensuremath{<10^{-300}}}" in lines


def test_permutation_p_floor_and_otherwise():
    f2 = {"n_shuffles": 2000, "n_shuffles_ge_observed": 0, "p": 1 / 2001}
    assert rpn.fmt(f2, "perm") == "1/2001"
    assert r"\newcommand{\OthreeFtwoP}{1/2001}" in rpn.render(SOURCES)
    f2 = {"n_shuffles": 2000, "n_shuffles_ge_observed": 7, "p": 8 / 2001}
    assert rpn.fmt(f2, "perm") == rpn.fmt(8 / 2001, "sci2")


def test_posthoc_o3a_macros():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    want = {"EoneLo": "0.465", "EoneHi": "0.527", "EthreeLo": "0.971", "EthreeHi": "0.988",
            "BlipCleanSALo": "0.971", "BlipCleanSAHi": "1.000",
            "ScatterCleanSBLo": "0.934", "ScatterCleanSBHi": "0.981",
            "RoneBiasLo": "0.615", "RoneBiasHi": "0.727",
            "BlipBiasUngatedLo": "2.00", "BlipBiasUngatedHi": "2.84",
            "BlipBiasGatedLo": "0.778", "BlipBiasGatedHi": "1.00",
            "ScatterBiasUngatedLo": "1.20", "ScatterBiasUngatedHi": "1.38",
            "ScatterBiasGatedLo": "1.14", "ScatterBiasGatedHi": "1.34",
            "GridBlipCleanSAMin": "1.000", "GridBlipCleanSAMax": "1.000",
            "GridScatterCleanSBMin": "0.964", "GridScatterCleanSBMax": "0.983"}  # fmt: skip
    for k, v in want.items():
        assert f"{{\\{k}}}{{{v}}}" in lines[k], lines[k]


def test_g2_and_list_aggregates():
    assert rpn.fmt(0.005540166, "g2") == "0.0055"
    assert rpn.fmt([0.3, 0.1, 0.2], "min:f3") == "0.100"
    assert rpn.fmt([0.3, 0.1, 0.2], "max:f3") == "0.300"
    grid = {"g": [{"a": {"x": 0.5}}, {"a": {"x": 0.7}}]}
    assert rpn.lookup(grid, ("g", "*", "a", "x"), "s") == [0.5, 0.7]
    with pytest.raises(KeyError):
        rpn.lookup(grid, ("g", "*", "a", "y"), "s")


def test_bias_macros_keep_three_significant_figures():
    assert rpn.fmt(2.0029, "s3") == "2.00" and rpn.fmt(1.0006, "s3") == "1.00"
    assert rpn.fmt(0.86128, "s3") == "0.861" and rpn.fmt(123.4, "s3") == "123"
    assert all(m[3] == "s3" for m in rpn.MACROS if "Bias" in m[0])
    assert all(m[3] != "s3" for m in rpn.MACROS if "Bias" not in m[0])


def test_draft1_macros():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    want = {"EoneP": "1", "EtwoP": r"\ensuremath{3.3\times 10^{-111}}",
            "EthreeP": r"\ensuremath{6.6\times 10^{-262}}", "EthreeRate": "0.981", "RoneN": "1000",
            "ThreshSA": "6.62", "ThreshSB": "0.879", "ThreshSC": "6.54", "CalibRows": "3709",
            "AlphaOthreeA": "0.0125", "AlphaOthreeB": "0.01",
            "OthreeFtwoVar": "0.199", "OthreeFthreeP": r"\ensuremath{2.8\times 10^{-45}}",
            "OthreeFfiveW": "38350", "OthreeRzeroN": "1000", "OthreeRoneN": "1000",
            "OthreeBlipN": "460", "OthreeScatterN": "1000", "OthreeBinsClean": "49",
            "OthreeBinsMixed": "33", "OthreeBinsBad": "43", "OthreeBinsFewRone": "28",
            "OthreeRoneLineFrac": "0.225", "OthreeBlipLineFrac": "0.222",
            "OthreeBlipBiasUngated": "2.10", "OthreeBlipBiasGated": "0.789",
            "OthreeRzeroBiasGated": "0.450"}  # fmt: skip
    for k, v in want.items():
        assert f"{{\\{k}}}{{{v}}}" in lines[k], lines[k]


def test_alpha_constants_match_blueprint():
    text = (ROOT / "docs" / "BLUEPRINT.md").read_text()
    assert "α = 0.05/4 = 0.0125" in text and "α = 0.05/5 = 0.01 " in text
    assert rpn.CONSTANTS == {"alpha_o3a": 0.05 / 4, "alpha_o3b": 0.05 / 5}


def test_draft2_macros():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    # O3b values are the committed file; the O3a R1 gated values come from the fixture.
    want = {"OthreeRoneCleanBiasUngated": "0.595", "OthreeRoneGatedRows": "420",
            "RoneBiasGated": "1.00", "RoneGatedRows": "1"}  # fmt: skip
    for k, v in want.items():
        assert f"{{\\{k}}}{{{v}}}" in lines[k], lines[k]


def test_simulation_and_constant_macros():
    lines = {ln.split("}{")[0][13:]: ln for ln in rpn.render(SOURCES).splitlines()[1:]}
    want = {"SimDoneK": "998", "SimDoneN": "1000", "SimDtwoMedianU": "-0.177", "SimDtwoW": "169735",
            "SimDthreeK": "24", "SimDthreeN": "1291", "SimDthreeRate": "0.019",
            "SimDthreeP": "0.00697", "SimAlpha": "0.0167", "SimCalibUnionFPR": "0.00971",
            "SimIdentitySA": r"\ensuremath{1.9\times 10^{-5}}",
            "FilterLengthS": "0.0542", "WindowFactor": "0.937", "TimeScale": "179"}  # fmt: skip
    for k, v in want.items():
        assert f"{{\\{k}}}{{{v}}}" in lines[k], lines[k]


def test_grid_blip_sentence_needs_equal_min_max():
    """main.tex says the clean R2-blip S_A rate "is \\GridBlipCleanSAMin{} in every cell";
    that wording is only valid while the min and max over the grid agree."""
    tex = (ROOT / "paper" / "main.tex").read_text()
    if r"is \GridBlipCleanSAMin{} in every cell" not in tex:
        return
    import json

    posthoc = json.loads((ROOT / "docs/results/phase6/posthoc_o3a.json").read_text())
    grid = posthoc["sensitivity_grid"]
    rates = [c["arms"]["R2-blip"]["clean"]["flag_rate_S_A"] for c in grid]
    assert format(min(rates), ".3f") == format(max(rates), ".3f")
