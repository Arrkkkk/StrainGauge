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
            "E1": {"rate": 0.4964, "p0": 0.05},
            "E2": {"k": 7, "n": 7},
            "E3": {"k": 9, "n": 10},
            "E4": {"median_u": -0.11749, "W": 19521.0, "p": 1.2494e-12},
        },
        "arms": {
            "R0": _arm(0.65606, 1.0, 1),
            "R1": _arm(0.66114, 1.0, 1),
            "R2-blip": _arm(2.36605, 0.86149, 7),
            "R2-scatter": _arm(1.29349, 1.23399, 9),
        },
    },
    "post_hoc": {
        "bins_by_status": {"clean": 5, "mixed": 2, "bad": 4, "R1_n<4": 3},
        "arms": {"R2-blip": {"clean": {"n": 3}}, "R2-scatter": {"clean": {"n": 4}}},
    },
}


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
