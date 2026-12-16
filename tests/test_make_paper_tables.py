"""Paper tables (scripts/make_paper_tables.py) from the committed JSON."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mpt", ROOT / "scripts" / "make_paper_tables.py")
mpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpt)

O3A = json.loads((ROOT / "docs" / "results" / "phase6" / "posthoc_o3a.json").read_text())


def test_tables_from_committed_json(tmp_path):
    res = mpt.make_all(tmp_path)
    made = {"tab_bias_o3a", "tab_auc_o3a", "tab_grid_o3a", "tab_funnel", "tab_pp"}
    for k in made:
        assert res[k] == str(tmp_path / f"{k}.tex")
        assert "\\begin{tabular}" in (tmp_path / f"{k}.tex").read_text()


def test_tables_are_byte_stable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    mpt.make_all(a)
    mpt.make_all(b)
    for f in a.glob("*.tex"):
        assert f.read_bytes() == (b / f.name).read_bytes()


def test_table_contents(tmp_path):
    mpt.make_all(tmp_path)
    grid = (tmp_path / "tab_grid_o3a.tex").read_text()
    assert grid.count("/2000 \\\\") == 9
    auc = (tmp_path / "tab_auc_o3a.tex").read_text()
    # Clean-bin S_A curves are circular (status comes from R1 S_A flags) and are marked.
    assert auc.count("$^\\dagger$") == 2
    assert "R2--blip & all & 367 & 1000 & 0.731 & 0.579 & 0.125" in auc
    bias = (tmp_path / "tab_bias_o3a.tex").read_text()
    assert "2.37 [2.00, 2.84]" in bias  # R2-blip ungated M_c, s3 rounding
    # R0 gated: 6 rows, bootstrap skipped; the row is dropped and named in a note.
    assert "R0 & gated" not in bias and "R0 & ungated" in bias
    assert "R0: 6 gated rows, too few for an interval; not shown." in bias
    assert bias.count(" & gated & ") == 3


def test_missing_key_skips_only_that_table(tmp_path):
    o3a = copy.deepcopy(O3A)
    del o3a["roc"]
    d = tmp_path / "res" / "phase6"
    d.mkdir(parents=True)
    (d / "posthoc_o3a.json").write_text(json.dumps(o3a))
    (d / "summary_o3b.json").write_text("{}")
    res = mpt.make_all(tmp_path / "out", tmp_path / "res")
    assert res["tab_auc_o3a"] == "skipped: missing roc"
    assert res["tab_bias_o3a"].endswith("tab_bias_o3a.tex")


def test_funnel_table(tmp_path):
    mpt.make_all(tmp_path)
    f = (tmp_path / "tab_funnel.tex").read_text()
    assert "O3a & R2--blip & 2598 & 2223 & 7 & 1 & 0 & 0 & 367 \\\\" in f
    assert "O3b & R2--scatter & 37298 & 36008 & 86 & 0 & 0 & 0 & 1204 \\\\" in f
    assert "O3a & R1 & 1000 & 2 & 127 & 0 & 0 & 397 & 29 \\\\" in f
    assert "O3b & R1 & 1000 & 4 & 63 & 0 & 0 & 683 & 31 \\\\" in f


def test_funnel_skipped_without_phase5_summary(tmp_path):
    d = tmp_path / "res" / "phase6"
    d.mkdir(parents=True)
    for f in ("posthoc_o3a.json", "summary_o3b.json"):
        (d / f).write_text((ROOT / "docs" / "results" / "phase6" / f).read_text())
    res = mpt.make_all(tmp_path / "out", tmp_path / "res")
    assert res["tab_funnel"] == "skipped: missing selection.arms.R2-blip.counts"


def test_pp_table(tmp_path):
    mpt.make_all(tmp_path)
    pp = (tmp_path / "tab_pp.tex").read_text()
    assert "R0 & 1000 & 0.031 & 6 & -- & -- \\\\" in pp
    assert "0.525" not in pp
    assert "R0 gated: 6 rows, fewer than 10" in pp
    assert "R2--blip & 367 & 0.272 & 367 & 0.096 & 0.025 \\\\" in pp
    assert "R2--scatter & 1000 & 0.294 & 865 & 0.278 & -- \\\\" in pp
