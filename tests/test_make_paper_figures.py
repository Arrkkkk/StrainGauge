"""Paper figures (scripts/make_paper_figures.py) from the committed JSON."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mpf", ROOT / "scripts" / "make_paper_figures.py")
mpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpf)


def test_figures_from_committed_json(tmp_path):
    res = mpf.make_all(tmp_path)
    assert set(res) == {"fig1", "fig2", "fig3", "fig4"}
    made = {"fig2": "fig2_mc_bias_o3a.pdf", "fig3": "fig3_flag_rates.pdf",
            "fig4": "fig4_l1_top_band_o3b.pdf"}  # fmt: skip
    for k, name in made.items():
        p = tmp_path / name
        assert res[k] == str(p) and p.read_bytes().startswith(b"%PDF")
    # the O3a per-bin R1 flag rates are not committed: fig1 is skipped and says why
    assert res["fig1"].startswith("skipped: missing the O3a per-bin R1 S_A flag rates")
    assert not (tmp_path / "fig1_bin_flag_rates.pdf").exists()


def test_figures_are_byte_stable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    mpf.make_all(a)
    mpf.make_all(b)
    for f in a.glob("*.pdf"):
        assert f.read_bytes() == (b / f.name).read_bytes()


def test_fig1_drawn_when_both_per_bin_tables_exist(tmp_path):
    bins = {"1": {"n_R1": 6, "r1_flag_rate": 0.0}, "2": {"n_R1": 5, "r1_flag_rate": 1.0}}
    p = mpf.fig1({"bins": bins}, {"bins": bins}, tmp_path)
    assert p.exists()
