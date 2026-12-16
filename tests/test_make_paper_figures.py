"""Paper figures (scripts/make_paper_figures.py) from the committed JSON."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mpf", ROOT / "scripts" / "make_paper_figures.py")
mpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpf)


def test_figures_from_committed_json(tmp_path):
    res = mpf.make_all(tmp_path)
    names = {"fig1": "fig1_bin_flag_rates.pdf", "fig2": "fig2_mc_bias_o3a.pdf",
             "fig3": "fig3_flag_rates.pdf", "fig4": "fig4_l1_top_band_o3b.pdf"}  # fmt: skip
    assert set(res) == set(names)
    for k, name in names.items():
        p = tmp_path / name
        assert res[k] == str(p) and p.read_bytes().startswith(b"%PDF")
    assert mpf.FIG3_NO_INTERVAL == []  # every O3b bar has a Wilson interval


def test_figures_are_byte_stable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    mpf.make_all(a)
    mpf.make_all(b)
    for f in a.glob("*.pdf"):
        assert f.read_bytes() == (b / f.name).read_bytes()


def test_fig1_uses_status_bins_only(tmp_path, monkeypatch):
    bins = {"1": {"n_R1": 6, "r1_flag_rate": 0.0, "status": "clean"},
            "2": {"n_R1": 5, "r1_flag_rate": 1.0, "status": "bad"},
            "3": {"n_R1": 4, "r1_flag_rate": 0.5, "status": "mixed"},
            "4": {"n_R1": 2, "r1_flag_rate": 0.5, "status": "R1_n<4"}}  # fmt: skip
    drawn = []
    real = mpf.plt.Axes.plot

    def spy(self, x, y, *a, **k):
        drawn.extend(list(y))
        return real(self, x, y, *a, **k)

    monkeypatch.setattr(mpf.plt.Axes, "plot", spy)
    assert mpf.fig1({"descriptive": {"bins": bins}}, tmp_path).exists()
    assert sorted(drawn) == [0.0, 0.5, 1.0]  # R1_n<4 excluded


def test_o3b_interval_rules():
    g = {"n": 10, "flag_rate_S_A": 0.5}
    lo, hi = mpf.o3b_interval(g, "S_A")
    assert lo[0] == pytest.approx(0.5 - 0.2366, abs=1e-4) and hi[0] == pytest.approx(
        0.7634 - 0.5, abs=1e-4
    )
    assert mpf.o3b_interval({"n": 3, "flag_rate_S_A": 0.5}, "S_A") is None  # 1.5 is not a count
    assert mpf.o3b_interval({"n": 1, "flag_rate_S_A": 0.0}, "S_A")[0][0] == 0.0  # clipped at 0


def test_figure_labels(tmp_path, monkeypatch):
    figs = {}
    real = mpf._save

    def keep(fig, path):
        figs[Path(path).name] = fig
        return real(fig, path)

    monkeypatch.setattr(mpf, "_save", keep)
    mpf.make_all(tmp_path)
    ax1 = figs["fig1_bin_flag_rates.pdf"].axes[0]
    assert ax1.get_xlabel() == "O3b stretches with at least four R1 rows, sorted"
    assert ax1.get_ylabel() == "R1 $S_A$ flag rate"
    legend = figs["fig3_flag_rates.pdf"].axes[1].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [
        "$S_A$, all", "$S_A$, clean", "$S_B$, all", "$S_B$, clean"]  # fmt: skip
    ticks = figs["fig4_l1_top_band_o3b.pdf"].axes[1].get_xticklabels()
    assert ticks and all(t.get_rotation() == 45 for t in ticks)
