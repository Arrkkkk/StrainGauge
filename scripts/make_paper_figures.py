"""Make the paper figures (PDF) in paper/figures/ from committed JSON results only.

Sources: docs/results/phase6/posthoc_o3a.json (O3a, post hoc, not pre-registered) and
docs/results/phase6/summary_o3b.json (O3b). No figure carries a title; captions are in
the LaTeX. Colours are the Okabe-Ito colour-blind-safe palette. A figure whose data is
not in the committed JSON is skipped, and the missing data is named.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "paper" / "figures"
# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#7F7F7F",
)  # fmt: skip
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
CLEAN_BELOW, BAD_ABOVE = 0.1, 0.9  # 14.11.2 status cutoffs
PDF_META = {"CreationDate": None, "Creator": None, "Producer": None}  # byte-stable output

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})  # fmt: skip


FIG3_NO_INTERVAL: list[str] = []  # O3b bars of the last fig3 drawn without an interval


def o3b_interval(g: Mapping[str, Any], score: str) -> list[list[float]] | None:
    """Wilson 95% error bar [[below], [above]] for an O3b group's flag rate, from k and
    n with ``wilson`` of scripts/phase6_analyse.py. k is the recorded count, else
    rate * n when that is within 1e-9 of an integer; otherwise None (no interval)."""
    n = int(g["n"])
    k = g.get(f"k_{score}")
    if k is None:
        kr = g[f"flag_rate_{score}"] * n
        if abs(kr - round(kr)) > 1e-9:
            return None
        k = round(kr)
    w = _analyse().wilson(int(k), n)
    lo, hi = w["ci95"]
    return [[max(0.0, w["rate"] - lo)], [max(0.0, hi - w["rate"])]]  # float round-off at 0 or 1


def _analyse():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "phase6_analyse", ROOT / "scripts" / "phase6_analyse.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Missing(LookupError):
    """The committed JSON lacks the data a figure needs."""


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata=PDF_META)
    plt.close(fig)
    return path


def fig1(o3b: Mapping, out: Path) -> Path:
    """O3b per-bin R1 S_A flag rate (bins with a status: clean, mixed or bad; R1_n<4
    excluded, as in F2), sorted, coloured by status, with the status cutoffs."""
    bins = o3b["descriptive"]["bins"]
    colours = {"clean": GREEN, "mixed": ORANGE, "bad": BLUE}
    rows = sorted((b["r1_flag_rate"], b["status"]) for b in bins.values() if b["status"] in colours)
    if not rows:
        raise Missing("O3b bins with status clean, mixed or bad")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(rows))
    for st, c in colours.items():
        m = np.array([s == st for _, s in rows])
        ax.plot(
            x[m], np.array([r for r, _ in rows])[m], "o", ms=2.5, color=c, label=f"{st} ({m.sum()})"
        )
    for y in (CLEAN_BELOW, BAD_ABOVE):
        ax.axhline(y, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("O3b stretches with at least four R1 rows, sorted")
    ax.set_ylabel("R1 $S_A$ flag rate")
    ax.legend(frameon=False, fontsize=6)
    return _save(fig, out / "fig1_bin_flag_rates.pdf")


def fig2(o3a: Mapping, out: Path) -> Path:
    """O3a median M_c bias by arm, ungated and gated, with bootstrap 95% intervals."""
    mb = o3a["median_bias"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(ARMS))
    for dx, kind, colour in ((-0.12, "ungated", BLUE), (0.12, "gated", ORANGE)):
        for i, a in enumerate(ARMS):
            e = mb[a]["all"].get(kind, {}).get("chirp_mass")
            if not e or e.get("median") is None:
                continue
            m, ci = e["median"], e.get("ci95")
            yerr = None if ci is None else [[m - ci[0]], [ci[1] - m]]
            ax.errorbar(i + dx, m, yerr=yerr, fmt="o", ms=3, color=colour, capsize=2,
                        label=kind if i == 0 else None)  # fmt: skip
    ax.set_xticks(x, ARMS)
    ax.set_ylabel("median chirp-mass bias (posterior std)")
    ax.legend(frameon=False)
    return _save(fig, out / "fig2_mc_bias_o3a.pdf")


def fig3(o3a: Mapping, o3b: Mapping, out: Path) -> Path:
    """S_A and S_B flag rates by arm and status (all, clean), O3a and O3b."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    bars = (
        ("S_A", "all", BLUE),
        ("S_A", "clean", SKY),
        ("S_B", "all", VERMILION),
        ("S_B", "clean", ORANGE),
    )
    w = 0.2
    no_interval: list[str] = []
    for ax, label in zip(axes, ("O3a", "O3b"), strict=True):
        for j, (sc, st, colour) in enumerate(bars):
            for i, a in enumerate(ARMS):
                xi = i + (j - 1.5) * w
                if label == "O3a":
                    g = o3a["flag_rates_wilson"].get(a, {}).get(st, {}).get(sc)
                    if not g or not g.get("n"):
                        ax.text(xi, 0.01, "n=0", rotation=90, fontsize=5, ha="center")
                        continue
                    r = g["rate"]
                    err = [[max(0.0, r - g["lo"])], [max(0.0, g["hi"] - r)]]
                else:
                    g = o3b["descriptive"]["arms"].get(a, {}).get(st)
                    if not g or not g.get("n"):
                        ax.text(xi, 0.01, "n=0", rotation=90, fontsize=5, ha="center")
                        continue
                    r = g[f"flag_rate_{sc}"]
                    err = o3b_interval(g, sc)
                    if err is None:
                        no_interval.append(f"O3b {a} {st} {sc}")
                ax.bar(xi, r, w, color=colour, yerr=err, capsize=1.5, error_kw={"lw": 0.6})
        ax.set_xticks(np.arange(len(ARMS)), ARMS)
        ax.set_xlabel(label)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("flag rate")
    from matplotlib.patches import Patch

    handles = [Patch(color=c, label=f"${sc}$, {st}") for sc, st, c in bars]
    axes[1].legend(handles=handles, frameon=False, fontsize=6, loc="upper left")
    if no_interval:
        logging.warning("fig3 bars without an interval: %s", ", ".join(no_interval))
    FIG3_NO_INTERVAL[:] = no_interval
    return _save(fig, out / "fig3_flag_rates.pdf")


def fig4(o3b: Mapping, out: Path) -> Path:
    """O3b L1 top-band whitened variance (Amendment B1): median per arm and per
    R2-scatter block, log scale, with the L1-line threshold."""
    b1 = o3b.get("amendment_B1")
    if not b1:
        raise Missing("amendment_B1 in docs/results/phase6/summary_o3b.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True,
                             gridspec_kw={"width_ratios": [4, 6]})  # fmt: skip
    v = b1["variance"]
    axes[0].plot(range(len(ARMS)), [v[a]["median"] for a in ARMS], "o", color=BLUE)
    axes[0].set_xticks(range(len(ARMS)), ARMS)
    blocks = b1["variance_by_block_R2-scatter"]
    keys = sorted(blocks, key=float)
    axes[1].plot(range(len(keys)), [blocks[k]["median"] for k in keys], "o", color=VERMILION)
    axes[1].set_xticks(range(len(keys)), keys, rotation=45, ha="right")
    axes[1].set_xlabel("R2-scatter block (GPS start)")
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(b1["line_threshold"], color=GREY, lw=0.8, ls="--")
        ax.axhline(1.0, color=GREY, lw=0.5, ls=":")
    lo, hi = b1["band"]["band_hz"]
    axes[0].set_ylabel(f"median L1 variance, {lo:.0f}-{hi:.0f} Hz")
    return _save(fig, out / "fig4_l1_top_band_o3b.pdf")


def make_all(out: Path = OUT, results: Path = RESULTS) -> dict[str, str]:
    """Write every figure whose data is committed; returns name -> path or skip reason."""
    o3a = json.loads((results / "phase6" / "posthoc_o3a.json").read_text())
    o3b = json.loads((results / "phase6" / "summary_o3b.json").read_text())
    jobs = {"fig1": lambda: fig1(o3b, out), "fig2": lambda: fig2(o3a, out),
            "fig3": lambda: fig3(o3a, o3b, out), "fig4": lambda: fig4(o3b, out)}  # fmt: skip
    res = {}
    for name, job in jobs.items():
        try:
            res[name] = str(job())
        except Missing as e:
            res[name] = f"skipped: missing {e}"
            logging.warning("%s %s", name, res[name])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    print(json.dumps(make_all(a.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
