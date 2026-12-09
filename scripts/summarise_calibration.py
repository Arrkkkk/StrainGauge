"""Summarise Phase 4a calibration shards into report.json and figures.

Usage::

    python scripts/summarise_calibration.py --shards /kaggle/working/phase4a

Reads ``run.json`` and every ``shard_*.npz`` written by ``calibrate_stage_a.py`` and
writes, to ``--out`` (default: the shard directory):

``report.json``
    Per noise route: overall, per data-based precision quintile (``by_precision_quintile``,
    a valid calibration test) and per optimal-SNR bin (``by_true_snr_diagnostic``:
    conditioned on true SNR, diagnostic, not a calibration test). Each panel has P-P
    statistics with the 99% simultaneous band for its own ``n``, SBC histogram summary,
    TARP, central-interval coverage, tail fractions, posterior-to-prior std ratio,
    prior-edge and out-of-prior fractions. Plus the paired full-minus-direct comparison
    (overall and per true-SNR bin, diagnostic).
Figures
    ``pp_overall.png``; data-based bins: ``pp_by_precision.png``,
    ``sbc_by_precision.png``, ``tarp_by_precision.png``, ``coverage_by_precision.png``;
    true-SNR diagnostic bins: ``pp_by_snr.png``, ``sbc_by_snr.png``, ``tarp.png``,
    ``coverage.png``.

Bands and intervals are per curve and not corrected across panels; p-values are
descriptive (see :mod:`straingauge.evaluate.scale`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from straingauge.evaluate.scale import (
    COVERAGE_LEVELS,
    BandCache,
    paired_report,
    route_report,
    to_json,
)

BINNINGS = {
    "by_precision_quintile": "precision",
    "by_true_snr_diagnostic": "true SNR (diagnostic)",
}
SNR_NOTE = "conditioned on true SNR: diagnostic, not a calibration test"
PREC_NOTE = "data-based bins: equal-count quintiles of posterior/prior std of chirp mass"
FIGURES = (
    "pp_overall.png",
    "pp_by_precision.png",
    "sbc_by_precision.png",
    "tarp_by_precision.png",
    "coverage_by_precision.png",
    "pp_by_snr.png",
    "sbc_by_snr.png",
    "tarp.png",
    "coverage.png",
)
LABELS = {
    "chirp_mass": r"$\mathcal{M}_c$",
    "mass_ratio": "$q$",
    "chi_eff": r"$\chi_\mathrm{eff}$",
    "luminosity_distance": "$d_L$",
    "cos_inclination": r"$\cos\iota$",
}


def load_shards(directory: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """``(run metadata, {route: {key: concatenated array}})``; shared keys are copied
    into every route."""
    d = Path(directory)
    meta = json.loads((d / "run.json").read_text())
    files = sorted(d.glob("shard_*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"no shards in {d}")
    parts = [dict(np.load(f)) for f in files]
    shared = ("rows", "theta", "snr", "sky", "tarp_reference")
    routes: dict[str, dict[str, np.ndarray]] = {}
    for r in meta["routes"]:
        routes[r] = {k: np.concatenate([p[k] for p in parts]) for k in shared}
        for key in parts[0]:
            if key.startswith(r + "_"):
                routes[r][key[len(r) + 1 :]] = np.concatenate([p[key] for p in parts])
    meta["prior_std"] = parts[0]["prior_std"].tolist()
    meta["n_shards"] = len(files)
    return meta, routes


def summarise(
    meta: Mapping[str, Any],
    routes: Mapping[str, Mapping[str, np.ndarray]],
    *,
    alpha: float = 0.01,
    band_seed: int = 0,
    n_sim: int = 5000,
) -> dict[str, Any]:
    """Full report (arrays kept for plotting)."""
    names = meta["parameters"]
    bands = BandCache(alpha, band_seed, n_sim)
    prior_std = np.asarray(meta["prior_std"])
    rep: dict[str, Any] = {
        "run": {k: v for k, v in meta.items()},
        "n_injections": int(len(next(iter(routes.values()))["snr"])),
        "alpha": alpha,
        "routes": {
            r: route_report(v, names, int(meta["n_samples"]), prior_std, bands)
            for r, v in routes.items()
        },
    }
    if {"direct", "full"} <= set(routes):
        rep["full_minus_direct"] = paired_report(
            routes["full"], routes["direct"], names, int(meta["n_samples"])
        )
    return rep


def headline(rep: Mapping[str, Any]) -> str:
    """Plain-text tables per binning: per route and panel, n, P-P inside/outside and
    maximum deviation per parameter, TARP inside/outside."""
    names = rep["run"]["parameters"]
    head = (
        f"{'route':7s} {'bin':26s} {'n':>5s}  "
        + " ".join(f"{n[:10]:>10s}" for n in names)
        + "  TARP"
    )
    lines = []
    for key, title in (("by_precision_quintile", PREC_NOTE), ("by_true_snr_diagnostic", SNR_NOTE)):
        lines += [f"== {key} ({title})", head]
        for r, rr in rep["routes"].items():
            for p in [rr["overall"], *rr[key]]:
                if "pp" not in p:
                    lines.append(f"{r:7s} {p['bin']:26s} {p['n']:5d}  (too few)")
                    continue
                cells = " ".join(
                    f"{'in ' if v['inside_band'] else 'OUT'} {v['max_abs_deviation']:.3f}"
                    for v in p["pp"]["parameters"].values()
                )
                tarp = "in" if p["tarp"]["inside_band"] else "OUT"
                lines.append(f"{r:7s} {p['bin']:26s} {p['n']:5d}  {cells}  {tarp}")
            frac = rr["fraction_pp_curves_outside"][key]
            lines.append(f"{r}: fraction of P-P curves outside their band in {key}: {frac:.3f}")
    lines.append("cells: inside/OUT of the 99% simultaneous band, max |ECDF - level|")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures


def _band(ax, band, *, label="99% simultaneous band"):
    z = band["z"]
    ax.fill_between(z, band["lower"] - z, band["upper"] - z, color="0.85", lw=0, label=label)
    ax.axhline(0, color="0.4", lw=0.6)


def _panels(rep, route, key, *, overall=True):
    rr = rep["routes"][route]
    return [p for p in ([rr["overall"]] if overall else []) + rr[key] if "pp" in p]


def _title(route, key, p):
    if p["bin"] == "all":
        return f"{route}, all, n = {p['n']}"
    return f"{route}, {BINNINGS[key]} {p['bin']}, n = {p['n']}"


def _note(key):
    return SNR_NOTE if key == "by_true_snr_diagnostic" else PREC_NOTE


def plot_pp_overall(rep):  # pragma: no cover - exercised by the smoke test
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    fig, axes = plt.subplots(1, len(routes), figsize=(6.5 * len(routes), 4.8), squeeze=False)
    for ax, r in zip(axes[0], routes, strict=True):
        p = rep["routes"][r]["overall"]
        _band(ax, p["band"])
        for j, name in enumerate(names):
            ax.plot(
                p["band"]["z"],
                p["pp"]["ecdf"][j] - p["band"]["z"],
                lw=1.4,
                label=LABELS.get(name, name),
            )
        ax.set_title(f"{r} noise, all injections (n = {p['n']})", fontsize=12)
        ax.set_xlabel("credible level", fontsize=11)
        ax.set_ylabel("ECDF − credible level", fontsize=11)
    axes[0][0].legend(fontsize=10, frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def plot_pp_bins(rep, key):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    n_col = max(len(_panels(rep, routes[0], key, overall=False)), 1)
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.8 * n_col, 3.5 * len(routes)), squeeze=False, sharex=True
    )
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r, key, overall=False)):
            ax = axes[i][k]
            _band(ax, p["band"])
            for j, name in enumerate(names):
                ax.plot(
                    p["band"]["z"],
                    p["pp"]["ecdf"][j] - p["band"]["z"],
                    lw=1.2,
                    label=LABELS.get(name, name),
                )
            ax.set_title(_title(r, key, p), fontsize=9)
            ax.set_xlabel("credible level")
            if k == 0:
                ax.set_ylabel("ECDF − level")
    axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"P-P, 99% band for each panel's own n; {_note(key)}", fontsize=12)
    fig.tight_layout()
    return fig


def plot_sbc(rep, key):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    panels = {r: _panels(rep, r, key) for r in routes}
    n_col = len(panels[routes[0]])
    fig, axes = plt.subplots(
        len(names), n_col, figsize=(3.3 * n_col, 2.4 * len(names)), squeeze=False
    )
    colours = ("C0", "C3")
    for k in range(n_col):
        for j, name in enumerate(names):
            ax = axes[j][k]
            for r, c in zip(routes, colours, strict=False):
                p = panels[r][k]
                h = p["sbc"]
                x = np.arange(len(h["expected"]))
                if r == routes[0] or key == "by_precision_quintile":
                    ax.fill_between(
                        x,
                        h["lower"],
                        h["upper"],
                        step="mid",
                        color=c,
                        alpha=0.12,
                        lw=0,
                        label=f"99% interval ({r})",
                    )
                ax.step(x, h["counts"][:, j], where="mid", color=c, lw=1.1, label=r)
            if j == 0:
                ax.set_title(_title("", key, panels[routes[0]][k]).lstrip(", "), fontsize=9)
            if k == 0:
                ax.set_ylabel(f"{LABELS.get(name, name)}\ncount", fontsize=10)
            if j == len(names) - 1:
                ax.set_xlabel("rank bin")
    axes[0][0].legend(fontsize=7, loc="upper right", framealpha=0.9)
    note = _note(key)
    if key == "by_precision_quintile":
        note += " (bins differ per route; titles show the first route's)"
    fig.suptitle(
        f"SBC rank histograms (20 bins), per-bin 99% binomial interval; {note}", fontsize=11
    )
    fig.tight_layout()
    return fig


def plot_tarp(rep, key):  # pragma: no cover
    import matplotlib.pyplot as plt

    routes = list(rep["routes"])
    n_col = len(_panels(rep, routes[0], key))
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.5 * n_col, 3.4 * len(routes)), squeeze=False, sharex=True
    )
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r, key)):
            ax = axes[i][k]
            _band(ax, p["band"])
            ax.plot(p["band"]["z"], p["tarp"]["ecp"] - p["band"]["z"], color="k", lw=1.3)
            ax.set_title(_title(r, key, p), fontsize=9)
            ax.set_xlabel("credibility level α")
            if k == 0:
                ax.set_ylabel("ECP − α")
    fig.suptitle(f"TARP expected coverage minus credibility, 99% band; {_note(key)}", fontsize=12)
    fig.tight_layout()
    return fig


def plot_coverage(rep, key):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    n_col = len(_panels(rep, routes[0], key))
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.5 * n_col, 3.4 * len(routes)), squeeze=False, sharey=True
    )
    probs = np.array(COVERAGE_LEVELS)
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r, key)):
            ax = axes[i][k]
            ax.axhline(0, color="0.4", lw=0.6)
            for j, name in enumerate(names):
                c = p["coverage"]["parameters"][name]
                cov = np.array([c[f"{q:g}"]["coverage"] for q in probs])
                lo = np.array([c[f"{q:g}"]["interval"][0] for q in probs])
                hi = np.array([c[f"{q:g}"]["interval"][1] for q in probs])
                x = probs + (j - 2) * 0.006
                ax.errorbar(
                    x,
                    cov - probs,
                    yerr=[cov - lo, hi - cov],
                    fmt="o",
                    ms=3,
                    lw=1,
                    capsize=2,
                    label=LABELS.get(name, name),
                )
            ax.set_title(_title(r, key, p), fontsize=9)
            ax.set_xlabel("nominal central-interval probability")
            if k == 0:
                ax.set_ylabel("empirical − nominal")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        f"Credible-interval coverage with 95% binomial intervals; {_note(key)}", fontsize=12
    )
    fig.tight_layout()
    return fig


def write_outputs(rep: Mapping[str, Any], out: str | Path) -> list[Path]:
    """Write report.json and the figures in :data:`FIGURES`; return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "report.json"]
    paths[0].write_text(json.dumps(to_json(rep), indent=1, default=str))
    p, s = "by_precision_quintile", "by_true_snr_diagnostic"
    makers = (
        plot_pp_overall,
        lambda r: plot_pp_bins(r, p),
        lambda r: plot_sbc(r, p),
        lambda r: plot_tarp(r, p),
        lambda r: plot_coverage(r, p),
        lambda r: plot_pp_bins(r, s),
        lambda r: plot_sbc(r, s),
        lambda r: plot_tarp(r, s),
        lambda r: plot_coverage(r, s),
    )
    for name, make in zip(FIGURES, makers, strict=True):
        fig = make(rep)
        fig.savefig(out / name, dpi=110)
        plt.close(fig)
        paths.append(out / name)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", required=True, help="directory written by calibrate_stage_a.py")
    ap.add_argument("--out", default=None, help="default: the shard directory")
    ap.add_argument("--alpha", type=float, default=0.01)
    args = ap.parse_args(argv)
    meta, routes = load_shards(args.shards)
    rep = summarise(meta, routes, alpha=args.alpha)
    for p in write_outputs(rep, args.out or args.shards):
        print("wrote", p)
    print(headline(rep))


if __name__ == "__main__":
    main(sys.argv[1:])
