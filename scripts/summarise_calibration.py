"""Summarise Phase 4a calibration shards into report.json and figures.

Usage::

    python scripts/summarise_calibration.py --shards /kaggle/working/phase4a

Reads ``run.json`` and every ``shard_*.npz`` written by ``calibrate_stage_a.py`` and
writes, to ``--out`` (default: the shard directory):

``report.json``
    Per noise route, overall and per SNR bin: P-P statistics with the 99% simultaneous
    band (own ``n`` per bin), SBC histogram summary, TARP, central-interval coverage,
    tail fractions, posterior-to-prior std ratio, prior-edge and out-of-prior
    fractions; and the paired full-minus-direct comparison.
``pp_overall.png``, ``pp_by_snr.png``, ``sbc_by_snr.png``, ``tarp.png``, ``coverage.png``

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

FIGURES = ("pp_overall.png", "pp_by_snr.png", "sbc_by_snr.png", "tarp.png", "coverage.png")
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
    """Plain-text table: per route and panel, n, P-P curves outside, TARP inside."""
    names = rep["run"]["parameters"]
    lines = [
        f"{'route':7s} {'SNR':12s} {'n':>5s}  "
        + " ".join(f"{n[:10]:>10s}" for n in names)
        + "  TARP"
    ]
    for r, rr in rep["routes"].items():
        for p in rr["panels"]:
            if "pp" not in p:
                lines.append(f"{r:7s} {p['snr']:12s} {p['n']:5d}  (too few)")
                continue
            cells = " ".join(
                f"{'in ' if v['inside_band'] else 'OUT'} {v['max_abs_deviation']:.3f}"
                for v in p["pp"]["parameters"].values()
            )
            tarp = "in" if p["tarp"]["inside_band"] else "OUT"
            lines.append(f"{r:7s} {p['snr']:12s} {p['n']:5d}  {cells}  {tarp}")
        lines.append(
            f"{r}: fraction of P-P curves outside their band {rr['fraction_pp_curves_outside']:.3f}"
        )
    lines.append("cells: inside/OUT of the 99% simultaneous band, max |ECDF - level|")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures


def _band(ax, band, *, label="99% simultaneous band"):
    z = band["z"]
    ax.fill_between(z, band["lower"] - z, band["upper"] - z, color="0.85", lw=0, label=label)
    ax.axhline(0, color="0.4", lw=0.6)


def _panels(rep, route):
    return [p for p in rep["routes"][route]["panels"] if "pp" in p]


def plot_pp_overall(rep):  # pragma: no cover - exercised by the smoke test
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    fig, axes = plt.subplots(1, len(routes), figsize=(6.5 * len(routes), 4.8), squeeze=False)
    for ax, r in zip(axes[0], routes, strict=True):
        p = _panels(rep, r)[0]
        _band(ax, p["band"])
        for j, name in enumerate(names):
            ax.plot(
                p["band"]["z"],
                p["pp"]["ecdf"][j] - p["band"]["z"],
                lw=1.4,
                label=LABELS.get(name, name),
            )
        ax.set_title(f"{r} noise, all SNR (n = {p['n']})", fontsize=12)
        ax.set_xlabel("credible level", fontsize=11)
        ax.set_ylabel("ECDF − credible level", fontsize=11)
    axes[0][0].legend(fontsize=10, frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def plot_pp_by_snr(rep):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    n_col = max(len(_panels(rep, routes[0])) - 1, 1)
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.6 * n_col, 3.4 * len(routes)), squeeze=False, sharex=True
    )
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r)[1:]):
            ax = axes[i][k]
            _band(ax, p["band"])
            for j, name in enumerate(names):
                ax.plot(
                    p["band"]["z"],
                    p["pp"]["ecdf"][j] - p["band"]["z"],
                    lw=1.2,
                    label=LABELS.get(name, name),
                )
            ax.set_title(f"{r}, SNR {p['snr']}, n = {p['n']}", fontsize=10)
            ax.set_xlabel("credible level")
            if k == 0:
                ax.set_ylabel("ECDF − level")
    axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("P-P by SNR; each panel has the 99% band for its own n", fontsize=12)
    fig.tight_layout()
    return fig


def plot_sbc(rep):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    panels = {r: _panels(rep, r) for r in routes}
    n_col = len(panels[routes[0]])
    fig, axes = plt.subplots(
        len(names), n_col, figsize=(3.2 * n_col, 2.4 * len(names)), squeeze=False
    )
    colours = ("C0", "C3")
    for k in range(n_col):
        for j, name in enumerate(names):
            ax = axes[j][k]
            p0 = panels[routes[0]][k]
            h = p0["sbc"]
            x = np.arange(len(h["expected"]))
            ax.fill_between(
                x,
                h["lower"],
                h["upper"],
                step="mid",
                color="0.85",
                lw=0,
                label="99% binomial interval",
            )
            for r, c in zip(routes, colours, strict=False):
                ax.step(
                    x, panels[r][k]["sbc"]["counts"][:, j], where="mid", color=c, lw=1.1, label=r
                )
            if j == 0:
                ax.set_title(f"SNR {p0['snr']}, n = {p0['n']}", fontsize=10)
            if k == 0:
                ax.set_ylabel(f"{LABELS.get(name, name)}\ncount", fontsize=10)
            if j == len(names) - 1:
                ax.set_xlabel("rank bin")
    axes[0][0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.suptitle("SBC rank histograms (20 bins), per-bin 99% binomial interval", fontsize=12)
    fig.tight_layout()
    return fig


def plot_tarp(rep):  # pragma: no cover
    import matplotlib.pyplot as plt

    routes = list(rep["routes"])
    n_col = len(_panels(rep, routes[0]))
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.4 * n_col, 3.3 * len(routes)), squeeze=False, sharex=True
    )
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r)):
            ax = axes[i][k]
            _band(ax, p["band"])
            ax.plot(p["band"]["z"], p["tarp"]["ecp"] - p["band"]["z"], color="k", lw=1.3)
            ax.set_title(f"{r}, SNR {p['snr']}, n = {p['n']}", fontsize=10)
            ax.set_xlabel("credibility level α")
            if k == 0:
                ax.set_ylabel("ECP − α")
    fig.suptitle("TARP expected coverage minus credibility, 99% simultaneous band", fontsize=12)
    fig.tight_layout()
    return fig


def plot_coverage(rep):  # pragma: no cover
    import matplotlib.pyplot as plt

    names = rep["run"]["parameters"]
    routes = list(rep["routes"])
    n_col = len(_panels(rep, routes[0]))
    fig, axes = plt.subplots(
        len(routes), n_col, figsize=(3.4 * n_col, 3.3 * len(routes)), squeeze=False, sharey=True
    )
    probs = np.array(COVERAGE_LEVELS)
    for i, r in enumerate(routes):
        for k, p in enumerate(_panels(rep, r)):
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
            ax.set_title(f"{r}, SNR {p['snr']}, n = {p['n']}", fontsize=10)
            ax.set_xlabel("nominal central-interval probability")
            if k == 0:
                ax.set_ylabel("empirical − nominal")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Credible-interval coverage with 95% binomial intervals", fontsize=12)
    fig.tight_layout()
    return fig


def write_outputs(rep: Mapping[str, Any], out: str | Path) -> list[Path]:
    """Write report.json and the five figures; return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "report.json"]
    paths[0].write_text(json.dumps(to_json(rep), indent=1, default=str))
    makers = (plot_pp_overall, plot_pp_by_snr, plot_sbc, plot_tarp, plot_coverage)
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
