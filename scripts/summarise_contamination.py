"""Summarise a Phase 4c run: the pre-registered analysis of BLUEPRINT.md section 14.6.

Input: the output directory of ``scripts/run_contamination.py`` (``clean/``, ``cells/``,
``mismatch.json``). The manifest is verified first and the script refuses to run if any
part is missing, incomplete or inconsistent (10 clean shards covering every selected row,
213 cell files: 195 stratum, 15 headline and 3 identity cells, every cell on its full
selected rows, no temporary files, the mismatch complete, identity cells exactly equal to
their clean partners).

Analysis (all as pre-registered; the implementation choices are in the 14.6
implementation notes):

- per cell and parameter: median |paired shift| (clean posterior std), mean paired shift
  with its Student-t 95% interval, fraction of injections whose JS exceeds
  max(3 x floor, 0.01 bits), and the change of log q at the true parameters (descriptive);
- the robust-cell rule (M_c and d_L) and the breakdown strength per family, stratum,
  offset and primary parameter (no monotonicity assumed);
- rank statistics (P-P with 99% simultaneous bands, SBC, TARP) on the headline cells
  only, against the clean statistics on the same rows;
- the confirmatory tests C1, C2a, C2b (one-sided Wilcoxon) and C3 (one-sided Spearman),
  alpha = 0.05 / 4;
- identity cells as implementation checks; glitch descriptives (in-segment energy
  fraction, eta, gain-weighted ratio, effective glitch SNR); the IS efficiency of
  ``scripts/contamination_is_efficiency.py`` when its output is given (descriptive).

Outputs: ``summary.json`` (with the sha256 of every input file and the code commit),
figures, and the generated Markdown block for BLUEPRINT.md section 14.7 (written into
BLUEPRINT.md only with ``--blueprint``).

Example::

    python scripts/summarise_contamination.py --run data/phase4c \\
        --out docs/results/phase4c --is-efficiency data/phase4c_is --blueprint
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from straingauge.data import load_config
from straingauge.evaluate.calibration import out_of_prior_per_injection, rank_statistics
from straingauge.evaluate.injections import prior_theta
from straingauge.evaluate.scale import (
    BandCache,
    edge_fraction,
    levels_from_ranks,
    tarp_statistic,
    unit_box,
)
from straingauge.robustness import design as D
from straingauge.robustness import paired as PM
from straingauge.train import parameter_bounds

log = logging.getLogger("summarise_contamination")
ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs" / "results" / "phase4c" / "selection.json"
BLUEPRINT = ROOT / "docs" / "BLUEPRINT.md"
SIM_CONFIG = ROOT / "configs" / "phase2.yaml"
BEGIN = "<!-- BEGIN GENERATED: phase4c results (scripts/summarise_contamination.py) -->"
END = "<!-- END GENERATED: phase4c results -->"
HEADING = "### 14.7 Phase 4c results (measured)"
N_CLEAN_SHARDS = 10
N_CELLS, N_STRATUM, N_HEADLINE, N_IDENTITY = 213, 195, 15, 3
PAIRED_KEYS = ("shift", "js", "log_q_change")
GLITCH_DESCRIPTIVES = ("in_segment_fraction", "eta", "gain_ratio", "effective_rho")


class ManifestError(RuntimeError):
    """The run directory is incomplete or inconsistent; nothing is summarised."""


# ------------------------------------------------------------------------- inputs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_commit() -> dict[str, Any]:
    def git(*a):
        return subprocess.run(
            ["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def expected_cells() -> list[D.Cell]:
    return D.grid_cells() + D.identity_cells()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify_manifest(run: Path, sel: Mapping[str, Any]) -> dict[str, Any]:
    """Check the run directory; raise :class:`ManifestError` listing every problem."""
    problems: list[str] = []
    tmp = sorted(str(p.relative_to(run)) for p in run.rglob("*.tmp*"))
    if tmp:
        problems.append(f"temporary files present: {tmp}")
    p4 = sel["phase4a"]
    first, size = p4["rows"][0], p4["shard_size"]
    cells = expected_cells()
    rows_needed = sorted({r for c in cells for r in D.rows_of(c, sel)})
    shards = sorted({(r - first) // size for r in rows_needed})
    found = sorted(p.name for p in (run / "clean").glob("shard_*.npz"))
    want = [f"shard_{k:04d}.npz" for k in shards]
    if len(want) != N_CLEAN_SHARDS or found != want:
        problems.append(f"clean shards: expected {N_CLEAN_SHARDS} {want}, found {found}")
    have_rows: set[int] = set()
    for name in set(found) & set(want):
        with np.load(run / "clean" / name, allow_pickle=False) as z:
            have_rows |= set(z["rows"].tolist())
    missing = sorted(set(rows_needed) - have_rows)
    if missing:
        problems.append(f"{len(missing)} selected rows have no clean record")
    names = {c.name for c in cells}
    files = {p.stem for p in (run / "cells").glob("*.npz")}
    n_str = sum(not c.headline and not c.family.startswith("identity") for c in cells)
    n_head = sum(c.headline for c in cells)
    n_id = sum(c.family.startswith("identity") for c in cells)
    if (len(cells), n_str, n_head, n_id) != (N_CELLS, N_STRATUM, N_HEADLINE, N_IDENTITY):
        problems.append("design does not give 213 / 195 / 15 / 3 cells")
    if files != names:
        problems.append(
            f"cell files: {len(files)} found, {N_CELLS} expected; missing "
            f"{sorted(names - files)[:5]}..., unexpected {sorted(files - names)[:5]}"
        )
    identity = {}
    for c in cells:
        path = run / "cells" / f"{c.name}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            if z["rows"].tolist() != D.rows_of(c, sel):
                problems.append(f"{c.name}: rows differ from the selection")
            if c.family.startswith("identity"):
                ok = not z["differs"].any() and all(np.all(z[k] == 0) for k in PAIRED_KEYS)
                identity[c.name] = {"n": int(len(z["rows"])), "datum_equal_and_zero": bool(ok)}
                if not ok:
                    problems.append(f"{c.name}: identity check failed")
    mm = run / "mismatch.json"
    if not mm.exists():
        problems.append("mismatch.json missing")
    else:
        m = json.loads(mm.read_text())
        if not m.get("complete") or len(m.get("mismatch", {})) != 9:
            problems.append("mismatch.json incomplete")
    if problems:
        raise ManifestError("; ".join(problems))
    return {
        "clean_shards": len(found),
        "cells": len(files),
        "stratum_cells": n_str,
        "headline_cells": n_head,
        "identity_cells": n_id,
        "selected_rows": len(rows_needed),
        "identity_checks": identity,
    }


def input_hashes(run: Path, extra: Sequence[Path] = ()) -> dict[str, str]:
    files = sorted(
        [
            *(run / "clean").glob("shard_*.npz"),
            *(run / "cells").glob("*.npz"),
            run / "mismatch.json",
        ]
    )
    out = {str(p.relative_to(run)): sha256(p) for p in files}
    for p in extra:
        out[str(p)] = sha256(p)
    return out


def clean_records(run: Path) -> dict[int, dict[str, np.ndarray]]:
    rec: dict[int, dict[str, np.ndarray]] = {}
    for f in sorted((run / "clean").glob("shard_*.npz")):
        z = load_npz(f)
        for j, r in enumerate(z["rows"].tolist()):
            rec[r] = {k: z[k][j] for k in ("theta", "snr", "samples", "tarp_reference")}
    return rec


# ----------------------------------------------------------------------- analysis


def summarise_cell(z: Mapping[str, np.ndarray], names: Sequence[str]) -> dict[str, Any]:
    out = PM.cell_summary(z["shift"], z["js"], z["floor"], names)
    dq = z["log_q_change"]
    lo, hi = PM.t_interval(dq)
    out["log_q_change"] = {
        "median": float(np.median(dq)),
        "mean": float(np.mean(dq)),
        "mean_ci95": [lo, hi],
    }
    desc = {k: float(np.median(z[k])) for k in GLITCH_DESCRIPTIVES if k in z}
    if desc:
        out["glitch_descriptive_medians"] = desc
    return out


def breakdowns(cells: Mapping[str, D.Cell], summ: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Breakdown strength per family, stratum, offset and primary parameter (H1 grid)."""
    out = []
    for fam in D.FAMILY_CODES:
        for k in range(len(D.STRATA)):
            for off in D.OFFSETS:
                for par in PM.PRIMARY:
                    names = [
                        D.glitch_cell(fam, D.GRID_DETECTOR, r, off, f"stratum:{k}").name
                        for r in D.STRENGTHS
                    ]
                    robust = [summ[n]["parameters"][par]["robust"] for n in names]
                    b = PM.breakdown(list(D.STRENGTHS), robust)
                    out.append(
                        {
                            "family": fam,
                            "stratum": D.stratum_label(k),
                            "offset": off,
                            "parameter": par,
                            **{k2: v for k2, v in b.items() if k2 != "robust_by_strength"},
                            "robust_by_strength": {
                                f"{s:g}": v for s, v in b["robust_by_strength"].items()
                            },
                        }
                    )
    return out


def clean_route(
    rec: Mapping[int, Mapping[str, np.ndarray]],
    rows: Sequence[int],
    bounds: np.ndarray,
    mass: tuple[float, float],
) -> dict[str, np.ndarray]:
    smp = np.stack([rec[r]["samples"] for r in rows])
    theta = np.stack([rec[r]["theta"] for r in rows])
    refs = np.stack([rec[r]["tarp_reference"] for r in rows])
    return {
        "ranks": rank_statistics(smp, theta).astype(np.int32),
        "snr": np.array([rec[r]["snr"] for r in rows]),
        "tarp": tarp_statistic(unit_box(smp, bounds), unit_box(theta, bounds), refs),
        "out_of_prior": out_of_prior_per_injection(smp, mass),
        "post_std": smp.std(axis=1),
        "edge_fraction": edge_fraction(smp, bounds),
    }


def cell_route(z: Mapping[str, np.ndarray], snr: np.ndarray) -> dict[str, np.ndarray]:
    keys = ("ranks", "tarp", "out_of_prior", "post_std", "edge_fraction")
    return {"snr": snr, **{k: z[k] for k in keys}}


def max_dev(ranks: np.ndarray, n_samples: int, j: int) -> float:
    return PM.max_pp_deviation(levels_from_ranks(ranks, n_samples)[:, j])


def pooled(run: Path, names: Sequence[str]) -> dict[str, np.ndarray]:
    parts = [load_npz(run / "cells" / f"{n}.npz") for n in names]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("rows", "shift")}


def confirmatory(
    run: Path,
    names: Sequence[str],
    headline: Mapping[str, Any],
    mismatch: Mapping[str, float],
) -> dict[str, Any]:
    strata = [f"stratum:{k}" for k in range(len(D.STRATA))]
    mc = names.index("chirp_mass")

    def cells(fam, off):
        return [D.glitch_cell(fam, D.GRID_DETECTOR, 20.0, off, s).name for s in strata]

    a, b = pooled(run, cells("blip", 0.0)), pooled(run, cells("blip", -2.0))
    if not np.array_equal(a["rows"], b["rows"]):
        raise ManifestError("C1: offset 0 and -2 s cells are not on the same rows")
    c1 = PM.test_c1(a["shift"][:, mc], b["shift"][:, mc])
    sc = pooled(run, cells("scatter", 0.0))
    c2a = PM.test_c2(sc["shift"], names, "chirp_mass")
    c2b = PM.test_c2(sc["shift"], names, "luminosity_distance")
    xs, ys, keys = [], [], []
    for c in D.grid_cells():
        if c.headline and c.family in ("amplitude", "tilt"):
            key = c.name.removesuffix("_headline")
            keys.append(key)
            xs.append(mismatch[key])
            ys.append(headline[c.name]["mc_max_pp_increase"])
    c3 = PM.test_c3(xs, ys)
    c3["settings"] = [
        {"setting": k, "mismatch": x, "mc_max_pp_increase": y}
        for k, x, y in zip(keys, xs, ys, strict=True)
    ]
    return {
        "alpha": PM.ALPHA,
        "C1": {"hypothesis": "RQ2: blip rho_g 20, |M_c shift| offset 0 > offset -2 s", **c1},
        "C2a": {
            "hypothesis": "RQ2: scattered light rho_g 20 offset 0, "
            "|M_c| > mean |q, chi_eff, cos i|",
            **c2a,
        },
        "C2b": {
            "hypothesis": "RQ2: scattered light rho_g 20 offset 0, "
            "|d_L| > mean |q, chi_eff, cos i|",
            **c2b,
        },
        "C3": {"hypothesis": "RQ3: Spearman(mismatch, M_c max |P-P| increase) > 0", **c3},
    }


def analyse(
    run: Path,
    sel: Mapping[str, Any],
    sim_cfg: Mapping[str, Any],
    *,
    is_efficiency: Path | None = None,
    n_sim: int = 5000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(summary, curves)``; ``curves`` holds arrays for the figures only."""
    manifest = verify_manifest(run, sel)
    names = list(sel["phase4a"]["parameters"])
    bounds = np.array(parameter_bounds(sim_cfg))
    cells = {c.name: c for c in expected_cells()}
    summ = {}
    for name, c in cells.items():
        if c.family.startswith("identity"):
            continue
        z = load_npz(run / "cells" / f"{name}.npz")
        summ[name] = {"cell": D.cell_dict(c), **summarise_cell(z, names)}

    rec = clean_records(run)
    n_samples = int(next(iter(rec.values()))["samples"].shape[0])
    mass = tuple(sim_cfg["priors"]["component_mass"])
    prior_std = prior_theta(sim_cfg, 100_000, int(sel["phase4a"]["seed"]) + 100_000).std(axis=0)
    bands = BandCache(0.01, 0, n_sim)
    head_rows = list(sel["headline"]["rows"])
    clean = clean_route(rec, head_rows, bounds, mass)
    mc = names.index("chirp_mass")
    clean_dev = max_dev(clean["ranks"], n_samples, mc)
    headline, curves = {}, {"clean_levels": levels_from_ranks(clean["ranks"], n_samples)}
    for name, c in cells.items():
        if not c.headline:
            continue
        z = load_npz(run / "cells" / f"{name}.npz")
        cont = cell_route(z, clean["snr"])
        comp = PM.rank_comparison(clean, cont, names, n_samples, prior_std, bands)
        dev = max_dev(z["ranks"], n_samples, mc)
        headline[name] = {
            "n": int(len(z["rows"])),
            "pp_overall": {
                "clean": comp["clean"]["overall"]["pp"]["parameters"],
                "contaminated": comp["contaminated"]["overall"]["pp"]["parameters"],
            },
            "tarp_overall": {
                "clean": comp["clean"]["overall"]["tarp"],
                "contaminated": comp["contaminated"]["overall"]["tarp"],
            },
            "paired": comp["paired"]["overall"],
            "mc_max_pp_deviation": {"clean": clean_dev, "contaminated": dev},
            "mc_max_pp_increase": dev - clean_dev,
        }
        curves[name] = levels_from_ranks(z["ranks"], n_samples)
    mismatch = json.loads((run / "mismatch.json").read_text())
    tests = confirmatory(run, names, headline, mismatch["mismatch"])
    out: dict[str, Any] = {
        "protocol": "BLUEPRINT.md section 14.6 (pre-registered) with its implementation notes",
        "code": code_commit(),
        "manifest": manifest,
        "implementation_checks": {"identity_cells": manifest["identity_checks"]},
        "parameters": names,
        "n_samples": n_samples,
        "rules": {
            "shift_limit": PM.SHIFT_LIMIT,
            "js_threshold": f"max({PM.JS_FLOOR_FACTOR:g} x floor, {PM.JS_MIN_BITS:g} bits)",
            "js_exceed_limit": PM.JS_EXCEED_LIMIT,
            "interval": "Student t, 95%",
            "primary": list(PM.PRIMARY),
            "pp_band": "99% simultaneous",
        },
        "confirmatory": tests,
        "cells": summ,
        "breakdown": breakdowns(cells, summ),
        "headline_rank_statistics": headline,
        "mismatch": mismatch,
        "descriptive_note": "everything except C1, C2a, C2b and C3 is descriptive",
    }
    if is_efficiency is not None:
        out["is_efficiency_descriptive"] = read_is_efficiency(is_efficiency)
    return out, curves


def read_is_efficiency(path: Path) -> dict[str, Any]:
    """Descriptive IS efficiency per headline cell (median, range, n)."""
    res = {}
    for f in sorted(Path(path).glob("*.npz")):
        z = load_npz(f)
        e = z["efficiency"]
        res[f.stem] = {
            "n": int(len(e)),
            "median": float(np.median(e)),
            "min": float(e.min()),
            "max": float(e.max()),
        }
    return {"note": "descriptive only; not a confirmatory test", "cells": res}


# ------------------------------------------------------------------------ outputs


def plot(summary: Mapping[str, Any], curves: Mapping[str, np.ndarray], out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = summary["parameters"]
    written = []
    for par in PM.PRIMARY:
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
        for i, fam in enumerate(D.FAMILY_CODES):
            for k in range(len(D.STRATA)):
                grid = np.array(
                    [
                        [
                            summary["cells"][
                                D.glitch_cell(fam, D.GRID_DETECTOR, r, o, f"stratum:{k}").name
                            ]["parameters"][par]["median_abs_shift"]
                            for o in D.OFFSETS
                        ]
                        for r in D.STRENGTHS
                    ]
                )
                ax = axes[i][k]
                im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
                ax.set_xticks(range(len(D.OFFSETS)), [f"{o:g}" for o in D.OFFSETS], fontsize=7)
                ax.set_yticks(range(len(D.STRENGTHS)), [f"{r:g}" for r in D.STRENGTHS])
                ax.set_title(f"{fam}, SNR {D.stratum_label(k)[3:]}", fontsize=9)
                for (y, x), v in np.ndenumerate(grid):
                    ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=6, color="w")
                fig.colorbar(im, ax=ax, fraction=0.046)
        for ax in axes[-1]:
            ax.set_xlabel("offset from merger arrival (s)")
        for ax in axes[:, 0]:
            ax.set_ylabel("rho_g")
        fig.suptitle(f"median |paired shift| of {par} (clean posterior std)")
        fig.tight_layout()
        name = f"median_shift_{par}.png"
        fig.savefig(out / name, dpi=120)
        plt.close(fig)
        written.append(name)

    head = [n for n in summary["headline_rank_statistics"]]
    mc = names.index("chirp_mass")
    fig, axes = plt.subplots(3, 5, figsize=(14, 8.5), sharex=True, sharey=True)
    z = np.linspace(0, 1, 101)
    clean = curves["clean_levels"][:, mc]
    for ax, n in zip(axes.flat, head, strict=False):
        for lv, lab in ((clean, "clean"), (curves[n][:, mc], "contaminated")):
            ax.plot(z, np.searchsorted(np.sort(lv), z, side="right") / len(lv) - z, label=lab)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(n.removesuffix("_headline"), fontsize=7)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("chirp mass P-P deviation (ECDF - uniform), headline cells")
    fig.tight_layout()
    fig.savefig(out / "pp_headline_chirp_mass.png", dpi=120)
    plt.close(fig)
    written.append("pp_headline_chirp_mass.png")

    c3 = summary["confirmatory"]["C3"]["settings"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter([s["mismatch"] for s in c3], [s["mc_max_pp_increase"] for s in c3])
    for s in c3:
        ax.annotate(s["setting"], (s["mismatch"], s["mc_max_pp_increase"]), fontsize=6)
    ax.set_xlabel("SNR-weighted |log(S_true / S_train)|")
    ax.set_ylabel("increase of M_c max |P-P deviation|")
    ax.set_title("C3 (n = 9 settings)")
    fig.tight_layout()
    fig.savefig(out / "c3_drift.png", dpi=120)
    plt.close(fig)
    written.append("c3_drift.png")
    return written


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}g}" if abs(x) < 1e-3 and x != 0 else f"{x:.{d}f}"


def blueprint_block(summary: Mapping[str, Any]) -> str:
    """Generated Markdown for BLUEPRINT.md section 14.7 (every number from summary)."""
    t = summary["confirmatory"]
    m = summary["manifest"]
    commit = (summary["code"]["commit"] or "unknown")[:7]
    lines = [
        BEGIN,
        "",
        f"Generated from `summary.json` (code commit `{commit}`). "
        f"Run: {m['clean_shards']} clean shards, {m['cells']} cell files "
        f"({m['stratum_cells']} stratum, {m['headline_cells']} headline, "
        f"{m['identity_cells']} identity), {m['selected_rows']} selected rows.",
        "",
        "**Implementation checks.** Identity cells (ρ_g = 0, A = 1, β = 0): "
        + ", ".join(
            f"{k}: {'pass' if v['datum_equal_and_zero'] else 'FAIL'} (n = {v['n']})"
            for k, v in summary["implementation_checks"]["identity_cells"].items()
        )
        + ".",
        "",
        f"**Confirmatory tests** (α = {t['alpha']:g} each):",
        "",
        "| Test | Hypothesis | n | Statistic | p | Reject H0 |",
        "|---|---|---|---|---|---|",
    ]
    for k in ("C1", "C2a", "C2b"):
        lines.append(
            f"| {k} | {t[k]['hypothesis']} | {t[k]['n']} | W = {t[k]['statistic']:.0f} | "
            f"{t[k]['p']:.3g} | {'yes' if t[k]['reject'] else 'no'} |"
        )
    lines.append(
        f"| C3 | {t['C3']['hypothesis']} | {t['C3']['n']} | ρ = {t['C3']['rho']:.3f} | "
        f"{t['C3']['p']:.3g} | {'yes' if t['C3']['reject'] else 'no'} |"
    )
    lines += ["", "C3 has low power (n = 9 settings).", ""]
    cells = summary["cells"]
    rob = [n for n, v in cells.items() if not v["cell"]["rows"] == "headline" and v["robust"]]
    n_str = sum(1 for v in cells.values() if v["cell"]["rows"] != "headline")
    lines += [
        f"**Robust-cell rule** (M_c and d_L): {len(rob)} of {n_str} stratum cells robust.",
        "",
        "**Headline cells** (n per cell; M_c max |P-P deviation|, clean → contaminated; "
        "median |shift| M_c, d_L; JS exceedance M_c, d_L; robust):",
        "",
        "| Cell | n | M_c max dev | median shift M_c | median shift d_L "
        "| JS exc. M_c | JS exc. d_L | Robust |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, h in summary["headline_rank_statistics"].items():
        c = cells[n]["parameters"]
        mc, dl = c["chirp_mass"], c["luminosity_distance"]
        d = h["mc_max_pp_deviation"]
        lines.append(
            f"| {n.removesuffix('_headline')} | {h['n']} | "
            f"{_f(d['clean'])} → {_f(d['contaminated'])} | "
            f"{_f(mc['median_abs_shift'])} | {_f(dl['median_abs_shift'])} | "
            f"{_f(mc['js_exceed_fraction'])} | {_f(dl['js_exceed_fraction'])} | "
            f"{'yes' if cells[n]['robust'] else 'no'} |"
        )
    lines += ["", "**Breakdown strength** (smallest ρ_g not robust; — if not reached at 50):", ""]
    lines += [
        "| Family | Stratum | Parameter | " + " | ".join(f"{o:+g} s" for o in D.OFFSETS) + " |"
    ]
    lines += ["|---|---|---|" + "---|" * len(D.OFFSETS)]
    by = {}
    for b in summary["breakdown"]:
        by.setdefault((b["family"], b["stratum"], b["parameter"]), {})[b["offset"]] = b["breakdown"]
    for (fam, st, par), v in by.items():
        lines.append(
            f"| {fam} | {st} | {par} | "
            + " | ".join("—" if v[o] is None else f"{v[o]:g}" for o in D.OFFSETS)
            + " |"
        )
    if "is_efficiency_descriptive" in summary:
        lines += [
            "",
            "**IS efficiency** (descriptive only, not a confirmatory test; median over rows):",
            "",
        ]
        for k, v in summary["is_efficiency_descriptive"]["cells"].items():
            lines.append(f"- {k}: {_f(v['median'])} (n = {v['n']})")
    lines += ["", "Everything except C1, C2a, C2b and C3 is descriptive.", "", END]
    return "\n".join(lines)


def write_blueprint(block: str, path: Path = BLUEPRINT) -> None:
    """Replace the generated block, or insert section 14.7 with it before section 15."""
    s = path.read_text()
    if BEGIN in s:
        a, b = s.index(BEGIN), s.index(END) + len(END)
        s = s[:a] + block + s[b:]
    else:
        k = s.index("## 15. Risks")
        s = s[:k] + f"{HEADING}\n\n{block}\n\n" + s[k:]
    path.write_text(s)


def to_json(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_json(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run(
    run_dir: str | Path,
    out: str | Path,
    *,
    selection: str | Path = SELECTION,
    simulator_config: str | Path = SIM_CONFIG,
    is_efficiency: str | Path | None = None,
    blueprint: bool = False,
    blueprint_path: Path = BLUEPRINT,
    n_sim: int = 5000,
    figures: bool = True,
) -> dict[str, Any]:
    run_dir, out = Path(run_dir), Path(out)
    sel = json.loads(Path(selection).read_text())
    sim_cfg = load_config(simulator_config)
    isd = Path(is_efficiency) if is_efficiency else None
    summary, curves = analyse(run_dir, sel, sim_cfg, is_efficiency=isd, n_sim=n_sim)
    extra = [Path(selection)] + (sorted(isd.glob("*.npz")) if isd else [])
    summary["inputs_sha256"] = input_hashes(run_dir, extra)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(to_json(summary), indent=1) + "\n")
    if figures:
        summary["figures"] = plot(summary, curves, out)
    block = blueprint_block(summary)
    (out / "blueprint_block.md").write_text(block + "\n")
    if blueprint:
        write_blueprint(block, blueprint_path)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="output directory of run_contamination.py")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "phase4c"))
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--simulator-config", default=str(SIM_CONFIG))
    ap.add_argument(
        "--is-efficiency", default=None, help="output of contamination_is_efficiency.py"
    )
    ap.add_argument("--blueprint", action="store_true", help="write the block into BLUEPRINT.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    try:
        run(
            args.run,
            args.out,
            selection=args.selection,
            simulator_config=args.simulator_config,
            is_efficiency=args.is_efficiency,
            blueprint=args.blueprint,
        )
    except ManifestError as e:
        sys.exit(f"refusing to summarise: {e}")


if __name__ == "__main__":
    main()
