"""Phase 4b: summary, figures and BLUEPRINT block from a reference-validation report.

Usage::

    python scripts/summarise_reference.py --run data/phase4b_run \\
        --out docs/results/phase4b --blueprint docs/BLUEPRINT.md

``--run`` (optional) is the output folder of ``scripts/validate_stage_a_reference.py``:
its ``report.json`` and ``selection.json`` are copied byte-identical into ``--out``, and
its ``inj_<row>.npz`` / ``dyn_<row>.npz`` samples give the marginals figure (skipped,
with a message, when they are absent). Without ``--run`` the report already in ``--out``
is used. Everything else is computed from ``report.json`` alone: ``summary.json``, the
figures, ``README.md`` (file list with sha256) and, with ``--blueprint``, the generated
block between the ``phase4b`` markers in BLUEPRINT.md.

``summary.json`` separates the quantities named by the pre-registered protocol
(BLUEPRINT.md section 14.4) from post hoc ``exploratory`` statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from straingauge.evaluate import accuracy

NAMES = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
LABELS = {
    "chirp_mass": r"$\mathcal{M}_c$",
    "mass_ratio": "$q$",
    "chi_eff": r"$\chi_\mathrm{eff}$",
    "luminosity_distance": "$d_L$",
    "cos_inclination": r"$\cos\iota$",
}
TEXT = {
    "chirp_mass": "M_c",
    "mass_ratio": "q",
    "chi_eff": "χ_eff",
    "luminosity_distance": "d_L",
    "cos_inclination": "cos ι",
}
# Okabe-Ito (colour-blind safe); one colour per method throughout
COLOURS = {"flow": "#E69F00", "is": "#0072B2", "dynesty": "#009E73", "truth": "#000000"}
CRITERIA = ("shift", "std_ratio", "js")
BEGIN = "<!-- BEGIN GENERATED: phase4b results (scripts/summarise_reference.py) -->"
END = "<!-- END GENERATED: phase4b results -->"
CONFIDENCE = 0.95


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def failed_criteria(m: Mapping[str, float]) -> list[str]:
    """Which of the pre-registered criteria (section 14.4) a pair fails."""
    lo, hi = accuracy.STD_RATIO_RANGE
    out = []
    if abs(m["median_shift"]) > accuracy.SHIFT_MAX:
        out.append("shift")
    if not lo <= m["std_ratio"] <= hi:
        out.append("std_ratio")
    if m["js"] > max(accuracy.JS_FLOOR_FACTOR * m["js_floor"], accuracy.JS_MIN):
        out.append("js")
    return out


def proportion(k: int, n: int) -> dict[str, Any]:
    """Fraction with a Clopper-Pearson interval at ``CONFIDENCE``."""
    if n == 0:
        return {"k": 0, "n": 0, "fraction": None, "ci": None}
    ci = stats.binomtest(k, n).proportion_ci(CONFIDENCE, method="exact")
    return {"k": k, "n": n, "fraction": k / n, "ci": [float(ci.low), float(ci.high)]}


def summarise(report: Mapping[str, Any]) -> dict[str, Any]:
    """Pre-registered aggregates and labelled exploratory statistics from a report."""
    recs = [r for r in report["injections"] if r["reliable"]]
    bins = [b["snr"] for b in report["by_snr"]]
    pairs = [(r, p, r["flow_vs_reference"][p]) for r in recs for p in NAMES]
    for _, _, m in pairs:  # the stored flag must follow the pre-registered rule
        assert m["agrees"] == (not failed_criteria(m))

    def prop(sel):
        sel = list(sel)
        return proportion(sum(m["agrees"] for _, _, m in sel), len(sel))

    cc = report["cross_check"]
    dyn = report["diagnostics"]
    ln_z = [
        {k: d[k] for k in ("row", "is", "dynesty", "dynesty_err", "is_minus_dynesty")}
        for d in dyn["log_evidence"]
    ]
    cross_rows = [d["row"] for d in ln_z]
    by_row = {r["row"]: r for r in report["injections"]}
    shifts = {p: np.array([r["flow_vs_reference"][p]["median_shift"] for r in recs]) for p in NAMES}
    rho = stats.spearmanr(shifts["chirp_mass"], shifts["chi_eff"])
    both = [
        (
            by_row[row]["flow_vs_reference"][p]["agrees"],
            dyn["flow_vs_dynesty"][str(row)][p]["agrees"],
        )
        for row in cross_rows
        for p in NAMES
    ]
    ratios = [m["std_ratio"] for _, _, m in pairs]
    return {
        "source": "report.json",
        "thresholds": {
            "median_shift_max": accuracy.SHIFT_MAX,
            "std_ratio_range": list(accuracy.STD_RATIO_RANGE),
            "js_floor_factor": accuracy.JS_FLOOR_FACTOR,
            "js_min_bits": accuracy.JS_MIN,
            "ess_floor": report["ess_floor"],
        },
        "confidence_interval": f"Clopper-Pearson {CONFIDENCE:g}",
        "n_injections": report["n_injections"],
        "n_reliable": len(recs),
        "unreliable": report["unreliable"],
        "ess_min": min(report["ess"].values()),
        "ess_max": max(report["ess"].values()),
        "reference_acceptance": {
            "rule": "IS vs dynesty meets the agreement criteria for every parameter on all "
            "cross-check injections (section 14.4)",
            "n_expected": cc["n_expected"],
            "n_run": cc["n"],
            "n_agreeing": cc["agreeing_injections"],
            "accepted": cc["reference_accepted"],
            "log_evidence": ln_z,
            "max_abs_ln_z_difference": max(abs(d["is_minus_dynesty"]) for d in ln_z),
        },
        "flow_vs_reference": {
            "overall": prop(pairs),
            "per_snr_bin": [
                {"snr": b, **prop(x for x in pairs if x[0]["bin"] == i)} for i, b in enumerate(bins)
            ],
            "per_parameter": {p: prop(x for x in pairs if x[1] == p) for p in NAMES},
            "per_parameter_and_bin": {
                p: [
                    prop(x for x in pairs if x[1] == p and x[0]["bin"] == i)
                    for i in range(len(bins))
                ]
                for p in NAMES
            },
        },
        "exploratory": {
            "label": "EXPLORATORY (post hoc, not pre-registered)",
            "failed_criterion_counts": {
                p: {
                    c: sum(c in failed_criteria(m) for _, q, m in pairs if q == p) for c in CRITERIA
                }
                for p in NAMES
            },
            "failed_criterion_counts_total": {
                c: sum(c in failed_criteria(m) for *_, m in pairs) for c in CRITERIA
            },
            "flow_wider_than_reference": {
                "definition": "std ratio (flow / reference) > 1",
                **proportion(sum(r > 1 for r in ratios), len(ratios)),
            },
            "spearman_shift_chirp_mass_vs_chi_eff": {
                "rho": float(rho.statistic),
                "p_value": float(rho.pvalue),
                "n": len(recs),
            },
            "flow_vs_is_against_flow_vs_dynesty": {
                "rows": cross_rows,
                "n_pairs": len(both),
                "same_verdict": sum(a == b for a, b in both),
                "both_agree": sum(a and b for a, b in both),
                "both_disagree": sum(not a and not b for a, b in both),
                "agree_vs_is_only": sum(a and not b for a, b in both),
                "agree_vs_dynesty_only": sum(b and not a for a, b in both),
            },
        },
    }


# ---------------------------------------------------------------------------- figures


def _bin_label(b: Sequence[float]) -> str:
    return f"[{b[0]:g}, {b[1]:g})"


def plot_agreement(summary):  # pragma: no cover - exercised by the smoke test
    import matplotlib.pyplot as plt

    fr = summary["flow_vs_reference"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 2]})

    def bars(ax, items, labels, title):
        x = np.arange(len(items))
        f = np.array([it["fraction"] for it in items])
        ci = np.array([it["ci"] for it in items])
        ax.bar(x, f, color=COLOURS["flow"], alpha=0.8, label="flow vs IS reference")
        ax.errorbar(x, f, yerr=[f - ci[:, 0], ci[:, 1] - f], fmt="none", ecolor="k", capsize=3)
        for xi, it in zip(x, items, strict=True):
            ax.text(xi, 1.02, f"{it['k']}/{it['n']}", ha="center", fontsize=8)
        ax.set(xticks=x, ylim=(0, 1.1), ylabel="fraction of pairs agreeing", title=title)
        ax.set_xticklabels(labels)

    bars(
        axes[0],
        [fr["per_parameter"][p] for p in NAMES],
        [LABELS[p] for p in NAMES],
        "per parameter",
    )
    bins = fr["per_snr_bin"]
    bars(axes[1], bins, [_bin_label(b["snr"]) for b in bins], "per optimal-SNR bin")
    axes[1].set_xlabel("optimal SNR")
    ax = axes[2]
    nb = len(bins)
    markers = "osD^v"
    for j, p in enumerate(NAMES):
        it = fr["per_parameter_and_bin"][p]
        x = np.arange(nb) + (j - 2) * 0.12
        f = np.array([i["fraction"] for i in it])
        ci = np.array([i["ci"] for i in it])
        ax.errorbar(
            x,
            f,
            yerr=[f - ci[:, 0], ci[:, 1] - f],
            fmt=markers[j],
            color="0.25",
            mfc="white" if j % 2 else "0.25",
            capsize=2,
            label=LABELS[p],
        )
    ax.set(
        xticks=np.arange(nb),
        ylim=(-0.05, 1.05),
        xlabel="optimal SNR",
        ylabel="fraction agreeing (4 injections per cell)",
        title="per parameter and SNR bin",
    )
    ax.set_xticklabels([_bin_label(b["snr"]) for b in bins])
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"Flow vs IS reference agreement ({summary['confidence_interval']} intervals)")
    fig.tight_layout()
    return fig


def plot_shift_ratio(report):  # pragma: no cover
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    recs = [r for r in report["injections"] if r["reliable"]]
    snr = np.array([r["snr"] for r in recs])
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True)
    lo, hi = accuracy.STD_RATIO_RANGE
    for j, p in enumerate(NAMES):
        sh = np.array([r["flow_vs_reference"][p]["median_shift"] for r in recs])
        ra = np.array([r["flow_vs_reference"][p]["std_ratio"] for r in recs])
        ok = np.array([r["flow_vs_reference"][p]["agrees"] for r in recs])
        for ax, y, band in (
            (axes[0, j], sh, (-accuracy.SHIFT_MAX, accuracy.SHIFT_MAX)),
            (axes[1, j], ra, (lo, hi)),
        ):
            ax.axhspan(*band, color="0.88", lw=0, label="pre-registered band")
            ax.scatter(
                snr[ok], y[ok], color=COLOURS["flow"], edgecolor="k", s=30, label="pair agrees"
            )
            ax.scatter(
                snr[~ok],
                y[~ok],
                facecolor="white",
                edgecolor=COLOURS["flow"],
                s=30,
                lw=1.5,
                label="pair disagrees",
            )
            ax.set_xscale("log")
            edges = sorted({e for b in report["by_snr"] for e in b["snr"]})
            ax.set_xticks(edges, [f"{e:g}" for e in edges])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axes[0, j].axhline(0, color="0.4", lw=0.6)
        axes[1, j].axhline(1, color="0.4", lw=0.6)
        axes[0, j].set_title(LABELS[p])
        axes[1, j].set_xlabel("optimal SNR")
    axes[0, 0].set_ylabel("median shift [reference std]")
    axes[1, 0].set_ylabel("std ratio (flow / reference)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Flow vs IS reference per injection")
    fig.tight_layout()
    return fig


def plot_cross_check(report, summary):  # pragma: no cover
    import matplotlib.pyplot as plt

    ln_z = summary["reference_acceptance"]["log_evidence"]
    rows = report["cross_check"]["rows"]
    fig = plt.figure(figsize=(17, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    d = np.array([z["is_minus_dynesty"] for z in ln_z])
    e = np.array([z["dynesty_err"] for z in ln_z])
    x = np.arange(len(ln_z))
    ax.errorbar(
        x,
        d,
        yerr=e,
        fmt="o",
        color=COLOURS["is"],
        ecolor=COLOURS["dynesty"],
        capsize=3,
        label="IS − dynesty (bars: dynesty ln Z error)",
    )
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set(
        xticks=x,
        ylabel=r"$\ln Z_\mathrm{IS} - \ln Z_\mathrm{dynesty}$",
        xlabel="cross-check row (optimal SNR)",
        title="log evidence",
    )
    ax.set_xticklabels([f"{r['row']}\n({r['snr']:.1f})" for r in rows], fontsize=8)
    ax.legend(fontsize=7)
    lo, hi = accuracy.STD_RATIO_RANGE

    def scaled(m, c):  # each criterion as a fraction of its pass limit (1 = limit)
        if c == "shift":
            return abs(m["median_shift"]) / accuracy.SHIFT_MAX
        if c == "std_ratio":
            r = np.log(m["std_ratio"])
            return r / np.log(hi) if r > 0 else r / np.log(lo)
        return m["js"] / max(accuracy.JS_FLOOR_FACTOR * m["js_floor"], accuracy.JS_MIN)

    titles = {
        "shift": "|median shift| / 0.2",
        "std_ratio": "log std ratio / log limit",
        "js": "JS / max(3 floor, 0.01)",
    }
    for k, c in enumerate(CRITERIA):
        ax = fig.add_subplot(gs[k + 1])
        v = np.array([[scaled(r["reference_vs_dynesty"][p], c) for p in NAMES] for r in rows])
        im = ax.imshow(v, cmap="cividis", vmin=0, vmax=1.5, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{v[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v[i, j] < 0.75 else "black",
                )
        ax.set(
            xticks=range(len(NAMES)), yticks=range(len(rows)), title=f"IS vs dynesty: {titles[c]}"
        )
        ax.set_xticklabels([LABELS[p] for p in NAMES])
        ax.set_yticklabels([str(r["row"]) for r in rows])
        fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of limit (pass ≤ 1)")
    fig.tight_layout()
    return fig


def plot_marginals(report, run):  # pragma: no cover
    import matplotlib.pyplot as plt

    rows = report["cross_check"]["rows"]
    fig, axes = plt.subplots(len(rows), len(NAMES), figsize=(16, 3 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        with np.load(run / f"inj_{r['row']}.npz") as f:
            flow, ref, truth = f["flow"], f["reference"], f["truth"]
        with np.load(run / f"dyn_{r['row']}.npz") as f:
            dy = f["samples"]
        for j, p in enumerate(NAMES):
            ax = axes[i, j]
            allv = np.concatenate([flow[:, j], ref[:, j], dy[:, j]])
            edges = np.linspace(*np.percentile(allv, [0.5, 99.5]), 41)
            for v, key, lab in (
                (ref, "is", "IS reference"),
                (dy, "dynesty", "dynesty"),
                (flow, "flow", "flow"),
            ):
                ax.hist(
                    v[:, j],
                    edges,
                    density=True,
                    histtype="step",
                    lw=1.4,
                    color=COLOURS[key],
                    label=lab,
                )
            ax.axvline(truth[j], color=COLOURS["truth"], ls="--", lw=1, label="truth")
            ax.set_yticks([])
            if i == len(rows) - 1:
                ax.set_xlabel(LABELS[p])
            if j == 0:
                ax.set_ylabel(f"row {r['row']}\nSNR {r['snr']:.1f}")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Cross-check injections: one-dimensional marginals")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------- text


def _f(v, d=2):
    return f"{v:.{d}f}"


def _pct(it):
    return f"{it['k']}/{it['n']} ({_f(it['fraction'])}, 95% CI {_f(it['ci'][0])}–{_f(it['ci'][1])})"


def blueprint_block(summary: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    """Markdown for the generated block of the Phase 4b results section."""
    acc = summary["reference_acceptance"]
    fr = summary["flow_vs_reference"]
    ex = summary["exploratory"]
    n_bins = len(fr["per_snr_bin"])
    per_bin_n = sorted({b["n_injections"] for b in report["by_snr"]})
    out = [
        "Generated by `scripts/summarise_reference.py` from `docs/results/phase4b/report.json` "
        "and `summary.json`.",
        "",
        "**Reference acceptance (pre-registered rule).** IS against dynesty met the agreement "
        f"criteria for every parameter on {acc['n_agreeing']} of {acc['n_expected']} "
        f"cross-check injections; reference accepted: **{acc['accepted']}**. "
        f"ESS ranged from {_f(summary['ess_min'], 0)} to {_f(summary['ess_max'], 0)} "
        f"(floor {summary['thresholds']['ess_floor']:g}); "
        f"unreliable injections: {len(summary['unreliable'])}.",
        "",
        "| Row | SNR | ln Z (IS) | ln Z (dynesty) | IS − dynesty |",
        "|---|---|---|---|---|",
    ]
    snr = {r["row"]: r["snr"] for r in report["injections"]}
    for z in acc["log_evidence"]:
        out.append(
            f"| {z['row']} | {_f(snr[z['row']], 1)} | {_f(z['is'], 3)} | "
            f"{_f(z['dynesty'], 3)} ± {_f(z['dynesty_err'], 3)} | "
            f"{z['is_minus_dynesty']:+.3f} |"
        )
    out += [
        "",
        f"**Flow against the IS reference.** Agreeing injection–parameter pairs, overall: "
        f"{_pct(fr['overall'])}.",
        "",
        "| Optimal-SNR bin | Agreeing pairs |",
        "|---|---|",
    ]
    out += [f"| {_bin_label(b['snr'])} | {_pct(b)} |" for b in fr["per_snr_bin"]]
    out += [
        "",
        "| Parameter | Agreeing pairs | Fails shift | Fails std ratio | Fails JS |",
        "|---|---|---|---|---|",
    ]
    fc = ex["failed_criterion_counts"]
    for p in NAMES:
        c = fc[p]
        out.append(
            f"| {TEXT[p]} | {_pct(fr['per_parameter'][p])} | {c['shift']} | "
            f"{c['std_ratio']} | {c['js']} |"
        )
    tot = ex["failed_criterion_counts_total"]
    most = max(CRITERIA, key=lambda c: tot[c])
    names = {"shift": "median shift", "std_ratio": "std ratio", "js": "JS divergence"}
    sp = ex["spearman_shift_chirp_mass_vs_chi_eff"]
    w = ex["flow_wider_than_reference"]
    b = ex["flow_vs_is_against_flow_vs_dynesty"]
    out += [
        "",
        "**EXPLORATORY (post hoc, not pre-registered).**",
        "",
        f"- Failed criteria over all pairs (a pair can fail several): median shift "
        f"{tot['shift']}, std ratio {tot['std_ratio']}, JS {tot['js']}; the most frequent "
        f"is the {names[most]} (per-parameter counts in the table above).",
        f"- Pairs where the flow is wider than the reference (std ratio > 1): {_pct(w)}.",
        f"- Spearman correlation between the M_c and χ_eff median shifts across injections: "
        f"ρ = {_f(sp['rho'])} (p = {sp['p_value']:.2g}, n = {sp['n']}).",
        f"- On the {len(b['rows'])} cross-check injections, flow-vs-IS and flow-vs-dynesty "
        f"give the same verdict for {b['same_verdict']} of {b['n_pairs']} pairs "
        f"(both agree {b['both_agree']}, both disagree {b['both_disagree']}, agree only "
        f"against IS {b['agree_vs_is_only']}, only against dynesty "
        f"{b['agree_vs_dynesty_only']}).",
        "",
        "**Limits.**",
        "",
        f"- {summary['n_injections']} injections, {', '.join(map(str, per_bin_n))} per SNR bin "
        f"over {n_bins} bins: no SNR trend is claimed.",
        f"- The reference was cross-checked with dynesty on {acc['n_run']} of "
        f"{summary['n_injections']} injections.",
        "- IS and dynesty share the likelihood implementation, so the cross-check validates "
        "the sampling, not the likelihood or the noise model (Phase 5).",
        "- The cause of the disagreements between the flow and the reference is not established.",
        "- Calibration passes in Phase 4a (section 14.3), while per-event agreement with the "
        "reference is lower: calibration and per-event accuracy are different properties.",
    ]
    return "\n".join(out)


def update_blueprint(path: str | Path, block: str) -> None:
    p = Path(path)
    s = p.read_text()
    if s.count(BEGIN) != 1 or s.count(END) != 1:
        raise ValueError(f"{p} needs exactly one pair of phase4b markers")
    a, b = s.index(BEGIN) + len(BEGIN), s.index(END)
    p.write_text(s[:a] + "\n" + block + "\n" + s[b:])


WRITTEN_BY = {
    "report.json": "copied from the run folder of `scripts/validate_stage_a_reference.py`",
    "selection.json": "copied from the run folder of `scripts/validate_stage_a_reference.py`",
    "input_projection.json": "`scripts/analyse_input_projection.py`",
    "input_projection.png": "`scripts/analyse_input_projection.py`",
}


def write_readme(out: str | Path, skipped: Sequence[str] = ()) -> None:
    """README.md listing every file in ``out`` (except itself) with its sha256, which
    script writes it, and the regenerate commands. Called by both Phase 4b scripts."""
    out = Path(out)
    files = sorted(
        p.name
        for p in out.iterdir()
        if p.is_file() and p.name != "README.md" and not p.name.startswith(".")
    )
    lines = [
        "# Phase 4b results",
        "",
        "Generated by `scripts/summarise_reference.py` and `scripts/analyse_input_projection.py`"
        "; do not edit by hand. Protocol: `docs/BLUEPRINT.md` section 14.4; results: section "
        "14.5 (14.5.1 for the exploratory input-projection follow-up).",
        "",
        "| File | sha256 | Written by |",
        "|---|---|---|",
    ]
    lines += [
        f"| `{f}` | `{sha256(out / f)}` | {WRITTEN_BY.get(f, '`scripts/summarise_reference.py`')} |"
        for f in files
    ]
    lines += [
        "",
        "`report.json` and `selection.json` are byte-identical copies of the run folder "
        "written by `scripts/validate_stage_a_reference.py` (Kaggle v1 importance sampling, "
        "dynesty cross-checks run locally). Samples (`*.npz`) are not committed.",
        "",
        "Regenerate (the summary, figures and the section 14.5 block):",
        "",
        "```bash",
        "python scripts/summarise_reference.py --run data/phase4b_run \\",
        "    --out docs/results/phase4b --blueprint docs/BLUEPRINT.md",
        "```",
        "",
        "Without `--run`, everything except `marginals.png` is rebuilt from `report.json`.",
        "",
        "Regenerate the exploratory input-projection analysis (section 14.5.1; needs the "
        "git-ignored trained weights, the bank and `data/phase4a`):",
        "",
        "```bash",
        "python scripts/analyse_input_projection.py --weights data/models/stage_a_weights.pt \\",
        "    --bank data/kaggle_bank --phase4a data/phase4a \\",
        "    --out docs/results/phase4b --blueprint docs/BLUEPRINT.md",
        "```",
    ]
    if skipped:
        lines += ["", "Not generated in the last summarise run: " + ", ".join(skipped) + "."]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def write_outputs(
    out: str | Path, run: str | Path | None = None, blueprint: str | Path | None = None
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if run is not None:
        run = Path(run)
        for f in ("report.json", "selection.json"):
            shutil.copyfile(run / f, out / f)
    report = json.loads((out / "report.json").read_text())
    summary = summarise(report)
    summary["report_sha256"] = sha256(out / "report.json")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    figs = {
        "agreement.png": plot_agreement(summary),
        "shift_and_std_ratio.png": plot_shift_ratio(report),
        "cross_check.png": plot_cross_check(report, summary),
    }
    skipped = []
    rows = [r["row"] for r in report["cross_check"]["rows"]]
    have = run is not None and all(
        (run / f"{k}_{r}.npz").exists() for r in rows for k in ("inj", "dyn")
    )
    if have:
        figs["marginals.png"] = plot_marginals(report, run)
    else:
        print("marginals.png skipped: the inj_/dyn_<row>.npz samples are not available")
        skipped.append("marginals.png (needs the samples; pass --run)")
        if (out / "marginals.png").exists():
            figs["marginals.png"] = None  # keep the existing figure listed
    for name, fig in figs.items():
        if fig is not None:
            fig.savefig(out / name, dpi=120, metadata={"Software": None})
            plt.close(fig)
    write_readme(out, skipped)
    if blueprint is not None:
        update_blueprint(blueprint, blueprint_block(summary, report))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=None, help="validate_stage_a_reference.py output folder")
    ap.add_argument("--out", default="docs/results/phase4b")
    ap.add_argument("--blueprint", default=None, help="BLUEPRINT.md to update between markers")
    args = ap.parse_args(argv)
    s = write_outputs(args.out, args.run, args.blueprint)
    acc = s["reference_acceptance"]
    print(
        f"reference accepted: {acc['accepted']}; flow vs reference agreeing pairs: "
        f"{_pct(s['flow_vs_reference']['overall'])}"
    )


if __name__ == "__main__":
    main()
