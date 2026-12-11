# ruff: noqa: E501
"""Phase 4d summary: detection metrics, mitigations and D1 to D3 (BLUEPRINT 14.8.5 to
14.8.7), with a generated BLUEPRINT block "14.9 Phase 4d results".

Manifest check first: refuses if the thresholds hash does not match, if any score or
mitigation file is missing or holds the wrong rows, or if the agreement stage is absent.
Everything except D1, D2 and D3 is descriptive. The 4c metric code
(``straingauge.robustness.paired``) gives shifts, JS exceedance and the M_c maximum |P-P|
deviation.

Example::

    python scripts/summarise_4d.py --run data/phase4c --eval data/phase4d_eval \\
        --out docs/results/phase4d --blueprint
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT = ROOT / "docs" / "BLUEPRINT.md"
BEGIN = "<!-- BEGIN GENERATED: phase4d results (scripts/summarise_4d.py) -->"
END = "<!-- END GENERATED: phase4d results -->"
HEADING = "### 14.9 Phase 4d results (measured)"
ALPHA = 0.05 / 3  # 14.8.7
D_CELL = "blip_H1_rho20_off+0.00_headline"
NAMES = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
MC, DL = 0, 3
SCORES = (("S_A", "s_a"), ("S_B", "s_b"), ("S_C", "s_c"))


class ManifestError(RuntimeError):
    """The evaluation outputs are incomplete or inconsistent."""


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- pure metrics


def tpr(scores: np.ndarray, threshold: float) -> float:
    return float(np.mean(np.asarray(scores) > threshold))


def auc_unpaired(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + P(tie) / 2 over all pairs (Mann-Whitney)."""
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def auc_paired(pos: np.ndarray, neg: np.ndarray) -> float:
    """Same-row comparison: mean of 1[pos > neg] + 1[pos == neg] / 2."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))


def fpr_by_stratum(
    scores: np.ndarray, rows: Sequence[int], groups: Mapping[str, Sequence[int]], th: float
) -> dict[str, dict[str, float]]:
    idx = {int(r): i for i, r in enumerate(rows)}
    out = {}
    for label, g in groups.items():
        s = np.asarray(scores)[[idx[int(r)] for r in g]]
        out[label] = {"n": int(len(s)), "fpr": tpr(s, th)}
    return out


def test_d1(k: int, n: int) -> dict[str, Any]:
    """D1: TPR > 0.8, one-sided exact binomial."""
    if int(n) != 1000:
        raise ValueError(f"D1 needs n = 1,000 rows, got {n}")
    r = stats.binomtest(int(k), int(n), 0.8, alternative="greater")
    return {"k": int(k), "n": int(n), "tpr": k / n, "p": float(r.pvalue),
            "alpha": ALPHA, "reject_h0": bool(r.pvalue < ALPHA)}  # fmt: skip


def d2_u(gated_mc: np.ndarray, ungated_mc: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """u_i = |M_c shift, gated| - 0.5 |M_c shift, ungated|, with the ungated shift used
    for rows S_A does not flag (so u = 0.5 |shift| there)."""
    g = np.where(flagged, gated_mc, ungated_mc)
    return np.abs(g) - 0.5 * np.abs(ungated_mc)


def test_d2(u: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    """D2: one-sided Wilcoxon signed-rank, median of u below 0 (``zero_method="wilcox"``
    drops u = 0). The effective n and the medians of u among S_A-flagged and unflagged
    rows are descriptive additions."""
    u, flagged = np.asarray(u, float), np.asarray(flagged, bool)
    if len(u) != 1000 or len(flagged) != 1000:
        raise ValueError(f"D2 needs n = 1,000 rows, got {len(u)}")
    r = stats.wilcoxon(u, alternative="less", zero_method="wilcox")

    def med(x):
        return float(np.median(x)) if len(x) else None

    return {"n": int(len(u)), "n_effective": int(np.sum(u != 0)),
            "median_u": float(np.median(u)), "W": float(r.statistic),
            "p": float(r.pvalue), "alpha": ALPHA, "reject_h0": bool(r.pvalue < ALPHA),
            "median_u_flagged": med(u[flagged]), "median_u_unflagged": med(u[~flagged]),
            "n_flagged": int(flagged.sum())}  # fmt: skip


def test_d3(k: int, n: int) -> dict[str, Any]:
    """D3: M1 false-positive rate on the clean rows below 0.03, one-sided exact binomial."""
    if int(n) != 1291:
        raise ValueError(f"D3 needs n = 1,291 rows, got {n}")
    r = stats.binomtest(int(k), int(n), 0.03, alternative="less")
    return {"k": int(k), "n": int(n), "fpr": k / n, "p": float(r.pvalue),
            "alpha": ALPHA, "reject_h0": bool(r.pvalue < ALPHA),
            "note": "pipeline check, not a finding"}  # fmt: skip


def mc_max_pp(ranks: np.ndarray, n_samples: int) -> float:
    from straingauge.robustness.paired import max_pp_deviation

    return max_pp_deviation(np.asarray(ranks, float)[:, MC] / n_samples)


def metrics_4c(shift: np.ndarray, js: np.ndarray, floor: np.ndarray, ranks: np.ndarray,
               n_samples: int) -> dict[str, Any]:  # fmt: skip
    """Median |shift| and JS exceedance for M_c and d_L, and the M_c max |P-P| deviation."""
    from straingauge.robustness.paired import js_threshold

    if len(shift) == 0:
        return {"n": 0}
    exceed = js > js_threshold(floor)
    return {
        "n": int(len(shift)),
        "median_abs_shift": {"chirp_mass": float(np.median(np.abs(shift[:, MC]))),
                             "luminosity_distance": float(np.median(np.abs(shift[:, DL])))},
        "js_exceedance": {"chirp_mass": float(np.mean(exceed[:, MC])),
                          "luminosity_distance": float(np.mean(exceed[:, DL]))},
        "mc_max_pp_deviation": mc_max_pp(ranks, n_samples),
    }  # fmt: skip


def m1(flag_cont: np.ndarray, flag_clean: np.ndarray, cont: Mapping[str, np.ndarray],
       clean_ranks: np.ndarray, n_samples: int) -> dict[str, Any]:  # fmt: skip
    """M1 abstention: retained fractions and the 4c metrics on retained rows."""
    keep, keep_c = ~np.asarray(flag_cont), ~np.asarray(flag_clean)
    sub = {k: np.asarray(cont[k])[keep] for k in ("shift", "js", "floor", "ranks")}
    return {
        "retained_fraction_contaminated": float(np.mean(keep)),
        "retained_fraction_clean": float(np.mean(keep_c)),
        "contaminated_retained": metrics_4c(
            sub["shift"], sub["js"], sub["floor"], sub["ranks"], n_samples
        ),  # fmt: skip
        "clean_retained_mc_max_pp_deviation": mc_max_pp(clean_ranks[keep_c], n_samples)
        if keep_c.any()
        else None,
    }


# ---------------------------------------------------------------- manifest


def check_manifest(ev: Path, results: Path, cells: Sequence[Any], rows_of: Any,
                   clean_rows: Sequence[int]) -> dict[str, Any]:  # fmt: skip
    """Raise :class:`ManifestError` listing every problem."""
    problems = []
    th, sh = results / "thresholds.json", results / "thresholds.sha256"
    if not (th.exists() and sh.exists()) or sha256(th) != sh.read_text().split()[0]:
        problems.append("thresholds.json missing or does not match thresholds.sha256")
    if not (ev / "agreement.json").exists():
        problems.append("agreement.json missing")
    expect = [("clean", list(clean_rows))] + [(c.name, list(rows_of(c))) for c in cells]
    for name, rows in expect:
        p = ev / "scores" / f"{name}.npz"
        if not p.exists():
            problems.append(f"scores/{name}.npz missing")
        elif [int(r) for r in np.load(p)["row"]] != [int(r) for r in rows]:
            problems.append(f"scores/{name}.npz holds different rows")
    for c in cells:
        if c.headline and not (ev / "mitigation" / f"{c.name}.npz").exists():
            problems.append(f"mitigation/{c.name}.npz missing")
    if list(ev.rglob("*.tmp*")):
        problems.append("temporary files present")
    if problems:
        raise ManifestError("; ".join(problems))
    return {"score_files": len(expect), "thresholds_sha256": sha256(th)}


# ---------------------------------------------------------------- analysis


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def analyse(run: Path, ev: Path, results: Path, sel: Mapping[str, Any]) -> dict[str, Any]:
    from straingauge.evaluate.calibration import rank_statistics
    from straingauge.robustness import design as D

    cal4d, s4c = _script("calibrate_4d"), _script("summarise_contamination")
    cells = D.grid_cells() + D.identity_cells()
    clean_rows = sorted(cal4d.evaluation_rows(sel))
    manifest = check_manifest(ev, results, cells, lambda c: D.rows_of(c, sel), clean_rows)
    th = json.loads((results / "thresholds.json").read_text())["thresholds"]
    agreement = json.loads((ev / "agreement.json").read_text())
    clean = load_npz(ev / "scores" / "clean.npz")
    cidx = {int(r): i for i, r in enumerate(clean["row"])}
    groups = {s["label"]: s["rows"] for s in sel["strata"]}
    in_strata = {int(r) for g in groups.values() for r in g}
    groups["headline_only"] = [r for r in sel["headline"]["rows"] if int(r) not in in_strata]

    detection, fallback = {}, {"clean": int(np.sum(clean["spin_fallback"]))}
    sc_all = {}
    for c in cells:
        z = load_npz(ev / "scores" / f"{c.name}.npz")
        sc_all[c.name] = z
        neg_idx = [cidx[int(r)] for r in z["row"]]
        detection[c.name] = {
            "n": int(len(z["row"])),
            **{f"tpr_{n}": tpr(z[k], th[n]) for n, k in SCORES},
            **{f"auc_paired_{n}": auc_paired(z[k], clean[k][neg_idx]) for n, k in SCORES},
            **{f"auc_unpaired_{n}": auc_unpaired(z[k], clean[k]) for n, k in SCORES},
        }
        fallback[c.name] = int(np.sum(z["spin_fallback"]))
    fpr = {n: fpr_by_stratum(clean[k], clean["row"], groups, th[n]) for n, k in SCORES}
    flag_clean = (clean["s_a"] > th["S_A"]) | (clean["s_b"] > th["S_B"])

    identity = {}
    for c in D.identity_cells():
        z = sc_all[c.name]
        idx = [cidx[int(r)] for r in z["row"]]
        identity[c.name] = {k: float(np.max(np.abs(z[k] - clean[k][idx]))) for _, k in SCORES}
    identity_ok = all(v == 0.0 for d in identity.values() for v in d.values())

    rec = s4c.clean_records(run)
    n_samples = int(next(iter(rec.values()))["samples"].shape[0])
    head_rows = [int(r) for r in sel["headline"]["rows"]]
    clean_ranks = rank_statistics(
        np.stack([rec[r]["samples"] for r in head_rows]),
        np.stack([rec[r]["theta"] for r in head_rows]),
    )
    head_flag_clean = flag_clean[[cidx[r] for r in head_rows]]
    mitig = {}
    for c in [c for c in cells if c.headline]:
        z = sc_all[c.name]
        cont = load_npz(run / "cells" / f"{c.name}.npz")
        flag = (z["s_a"] > th["S_A"]) | (z["s_b"] > th["S_B"])
        mt = load_npz(ev / "mitigation" / f"{c.name}.npz")
        fl = mt["flagged_s_a"].astype(bool)
        ranks_after = np.where(fl[:, None], mt["ranks_gated"], cont["ranks"])
        entry = {
            "m1": m1(flag, head_flag_clean, cont, clean_ranks, n_samples),
            "m2": {
                "gated_rows": int(fl.sum()),
                "gated": metrics_4c(mt["shift_gated"][fl], mt["js_gated"][fl],
                                    cont["floor"][fl], mt["ranks_gated"][fl], n_samples),
                "ungated_same_rows": metrics_4c(cont["shift"][fl], cont["js"][fl],
                                                cont["floor"][fl], cont["ranks"][fl], n_samples),
                "cell_mc_max_pp_after_gating": mc_max_pp(ranks_after, n_samples),
                "cell_mc_max_pp_ungated": mc_max_pp(cont["ranks"], n_samples),
                "control_cost": metrics_4c(mt["shift_control"][fl], mt["js_control"][fl],
                                           cont["floor"][fl], mt["ranks_control"][fl], n_samples),
            },
        }  # fmt: skip
        if "shift_oracle" in mt:
            entry["oracle"] = metrics_4c(mt["shift_oracle"], mt["js_oracle"], cont["floor"],
                                         mt["ranks_oracle"], n_samples)  # fmt: skip
        if c.name == D_CELL:
            u = d2_u(mt["shift_gated"][:, MC], cont["shift"][:, MC], fl)
            entry["d2_u"] = u.tolist()
            entry["d2_flagged"] = fl.tolist()
        mitig[c.name] = entry

    zd = sc_all[D_CELL]
    d1 = test_d1(int(np.sum(zd["s_a"] > th["S_A"])), len(zd["s_a"]))
    d2 = test_d2(np.array(mitig[D_CELL].pop("d2_u")), np.array(mitig[D_CELL].pop("d2_flagged")))
    d3 = test_d3(int(flag_clean.sum()), len(flag_clean))
    return {
        "manifest": manifest,
        "thresholds": th,
        "agreement": agreement,
        "fallback_local_used": bool(agreement.get("fallback_local")),
        "confirmatory": {"D1": d1, "D2": d2, "D3": d3, "alpha": ALPHA},
        "detection": detection,
        "fpr_clean_by_stratum": fpr,
        "m1_union_fpr_clean": float(np.mean(flag_clean)),
        "identity": {"max_abs_difference": identity, "pipeline_check_passed": identity_ok},
        "mitigation": mitig,
        "spin_fallback_rows": fallback,
        "descriptive_note": "Everything except D1, D2 and D3 is descriptive.",
    }


def fmt(x: float) -> str:
    return f"{x:.3g}"


def blueprint_block(s: Mapping[str, Any], commit: str) -> str:
    c = s["confirmatory"]
    head = [k for k in s["mitigation"]]
    lines = [
        BEGIN, "",
        f"Generated from `summary.json` (code commit `{commit[:7]}`). "
        f"Agreement check: {'passed' if s['agreement']['passed'] else 'FAILED'}"
        f"{'; fallback to locally computed samples used' if s['fallback_local_used'] else ''}. "
        f"Identity cells (pipeline check): {'pass' if s['identity']['pipeline_check_passed'] else 'FAIL'}.",
        "",
        f"**Confirmatory tests** (α = 0.05/3 = {fmt(ALPHA)}):",
        "",
        "| Test | Statistic | p | Reject H0 |",
        "|---|---|---|---|",
        f"| D1: S_A TPR > 0.8 on {D_CELL} | {c['D1']['k']}/{c['D1']['n']} = {fmt(c['D1']['tpr'])} "
        f"| {fmt(c['D1']['p'])} | {'yes' if c['D1']['reject_h0'] else 'no'} |",
        f"| D2: median u < 0 (detect-then-gate) | W {fmt(c['D2']['W'])}, median u "
        f"{fmt(c['D2']['median_u'])} | {fmt(c['D2']['p'])} | {'yes' if c['D2']['reject_h0'] else 'no'} |",
        f"| D3: M1 FPR < 0.03 on clean rows (pipeline check) | {c['D3']['k']}/{c['D3']['n']} = "
        f"{fmt(c['D3']['fpr'])} | {fmt(c['D3']['p'])} | {'yes' if c['D3']['reject_h0'] else 'no'} |",
        "",
        "**Detection on headline cells** (descriptive; TPR at the committed thresholds, paired AUC):",
        "",
        "| Cell | TPR S_A | TPR S_B | TPR S_C | AUC S_A | AUC S_B | AUC S_C |",
        "|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for k in head:
        d = s["detection"][k]
        lines.append(f"| {k} | " + " | ".join(
            [fmt(d[f"tpr_{n}"]) for n, _ in SCORES] + [fmt(d[f"auc_paired_{n}"]) for n, _ in SCORES]
        ) + " |")  # fmt: skip
    lines += ["", "**False-positive rate on the clean evaluation rows** (descriptive):", "",
              "| Group | n | S_A | S_B | S_C |", "|---|---|---|---|---|"]  # fmt: skip
    for g in s["fpr_clean_by_stratum"]["S_A"]:
        f = s["fpr_clean_by_stratum"]
        lines.append(f"| {g} | {f['S_A'][g]['n']} | " + " | ".join(fmt(f[n][g]["fpr"]) for n, _ in SCORES) + " |")  # fmt: skip
    lines += ["", "**Mitigations on headline cells** (descriptive; M_c median |shift| in clean "
              "posterior std):", "",
              "| Cell | M1 retained (cont / clean) | M1 retained median abs M_c shift | M2 gated rows "
              "| M2 median abs M_c shift, ungated → gated | control cost | oracle median abs M_c shift |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in head:
        m = s["mitigation"][k]
        r = m["m1"]["contaminated_retained"]
        g, u, ct = m["m2"]["gated"], m["m2"]["ungated_same_rows"], m["m2"]["control_cost"]
        o = m.get("oracle")
        lines.append(
            f"| {k} | {fmt(m['m1']['retained_fraction_contaminated'])} / "
            f"{fmt(m['m1']['retained_fraction_clean'])} | "
            f"{fmt(r['median_abs_shift']['chirp_mass']) if r['n'] else '—'} | {m['m2']['gated_rows']} | "
            + (f"{fmt(u['median_abs_shift']['chirp_mass'])} → {fmt(g['median_abs_shift']['chirp_mass'])}"
               if g["n"] else "—")
            + f" | {fmt(ct['median_abs_shift']['chirp_mass']) if ct['n'] else '—'} | "
            + (fmt(o["median_abs_shift"]["chirp_mass"]) if o else "—") + " |"
        )  # fmt: skip
    fb = s["spin_fallback_rows"]
    lines += ["", f"Spin-split fallback rows (descriptive): {sum(v for k, v in fb.items() if k != 'clean')} "
              f"in contaminated cells, {fb['clean']} in clean evaluation rows.", "",
              "Everything except D1, D2 and D3 is descriptive.", "", END]  # fmt: skip
    return "\n".join(lines) + "\n"


def write_blueprint(block: str, path: Path = BLUEPRINT) -> None:
    t = path.read_text()
    if BEGIN in t:
        a, b = t.index(BEGIN), t.index(END) + len(END) + 1
        t = t[:a] + block + t[b:]
    else:
        k = "## 15. Risks and Mitigations"
        t = t.replace(k, f"{HEADING}\n\n{block}\n{k}", 1)
    path.write_text(t)


def git_state() -> tuple[str, bool]:
    c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    d = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return c.stdout.strip(), bool(d.stdout.strip())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=Path("data/phase4c"))
    ap.add_argument("--eval", type=Path, default=Path("data/phase4d_eval"))
    ap.add_argument("--out", type=Path, default=Path("docs/results/phase4d"))
    ap.add_argument("--selection", default="docs/results/phase4c/selection.json")
    ap.add_argument("--blueprint", action="store_true")
    a = ap.parse_args(argv)
    sel = json.loads(Path(a.selection).read_text())
    try:
        s = analyse(a.run, a.eval, a.out, sel)
    except ManifestError as e:
        print(f"refusing: {e}")
        return 2
    commit, dirty = git_state()
    s["code"] = {"commit": commit, "dirty": dirty}
    s["inputs_sha256"] = {
        str(p.relative_to(a.eval)): sha256(p) for p in sorted(a.eval.rglob("*")) if p.is_file()
    }
    (a.out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    block = blueprint_block(s, commit)
    (a.out / "blueprint_block.md").write_text(block)
    if a.blueprint:
        write_blueprint(block)
    print(json.dumps(s["confirmatory"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
