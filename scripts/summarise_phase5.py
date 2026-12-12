# ruff: noqa: E501
"""Phase 5 summary (BLUEPRINT.md 14.10 items 6 and 7, amendments A1 to A12).

The manifest check runs first. Then the confirmatory tests E1 to E4 exactly as frozen
(alpha = 0.05/4 = 0.0125, n >= 300 for every test) and the item 6 descriptive outputs.
Strata of Omicron snr apply to the R2 arms only (A6). Writes ``summary.json``; with
``--blueprint`` it also writes the generated block of "14.11 Phase 5 results".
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
RESULTS_4D = ROOT / "docs" / "results" / "phase4d"
ALPHA = 0.05 / 4
N_MIN = 300
E4_MIN_FLAGGED = 100
E1_P0, E2_P0, E3_P0 = 0.05, 0.5, 0.5
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
STRATA = ((10.0, 20.0), (20.0, 50.0), (50.0, 100.0))  # [10, 20), [20, 50), [50, 100]
MC = 0
N_SAMPLES = 1000
PARAMETERS = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
BEGIN = "<!-- BEGIN GENERATED: phase5 results -->"
END = "<!-- END GENERATED: phase5 results -->"


class ManifestError(RuntimeError):
    pass


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _need(n: int, name: str) -> None:
    if n < N_MIN:
        raise ValueError(f"{name}: n = {n} < {N_MIN}")


def binom(k: int, n: int, p0: float, alternative: str, name: str) -> dict[str, Any]:
    _need(n, name)
    p = float(stats.binomtest(int(k), int(n), p0, alternative=alternative).pvalue)
    return {"k": int(k), "n": int(n), "rate": k / n, "p0": p0, "alternative": alternative,
            "p": p, "alpha": ALPHA, "reject_h0": p < ALPHA}  # fmt: skip


def test_e1(flag_m1_r1: np.ndarray) -> dict[str, Any]:
    """M1 false-positive rate on all R1 rows below 0.05."""
    f = np.asarray(flag_m1_r1, bool)
    return binom(int(f.sum()), len(f), E1_P0, "less", "E1")


def test_e2(flag_a_blip: np.ndarray) -> dict[str, Any]:
    f = np.asarray(flag_a_blip, bool)
    return binom(int(f.sum()), len(f), E2_P0, "greater", "E2")


def test_e3(flag_b_scatter: np.ndarray) -> dict[str, Any]:
    f = np.asarray(flag_b_scatter, bool)
    return binom(int(f.sum()), len(f), E3_P0, "greater", "E3")


def e4_u(
    gated_mc: np.ndarray, ungated_mc: np.ndarray, ungated_std_mc: np.ndarray, truth_mc: np.ndarray
) -> np.ndarray:
    """u_i = (|gated median - truth| - |ungated median - truth|) / ungated std (M_c)."""
    return (np.abs(gated_mc - truth_mc) - np.abs(ungated_mc - truth_mc)) / ungated_std_mc


def test_e4(u: np.ndarray, n_arm: int) -> dict[str, Any]:
    """One-sided Wilcoxon signed-rank, median of u below 0, on S_A-flagged R2-blip rows."""
    _need(n_arm, "E4")
    u = np.asarray(u, float)
    out: dict[str, Any] = {"n_arm": int(n_arm), "n_flagged": int(len(u)), "alpha": ALPHA}
    if len(u) < E4_MIN_FLAGGED:
        return {
            **out,
            "testable": False,
            "reject_h0": False,
            "note": f"fewer than {E4_MIN_FLAGGED} flagged rows",
        }
    r = stats.wilcoxon(u, alternative="less", zero_method="wilcox")
    return {**out, "testable": True, "n_effective": int(np.sum(u != 0)), "median_u": float(np.median(u)),
            "W": float(r.statistic), "p": float(r.pvalue), "reject_h0": bool(r.pvalue < ALPHA)}  # fmt: skip


def strata_masks(arm: str, omicron_snr: np.ndarray) -> dict[str, np.ndarray]:
    """Omicron-snr strata, R2 arms only (amendment A6); R0 and R1 are reported overall."""
    if not arm.startswith("R2"):
        return {}
    s = np.asarray(omicron_snr, float)
    out = {}
    for k, (lo, hi) in enumerate(STRATA):
        last = k == len(STRATA) - 1
        out[f"snr{lo:g}-{hi:g}"] = (s >= lo) & ((s <= hi) if last else (s < hi))
    return out


def m1_retained(flag_a: np.ndarray, flag_b: np.ndarray) -> float:
    return float(np.mean(~(np.asarray(flag_a, bool) | np.asarray(flag_b, bool))))


def posterior_metrics(
    med: np.ndarray, std: np.ndarray, rank: np.ndarray, truth: np.ndarray
) -> dict[str, Any]:
    from straingauge.robustness.paired import max_pp_deviation

    ok = np.all(np.isfinite(med), axis=1)
    if not ok.any():
        return {"n": 0}
    z = np.abs(med[ok] - truth[ok]) / std[ok]
    return {
        "n": int(ok.sum()),
        "mc_max_pp_deviation": float(max_pp_deviation(rank[ok, MC].astype(float) / N_SAMPLES)),
        "median_abs_bias": dict(zip(PARAMETERS, np.median(z, axis=0).tolist(), strict=True)),
    }


def auc_unpaired(pos: np.ndarray, neg: np.ndarray) -> float:
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def describe(
    arm: str, z: Mapping[str, np.ndarray], r1: Mapping[str, np.ndarray] | None
) -> dict[str, Any]:
    out: dict[str, Any] = {"n": int(len(z["row"]))}
    for name, key in (("S_A", "flag_a"), ("S_B", "flag_b"), ("S_C", "flag_c")):
        out[f"tpr_{name}"] = float(np.mean(z[key]))
    if r1 is not None and arm != "R1":
        out["auc_unpaired_vs_R1"] = {
            s: auc_unpaired(z[k], r1[k])
            for s, k in (("S_A", "s_a"), ("S_B", "s_b"), ("S_C", "s_c"))
        }
    out["m1_retained_fraction"] = m1_retained(z["flag_a"], z["flag_b"])
    out["ungated"] = posterior_metrics(
        z["ungated_median"], z["ungated_std"], z["ungated_rank"], z["theta"]
    )
    fl = np.asarray(z["flag_a"], bool)
    out["m2"] = {
        "gated_rows": int(fl.sum()),
        "ungated_same_rows": posterior_metrics(
            z["ungated_median"][fl], z["ungated_std"][fl], z["ungated_rank"][fl], z["theta"][fl]
        ),
        "gated": posterior_metrics(
            z["gated_median"][fl], z["gated_std"][fl], z["gated_rank"][fl], z["theta"][fl]
        ),
    }
    if arm == "R2-blip":
        out["oracle"] = posterior_metrics(
            z["oracle_median"], z["oracle_std"], z["oracle_rank"], z["theta"]
        )
    out["strata"] = {}
    for s, m in strata_masks(arm, z["omicron_snr"]).items():
        sub = {k: v[m] for k, v in z.items()}
        out["strata"][s] = {"n": int(m.sum()),
                            "ungated": posterior_metrics(sub["ungated_median"], sub["ungated_std"], sub["ungated_rank"], sub["theta"]),
                            **{f"tpr_{n}": (float(np.mean(sub[k])) if m.any() else None) for n, k in (("S_A", "flag_a"), ("S_B", "flag_b"), ("S_C", "flag_c"))}}  # fmt: skip
    return out


def check_manifest(out: Path, results: Path = RESULTS_4D) -> dict[str, Any]:
    """Raise :class:`ManifestError` listing every problem."""
    problems = []
    th, sh = results / "thresholds.json", results / "thresholds.sha256"
    if not (th.exists() and sh.exists()) or sha256(th) != sh.read_text().split()[0]:
        problems.append("thresholds.json missing or does not match thresholds.sha256")
    chk = out / "check.json"
    if not chk.exists() or not json.loads(chk.read_text()).get("all_finite"):
        problems.append("check.json missing or reports a non-finite datum")
    rec_p, tab_p = out / "selection" / "record.json", out / "selection" / "table.json"
    if not (rec_p.exists() and tab_p.exists()):
        problems.append("selection record or table missing")
    else:
        table = json.loads(tab_p.read_text())
        run = _script("phase5_run")
        for arm in ARMS:
            want = [int(r["row"]) for r in table if r["arm"] == arm]
            z = run.load_arm(out, "scores", arm)
            got = [int(r) for r in z["row"]] if z else []
            if got != want:
                problems.append(f"scores of {arm} hold {len(got)} rows, selection {len(want)}")
    if list(out.rglob("*.tmp*")):
        problems.append("temporary files present")
    if problems:
        raise ManifestError("; ".join(problems))
    return {"thresholds_sha256": sha256(th)}


def analyse(out: Path) -> dict[str, Any]:
    manifest = check_manifest(out)
    run = _script("phase5_run")
    z = {arm: run.load_arm(out, "scores", arm) for arm in ARMS}
    r1, blip, sc = z["R1"], z["R2-blip"], z["R2-scatter"]
    fl = np.asarray(blip["flag_a"], bool)
    u = e4_u(
        blip["gated_median"][fl, MC],
        blip["ungated_median"][fl, MC],
        blip["ungated_std"][fl, MC],
        blip["theta"][fl, MC],
    )
    record = json.loads((out / "selection" / "record.json").read_text())
    return {
        "tests": {
            "E1": test_e1(np.asarray(r1["flag_a"], bool) | np.asarray(r1["flag_b"], bool)),
            "E2": test_e2(blip["flag_a"]),
            "E3": test_e3(sc["flag_b"]),
            "E4": test_e4(u, len(blip["row"])),
            "alpha": ALPHA,
        },
        "arms": {arm: describe(arm, z[arm], r1) for arm in ARMS},
        "selection": {
            "blocks": record["blocks"],
            "arms": record["arms"],
            "time_columns": record.get("time_columns"),
        },
        "manifest": manifest,
        "spin_fallback_rows": {arm: int(np.sum(z[arm]["spin_fallback"])) for arm in ARMS},
    }


def fmt(x: Any) -> str:
    return "—" if x is None else f"{x:.3g}"


def blueprint_block(s: Mapping[str, Any], commit: str) -> str:
    t = s["tests"]
    lines = [BEGIN, "", f"Generated by `scripts/summarise_phase5.py` from `docs/results/phase5/summary.json` (code {commit[:7]}).", "",
             f"**Confirmatory tests** (alpha = {fmt(t['alpha'])}):", ""]  # fmt: skip
    for k in ("E1", "E2", "E3"):
        e = t[k]
        lines.append(
            f"- {k}: k/n = {e['k']}/{e['n']} = {fmt(e['rate'])} against {e['p0']} ({e['alternative']}), p = {fmt(e['p'])}; reject H0: {e['reject_h0']}."
        )
    e4 = t["E4"]
    if e4["testable"]:
        lines.append(
            f"- E4: {e4['n_flagged']} flagged rows (n effective {e4['n_effective']}), median u = {fmt(e4['median_u'])}, W = {fmt(e4['W'])}, p = {fmt(e4['p'])}; reject H0: {e4['reject_h0']}."
        )
    else:
        lines.append(
            f"- E4: not testable ({e4['n_flagged']} flagged rows < {E4_MIN_FLAGGED}); counts as not rejected."
        )
    lines += ["", "**Per arm** (descriptive):", "",
              "| Arm | n | TPR S_A | TPR S_B | TPR S_C | M1 retained | M_c max P-P dev. | median abs bias M_c | M2 gated rows |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, a in s["arms"].items():
        u = a["ungated"]
        lines.append(f"| {arm} | {a['n']} | {fmt(a['tpr_S_A'])} | {fmt(a['tpr_S_B'])} | {fmt(a['tpr_S_C'])} | {fmt(a['m1_retained_fraction'])} | "
                     f"{fmt(u.get('mc_max_pp_deviation'))} | {fmt(u.get('median_abs_bias', {}).get('chirp_mass'))} | {a['m2']['gated_rows']} |")  # fmt: skip
    lines += [
        "",
        f"Selected blocks: {len(s['selection']['blocks'])}. Counts per exclusion rule and all other outputs are in `summary.json`.",
        "",
        "Everything except E1 to E4 is descriptive.",
        "",
        END,
    ]
    return "\n".join(lines)


def write_blueprint(block: str, path: Path = BLUEPRINT) -> None:
    t = path.read_text()
    if BEGIN in t:
        i, j = t.index(BEGIN), t.index(END) + len(END)
        t = t[:i] + block + t[j:]
    else:
        k = "\n## 15. Risks and Mitigations"
        i = t.index(k)
        t = (
            t[:i].rstrip("\n")
            + "\n\n### 14.11 Phase 5 results (measured)\n\n"
            + block
            + "\n"
            + t[i:]
        )
    path.write_text(t)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, help="the phase5 output folder")
    ap.add_argument(
        "--from-summary",
        type=Path,
        help="render the block from an existing summary.json (no analysis)",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "phase5")
    ap.add_argument("--blueprint", action="store_true")
    ap.add_argument("--commit", default=None, help="code commit (default: git HEAD)")
    ap.add_argument("--weights", type=Path, help="stage A weights, hashed into the summary")
    a = ap.parse_args(argv)
    if a.from_summary:
        s = json.loads(a.from_summary.read_text())
        block = blueprint_block(s, s["code"]["commit"])
        if a.blueprint:
            (a.out / "blueprint_block.md").write_text(block + "\n")
            write_blueprint(block)
        print(block)
        return 0
    if a.run is None:
        ap.error("--run or --from-summary is required")
    s = analyse(a.run)
    commit = (
        a.commit
        or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    s["code"] = {"commit": commit}
    if a.weights:
        s["manifest"]["weights_sha256"] = sha256(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s["tests"], indent=2))
    if a.blueprint:
        block = blueprint_block(s, commit)
        (a.out / "blueprint_block.md").write_text(block + "\n")
        write_blueprint(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
