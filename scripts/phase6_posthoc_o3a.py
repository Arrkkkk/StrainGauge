# ruff: noqa: E501
"""Post hoc analyses of the Phase 5 O3a outputs (BLUEPRINT.md 14.12 (h); tag phase6-prereg).

POST HOC, NOT PRE-REGISTERED. Declared in 14.12 (h) before any of them was computed,
after the Phase 5 results were seen. Reads the 06b outputs (``phase5/scores`` and
``phase5/datums``), ``docs/results/phase4d/thresholds.json`` (flag = score > threshold),
``docs/results/phase5/summary.json`` and ``docs/results/phase5/post_hoc.json``, and
writes ``docs/results/phase6/posthoc_o3a.json``.

Groups are every arm overall ("all") and every stretch-status group of 14.11.2
(clean, mixed, bad, R1_n<4, no_R1; R0 has no GPS time, so only "all").

1. Wilson 95% intervals for the flag rates of S_A, S_B, S_C and M1 (S_A or S_B), per group.
2. Bootstrap 95% percentile intervals, 10,000 resamples with one
   ``numpy.random.default_rng(20261803)`` consumed in a fixed order (arms, then groups,
   then the row sets below). Rows are resampled within each group. Groups with fewer
   than 10 rows are skipped and listed. Row sets: the group's rows for the ungated
   (and, for R2-blip, oracle) medians; the group's gated (S_A-flagged) rows for the
   gated medians, the M2 change and the paired M2 effect.
3. Paired M2 effect on the same gated rows: d_i = gated bias - ungated bias per row;
   median of d, share of d < 0, and a bootstrap interval of the median of d.
4. Median bias |median - truth| / std of the same posterior's samples, for all five
   parameters, ungated, gated (gated rows) and, for R2-blip, oracle.
   M2 change = median gated bias - median ungated bias on the gated rows.
5. ROC curves (false- and true-positive rates as arrays) and AUC, for S_A, S_B and S_C,
   R1 against each glitch arm: overall (all R1 rows against all of the arm's rows) and
   in clean bins (clean-bin R1 rows against the arm's clean-bin rows). The clean-bin
   S_A curves are circular, because status is defined by the R1 S_A flags.
6. Sensitivity of the stretch-status finding (claim C4) on the full grid of status
   cutoffs (0.1/0.9, 0.05/0.95, 0.2/0.8) by bin size (4,096, 2,048, 8,192 s): bins by
   status, the permutation check with the 14.11.2 settings (2,000 shuffles,
   ``default_rng(0)``) in every cell, and per arm and status the n and the S_A and S_B
   flag rates.

Guards (raise :class:`GuardError`): the recomputed Phase 5 flag rates and ungated M_c
medians must match ``summary.json`` (the 14.11.2 guards), the recomputed 14.11.2
breakdown must equal ``post_hoc.json``, and the baseline grid cell (0.1/0.9, 4,096 s)
must reproduce ``post_hoc.json`` exactly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
GLITCH_ARMS = ("R2-blip", "R2-scatter")
PARAMETERS = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
SCORES = (("S_A", "s_a"), ("S_B", "s_b"), ("S_C", "s_c"))
N_BOOT, BOOT_SEED, BOOT_MIN_N = 10_000, 20261803, 10
Z95 = float(stats.norm.ppf(0.975))
CUTOFFS = ((0.1, 0.9), (0.05, 0.95), (0.2, 0.8))
BIN_SIZES = (4096.0, 2048.0, 8192.0)
BASELINE = (0.1, 0.9, 4096.0)
GRID_STATUSES = ("clean", "mixed", "bad", "R1_n<4", "no_R1")


class GuardError(RuntimeError):
    pass


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ph5 = _script("phase5_post_hoc")
sm5 = _script("summarise_phase5")


# ---------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = Z95) -> dict[str, Any]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {
        "k": int(k),
        "n": int(n),
        "rate": p,
        "lo": max(0.0, centre - half),
        "hi": min(1.0, centre + half),
    }


def bias(med: np.ndarray, std: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """|median - truth| / std per row and parameter, [N, 5]; NaN where no posterior."""
    return np.abs(np.asarray(med, float) - np.asarray(theta, float)) / np.asarray(std, float)


def boot_median(x: np.ndarray, idx: np.ndarray) -> list[float]:
    """95% percentile interval of the median of ``x`` over the resampled rows ``idx`` [B, n]."""
    m = np.median(x[idx], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def roc(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    """ROC points (one per distinct score, descending, from (0, 0) to (1, 1)) and AUC.

    AUC is the Mann-Whitney statistic (ties count half), as in Phase 5; it equals the
    trapezoidal area under these points.
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return {"n_pos": int(len(pos)), "n_neg": int(len(neg)), "fpr": [], "tpr": [], "auc": None}
    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = [0.0] + [float(np.mean(pos >= t)) for t in thr]
    fpr = [0.0] + [float(np.mean(neg >= t)) for t in thr]
    return {"n_pos": int(len(pos)), "n_neg": int(len(neg)), "fpr": fpr, "tpr": tpr,
            "auc": sm5.auc_unpaired(pos, neg)}  # fmt: skip


# ---------------------------------------------------------------- status (parametrised)


def bin_status(
    r1_bins: np.ndarray, r1_flags: np.ndarray, clean_below: float, bad_above: float
) -> dict[float, dict[str, Any]]:
    """14.11.2 status table with the given cutoffs (``ph5.bin_status`` at 0.1/0.9)."""
    out = {}
    for b in np.unique(r1_bins):
        m = r1_bins == b
        n, rate = int(m.sum()), float(np.mean(r1_flags[m]))
        if n < ph5.MIN_R1:
            st = "R1_n<4"
        else:
            st = "clean" if rate < clean_below else "bad" if rate > bad_above else "mixed"
        out[float(b)] = {"n_R1": n, "r1_flag_rate": rate, "status": st}
    return out


def arm_statuses(
    gps: Mapping[str, np.ndarray],
    fa_r1: np.ndarray,
    clean_below: float,
    bad_above: float,
    size: float,
):
    r1_bins = np.floor(np.asarray(gps["R1"], float) / size)
    table = bin_status(r1_bins, fa_r1, clean_below, bad_above)
    st = {}
    for a in ARMS:
        g = np.asarray(gps[a], float)
        st[a] = ph5.statuses(
            None if a == "R0" or not np.isfinite(g).any() else np.floor(g / size), table, len(g)
        )
    return st, table, r1_bins


# ---------------------------------------------------------------- analyses


def flags(
    sc: Mapping[str, Mapping[str, np.ndarray]], th: Mapping[str, float]
) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for a, z in sc.items():
        f = {s: np.asarray(z[k]) > th[s] for s, k in SCORES}
        f["M1"] = f["S_A"] | f["S_B"]
        out[a] = f
    return out


def group_masks(st: np.ndarray) -> dict[str, np.ndarray]:
    m = {"all": np.ones(len(st), bool)}
    for s in ph5.STATUSES:
        if s != "no_gps" and (st == s).any():
            m[s] = st == s
    return m


def wilson_table(fl, masks) -> dict[str, Any]:
    return {a: {g: {s: wilson(int(fl[a][s][m].sum()), int(m.sum())) for s in ("S_A", "S_B", "S_C", "M1")}
                for g, m in masks[a].items()} for a in ARMS}  # fmt: skip


def _med(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def bias_tables(sc, fl, masks) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Items 2 to 4: median biases, M2 change and paired effect, and their bootstrap intervals."""
    rng = np.random.default_rng(BOOT_SEED)
    med_out: dict[str, Any] = {}
    paired_out: dict[str, Any] = {}
    skipped: list[dict[str, Any]] = []
    for a in ARMS:
        z = sc[a]
        b_un = bias(z["ungated_median"], z["ungated_std"], z["theta"])
        b_ga = bias(z["gated_median"], z["gated_std"], z["theta"])
        b_or = bias(z["oracle_median"], z["oracle_std"], z["theta"]) if a == "R2-blip" else None
        gated = fl[a]["S_A"] & np.all(np.isfinite(b_ga), axis=1)
        med_out[a], paired_out[a] = {}, {}
        for g, m in masks[a].items():
            rows = np.flatnonzero(m & np.all(np.isfinite(b_un), axis=1))
            grows = np.flatnonzero(m & gated)
            res: dict[str, Any] = {
                "n": int(len(rows)),
                "n_gated": int(len(grows)),
                "ungated": {},
                "gated": {},
                "m2_change": {},
            }
            if b_or is not None:
                res["oracle"] = {}
            for j, p in enumerate(PARAMETERS):
                res["ungated"][p] = {"median": _med(b_un[rows, j])}
                res["gated"][p] = {"median": _med(b_ga[grows, j])}
                ug = _med(b_un[grows, j])
                gg = res["gated"][p]["median"]
                res["m2_change"][p] = {"median_gated_minus_median_ungated": None if gg is None or ug is None else gg - ug,
                                       "ungated_median_same_rows": ug}  # fmt: skip
                if b_or is not None:
                    res["oracle"][p] = {"median": _med(b_or[rows, j])}
            # bootstrap: group rows
            if len(rows) >= BOOT_MIN_N:
                idx = rows[rng.integers(0, len(rows), size=(N_BOOT, len(rows)))]
                for j, p in enumerate(PARAMETERS):
                    res["ungated"][p]["ci95"] = boot_median(b_un[:, j], idx)
                    if b_or is not None:
                        res["oracle"][p]["ci95"] = boot_median(b_or[:, j], idx)
            else:
                skipped.append({"arm": a, "group": g, "rows": "group", "n": int(len(rows))})
            # bootstrap: gated rows (gated medians, M2 change, paired effect)
            pe: dict[str, Any] = {"n_gated": int(len(grows))}
            if len(grows):
                for j, p in enumerate(PARAMETERS):
                    d = b_ga[grows, j] - b_un[grows, j]
                    pe[p] = {
                        "median_d": float(np.median(d)),
                        "share_d_below_0": float(np.mean(d < 0)),
                    }
            if len(grows) >= BOOT_MIN_N:
                gidx = grows[rng.integers(0, len(grows), size=(N_BOOT, len(grows)))]
                for j, p in enumerate(PARAMETERS):
                    res["gated"][p]["ci95"] = boot_median(b_ga[:, j], gidx)
                    ch = np.median(b_ga[gidx, j], axis=1) - np.median(b_un[gidx, j], axis=1)
                    res["m2_change"][p]["ci95"] = [
                        float(np.percentile(ch, 2.5)),
                        float(np.percentile(ch, 97.5)),
                    ]
                    pe[p]["median_d_ci95"] = boot_median(b_ga[:, j] - b_un[:, j], gidx)
            elif len(grows):
                skipped.append({"arm": a, "group": g, "rows": "gated", "n": int(len(grows))})
            med_out[a][g] = res
            paired_out[a][g] = pe
    return med_out, paired_out, skipped


def roc_tables(sc, masks) -> dict[str, Any]:
    out: dict[str, Any] = {}
    r1 = sc["R1"]
    for a in GLITCH_ARMS:
        out[a] = {}
        for setting in ("overall", "clean_bins"):
            out[a][setting] = {}
            neg_m = (
                masks["R1"]["all"]
                if setting == "overall"
                else masks["R1"].get("clean", np.zeros(len(r1["row"]), bool))
            )
            pos_m = (
                masks[a]["all"]
                if setting == "overall"
                else masks[a].get("clean", np.zeros(len(sc[a]["row"]), bool))
            )
            for s, k in SCORES:
                c = roc(np.asarray(sc[a][k])[pos_m], np.asarray(r1[k])[neg_m])
                c["circular"] = bool(setting == "clean_bins" and s == "S_A")
                out[a][setting][s] = c
    out["note"] = (
        "negatives: R1 rows (overall: all; clean_bins: R1 rows in clean bins); positives: the arm's rows "
        "in the same setting. clean_bins S_A curves are circular: status is defined by the R1 S_A flags."
    )
    return out


def grid_cell(gps, fl, clean_below, bad_above, size) -> dict[str, Any]:
    st, table, r1_bins = arm_statuses(gps, fl["R1"]["S_A"], clean_below, bad_above, size)
    cell: dict[str, Any] = {
        "clean_below": clean_below, "bad_above": bad_above, "bin_s": size,
        "bins_by_status": {s: sum(v["status"] == s for v in table.values()) for s in ("clean", "mixed", "bad", "R1_n<4")},
        "permutation": ph5.permutation(r1_bins, fl["R1"]["S_A"]),
        "arms": {},
    }  # fmt: skip
    for a in ("R1", *GLITCH_ARMS):
        cell["arms"][a] = {}
        for s in GRID_STATUSES:
            m = st[a] == s
            if m.any():
                cell["arms"][a][s] = {"n": int(m.sum()), "flag_rate_S_A": float(fl[a]["S_A"][m].mean()),
                                      "flag_rate_S_B": float(fl[a]["S_B"][m].mean())}  # fmt: skip
    return cell


def check_baseline(cell: Mapping[str, Any], post_hoc: Mapping[str, Any]) -> None:
    """The baseline grid cell must reproduce post_hoc.json exactly."""
    if cell["bins_by_status"] != post_hoc["bins_by_status"]:
        raise GuardError("baseline cell: bins_by_status differs from post_hoc.json")
    if cell["permutation"] != post_hoc["permutation"]:
        raise GuardError("baseline cell: permutation differs from post_hoc.json")
    for a, groups in cell["arms"].items():
        for s, g in groups.items():
            ref = post_hoc["arms"][a].get(s)
            if ref is None or any(g[k] != ref[k] for k in ("n", "flag_rate_S_A", "flag_rate_S_B")):
                raise GuardError(f"baseline cell: {a} {s} differs from post_hoc.json")
    for a in cell["arms"]:
        want = {
            s for s in post_hoc["arms"][a] if s in GRID_STATUSES and post_hoc["arms"][a][s].get("n")
        }
        if set(cell["arms"][a]) != want:
            raise GuardError(f"baseline cell: {a} groups differ from post_hoc.json")


def _same(x: Any, y: Any) -> bool:
    """Equality after a JSON round trip, with NaN and null treated as equal."""
    return json.dumps(ph5.nan_to_none(x), sort_keys=True) == json.dumps(
        ph5.nan_to_none(y), sort_keys=True
    )


def analyse(
    run: Path,
    thresholds: Mapping[str, float],
    summary: Mapping[str, Any],
    post_hoc: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        recomputed = ph5.analyse(run, thresholds, summary)  # 14.11.2 guards against summary.json
    except ph5.GuardError as e:
        raise GuardError(str(e)) from e
    if not _same(json.loads(json.dumps(recomputed, allow_nan=True)), post_hoc):
        raise GuardError("the recomputed 14.11.2 breakdown differs from post_hoc.json")
    sc = {a: ph5.load_arm(run, "scores", a) for a in ARMS}
    dm = {a: ph5.load_arm(run, "datums", a) for a in ARMS}
    fl = flags(sc, thresholds)
    gps = {a: np.asarray(dm[a]["target_gps"], float) for a in ARMS}
    st, _, _ = arm_statuses(gps, fl["R1"]["S_A"], *BASELINE)
    masks = {a: group_masks(st[a]) for a in ARMS}
    med, paired, skipped = bias_tables(sc, fl, masks)
    grid = [grid_cell(gps, fl, cb, ba, size) for size in BIN_SIZES for cb, ba in CUTOFFS]
    base = next(c for c in grid if (c["clean_below"], c["bad_above"], c["bin_s"]) == BASELINE)
    check_baseline(base, post_hoc)
    return {
        "label": "POST HOC, not pre-registered (BLUEPRINT 14.12 (h), declared before computation)",
        "definitions": {
            "groups": "each arm overall ('all') and each 14.11.2 status group (0.1/0.9 cutoffs, 4,096 s bins)",
            "flag": "score > committed threshold; M1 = S_A or S_B",
            "wilson": "95% Wilson score interval",
            "bias": "|posterior median - truth| / std of the same posterior's samples",
            "bootstrap": f"{N_BOOT} resamples, numpy default_rng({BOOT_SEED}), rows resampled within each group; percentile 95% interval; groups with n < {BOOT_MIN_N} skipped",
            "m2_change": "median gated bias - median ungated bias, on the group's gated (S_A-flagged) rows",
            "paired_m2": "d_i = gated bias - ungated bias on the same gated row",
            "grid": "cutoffs x bin sizes; permutation with 2,000 shuffles and default_rng(0) in every cell (14.11.2 settings)",
        },
        "flag_rates_wilson": wilson_table(fl, masks),
        "median_bias": med,
        "paired_m2": paired,
        "bootstrap_skipped": skipped,
        "roc": roc_tables(sc, masks),
        "sensitivity_grid": grid,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", type=Path, required=True, help="the 06b phase5 folder (scores/ and datums/)"
    )
    ap.add_argument(
        "--thresholds", type=Path, default=ROOT / "docs/results/phase4d/thresholds.json"
    )
    ap.add_argument("--summary", type=Path, default=ROOT / "docs/results/phase5/summary.json")
    ap.add_argument("--post-hoc", type=Path, default=ROOT / "docs/results/phase5/post_hoc.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/results/phase6/posthoc_o3a.json")
    a = ap.parse_args(argv)
    th = json.loads(a.thresholds.read_text())["thresholds"]
    res = analyse(a.run, th, json.loads(a.summary.read_text()), json.loads(a.post_hoc.read_text()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, allow_nan=True) + "\n")
    print(json.dumps({"bootstrap_skipped": res["bootstrap_skipped"],
                      "grid_cells": len(res["sensitivity_grid"])}, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
