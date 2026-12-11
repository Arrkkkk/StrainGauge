# ruff: noqa: E501
"""Phase 4d supplementary descriptive tables (post hoc; they test no hypothesis).

Written after the results were seen. Uses only the files ``scripts/summarise_4d.py``
uses, plus injection metadata (network SNR): the clean-shard SNR for evaluation rows and
the replayed Phase 4a SNR for calibration rows. It computes no detection or mitigation
score and changes no frozen quantity. Writes ``docs/results/phase4d/supplement.json``.

a. Per headline cell: M2-gated rows; median |M_c shift| ungated on gated rows, on
   unflagged rows and on all rows; median |gated shift| and median |control cost| on the
   gated rows (one population for the gated columns).
b. For cells with at most 30 gated rows: network SNR of the gated rows and whether the
   same rows are gated across those cells.
c. False-positive rates (k / n) of S_A, S_B, S_C and the union of S_A and S_B at the
   committed thresholds with network-SNR quantiles: on the clean evaluation rows by
   group, and on the calibration rows by SNR stratum and overall.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTE = "post hoc, descriptive only; tests nothing and changes no frozen quantity"
MC = 0
FEW = 30
STRATA = {"snr8-12": (8.0, 12.0), "snr18-25": (18.0, 25.0), "snr25-40": (25.0, 40.0)}
Q = (10, 50, 90)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _med(x: np.ndarray) -> float | None:
    x = np.asarray(x, float)
    return float(np.median(np.abs(x))) if len(x) else None


def m2_populations(
    ungated: np.ndarray, gated: np.ndarray, control: np.ndarray, flagged: np.ndarray
) -> dict[str, Any]:
    """M_c shifts [N] (gated and control are NaN on unflagged rows)."""
    fl = np.asarray(flagged, bool)
    return {
        "n_rows": int(len(fl)),
        "gated_rows": int(fl.sum()),
        "median_abs_shift_ungated_gated_rows": _med(ungated[fl]),
        "median_abs_shift_ungated_unflagged_rows": _med(ungated[~fl]),
        "median_abs_shift_ungated_all_rows": _med(ungated),
        "median_abs_shift_gated_gated_rows": _med(gated[fl]),
        "median_abs_control_cost_gated_rows": _med(control[fl]),
    }


def snr_summary(snr: np.ndarray) -> dict[str, Any]:
    snr = np.asarray(snr, float)
    if not len(snr):
        return {"n": 0}
    return {
        "n": int(len(snr)),
        "min": float(snr.min()),
        "median": float(np.median(snr)),
        "max": float(snr.max()),
    }


def few_gated(
    gated_rows: Mapping[str, Sequence[int]], snr: Mapping[int, float], few: int = FEW
) -> dict[str, Any]:
    cells = {k: sorted(int(r) for r in v) for k, v in gated_rows.items() if len(v) <= few}
    sets = [set(v) for v in cells.values()]
    return {
        "cells": {
            k: {"rows": v, "snr": snr_summary([snr[r] for r in v])} for k, v in cells.items()
        },
        "same_rows_in_all": bool(sets) and all(s == sets[0] for s in sets),
        "rows_in_all": sorted(set.intersection(*sets)) if sets else [],
        "rows_in_any": sorted(set.union(*sets)) if sets else [],
    }


def fpr_group(
    scores: Mapping[str, np.ndarray], th: Mapping[str, float], snr: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    m = np.asarray(mask, bool)
    fa, fb = scores["s_a"][m] > th["S_A"], scores["s_b"][m] > th["S_B"]
    fc = scores["s_c"][m] > th["S_C"]
    n = int(m.sum())
    out: dict[str, Any] = {"n": n}
    for name, f in (("S_A", fa), ("S_B", fb), ("S_C", fc), ("union_S_A_or_S_B", fa | fb)):
        out[name] = {"k": int(f.sum()), "n": n, "fpr": float(f.mean()) if n else None}
    out["snr_quantiles"] = (
        dict(zip([f"q{q}" for q in Q], np.percentile(snr[m], Q).tolist(), strict=True))
        if n
        else None
    )
    return out


def stratum_masks(snr: np.ndarray) -> dict[str, np.ndarray]:
    return {k: (snr >= lo) & (snr < hi) for k, (lo, hi) in STRATA.items()}


def calibration_snr(rows: Sequence[int], sel: Mapping[str, Any]) -> np.ndarray:
    """Network SNR of calibration rows from the Phase 4a replay (signals only)."""
    from straingauge.evaluate.injections import replay_shard
    from straingauge.evaluate.release import load_release

    rel = load_release(
        "data/models/stage_a_weights.pt",
        "data/kaggle_bank",
        simulator_config="configs/phase2.yaml",
        reference_psd="data/kaggle_bank/reference_psd/GW190521_074359.npz",
    )
    p4 = sel["phase4a"]
    want = {int(r) for r in rows}
    snr: dict[int, float] = {}
    for k in range(p4["n"] // p4["shard_size"]):
        sig = replay_shard(
            rel["sim_cfg"],
            rel["psd_freqs"],
            rel["psd"],
            rel["detectors"],
            rel["t_trigger"],
            "data/kaggle_bank",
            seed=p4["seed"],
            shard=k,
            shard_size=p4["shard_size"],
            n=p4["n"],
            first_row=p4["rows"][0],
        )
        for r, s in zip(sig["rows"].tolist(), sig["snr"].tolist(), strict=True):
            if r in want:
                snr[r] = float(s)
    return np.array([snr[int(r)] for r in rows])


V1_ROWS = (55103, 55130, 55288, 55535, 55767, 55811)
V3_QUOTE = {
    "source": "BLUEPRINT 14.7 headline table (robust column) and 14.7.1",
    "not_robust": ["amplitude_A1.5", "tilt_b-0.50"],
    "robust": ["amplitude_A0.8", "amplitude_A0.9", "amplitude_A1.1", "amplitude_A1.25",
               "tilt_b-0.25", "tilt_b+0.25", "tilt_b+0.50"],
    "quote_14_7_1": "Modest amplitude and tilt drift are tolerated; the largest amplitude and the steepest negative tilt are not robust, mainly through the JS criterion.",
}  # fmt: skip


def clean_flags(
    rows: Sequence[int], clean_rows: Sequence[int], s_a: np.ndarray, threshold: float
) -> dict[str, Any]:
    """V1: clean-data S_A flag and S_A / threshold for the given rows."""
    idx = {int(r): i for i, r in enumerate(clean_rows)}
    return {
        str(r): {
            "flagged_clean": bool(s_a[idx[r]] > threshold),
            "s_a_over_threshold": float(s_a[idx[r]] / threshold),
        }
        for r in rows
    }


def exact_ci(k: int, n: int, level: float = 0.95) -> dict[str, Any]:
    """V2: Clopper-Pearson interval (no test)."""
    from scipy import stats

    ci = stats.binomtest(k, n).proportion_ci(level, method="exact")
    return {"k": int(k), "n": int(n), "rate": k / n, "low": float(ci.low), "high": float(ci.high)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=Path("data/phase4c"))
    ap.add_argument("--eval", type=Path, default=Path("data/phase4d_eval"))
    ap.add_argument("--cal", type=Path, default=Path("data/phase4d_cal"))
    ap.add_argument("--out", type=Path, default=Path("docs/results/phase4d/supplement.json"))
    ap.add_argument("--selection", default="docs/results/phase4c/selection.json")
    a = ap.parse_args(argv)
    from straingauge.robustness import design as D

    s4c, cal4d = _script("summarise_contamination"), _script("calibrate_4d")
    sel = json.loads(Path(a.selection).read_text())
    th = json.loads((ROOT / "docs/results/phase4d/thresholds.json").read_text())["thresholds"]
    rec = s4c.clean_records(a.run)
    snr_ev = {int(r): float(v["snr"]) for r, v in rec.items()}

    part_a, gated = {}, {}
    for c in [c for c in D.grid_cells() if c.headline]:
        cont = np.load(a.run / "cells" / f"{c.name}.npz")
        mt = np.load(a.eval / "mitigation" / f"{c.name}.npz")
        if list(mt["row"]) != list(cont["rows"]):
            raise ValueError(f"{c.name}: rows differ")
        fl = mt["flagged_s_a"].astype(bool)
        part_a[c.name] = m2_populations(
            cont["shift"][:, MC], mt["shift_gated"][:, MC], mt["shift_control"][:, MC], fl
        )
        gated[c.name] = mt["row"][fl].tolist()

    clean = dict(np.load(a.eval / "scores" / "clean.npz"))
    rows = [int(r) for r in clean["row"]]
    snr_c = np.array([snr_ev[r] for r in rows])
    groups = {s["label"]: np.isin(rows, s["rows"]) for s in sel["strata"]}
    in_strata = np.any(list(groups.values()), axis=0)
    groups["headline_only"] = np.isin(rows, sel["headline"]["rows"]) & ~in_strata
    groups["all"] = np.ones(len(rows), bool)
    clean_tab = {g: fpr_group(clean, th, snr_c, m) for g, m in groups.items()}

    cal_rows = cal4d.calibration_rows(sel)
    cs = cal4d.load_scores(sorted(a.cal.glob("cal_*.npz")))
    if [int(r) for r in cs["row"]] != cal_rows:
        raise ValueError("calibration scores do not cover the calibration rows")
    snr_cal = calibration_snr(cal_rows, sel)
    cmasks = {**stratum_masks(snr_cal), "all": np.ones(len(cal_rows), bool)}
    cmasks["outside_strata"] = ~np.any([v for k, v in cmasks.items() if k in STRATA], axis=0)
    cal_tab = {g: fpr_group(cs, th, snr_cal, m) for g, m in cmasks.items()}
    u = "union_S_A_or_S_B"
    v2 = {
        "evaluation_all": exact_ci(clean_tab["all"][u]["k"], clean_tab["all"]["n"]),
        "evaluation_headline_only": exact_ci(
            clean_tab["headline_only"][u]["k"], clean_tab["headline_only"]["n"]
        ),
        "calibration_all": exact_ci(cal_tab["all"][u]["k"], cal_tab["all"]["n"]),
        "calibration_outside_strata": exact_ci(
            cal_tab["outside_strata"][u]["k"], cal_tab["outside_strata"]["n"]
        ),
    }

    out = {
        "note": NOTE,
        "a_m2_populations": part_a,
        "b_few_gated": few_gated(gated, snr_ev),
        "c_clean_evaluation_fpr": clean_tab,
        "c_calibration_fpr": cal_tab,
        "v1_common_false_alarm_rows_on_clean_data": clean_flags(
            V1_ROWS, rows, clean["s_a"], th["S_A"]
        ),
        "v1_network_snr": {str(r): snr_ev[r] for r in V1_ROWS},
        "v2_union_fpr_exact_95": v2,
        "v3_4c_robustness": V3_QUOTE,
        "calibration_snr_quantiles": dict(
            zip([f"q{q}" for q in Q], np.percentile(snr_cal, Q).tolist(), strict=True)
        ),
    }
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
