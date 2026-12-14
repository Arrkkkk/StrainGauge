# ruff: noqa: E501
"""Phase 6 confirmatory analysis on O3b (BLUEPRINT.md 14.12 (d), (e) and (g); tag phase6-prereg).

Runs on the output folder of the Phase 6 score stage (``phase6/``: ``selection/``,
``check.json``, ``datums/``, ``scores/``), produced by ``scripts/phase5_run.py --config
configs/phase6_o3b.yaml``. The manifest check of Phase 5 runs first, then the stored
flags are checked against the committed thresholds (flag = score > threshold), then:

- (d) stretch status, frozen from 14.11.2: bin = floor(target_gps / 4096); a bin's
  status from its R1 S_A flag rate over bins with at least 4 R1 windows: clean < 0.1,
  bad > 0.9, else mixed. An R2 row takes its bin's status; an R2 row in a bin with
  fewer than 4 R1 windows, or none, is not clean.
- (e) F1 to F5, alpha = 0.05/5 = 0.01 each:
  F1 M1 (S_A or S_B) flag rate on all R1 rows > 0.05, one-sided exact binomial;
  F2 variance (np.var, ddof 0) of the per-bin R1 S_A flag rates over bins with at least
  4 R1 windows against 2,000 shuffles of those rows' flags (default_rng(20261802)),
  p = (1 + number of shuffles >= observed) / 2001;
  F3 S_A flag rate on R2-blip rows in clean bins > 0.5, exact binomial, needs >= 50 rows;
  F4 S_B flag rate on R2-scatter rows in clean bins > 0.5, exact binomial, needs >= 50 rows;
  F5 one-sided Wilcoxon signed-rank (zero_method="wilcox") that the median of E4's u on
  the S_A-flagged R2-blip rows is below 0, needs >= 100 flagged rows.
- (g) descriptive extras, labelled descriptive: per-bin table, per-status groups with
  edge share and bias, and the S_A detector-index split (the Phase 5 post hoc functions).

R0 is built and scored as a descriptive pipeline check only; it is not used by F1 to F5.
Writes ``summary_o3b.json`` with the input hashes and the code commit. ``--render``
writes the generated block for a future 14.13 to ``blueprint_block_o3b.md`` (it does
not edit BLUEPRINT.md).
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
RESULTS_4D = ROOT / "docs" / "results" / "phase4d"
SELECTION_4C = ROOT / "docs" / "results" / "phase4c" / "selection.json"
OUT = ROOT / "docs" / "results" / "phase6"
ALPHA = 0.05 / 5
F1_P0, F3_P0, F4_P0 = 0.05, 0.5, 0.5
F2_SHUFFLES, F2_SEED = 2000, 20261802
F34_MIN_ROWS = 50
F5_MIN_FLAGGED = 100
MC = 0
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
BEGIN = "<!-- BEGIN GENERATED: phase6 o3b results -->"
END = "<!-- END GENERATED: phase6 o3b results -->"
# frozen inputs of 14.12 (b)
SHA_WEIGHTS = "e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9"
SHA_THRESHOLDS = "7ab1818eb611c6f303a5260ff852dc82400bf636c28114d9339be1dc0d81e2cd"
SHA_SELECTION_4C = "fc4a6801a8fbdbc6468b64dbc9d4201cd9bc90c59a9d9f366c64447529bbed33"


class GuardError(RuntimeError):
    pass


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIM_CONFIG = ROOT / "configs" / "phase2.yaml"
SHA_SIM_CONFIG = "25ca3290d44851f843ac0856d8a45e14a2b6e65fd201cb2c22664ed998817cc0"
B1_DETECTOR = 1  # L1 (detector order H1, L1)
B1_LINE_VARIANCE = 10.0  # Amendment B1 (b): L1-line row threshold, fixed before any score
WILSON_Z = 1.959963984540054  # 95%

ph5 = _script("phase5_post_hoc")  # bins, status, permutation, descriptive groups (14.11.2)
sm5 = _script("summarise_phase5")  # manifest check, e4_u


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- (d) status


def status_of_rows(
    r1_gps: np.ndarray, r1_flag_a: np.ndarray, gps: np.ndarray
) -> tuple[np.ndarray, dict[float, dict[str, Any]]]:
    """Status per row of an arm with GPS times ``gps`` and the per-bin table of 14.12 (d).

    Statuses: ``clean``, ``mixed``, ``bad`` (bins with >= 4 R1 windows), ``R1_n<4``
    (1 to 3 R1 windows) and ``no_R1`` (none); only ``clean`` counts as a clean bin.
    """
    table = ph5.bin_status(ph5.bins_of(r1_gps), np.asarray(r1_flag_a, bool))
    return ph5.statuses(ph5.bins_of(gps), table, len(gps)), table


# ---------------------------------------------------------------- (e) tests


def _binom(k: int, n: int, p0: float) -> dict[str, Any]:
    p = float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)
    return {"k": int(k), "n": int(n), "rate": k / n, "p0": p0, "alternative": "greater",
            "p": p, "alpha": ALPHA, "tested": True, "reject_h0": bool(p < ALPHA)}  # fmt: skip


def test_f1(flag_m1_r1: np.ndarray) -> dict[str, Any]:
    """M1 flag rate on all R1 rows above 0.05 (one-sided exact binomial)."""
    f = np.asarray(flag_m1_r1, bool)
    return _binom(int(f.sum()), len(f), F1_P0)


def f2_variance(bins: np.ndarray, flags: np.ndarray) -> float:
    """np.var (ddof 0) of the per-bin flag rates over the given rows."""
    f = np.asarray(flags, float)
    return float(np.var([f[bins == b].mean() for b in np.unique(bins)]))


def test_f2(r1_bins: np.ndarray, r1_flag_a: np.ndarray) -> dict[str, Any]:
    """Per-bin R1 S_A flag-rate variance against 2,000 shuffles (default_rng(20261802))."""
    r1_bins = np.asarray(r1_bins, float)
    keep = [b for b in np.unique(r1_bins) if np.sum(r1_bins == b) >= ph5.MIN_R1]
    m = np.isin(r1_bins, keep)
    b, f = r1_bins[m], np.asarray(r1_flag_a, bool)[m]
    groups = [b == x for x in keep]

    def var(ff: np.ndarray) -> float:
        return float(np.var([ff[g].mean() for g in groups]))

    obs = var(f.astype(float))
    rng = np.random.default_rng(F2_SEED)
    shuf = np.array([var(rng.permutation(f).astype(float)) for _ in range(F2_SHUFFLES)])
    count = int(np.sum(shuf >= obs))
    p = (1 + count) / (F2_SHUFFLES + 1)
    return {"n_bins": len(keep), "n_rows": int(m.sum()), "observed_variance": obs, "ddof": 0,
            "n_shuffles": F2_SHUFFLES, "rng": f"numpy default_rng({F2_SEED})", "n_shuffles_ge_observed": count,
            "p": p, "alpha": ALPHA, "tested": True, "reject_h0": bool(p < ALPHA)}  # fmt: skip


def test_clean_binomial(flags_clean: np.ndarray, p0: float) -> dict[str, Any]:
    """F3 or F4: exact binomial on the clean-bin rows; below 50 rows, not tested."""
    f = np.asarray(flags_clean, bool)
    if len(f) < F34_MIN_ROWS:
        return {"k": int(f.sum()), "n": int(len(f)), "p0": p0, "alpha": ALPHA, "tested": False,
                "reject_h0": False, "note": "underpowered, not tested"}  # fmt: skip
    return _binom(int(f.sum()), len(f), p0)


def test_f5(u: np.ndarray) -> dict[str, Any]:
    """One-sided Wilcoxon signed-rank, median of u below 0 (zero_method="wilcox", as E4)."""
    u = np.asarray(u, float)
    out: dict[str, Any] = {"n_flagged": int(len(u)), "alpha": ALPHA}
    if len(u) < F5_MIN_FLAGGED:
        return {**out, "tested": False, "reject_h0": False,
                "note": f"not tested: fewer than {F5_MIN_FLAGGED} flagged rows"}  # fmt: skip
    r = stats.wilcoxon(u, alternative="less", zero_method="wilcox")
    p = float(r.pvalue)
    return {**out, "tested": True, "n_effective": int(np.sum(u != 0)), "median_u": float(np.median(u)),
            "W": float(r.statistic), "p": p, "reject_h0": bool(p < ALPHA)}  # fmt: skip


# ---------------------------------------------------------------- analysis


def load(run: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    sc = {a: ph5.load_arm(run, "scores", a) for a in ARMS}
    dm = {a: ph5.load_arm(run, "datums", a) for a in ARMS}
    for a in ARMS:
        if not sc[a] or not dm[a] or list(sc[a]["row"]) != list(dm[a]["row"]):
            raise GuardError(f"{a}: scores and datums do not hold the same rows")
    return sc, dm


def check_flags(sc: Mapping[str, Mapping[str, np.ndarray]], th: Mapping[str, float]) -> None:
    """The stored flags must equal score > threshold for every arm and score."""
    for a, z in sc.items():
        for s, k in (("S_A", "a"), ("S_B", "b"), ("S_C", "c")):
            if not np.array_equal(
                np.asarray(z[f"flag_{k}"], bool), np.asarray(z[f"s_{k}"]) > th[s]
            ):
                raise GuardError(f"{a}: stored flag_{k} differs from s_{k} > threshold")


def analyse_scores(
    sc: Mapping[str, Mapping[str, np.ndarray]], dm: Mapping[str, Mapping[str, np.ndarray]]
) -> dict[str, Any]:
    """F1 to F5 and the descriptive extras from loaded scores and datum metadata."""
    r1, blip, scat = sc["R1"], sc["R2-blip"], sc["R2-scatter"]
    r1_gps = np.asarray(dm["R1"]["target_gps"], float)
    r1_fa = np.asarray(r1["flag_a"], bool)
    st_blip, table = status_of_rows(r1_gps, r1_fa, np.asarray(dm["R2-blip"]["target_gps"], float))
    st_scat, _ = status_of_rows(r1_gps, r1_fa, np.asarray(dm["R2-scatter"]["target_gps"], float))
    fl = np.asarray(blip["flag_a"], bool)
    u = sm5.e4_u(blip["gated_median"][fl, MC], blip["ungated_median"][fl, MC],
                 blip["ungated_std"][fl, MC], blip["theta"][fl, MC])  # fmt: skip
    tests = {
        "F1": test_f1(r1_fa | np.asarray(r1["flag_b"], bool)),
        "F2": test_f2(ph5.bins_of(r1_gps), r1_fa),
        "F3": test_clean_binomial(np.asarray(blip["flag_a"], bool)[st_blip == "clean"], F3_P0),
        "F4": test_clean_binomial(np.asarray(scat["flag_b"], bool)[st_scat == "clean"], F4_P0),
        "F5": test_f5(u),
        "alpha": ALPHA,
    }
    desc: dict[str, Any] = {
        "note": "descriptive (14.12 (g)); not a test",
        "bins": {str(int(b)): v for b, v in table.items()},
        "bins_by_status": {s: sum(v["status"] == s for v in table.values()) for s in ("clean", "mixed", "bad", "R1_n<4")},
        "arms": {},
        "s_a_detector": {},
    }  # fmt: skip
    for a in ARMS:
        z = sc[a]
        fa, fb = np.asarray(z["flag_a"], bool), np.asarray(z["flag_b"], bool)
        gps = np.asarray(dm[a]["target_gps"], float)
        if a == "R0" or not np.isfinite(gps).any():
            st = np.array(["no_gps"] * len(gps), dtype=object)
        else:
            st, _ = status_of_rows(r1_gps, r1_fa, gps)
        desc["arms"][a] = {"all": ph5.group(z, np.ones(len(st), bool), fa, fb)}
        for s in ph5.STATUSES:
            if (st == s).any():
                desc["arms"][a][s] = ph5.group(z, st == s, fa, fb)
        det = np.asarray(z["s_a_detector"], int)
        desc["s_a_detector"][a] = {"all": {str(k): int(np.sum(det == k)) for k in (0, 1)},
                                   "S_A_flagged": {str(k): int(np.sum(det[fa] == k)) for k in (0, 1)}}  # fmt: skip
    return {"tests": tests, "descriptive": desc,
            "r0_note": "R0 is a descriptive pipeline check only; not used by F1 to F5"}  # fmt: skip


def analyse(run: Path, results: Path = RESULTS_4D) -> dict[str, Any]:
    manifest = sm5.check_manifest(run, results)
    th = json.loads((results / "thresholds.json").read_text())["thresholds"]
    sc, dm = load(run)
    check_flags(sc, th)
    out = analyse_scores(sc, dm)
    out["amendment_B1"] = amendment_b1(sc, dm, band_grid())
    record = json.loads((run / "selection" / "record.json").read_text())
    out["selection"] = {"blocks": record["blocks"], "arms": record["arms"],
                        "run_config": record.get("run_config")}  # fmt: skip
    out["inputs"] = {
        "thresholds_sha256": manifest["thresholds_sha256"],
        "selection_4c_sha256": sha256(SELECTION_4C),
        "selection_record_sha256": sha256(run / "selection" / "record.json"),
        "selection_table_sha256": sha256(run / "selection" / "table.json"),
        "check_sha256": sha256(run / "check.json"),
    }
    if out["inputs"]["thresholds_sha256"] != SHA_THRESHOLDS:
        raise GuardError("thresholds.json differs from the 14.12 (b) hash")
    if out["inputs"]["selection_4c_sha256"] != SHA_SELECTION_4C:
        raise GuardError("phase4c/selection.json differs from the 14.12 (b) hash")
    return out


# ---------------------------------------------------------------- Amendment B1 (descriptive)


def band_grid(sim_config: Path = SIM_CONFIG) -> np.ndarray:
    """The datum frequency grid [F] (Hz): the frozen simulator config, as the build and
    check stages construct it (``band_frequencies(f_min, f_max, delta_f)``)."""
    import yaml

    from straingauge.sim.waveforms import band_frequencies

    if sha256(sim_config) != SHA_SIM_CONFIG:
        raise GuardError("configs/phase2.yaml differs from its frozen hash")
    c = yaml.safe_load(Path(sim_config).read_text())
    return band_frequencies(c["segment"]["f_min"], c["segment"]["f_max"], c["waveform"]["delta_f"])


def l1_top_band_variance(data: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, dict]:
    """Per-row whitened variance [N] of the L1 top band, from the check stage's own
    ``check_datum`` (``scripts/phase5_check_convention.py``); ``data`` is [N, D, F]."""
    cc = _script("phase5_check_convention")
    if len(data) == 0:
        return np.zeros(0), {}
    per = [cc.check_datum(d, band) for d in data]
    k = cc.N_BANDS - 1
    edges = per[0]["band_edges_hz"]
    v = np.array([p["variance_per_component"][B1_DETECTOR][k] for p in per], float)
    return v, {"detector": "L1", "detector_index": B1_DETECTOR, "band_index": k,
               "band_hz": [edges[k], edges[k + 1]]}  # fmt: skip


def wilson(k: int, n: int) -> dict[str, Any]:
    """k, n, rate and the Wilson 95% interval (None when n = 0)."""
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p, z2 = k / n, WILSON_Z**2
    c = (p + z2 / (2 * n)) / (1 + z2 / n)
    h = WILSON_Z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return {"k": int(k), "n": int(n), "rate": p, "ci95": [float(c - h), float(c + h)]}


def _var_summary(v: np.ndarray) -> dict[str, Any]:
    return {"n": int(len(v)), "median": float(np.median(v)) if len(v) else None,
            "fraction_above_10": float(np.mean(v > B1_LINE_VARIANCE)) if len(v) else None}  # fmt: skip


def amendment_b1(
    sc: Mapping[str, Mapping[str, np.ndarray]],
    dm: Mapping[str, Mapping[str, np.ndarray]],
    band: np.ndarray,
) -> dict[str, Any]:
    """Amendment B1 (BLUEPRINT 14.12): descriptive only, not a test; F4 is as frozen."""
    r1_gps = np.asarray(dm["R1"]["target_gps"], float)
    r1_fa = np.asarray(sc["R1"]["flag_a"], bool)
    var, info = {}, {}
    for a in ARMS:
        var[a], i = l1_top_band_variance(np.asarray(dm[a]["data"]), band)
        info = info or i
    out: dict[str, Any] = {
        "note": "Amendment B1: descriptive, not a test; F4 is reported exactly as frozen",
        "band": info,
        "line_threshold": B1_LINE_VARIANCE,
        "variance": {a: _var_summary(var[a]) for a in ARMS},
    }
    gps = np.asarray(dm["R2-scatter"]["target_gps"], float)
    blk = ph5.bins_of(gps) * ph5.BLOCK
    out["variance_by_block_R2-scatter"] = {
        str(int(b)): _var_summary(var["R2-scatter"][blk == b]) for b in np.unique(blk)
    }
    rates = {}
    for a in ("R2-scatter", "R1"):
        fb = np.asarray(sc[a]["flag_b"], bool)
        line = var[a] > B1_LINE_VARIANCE
        st, _ = status_of_rows(r1_gps, r1_fa, np.asarray(dm[a]["target_gps"], float))
        clean = st == "clean"
        rates[a] = {
            scope: {grp: wilson(int(np.sum(fb & m & sel)), int(np.sum(m & sel)))
                    for grp, m in (("L1_line", line), ("other", ~line))}
            for scope, sel in (("all", np.ones(len(fb), bool)), ("clean", clean))
        }  # fmt: skip
    out["S_B_flag_rate"] = rates
    out["S_B_dominant_detector_band"] = (
        "not recorded: the score stage drops S_B's per-band ratios (band_ratios), so which "
        "detector or band dominates S_B is not in the score outputs"
    )
    return out


# ---------------------------------------------------------------- render


def fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def fmt_p(p: Any) -> str:
    """A p-value for the rendered block; one that underflows to 0 is named as such."""
    if isinstance(p, (int, float)) and p == 0:
        return "below 1e-300 (floating-point underflow)"
    return fmt(p)


def f2_text(f2: Mapping[str, Any]) -> str:
    """The shuffle count and p of F2; when no shuffle reaches the observed value the
    permutation p is its floor, 1/(n_shuffles + 1)."""
    n, k = f2["n_shuffles"], f2["n_shuffles_ge_observed"]
    if k == 0:
        return f"none of {n} shuffles reached the observed value; p = 1/{n + 1}"
    return f"{k} of {n} shuffles >= observed, p = {fmt_p(f2['p'])}"


def render(s: Mapping[str, Any]) -> str:
    t = s["tests"]
    lines = [BEGIN, "", f"Generated by `scripts/phase6_analyse.py --render` from `docs/results/phase6/summary_o3b.json` (code {s['code']['commit'][:7]}).", "",
             f"**Confirmatory tests** (BLUEPRINT 14.12 (e); alpha = {fmt(t['alpha'])} each):", ""]  # fmt: skip
    for k, label in (
        ("F1", "M1 flag rate, all R1"),
        ("F3", "S_A flag rate, R2-blip in clean bins"),
        ("F4", "S_B flag rate, R2-scatter in clean bins"),
    ):
        e = t[k]
        if e["tested"]:
            lines.append(
                f"- {k} ({label}): k/n = {e['k']}/{e['n']} = {fmt(e['rate'])} against {e['p0']} (greater), p = {fmt_p(e['p'])}; reject H0: {e['reject_h0']}."
            )
        else:
            lines.append(f"- {k} ({label}): {e['note']} (n = {e['n']} < {F34_MIN_ROWS}).")
        if k == "F1":
            f2 = t["F2"]
            lines.append(f"- F2 (per-bin R1 S_A flag-rate variance): {f2['n_bins']} bins, {f2['n_rows']} rows, observed variance {fmt(f2['observed_variance'])}; "
                         f"{f2_text(f2)}; reject H0: {f2['reject_h0']}.")  # fmt: skip
    f5 = t["F5"]
    if f5["tested"]:
        lines.append(
            f"- F5 (M2 on S_A-flagged R2-blip): {f5['n_flagged']} flagged rows (n effective {f5['n_effective']}), median u = {fmt(f5['median_u'])}, W = {fmt(f5['W'])}, p = {fmt_p(f5['p'])}; reject H0: {f5['reject_h0']}."
        )
    else:
        lines.append(f"- F5 (M2 on S_A-flagged R2-blip): {f5['note']} ({f5['n_flagged']} rows).")
    b1 = s.get("amendment_B1")
    if b1:
        bd = b1["band"]
        lines += ["", f"**Amendment B1** (descriptive, not a test; F4 above is as frozen). L1 top band {fmt(bd['band_hz'][0])} to {fmt(bd['band_hz'][1])} Hz (band {bd['band_index']}); L1-line rows have variance > {fmt(b1['line_threshold'])}.", ""]  # fmt: skip
        for a, v in b1["variance"].items():
            lines.append(
                f"- {a}: median L1 top-band variance {fmt(v['median'])}, fraction > 10 {fmt(v['fraction_above_10'])} (n = {v['n']})."
            )
        for a, sc_ in b1["S_B_flag_rate"].items():
            for scope, g in sc_.items():
                parts = [
                    f"{grp} {x['k']}/{x['n']} = {fmt(x['rate'])} [{fmt(x['ci95'][0]) if x['ci95'] else '—'}, {fmt(x['ci95'][1]) if x['ci95'] else '—'}]"
                    for grp, x in g.items()
                ]
                lines.append(f"- S_B flag rate, {a}, {scope}: " + "; ".join(parts) + ".")
        lines.append(f"- S_B dominant detector or band: {b1['S_B_dominant_detector_band']}.")
    d = s["descriptive"]
    lines += ["", "**Descriptive** (14.12 (g); not tests). Bins by status (R1 bins): " + ", ".join(f"{k} {v}" for k, v in d["bins_by_status"].items()) + ".", "",
              "| Arm | Status | n | S_A flag rate | S_B flag rate | edge share (all) | M_c bias ungated | M_c bias gated (n gated) |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a, groups in d["arms"].items():
        for st, g in groups.items():
            if g.get("n"):
                lines.append(f"| {a} | {st} | {g['n']} | {fmt(g['flag_rate_S_A'])} | {fmt(g['flag_rate_S_B'])} | {fmt(g['edge_share_all'])} | "
                             f"{fmt(g['mc_bias_median_ungated'])} | {fmt(g['mc_bias_median_gated'])} ({g['n_gated']}) |")  # fmt: skip
    lines += ["", "S_A argmax detector (index 0 = H1, 1 = L1), all rows / S_A-flagged rows:", ""]
    for a, x in d["s_a_detector"].items():
        lines.append(
            f"- {a}: H1 {x['all']['0']}, L1 {x['all']['1']} / H1 {x['S_A_flagged']['0']}, L1 {x['S_A_flagged']['1']}"
        )
    lines += ["", "R0 is a descriptive pipeline check only; it is not used by F1 to F5.", "", END]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, help="the Phase 6 output folder (phase6/)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--commit", default=None, help="code commit (default: git HEAD)")
    ap.add_argument("--weights", type=Path, help="stage A weights, hashed into the summary")
    ap.add_argument(
        "--render", action="store_true", help="write blueprint_block_o3b.md from summary_o3b.json"
    )
    a = ap.parse_args(argv)
    if a.render:
        block = render(json.loads((a.out / "summary_o3b.json").read_text()))
        (a.out / "blueprint_block_o3b.md").write_text(block + "\n")
        print(block)
        return 0
    if a.run is None:
        ap.error("--run is required unless --render")
    s = analyse(a.run)
    commit = (
        a.commit
        or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    s["code"] = {"commit": commit}
    if a.weights:
        s["inputs"]["weights_sha256"] = sha256(a.weights)
        if s["inputs"]["weights_sha256"] != SHA_WEIGHTS:
            raise GuardError("stage A weights differ from the 14.12 (b) hash")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary_o3b.json").write_text(json.dumps(s, indent=2, allow_nan=True) + "\n")
    print(json.dumps(s["tests"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
