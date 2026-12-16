# ruff: noqa: E501
"""Phase 5 post hoc breakdown by data stretch (written after the Phase 5 results were seen).

Not pre-registered and descriptive only. It changes no frozen item, no pre-registered
result and neither ``summary.json`` nor its analysis. It reads the 06b outputs
(``phase5/scores/<arm>_<row>.npz`` and ``phase5/datums/<arm>_<row>.npz``),
``docs/results/phase4d/thresholds.json`` (flag = score > threshold) and
``docs/results/phase5/summary.json``, and writes ``post_hoc.json``.

Definitions (fixed when this script was written, after the results were seen):

- bin = floor(target_gps / 4096), an approximation of the A20 blocks. R0 has no GPS
  time: status ``no_gps``.
- Status of a bin, from the R1 per-bin S_A flag rate over bins with at least 4 R1
  windows: ``clean`` if < 0.1, ``bad`` if > 0.9, otherwise ``mixed``. Bins with 1 to 3
  R1 windows: ``R1_n<4``. Bins with no R1 window: ``no_R1``. Every arm's window takes
  the status of its bin.
- Permutation check: variance of the per-bin S_A flag rates (bins with >= 4 R1
  windows) against 2,000 shuffles of the flags across those rows
  (``numpy.random.default_rng(0)``); p = share of shuffles >= the observed variance.
- edge = ``s_a_start`` < 0.3 s (segment time).
- S_A argmax detector: counts of ``s_a_detector`` for flagged and for all rows. The
  index is the row of the datum, in the release's detector order.
- M_c bias per window = |median - truth| / std of the same posterior's M_c samples,
  ungated and gated. Gated posteriors exist only for S_A-flagged rows (M2 gates S_A
  flags); the gated median is null for a group with no gated row.

Guards: the recomputed S_A and S_B flag rates per arm must equal ``summary.json``
``tpr_S_A``/``tpr_S_B``, and the per-arm ungated M_c bias medians must match
``summary.json`` to rounding; otherwise it raises.

``--render`` writes the generated 14.11.2 tables from ``post_hoc.json`` into
docs/BLUEPRINT.md between the phase5 post hoc markers.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
BLOCK = 4096.0
MIN_R1 = 4
CLEAN_BELOW, BAD_ABOVE = 0.1, 0.9
EDGE_S = 0.3
N_PERM = 2000
STATUSES = ("clean", "mixed", "bad", "R1_n<4", "no_R1", "no_gps")
BEGIN = "<!-- BEGIN GENERATED: phase5 post hoc -->"
END = "<!-- END GENERATED: phase5 post hoc -->"


class GuardError(RuntimeError):
    pass


def load_arm(run: Path, sub: str, arm: str) -> dict[str, np.ndarray]:
    files = [f for f in (run / sub).glob(f"{arm}_*.npz") if not f.stem.endswith(".tmp")]
    files.sort(key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    zs = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0]} if zs else {}


def bins_of(gps: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(gps, float) / BLOCK)


def bin_status(r1_bins: np.ndarray, r1_flags: np.ndarray) -> dict[float, dict[str, Any]]:
    out = {}
    for b in np.unique(r1_bins):
        m = r1_bins == b
        n, rate = int(m.sum()), float(np.mean(r1_flags[m]))
        if n < MIN_R1:
            st = "R1_n<4"
        else:
            st = "clean" if rate < CLEAN_BELOW else "bad" if rate > BAD_ABOVE else "mixed"
        out[float(b)] = {"n_R1": n, "r1_flag_rate": rate, "status": st}
    return out


def statuses(
    bins: np.ndarray | None, table: Mapping[float, Mapping[str, Any]], n: int
) -> np.ndarray:
    if bins is None:
        return np.array(["no_gps"] * n, dtype=object)
    return np.array(
        [table[float(b)]["status"] if float(b) in table else "no_R1" for b in bins], dtype=object
    )


def permutation(
    r1_bins: np.ndarray, flags: np.ndarray, n_perm: int = N_PERM, seed: int = 0
) -> dict[str, Any]:
    keep_bins = [b for b in np.unique(r1_bins) if np.sum(r1_bins == b) >= MIN_R1]
    m = np.isin(r1_bins, keep_bins)
    b, f = r1_bins[m], np.asarray(flags, float)[m]
    groups = [b == x for x in keep_bins]

    def var(ff):
        return float(np.var([ff[g].mean() for g in groups]))

    obs = var(f)
    rng = np.random.default_rng(seed)
    shuf = np.array([var(rng.permutation(f)) for _ in range(n_perm)])
    return {"n_bins": len(keep_bins), "n_rows": int(m.sum()), "observed_variance": obs,
            "n_shuffles": n_perm, "p": float(np.mean(shuf >= obs))}  # fmt: skip


def mc_bias(med: np.ndarray, std: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.abs(med[:, 0] - theta[:, 0]) / std[:, 0]


def nan_to_none(x: Any) -> Any:
    """Replace float NaN with None, recursively, so the JSON written is strict (null)."""
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [nan_to_none(v) for v in x]
    return x


def _med(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def group(
    z: Mapping[str, np.ndarray], m: np.ndarray, fa: np.ndarray, fb: np.ndarray
) -> dict[str, Any]:
    n = int(m.sum())
    if not n:
        return {"n": 0}
    ung = mc_bias(z["ungated_median"], z["ungated_std"], z["theta"])
    gat = mc_bias(z["gated_median"], z["gated_std"], z["theta"])
    edge = np.asarray(z["s_a_start"], float) < EDGE_S
    return {
        "n": n, "flag_rate_S_A": float(fa[m].mean()), "flag_rate_S_B": float(fb[m].mean()),
        "edge_share_all": float(edge[m].mean()),
        "edge_share_S_A_flagged": float(edge[m & fa].mean()) if (m & fa).any() else float("nan"),
        "mc_bias_median_ungated": _med(ung[m]), "n_gated": int(np.isfinite(gat[m]).sum()),
        "mc_bias_median_gated": _med(gat[m]),
    }  # fmt: skip


def analyse(
    run: Path, thresholds: Mapping[str, float], summary: Mapping[str, Any]
) -> dict[str, Any]:
    sc = {a: load_arm(run, "scores", a) for a in ARMS}
    dm = {a: load_arm(run, "datums", a) for a in ARMS}
    for a in ARMS:
        if not sc[a] or not dm[a] or list(sc[a]["row"]) != list(dm[a]["row"]):
            raise GuardError(f"{a}: scores and datums do not hold the same rows")
    fa = {a: np.asarray(sc[a]["s_a"]) > thresholds["S_A"] for a in ARMS}
    fb = {a: np.asarray(sc[a]["s_b"]) > thresholds["S_B"] for a in ARMS}
    for a in ARMS:
        arm = summary["arms"][a]
        if float(fa[a].mean()) != arm["tpr_S_A"] or float(fb[a].mean()) != arm["tpr_S_B"]:
            raise GuardError(f"{a}: recomputed flag rates differ from summary.json")
        u = mc_bias(sc[a]["ungated_median"], sc[a]["ungated_std"], sc[a]["theta"])
        ok = np.all(np.isfinite(sc[a]["ungated_median"]), axis=1)
        if not np.isclose(
            np.median(u[ok]), arm["ungated"]["median_abs_bias"]["chirp_mass"], rtol=1e-9, atol=1e-12
        ):
            raise GuardError(f"{a}: recomputed ungated M_c bias differs from summary.json")
    r1_bins = bins_of(dm["R1"]["target_gps"])
    table = bin_status(r1_bins, fa["R1"])
    out: dict[str, Any] = {
        "note": "post hoc, not pre-registered; descriptive only",
        "definitions": {"bin_s": BLOCK, "min_R1": MIN_R1, "clean_below": CLEAN_BELOW, "bad_above": BAD_ABOVE,
                        "edge_s": EDGE_S, "n_perm": N_PERM, "rng": "numpy default_rng(0)"},
        "bins_by_status": {s: sum(v["status"] == s for v in table.values()) for s in ("clean", "mixed", "bad", "R1_n<4")},
        "permutation": permutation(r1_bins, fa["R1"]),
        "arms": {},
        "s_a_detector": {},
    }  # fmt: skip
    for a in ARMS:
        z = {**sc[a]}
        gps = dm[a]["target_gps"].astype(float)
        bins = None if a == "R0" or not np.isfinite(gps).any() else bins_of(gps)
        st = statuses(bins, table, len(gps))
        out["arms"][a] = {"all": group(z, np.ones(len(st), bool), fa[a], fb[a])}
        for s in STATUSES:
            m = st == s
            if m.any():
                out["arms"][a][s] = group(z, m, fa[a], fb[a])
        det = np.asarray(sc[a]["s_a_detector"], int)
        out["s_a_detector"][a] = {"all": {str(k): int(np.sum(det == k)) for k in (0, 1)},
                                  "S_A_flagged": {str(k): int(np.sum(det[fa[a]] == k)) for k in (0, 1)}}  # fmt: skip
    return out


def fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def perm_text(p: Mapping[str, Any]) -> str:
    if p["p"] == 0:
        return f"none of {p['n_shuffles']} shuffles reached the observed value"
    return f"p = {fmt(p['p'])} over {p['n_shuffles']} shuffles"


def render(ph: Mapping[str, Any]) -> str:
    p = ph["permutation"]
    lines = [BEGIN, "", "Generated by `scripts/phase5_post_hoc.py --render` from `docs/results/phase5/post_hoc.json`.", "",
             "Bins by status (R1 bins): " + ", ".join(f"{k} {v}" for k, v in ph["bins_by_status"].items()) + ".", "",
             f"Permutation check of the per-bin R1 S_A flag rates: {p['n_bins']} bins, {p['n_rows']} rows, observed variance {fmt(p['observed_variance'])}; {perm_text(p)}.", "",
             "| Arm | Status | n | S_A flag rate | S_B flag rate | edge share (all) | edge share (S_A flagged) | M_c bias ungated | M_c bias gated (n gated) |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a, groups in ph["arms"].items():
        for s, g in groups.items():
            if not g.get("n"):
                continue
            lines.append(f"| {a} | {s} | {g['n']} | {fmt(g['flag_rate_S_A'])} | {fmt(g['flag_rate_S_B'])} | {fmt(g['edge_share_all'])} | "
                         f"{fmt(g['edge_share_S_A_flagged'])} | {fmt(g['mc_bias_median_ungated'])} | {fmt(g['mc_bias_median_gated'])} ({g['n_gated']}) |")  # fmt: skip
    lines += ["", "S_A argmax detector (index 0 = H1, 1 = L1), all rows / S_A-flagged rows:", ""]
    for a, d in ph["s_a_detector"].items():
        lines.append(
            f"- {a}: H1 {d['all']['0']}, L1 {d['all']['1']} / H1 {d['S_A_flagged']['0']}, L1 {d['S_A_flagged']['1']}"
        )
    lines += ["", *reading(ph), "", END]
    return "\n".join(lines)


def reading(ph: Mapping[str, Any]) -> list[str]:
    """The 14.11.2 reading, every number rendered from ``post_hoc.json``."""
    A, b, p, d = ph["arms"], ph["bins_by_status"], ph["permutation"], ph["s_a_detector"]

    def g(a: str, s: str, k: str) -> str:
        return fmt(A[a].get(s, {}).get(k))

    pv = (
        f"none of {p['n_shuffles']} shuffles reached the observed value"
        if p["p"] == 0
        else f"p = {fmt(p['p'])} over {p['n_shuffles']} shuffles"
    )
    fl = lambda a: f"H1 {d[a]['S_A_flagged']['0']}, L1 {d[a]['S_A_flagged']['1']}"  # noqa: E731

    def cb(a):
        return (
            f"{a} clean {g(a, 'clean', 'mc_bias_median_ungated')} ungated / {g(a, 'clean', 'mc_bias_median_gated')} gated (n_gated {g(a, 'clean', 'n_gated')}), "
            f"bad {g(a, 'bad', 'mc_bias_median_ungated')} / {g(a, 'bad', 'mc_bias_median_gated')} (n_gated {g(a, 'bad', 'n_gated')})"
        )  # noqa: E731

    sc = [s for s in A["R2-scatter"] if s not in ("all", "no_R1")]
    return [
        "**Reading** (generated from `post_hoc.json`; keys in brackets; status labels as defined above).", "",
        f"- **(f) Stretch structure.** The R1 bins are clean {b['clean']}, mixed {b['mixed']} and bad {b['bad']}, with {b['R1_n<4']} bins having fewer than 4 R1 windows (`bins_by_status`). "
        f"Across {p['n_bins']} bins, the per-bin R1 S_A flag rates have variance {fmt(p['observed_variance'])}; {pv} (`permutation.n_bins`, `observed_variance`, `n_shuffles`, `p`). "
        "The variance is `np.var` with its default ddof 0 (`permutation` in `scripts/phase5_post_hoc.py`).",
        f"- **(g) Detector on clean stretches.** On clean stretches the S_A and S_B flag rates are {g('R2-blip', 'clean', 'flag_rate_S_A')} and {g('R2-blip', 'clean', 'flag_rate_S_B')} on R2-blip (n = {g('R2-blip', 'clean', 'n')}), "
        f"and {g('R2-scatter', 'clean', 'flag_rate_S_A')} and {g('R2-scatter', 'clean', 'flag_rate_S_B')} on R2-scatter (n = {g('R2-scatter', 'clean', 'n')}) (`arms.R2-blip.clean`, `arms.R2-scatter.clean`). "
        f"On R1 clean they are {g('R1', 'clean', 'flag_rate_S_A')} and {g('R1', 'clean', 'flag_rate_S_B')} (n = {g('R1', 'clean', 'n')}; `arms.R1.clean`). The R1 S_A rate is circular, because status is defined by R1 S_A, and the R1 S_B rate is only partly independent of it.",
        f"- **(h) Start-of-window peak.** The share of windows with the S_A peak in the first 0.3 s is, bad against clean, {g('R1', 'bad', 'edge_share_all')} against {g('R1', 'clean', 'edge_share_all')} on R1, "
        f"{g('R2-blip', 'bad', 'edge_share_all')} against {g('R2-blip', 'clean', 'edge_share_all')} on R2-blip and {g('R2-scatter', 'bad', 'edge_share_all')} against {g('R2-scatter', 'clean', 'edge_share_all')} on R2-scatter. "
        f"The simulated baseline is {g('R0', 'all', 'edge_share_all')} on R0 (`arms.*.{{bad,clean}}.edge_share_all`, `arms.R0.all.edge_share_all`).",
        f"- **(i) Detector index.** The S_A-flagged rows peak in R1 at {fl('R1')}, in R2-blip at {fl('R2-blip')} and in R2-scatter at {fl('R2-scatter')} (`s_a_detector.*.S_A_flagged`).",
        f"- **(j) Estimator by stretch.** The M_c bias medians are: {cb('R1')}; {cb('R2-blip')}; {cb('R2-scatter')} (`arms.*.{{clean,bad}}.mc_bias_median_ungated`, `mc_bias_median_gated`, `n_gated`). "
        "A gated value of — means the group has no S_A-flagged row (n_gated = 0).",
        "- **(k) Not concluded.**",
        "  - The cause of the bad stretches is not identified.",
        "  - It is not determined whether those stretches are noisy or are mishandled by the pipeline.",
        f"  - The status groups are not matched on glitch strength or SNR. R2-scatter no_R1 has ungated M_c bias {g('R2-scatter', 'no_R1', 'mc_bias_median_ungated')} (n = {g('R2-scatter', 'no_R1', 'n')}), "
        "against " + ", ".join(f"{g('R2-scatter', s, 'mc_bias_median_ungated')} ({s})" for s in sc) + " in the other scatter groups. This is a composition effect that this table cannot separate.",
        f"  - The clean-stretch R2 groups have n = {g('R2-blip', 'clean', 'n')} (R2-blip) and {g('R2-scatter', 'clean', 'n')} (R2-scatter).",
        "  - The pre-registered verdicts are unchanged, and E1 stays failed.",
    ]  # fmt: skip


def write_render(block: str, path: Path) -> None:
    t = path.read_text()
    if BEGIN not in t:
        raise GuardError("14.11.2 markers missing in BLUEPRINT")
    i, j = t.index(BEGIN), t.index(END) + len(END)
    path.write_text(t[:i] + block + t[j:])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, help="the 06b phase5 folder (scores/ and datums/)")
    ap.add_argument(
        "--thresholds", type=Path, default=ROOT / "docs/results/phase4d/thresholds.json"
    )
    ap.add_argument("--summary", type=Path, default=ROOT / "docs/results/phase5/summary.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/results/phase5/post_hoc.json")
    ap.add_argument(
        "--render", action="store_true", help="render 14.11.2 from --out into BLUEPRINT"
    )
    ap.add_argument("--blueprint", type=Path, default=ROOT / "docs/BLUEPRINT.md")
    a = ap.parse_args(argv)
    if a.render:
        write_render(render(json.loads(a.out.read_text())), a.blueprint)
        return 0
    if a.run is None:
        ap.error("--run is required unless --render")
    th = json.loads(a.thresholds.read_text())["thresholds"]
    res = analyse(a.run, th, json.loads(a.summary.read_text()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(nan_to_none(res), indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"bins_by_status": res["bins_by_status"], "permutation_p": res["permutation"]["p"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
