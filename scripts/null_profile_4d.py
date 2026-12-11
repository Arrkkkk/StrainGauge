"""Phase 4d null behaviour of the scores on synthetic full-route noise (BLUEPRINT 14.8.2
item 7 and amendment A1).

Synthetic coloured noise -> Tukey window -> whitening (``to_training_frame``) -> scores.
Seeds: ``SeedSequence([20261601, 7001, k])`` for realisation k (never row seeds).

- ``--psd smooth``: the smooth line-free analytic PSD of the tests; writes the Monte Carlo
  table ``mc_smooth_psd.json`` (the tests of 14.8.2 item 7 check the same quantities).
- ``--psd reference``: the reference PSD; writes the descriptive
  ``null_profile_reference_psd.json`` (no pass or fail).

Standard errors are over realisations: each realisation contributes one mean per
quantity, so overlapping windows within a realisation do not shrink the error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from straingauge.data import load_config
from straingauge.evaluate.injections import to_training_frame
from straingauge.robustness import detect
from straingauge.sim.noise import coloured_noise

ROOT = Path(__file__).resolve().parents[1]
MC_BASE, MC_KEY = 20261601, 7001
REGIONS_S = [(0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 3.5), (3.5, 3.75)]
EDGE_S = 0.5  # edge windows: inside the first or last 0.5 s of the usable interval
CENTRAL_S = (1.5, 2.5)  # central windows: inside [1.5, 2.5] s


def smooth_psd(f: np.ndarray) -> np.ndarray:
    """Smooth aLIGO-like PSD without lines (same as ``tests/conftest.analytic_psd``)."""
    f = np.maximum(f, 5.0)
    return 1e-47 * ((f / 30.0) ** -8 + 2.0 + 2.0 * (f / 300.0) ** 2)


def _mean_se(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x)))}


def simulate(
    psd_freqs: np.ndarray,
    psd: np.ndarray,
    seg: dict[str, Any],
    consts: dict[str, Any],
    n_real: int,
) -> dict[str, Any]:
    """Per-realisation null summaries on one detector's synthetic full-route noise."""
    n_t, fs = consts["n_t"], consts["fs"]
    f = np.fft.rfftfreq(n_t, 1.0 / fs)
    m = (f >= seg["f_min"]) & (f <= seg["f_max"])
    sigma = np.sqrt(consts["window_factor_c"] * np.interp(f[m], psd_freqs, psd) / (4 * fs / n_t))
    lo, hi = consts["usable_interval_s"]
    t = np.arange(n_t) / fs
    sel = (t >= lo) & (t <= hi)
    wins = {}
    for w in detect.WINDOWS_S:
        n = int(round(w * fs))
        var = detect.window_variance(detect.band_acf(seg, n), n)
        st = detect.window_starts(n, fs, (lo, hi))
        a, b = st / fs, (st + n) / fs
        edge = (a < lo + EDGE_S) | (b > hi - EDGE_S)
        cen = (a >= CENTRAL_S[0]) & (b <= CENTRAL_S[1])
        wins[w] = (n, var, edge, cen)
    rec: dict[str, list] = {"var": [], "regions": [], "bands": []}
    for w in detect.WINDOWS_S:
        for part in ("all", "edge", "central"):
            rec[f"{w}_{part}_m1"], rec[f"{w}_{part}_m2"] = [], []
    for k in range(n_real):
        rng = np.random.default_rng(np.random.SeedSequence([MC_BASE, MC_KEY, k]))
        x = coloured_noise(f, np.interp(f, psd_freqs, psd), n_t, fs, rng)
        r_w = to_training_frame(x[None], sigma[None], seg)[0]
        r_t = detect.residual_to_time(r_w, seg, consts["time_scale"])
        rec["var"].append(np.mean(r_t[sel] ** 2))
        rec["regions"].append([np.mean(r_t[(t >= a) & (t < b)] ** 2) for a, b in REGIONS_S])
        rec["bands"].append(detect.band_ratios(r_w, seg))
        for w, (n, var, edge, cen) in wins.items():
            s, _ = detect.window_statistics(r_t, n, fs, (lo, hi), var)
            for part, mask in (("all", slice(None)), ("edge", edge), ("central", cen)):
                rec[f"{w}_{part}_m1"].append(np.mean(s[mask]))
                rec[f"{w}_{part}_m2"].append(np.mean(s[mask] ** 2))
    out: dict[str, Any] = {
        "n_realisations": n_real,
        "seeds": f"SeedSequence([{MC_BASE}, {MC_KEY}, k]), k = 0..{n_real - 1}",
        "usable_interval_s": [lo, hi],
        "per_sample_variance_in_interval": _mean_se(rec["var"]),
        "per_sample_variance_by_region": [
            {"region_s": list(r), **_mean_se(np.array(rec["regions"])[:, i])}
            for i, r in enumerate(REGIONS_S)
        ],
        "band_edges_hz": detect.band_edges(seg).tolist(),
        "band_ratio": [_mean_se(np.array(rec["bands"])[:, i]) for i in range(detect.N_BANDS)],
        "band_ratio_all": _mean_se(np.array(rec["bands"]).mean(axis=1)),
        "window_definitions": {
            "edge": f"window inside the first or last {EDGE_S} s of the usable interval",
            "central": f"window inside [{CENTRAL_S[0]}, {CENTRAL_S[1]}] s",
        },
        "s_a_per_window": {},
    }
    for w in detect.WINDOWS_S:
        row = {}
        for part in ("all", "edge", "central"):
            m1 = np.array(rec[f"{w}_{part}_m1"])
            m2 = np.array(rec[f"{w}_{part}_m2"])
            sd = np.sqrt(np.mean(m2) - np.mean(m1) ** 2)
            # delta-method SE of the sd from the realisation-level spread of m2
            row[part] = {
                **_mean_se(m1),
                "sd": float(sd),
                "sd_se": float(m2.std(ddof=1) / np.sqrt(len(m2)) / (2 * sd)),
            }
        out["s_a_per_window"][str(w)] = row
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--psd", choices=("smooth", "reference"), required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--reference-psd", type=Path,
        default=Path("data/kaggle_bank/reference_psd/GW190521_074359.npz"),
    )  # fmt: skip
    ap.add_argument("--constants", type=Path, default=Path("docs/results/phase4d/constants.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/results/phase4d"))
    a = ap.parse_args(argv)
    seg = load_config(ROOT / "configs" / "phase2.yaml")["segment"]
    consts = json.loads(a.constants.read_text())
    if a.psd == "smooth":
        f = np.fft.rfftfreq(consts["n_t"], 1.0 / consts["fs"])
        out = {"psd": "smooth analytic (tests/conftest.analytic_psd)",
               "H1": simulate(f, smooth_psd(f), seg, consts, a.n)}  # fmt: skip
        path = a.out_dir / "mc_smooth_psd.json"
    else:
        ref = np.load(a.reference_psd)
        out = {"psd": str(a.reference_psd), "descriptive": True}
        for d in ("H1", "L1"):
            out[d] = simulate(ref["freqs"], ref[d], seg, consts, a.n)
        path = a.out_dir / "null_profile_reference_psd.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
