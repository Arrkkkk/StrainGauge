"""Phase 4d calibration: scores on the clean calibration rows and the thresholds
(BLUEPRINT 14.8.1 item 2, 14.8.2, 14.8.4; amendments A1 and A2).

Calibration rows are the Phase 4a rows (seed 20261401, bank rows 55,000-59,999) minus the
1,291 selected Phase 4c rows (headline and strata rows of ``selection.json``): 3,709 rows.
No evaluation row is scored: the Phase 4a shards are replayed whole (their extrinsics are
drawn per shard), but only calibration rows get a datum, samples or scores.

Per row: the clean full-route datum exactly as the Phase 4c clean stage builds it
(``noise_states`` with the shard seed + 2, ``row_noise``, ``row_datum``); 1,000 flow
samples with base samples seeded by ``SeedSequence([20261601, 9001, row])``; the
per-parameter medians; the A2 profiled residual; S_A (with its window and detector),
S_B (with the per-detector band ratios) and S_C (z-space ``log q``).

Stages: ``score`` (resumable, shards of 250 calibration rows, ``data/phase4d_cal``) and
``thresholds`` (writes ``thresholds.json``, ``thresholds.sha256`` and
``calibration_summary.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("calibrate_4d")

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA256 = "e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9"
BASE_SEED, FLOW_KEY = 20261601, 9001  # 14.8.1 item 2
N_SAMPLES = 1000
SHARD = 250
N_CALIBRATION = 3709
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 1.0)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flow_seed(row: int) -> int:
    """64-bit torch seed from ``SeedSequence([20261601, 9001, row])``."""
    s = np.random.SeedSequence([BASE_SEED, FLOW_KEY, int(row)])
    return int(s.generate_state(1, np.uint64)[0])


def evaluation_rows(selection: dict) -> set[int]:
    """The 1,291 selected Phase 4c rows: headline rows and all strata rows."""
    rows = set(int(r) for r in selection["headline"]["rows"])
    for s in selection["strata"]:
        rows |= set(int(r) for r in s["rows"])
    return rows


def calibration_rows(selection: dict, expected: int | None = N_CALIBRATION) -> list[int]:
    """Phase 4a rows minus the evaluation rows, sorted; asserts count and disjointness."""
    lo, hi = selection["phase4a"]["rows"]
    ev = evaluation_rows(selection)
    if not ev <= set(range(lo, hi)):
        raise ValueError("evaluation rows outside the Phase 4a range")
    cal = sorted(set(range(lo, hi)) - ev)
    if set(cal) & ev:
        raise ValueError("calibration and evaluation rows overlap")
    if expected is not None and len(cal) != expected:
        raise ValueError(f"expected {expected} calibration rows, got {len(cal)}")
    return cal


def check_disjoint(cal: Sequence[int], selection: dict) -> None:
    overlap = set(int(r) for r in cal) & evaluation_rows(selection)
    if overlap:
        raise ValueError(f"{len(overlap)} calibration rows are evaluation rows")


def rows_hash(rows: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(sorted(int(r) for r in rows)).encode()).hexdigest()


def shard_path(out: Path, k: int) -> Path:
    return out / f"cal_{k:03d}.npz"


def score_row(row_input: dict[str, Any], env: dict[str, Any]) -> dict[str, Any]:
    """Scores of one calibration row from its datum (pure apart from the flow call)."""
    from straingauge.robustness import detect
    from straingauge.robustness.profile import profile_residual

    d, sky = row_input["data"], row_input["sky"]
    samples, log_q = env["sampler"](d, sky, N_SAMPLES, flow_seed(row_input["row"]))
    theta_hat = np.median(samples, axis=0)
    r_w, fit = profile_residual(
        d, theta_hat, float(row_input["ra"]), float(row_input["dec"]), **env["profile"]
    )
    r_t = detect.residual_to_time(r_w, env["seg"], env["scale"])
    s_a, where = detect.s_a(r_t, env["seg"], env["interval"])
    return {
        "row": row_input["row"],
        "s_a": s_a,
        "s_a_detector": where["detector"],
        "s_a_start": where["start"],
        "s_a_end": where["end"],
        "s_b": detect.s_b(r_w, env["seg"]),
        "band_ratios": detect.band_ratios(r_w, env["seg"]),
        "s_c": detect.s_c(log_q),
        "theta_hat": theta_hat,
        "psi": fit["psi"],
        "delta_tc": fit["delta_tc"],
        "phase": fit["phase"],
        "chi1z": fit["chi1z"],
        "chi2z": fit["chi2z"],
        "spin_fallback": fit["spin_fallback"],
    }


def run_scores(
    cal: Sequence[int],
    out: Path,
    rows_source: Any,
    env: dict[str, Any],
    selection: dict,
    shard_size: int = SHARD,
) -> list[Path]:
    """Score ``cal`` in shards of ``shard_size``; existing shard files are skipped.

    ``rows_source(rows) -> iterable of row inputs`` (dicts with ``row``, ``data`` [D, F],
    ``sky`` [3], ``ra``, ``dec``) yields the calibration rows' data only.
    """
    check_disjoint(cal, selection)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(0, len(cal), shard_size):
        rows = list(cal[k : k + shard_size])
        path = shard_path(out, k // shard_size)
        paths.append(path)
        if path.exists():
            z = np.load(path)
            if list(z["row"]) != rows:
                raise ValueError(f"{path.name} holds different rows")
            continue
        t0 = time.monotonic()
        recs = []
        for ri in rows_source(rows):
            t1 = time.monotonic()
            rec = score_row(ri, env)
            rec["t_row"] = time.monotonic() - t1
            recs.append(rec)
        if [r["row"] for r in recs] != rows:
            raise ValueError("row source returned different rows")
        arrays = {key: np.array([r[key] for r in recs]) for key in recs[0]}
        tmp = path.with_name(path.stem + ".tmp.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        log.info("%s: %d rows in %.1f s", path.name, len(rows), time.monotonic() - t0)
    return paths


def load_scores(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    parts = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def git_state() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    return commit, dirty


def thresholds(scores: dict[str, np.ndarray], cal: Sequence[int]) -> dict[str, Any]:
    from straingauge.robustness import detect

    if sorted(int(r) for r in scores["row"]) != sorted(int(r) for r in cal):
        raise ValueError("scores do not cover exactly the calibration rows")
    th = {
        "S_A": detect.threshold(scores["s_a"], "S_A"),
        "S_B": detect.threshold(scores["s_b"], "S_B"),
        "S_C": detect.threshold(scores["s_c"], "S_C"),
    }
    flag_a = scores["s_a"] > th["S_A"]
    flag_b = scores["s_b"] > th["S_B"]
    summary = {
        "n_rows": int(len(cal)),
        "union_fpr_s_a_or_s_b": float(np.mean(flag_a | flag_b)),
        "fpr": {
            "S_A": float(np.mean(flag_a)),
            "S_B": float(np.mean(flag_b)),
            "S_C": float(np.mean(scores["s_c"] > th["S_C"])),
        },
        "spin_fallback_rows": int(np.sum(scores["spin_fallback"])),
        "quantiles": {
            name: dict(
                zip(
                    [str(q) for q in QUANTILES],
                    np.quantile(scores[key], QUANTILES).tolist(),
                    strict=True,
                )
            )
            for name, key in (("S_A", "s_a"), ("S_B", "s_b"), ("S_C", "s_c"))
        },
    }
    return {"thresholds": th, "summary": summary}


def write_thresholds(
    result: dict[str, Any], cal: Sequence[int], hashes: dict[str, str], out_dir: Path
) -> Path:
    from straingauge.robustness import detect

    commit, dirty = git_state()
    doc = {
        "thresholds": result["thresholds"],
        "percentiles": detect.PERCENTILES,
        "percentile_method": "numpy.percentile, method='linear'",
        "flag_rule": "score > threshold",
        "n_rows": len(cal),
        "calibration_rows_sha256": rows_hash(cal),
        "calibration_rows_hash_definition": "sha256 of json.dumps(sorted rows) (bank row ids)",
        "inputs_sha256": hashes,
        "code_commit": commit,
        "code_dirty": dirty,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "thresholds.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    (out_dir / "thresholds.sha256").write_text(f"{sha256(path)}  thresholds.json\n")
    (out_dir / "calibration_summary.json").write_text(
        json.dumps(result["summary"], indent=2) + "\n"
    )
    return path


# ---------------------------------------------------------------- production wiring


def production_env(a: argparse.Namespace) -> tuple[dict[str, Any], Any, dict]:
    import torch  # noqa: F401

    from straingauge.evaluate.injections import replay_shard, shard_seed
    from straingauge.evaluate.release import load_release
    from straingauge.robustness.contamination import noise_states, row_datum, row_noise
    from straingauge.robustness.profile import flow_samples_log_q
    from straingauge.sim.projection import DetectorNetwork
    from straingauge.sim.waveforms import band_waveform
    from straingauge.train import resolve_device

    dev = resolve_device(a.device)
    rel = load_release(
        a.weights, a.bank, simulator_config=a.simulator_config, reference_psd=a.reference_psd,
        device=dev,
    )  # fmt: skip
    sim, dets = rel["sim_cfg"], rel["detectors"]
    seg, wcfg, pri = sim["segment"], sim["waveform"], sim["priors"]
    consts = json.loads(Path(a.constants).read_text())
    sel = json.loads(Path(a.selection).read_text())
    p4 = sel["phase4a"]
    net = DetectorNetwork(tuple(dets), rel["t_trigger"])
    cache: dict[int, Any] = {}

    def replay(k: int) -> Any:
        if k not in cache:
            cache.clear()
            sig = replay_shard(
                sim, rel["psd_freqs"], rel["psd"], dets, rel["t_trigger"], a.bank,
                seed=p4["seed"], shard=k, shard_size=p4["shard_size"], n=p4["n"],
                first_row=p4["rows"][0],
            )  # fmt: skip
            cache[k] = (sig, noise_states(sig, shard_seed(p4["seed"], k) + 2))
        return cache[k]

    def rows_source(rows: Sequence[int]):
        for r in rows:
            k = (r - p4["rows"][0]) // p4["shard_size"]
            sig, states = replay(k)
            i = int(np.searchsorted(sig["rows"], r))
            d = row_datum(sig["hw"].numpy()[i], sig["sigma"], sig["band"], seg,
                          row_noise(sig, states[i]))  # fmt: skip
            e = sig["extrinsic"]
            yield {"row": r, "data": d, "sky": sig["sky"][i], "ra": e["ra"][i],
                   "dec": e["dec"][i]}  # fmt: skip

    def sampler(d, sky, n, seed):
        return flow_samples_log_q(rel["model"], d, sky, n, seed, dev)

    # sigma and band are the same for every shard (reference PSD, config), computed as
    # in ``injection_signals``
    from straingauge.data import tukey_power_correction
    from straingauge.sim.waveforms import band_frequencies

    band = band_frequencies(seg["f_min"], seg["f_max"], wcfg["delta_f"])
    c = tukey_power_correction(int(seg["duration"] * seg["sample_rate"]), seg["tukey_alpha"])
    S = np.stack([np.interp(band, rel["psd_freqs"], rel["psd"][d]) for d in dets])
    sigma = np.sqrt(c * S / (4.0 * wcfg["delta_f"]))
    env = {
        "sampler": sampler,
        "seg": seg,
        "scale": consts["time_scale"],
        "interval": consts["usable_interval_s"],
        "profile": {
            "h0_fn": lambda intr: band_waveform(intr, wcfg, band).astype(complex),
            "band": band,
            "sigma": sigma,
            "network": net,
            "t_trigger": rel["t_trigger"],
            "delta_tc": tuple(pri["delta_tc"]),
            "chi": tuple(pri["chi"]),
            "fs": float(seg["sample_rate"]),
            "reference_distance": wcfg["reference_distance"],
        },
    }
    return env, rows_source, sel


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("score", "thresholds"))
    ap.add_argument("--weights", default="data/models/stage_a_weights.pt")
    ap.add_argument("--bank", default="data/kaggle_bank")
    ap.add_argument("--simulator-config", default="configs/phase2.yaml")
    ap.add_argument("--reference-psd", default="data/kaggle_bank/reference_psd/GW190521_074359.npz")
    ap.add_argument("--selection", default="docs/results/phase4c/selection.json")
    ap.add_argument("--constants", default="docs/results/phase4d/constants.json")
    ap.add_argument("--out", type=Path, default=Path("data/phase4d_cal"))
    ap.add_argument("--results", type=Path, default=Path("docs/results/phase4d"))
    ap.add_argument("--rows", type=int, default=None, help="dry run: first N calibration rows")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    w = sha256(a.weights)
    print(f"weights sha256 {w}")
    if w != WEIGHTS_SHA256:
        raise SystemExit("weights sha256 differs from the release; refusing")
    sel = json.loads(Path(a.selection).read_text())
    cal = calibration_rows(sel)
    check_disjoint(cal, sel)
    print(f"calibration rows: {len(cal)} (disjoint from the {len(evaluation_rows(sel))} 4c rows)")

    if a.stage == "score":
        env, rows_source, _ = production_env(a)
        rows = cal if a.rows is None else cal[: a.rows]
        out = a.out if a.rows is None else a.out / f"dry_{a.rows}"
        t0 = time.monotonic()
        paths = run_scores(rows, out, rows_source, env, sel)
        s = load_scores(paths)
        print(
            json.dumps(
                {
                    "rows": len(s["row"]),
                    "wall_s": round(time.monotonic() - t0, 1),
                    "mean_row_s": float(np.mean(s["t_row"])),
                    "spin_fallback_rows": int(np.sum(s["spin_fallback"])),
                    "s_a_range": [float(s["s_a"].min()), float(s["s_a"].max())],
                    "s_b_range": [float(s["s_b"].min()), float(s["s_b"].max())],
                    "s_c_range": [float(s["s_c"].min()), float(s["s_c"].max())],
                },
                indent=2,
            )
        )
        return 0

    paths = [shard_path(a.out, k) for k in range((len(cal) + SHARD - 1) // SHARD)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing shards: {missing}")
    scores = load_scores(paths)
    result = thresholds(scores, cal)
    hashes = {
        str(p): sha256(p)
        for p in (a.weights, a.constants, a.selection, a.simulator_config, a.reference_psd)
    }
    path = write_thresholds(result, cal, hashes, a.results)
    print(path.read_text())
    print(json.dumps(result["summary"], indent=2))
    if result["summary"]["union_fpr_s_a_or_s_b"] > 0.01 + 1e-12:
        print("STOP: union false-positive rate on the calibration rows exceeds 1%")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
