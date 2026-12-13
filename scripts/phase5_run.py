# ruff: noqa: E501
"""Phase 5 runner (BLUEPRINT.md 14.10 and its implementation notes): build, check, score.

Stages
------
select  selection table and record from the fetch-layer JSON and the catalogues
        (``straingauge.real.select``); writes ``selection/``.
build   streams strain block by block (one block in memory at a time), cuts the
        windows of the selected rows, builds every datum with
        ``straingauge.real.datum`` and writes ``datums/<arm>_<shard>.npz`` (datum,
        GPS times, truth, sky); no strain is written, no flow is run.
check   the non-scoring convention check (``scripts/phase5_check_convention.py``) on
        every datum; writes ``check.json`` (finiteness, per-band whitened variances).
score   refuses unless the guards pass (weights and thresholds hashes, thresholds
        committed in HEAD, ``check.json`` present with every datum finite, the
        selection record with every arm >= 300 rows). Then, per row, the Phase 4d
        pipeline unchanged, by import: the profiled residual, S_A, S_B, S_C, the
        committed thresholds, M1 flags, M2 gating on S_A-flagged rows and, for blip
        rows only, catalogue-oracle gating; 1,000 flow samples with the base samples
        seeded by ``SeedSequence([20261701, 9001, row])``. Writes
        ``scores/<arm>_<shard>.npz``. Prints counts and timings only, never scores.

Every stage is resumable per arm and shard: finished shard files are skipped.

``--config`` (Phase 6, BLUEPRINT 14.12) reads a run configuration
(``straingauge.real.config``): the Gravity Spy files, the base seed and the default
folders. Without it every value is the Phase 5 one (``configs/phase5_o3a.yaml``); the
selection rules, caps and STOP thresholds are never configurable.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "phase4d"
ARMS = ("R0", "R1", "R2-blip", "R2-scatter")
SHARD = 100
N_SAMPLES = 1000
BASE_SEED = 20261701
FLOW_CODE = 9001
N_MIN = 300
CATALOG_FILES = ("H1_O3a.csv", "L1_O3a.csv")
PARAMETERS = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev4d = _script("evaluate_4d")


def run_config(path: str | Path | None):
    """The run configuration at ``path``; without one, the Phase 5 values."""
    from straingauge.real.config import PHASE5_O3A, load_run_config

    return PHASE5_O3A if path is None else load_run_config(path)


GuardError = ev4d.GuardError
save_npz = ev4d.save_npz


def flow_seed(row: int, base_seed: int = BASE_SEED) -> int:
    """64-bit torch seed from ``SeedSequence([base_seed, 9001, row])`` (14.10 item 1;
    base_seed 20261801 in Phase 6, 14.12 (c))."""
    return int(
        np.random.SeedSequence([base_seed, FLOW_CODE, int(row)]).generate_state(1, np.uint64)[0]
    )


def shards(rows: Sequence[int], size: int = SHARD) -> list[list[int]]:
    return [list(rows[i : i + size]) for i in range(0, len(rows), size)]


def arm_rows(table: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
    return [dict(r) for r in table if r["arm"] == arm]


def load_selection(out: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    d = out / "selection"
    return json.loads((d / "table.json").read_text()), json.loads((d / "record.json").read_text())


# ---------------------------------------------------------------- select


def stage_select(
    inputs: Path,
    out: Path,
    headline_rows: Sequence[int],
    files: Sequence[str] = CATALOG_FILES,
    base_seed: int = BASE_SEED,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Selection from the fetch-layer files in ``inputs`` (catalogues as CSV). ``extra``
    is added to the record (the run configuration, when one is given)."""
    import csv

    from straingauge.real.select import check_time_columns, select_rows

    cats = []
    for name in files:
        with (inputs / name).open() as f:
            rows = list(csv.DictReader(f))
        cats.append({k: np.array([r[k] for r in rows]) for k in rows[0]})
    for c in cats:
        for k in (
            "peak_time",
            "peak_time_ns",
            "start_time",
            "start_time_ns",
            "duration",
            "snr",
            "ml_confidence",
            "event_time",
        ):
            c[k] = c[k].astype(float)
    events = json.loads((inputs / "events.json").read_text())["gps"]
    dq = json.loads((inputs / "dq.json").read_text())
    nan = (
        json.loads((inputs / "nan.json").read_text())["nan"]
        if (inputs / "nan.json").exists()
        else {}
    )
    from straingauge.real.select import StopCondition

    d = out / "selection"
    d.mkdir(parents=True, exist_ok=True)
    times = {f"catalog_{i}": check_time_columns(c) for i, c in enumerate(cats)}
    try:
        table, record = select_rows(cats, events, dq, nan, headline_rows, base_seed=base_seed)
    except StopCondition as e:
        if e.record is not None:  # a stop still leaves its counts on disk
            e.record.update(extra or {})
            e.record["time_columns"] = times
            e.record["stopped"] = str(e)
            (d / "record.json").write_text(json.dumps(e.record, indent=2) + "\n")
        raise
    record.update(extra or {})
    record["time_columns"] = times
    (d / "table.json").write_text(json.dumps(table) + "\n")
    (d / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _load_inputs(inputs: Path, files: Sequence[str] = CATALOG_FILES):
    import csv

    cats = []
    for name in files:
        with (inputs / name).open() as f:
            rows = list(csv.DictReader(f))
        cats.append({k: np.array([r[k] for r in rows]) for k in rows[0]})
    for c in cats:
        for k in (
            "peak_time",
            "peak_time_ns",
            "start_time",
            "start_time_ns",
            "duration",
            "snr",
            "ml_confidence",
            "event_time",
        ):
            c[k] = c[k].astype(float)
    return (
        cats,
        json.loads((inputs / "events.json").read_text())["gps"],
        json.loads((inputs / "dq.json").read_text()),
    )


def stage_diagnose(
    inputs: Path,
    out: Path,
    headline_rows: Sequence[int],
    files: Sequence[str] = CATALOG_FILES,
    base_seed: int = BASE_SEED,
) -> dict[str, Any]:
    """Diagnostics only (no strain): ``selection/diagnose.json``. Re-runs the selection
    to get the assigned rows (a STOP still yields them) and writes nothing else."""
    from straingauge.real.select import StopCondition, diagnose, select_rows

    cats, events, dq = _load_inputs(inputs, files)
    nan = (
        json.loads((inputs / "nan.json").read_text())["nan"]
        if (inputs / "nan.json").exists()
        else {}
    )
    try:
        table, _ = select_rows(cats, events, dq, nan, headline_rows, base_seed=base_seed)
    except StopCondition as e:
        table = e.table
    res = diagnose(cats, events, dq, table)
    d = out / "selection"
    d.mkdir(parents=True, exist_ok=True)
    (d / "diagnose.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def download_estimate(
    n_blocks: int, detectors: int = 2, mb_per_block: float = 130.0
) -> dict[str, float]:
    """Rough download of ``n_blocks`` 4,096 s blocks at 4,096 Hz (GWOSC HDF5, about
    130 MB per block and detector, unverified, A19); A20 stops above 220 blocks."""
    return {"blocks": n_blocks, "gb": n_blocks * detectors * mb_per_block / 1e3}


# ---------------------------------------------------------------- build


def stage_build(env: Any, out: Path, table: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Datums per arm and shard. ``env`` provides ``injection(row)``, ``r0(inj, row)``,
    ``block_of(gps)``, ``strain(block) -> (strain [D, n], t0)`` and
    ``real(inj, strain, t0, target)``."""
    counts = {"files_written": 0, "rows": 0, "blocks_read": 0}
    t_start = time.monotonic()
    todo: dict[str, list[list[dict]]] = {}
    for arm in ARMS:
        todo[arm] = [
            s
            for s in shards(arm_rows(table, arm))
            if not (out / "datums" / f"{arm}_{_k(s)}.npz").exists()
        ]
    # R0 needs no strain
    for sh in todo.pop("R0"):
        recs = []
        for r in sh:
            inj = env.injection(r["row"])
            recs.append(_record(r, inj, env.r0(inj, r["row"]), None))
        _write(out, "R0", sh, recs, counts)
    # real arms: group every pending row by block, read each block once
    pending = [(arm, j, r) for arm, shs in todo.items() for j, sh in enumerate(shs) for r in sh]
    by_block: dict[float, list] = {}
    for item in pending:
        by_block.setdefault(env.block_of(item[2]["target_gps"]), []).append(item)
    built: dict[tuple[str, int], dict[int, dict]] = {}
    for b in sorted(by_block):
        strain, t0 = env.strain(b)
        counts["blocks_read"] += 1
        for arm, j, r in by_block[b]:
            inj = env.injection(r["row"])
            res = env.real(inj, strain, t0, r["target_gps"])
            built.setdefault((arm, j), {})[r["row"]] = _record(r, inj, res["data"], res)
        del strain
        for arm, shs in todo.items():
            for j, sh in enumerate(shs):
                got = built.get((arm, j), {})
                if got and len(got) == len(sh):
                    _write(out, arm, sh, [got[r["row"]] for r in sh], counts)
                    built.pop((arm, j))
    if built:
        raise RuntimeError(f"rows left unbuilt: {sorted(built)}")
    logging.info("build: %s in %.0f s", counts, time.monotonic() - t_start)
    return counts


def _k(sh: Sequence[Mapping[str, Any]]) -> str:
    return f"{int(sh[0]['row'])}"


def _record(
    r: Mapping[str, Any], inj: Mapping[str, Any], data: np.ndarray, res: Mapping[str, Any] | None
) -> dict[str, Any]:
    seg_start = np.nan if res is None else res["segment_start"]
    oracle = (np.nan, np.nan)
    if r["arm"] == "R2-blip":
        oracle = (r["start_time"] - seg_start, r["start_time"] + r["duration"] - seg_start)
    return {
        "row": int(r["row"]), "data": data, "theta": inj["theta"], "sky": inj["sky"],
        "ra": inj["ra"], "dec": inj["dec"], "target_gps": np.nan if r.get("target_gps") is None else r["target_gps"],
        "segment_start": seg_start, "h1_arrival": np.nan if res is None else res["h1_arrival"],
        "omicron_snr": r.get("omicron_snr", np.nan), "oracle_window": oracle,
    }  # fmt: skip


def _write(
    out: Path,
    arm: str,
    sh: Sequence[Mapping[str, Any]],
    recs: Sequence[Mapping[str, Any]],
    counts: dict,
) -> None:
    arrays = {k: np.array([x[k] for x in recs]) for k in recs[0]}
    save_npz(out / "datums" / f"{arm}_{_k(sh)}.npz", arrays)
    counts["files_written"] += 1
    counts["rows"] += len(recs)


def load_arm(out: Path, sub: str, arm: str) -> dict[str, np.ndarray]:
    files = sorted((out / sub).glob(f"{arm}_*.npz"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    files = [f for f in files if not f.stem.endswith(".tmp")]
    zs = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0]} if zs else {}


# ---------------------------------------------------------------- check


def stage_check(out: Path, band: np.ndarray) -> dict[str, Any]:
    cc = _script("phase5_check_convention")
    res: dict[str, Any] = {"arms": {}}
    for arm in ARMS:
        z = load_arm(out, "datums", arm)
        if not z:
            res["arms"][arm] = {"n": 0}
            continue
        per = [cc.check_datum(d, band) for d in z["data"]]
        v = np.array([p["variance_per_component"] for p in per])  # [N, D, bands]
        res["arms"][arm] = {
            "n": len(per),
            "n_nonfinite": int(sum(not p["finite"] for p in per)),
            "shape": per[0]["shape"],
            "variance_median": np.nanmedian(v, axis=0).tolist(),
            "variance_q05": np.nanpercentile(v, 5, axis=0).tolist(),
            "variance_q95": np.nanpercentile(v, 95, axis=0).tolist(),
        }
    res["band_edges_hz"] = per[0]["band_edges_hz"] if res["arms"] else None
    res["all_finite"] = all(a.get("n_nonfinite", 0) == 0 for a in res["arms"].values())
    (out / "check.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


# ---------------------------------------------------------------- score


def score_guards(
    out: Path, weights: str | Path, results: Path = RESULTS, repo: Path = ROOT
) -> dict[str, float]:
    """Raise :class:`GuardError` unless every precondition of the score stage holds;
    returns the committed thresholds."""
    th = ev4d.check_guards(results, weights, repo)
    chk = out / "check.json"
    if not chk.exists():
        raise GuardError("check.json missing: run the check stage first")
    if not json.loads(chk.read_text()).get("all_finite"):
        raise GuardError("check.json reports a non-finite datum")
    rec_path = out / "selection" / "record.json"
    if not rec_path.exists():
        raise GuardError("selection record missing")
    arms = json.loads(rec_path.read_text())["arms"]
    short = {a: arms.get(a, {}).get("n", 0) for a in ARMS if arms.get(a, {}).get("n", 0) < N_MIN}
    if short:
        raise GuardError(f"arms below {N_MIN} rows: {short}")
    return th["thresholds"]


def _posterior(samples: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
    from straingauge.evaluate.calibration import rank_statistics

    return {
        "median": np.median(samples, axis=0),
        "std": samples.std(axis=0),
        "rank": rank_statistics(samples[None], theta[None])[0].astype(np.int32),
    }


def score_row(
    env: Any, z: Mapping[str, np.ndarray], i: int, arm: str, th: Mapping[str, float]
) -> dict[str, Any]:
    """One row: Phase 4d scores, flags, posterior summaries; M2 and (blip) oracle."""
    d, sky, row = z["data"][i], z["sky"][i], int(z["row"][i])
    ra, dec, theta = float(z["ra"][i]), float(z["dec"][i]), z["theta"][i]
    smp, log_q = env.sample(d, sky, row)
    rec = ev4d.score_record(env, d, sky, ra, dec, smp, log_q)
    rec.pop("band_ratios", None)
    rec["row"] = row
    rec["flag_a"] = bool(rec["s_a"] > th["S_A"])
    rec["flag_b"] = bool(rec["s_b"] > th["S_B"])
    rec["flag_c"] = bool(rec["s_c"] > th["S_C"])
    rec.update({f"ungated_{k}": v for k, v in _posterior(smp, theta).items()})
    nan = {
        "median": np.full(len(theta), np.nan),
        "std": np.full(len(theta), np.nan),
        "rank": np.full(len(theta), -1, np.int32),
    }
    g = nan
    if rec["flag_a"]:
        win = (float(rec["s_a_start"]), float(rec["s_a_end"]))
        g = _posterior(env.sample(env.gate(d, int(rec["s_a_detector"]), win), sky, row)[0], theta)
    rec.update({f"gated_{k}": v for k, v in g.items()})
    o = nan
    if arm == "R2-blip":
        win = tuple(float(x) for x in z["oracle_window"][i])
        o = _posterior(env.sample(env.gate(d, 0, win), sky, row)[0], theta)
    rec.update({f"oracle_{k}": v for k, v in o.items()})
    rec["theta"] = theta
    rec["omicron_snr"] = float(z["omicron_snr"][i])
    return rec


def stage_score(
    env: Any, out: Path, th: Mapping[str, float], arms: Iterable[str] = ARMS
) -> dict[str, Any]:
    counts = {"files_written": 0, "rows": 0, "gated_rows": 0}
    t0 = time.monotonic()
    for arm in arms:
        for f in sorted((out / "datums").glob(f"{arm}_*.npz")):
            if f.stem.endswith(".tmp"):
                continue
            dest = out / "scores" / f.name
            if dest.exists():
                continue
            z = np.load(f)
            recs = [score_row(env, z, i, arm, th) for i in range(len(z["row"]))]
            arrays = {k: np.array([r[k] for r in recs]) for k in recs[0]}
            save_npz(dest, arrays)
            counts["files_written"] += 1
            counts["rows"] += len(recs)
            counts["gated_rows"] += int(arrays["flag_a"].sum())
            print(f"score {f.stem}: {len(recs)} rows, {time.monotonic() - t0:.0f} s", flush=True)
    return counts


# ---------------------------------------------------------------- production wiring


class Env:
    """Production environment (Kaggle): release, reference PSD, Phase 4a replay of the
    headline injections, strain streaming and the Phase 4d score functions."""

    def __init__(self, a: argparse.Namespace, need_model: bool = True) -> None:
        from straingauge.sim.waveforms import band_frequencies, band_waveform

        self.rc = _script("run_contamination")
        ctx = self.rc.Context(
            a.weights, a.bank, a.selection, a.simulator_config, a.reference_psd, a.device
        )
        self.ctx = ctx
        self.sigma = self.rc._sigma(ctx)
        w = ctx.sim_cfg["waveform"]
        self.band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], w["delta_f"])
        consts = json.loads(Path(a.constants).read_text())
        self.scale, self.interval = consts["time_scale"], consts["usable_interval_s"]
        self.fs = float(ctx.seg["sample_rate"])
        # the profile_residual arguments exactly as evaluate_4d.Env builds them
        self.profile_kw = {
            "h0_fn": lambda intr: band_waveform(intr, w, self.band).astype(complex),
            "band": self.band, "sigma": self.sigma, "network": ctx.net,
            "t_trigger": ctx.t_trigger, "delta_tc": tuple(ctx.sim_cfg["priors"]["delta_tc"]),
            "chi": tuple(ctx.sim_cfg["priors"]["chi"]), "fs": self.fs,
            "reference_distance": w["reference_distance"],
        }  # fmt: skip
        self._inj: dict[int, dict] = {}
        self.base_seed = int(getattr(a, "base_seed", BASE_SEED))
        self._fetch = _script("phase5_fetch")

    # injections (Phase 4a replay, as in 4c)
    def injection(self, row: int) -> dict[str, Any]:
        if row not in self._inj:
            from straingauge.evaluate.injections import replay_shard

            ctx = self.ctx
            sig = replay_shard(ctx.sim_cfg, ctx.psd_freqs, ctx.psd, ctx.dets, ctx.t_trigger, ctx.bank,
                               seed=ctx.seed, shard=ctx.shard_of(row), shard_size=ctx.shard_size,
                               n=ctx.n4a, first_row=ctx.first_row)  # fmt: skip
            hw, e = sig["hw"].numpy(), sig["extrinsic"]
            for i, r in enumerate(sig["rows"].tolist()):
                self._inj[r] = {"hw": hw[i], "theta": sig["theta"][i], "sky": sig["sky"][i],
                                "ra": float(e["ra"][i]), "dec": float(e["dec"][i]),
                                "delta_tc": float(e["delta_tc"][i])}  # fmt: skip
        return self._inj[row]

    def _offset(self, inj: Mapping[str, Any]) -> float:
        from straingauge.real.datum import h1_offset

        return h1_offset(
            self.ctx.net,
            inj["ra"],
            inj["dec"],
            inj["delta_tc"],
            self.ctx.t_trigger,
            list(self.ctx.dets).index("H1"),
        )

    def r0(self, inj: Mapping[str, Any], row: int) -> np.ndarray:
        from straingauge.real.datum import r0_datum

        c = self.ctx
        return r0_datum(inj["hw"], self.sigma, self.band, c.seg, c.psd_freqs, c.psd, c.dets, row,
                        self.base_seed)  # fmt: skip

    def real(
        self, inj: Mapping[str, Any], strain: np.ndarray, t0: float, target: float
    ) -> dict[str, Any]:
        from straingauge.real.datum import real_datum

        return real_datum(
            inj["hw"], self.sigma, self.band, self.ctx.seg, strain, t0, target, self._offset(inj)
        )

    def block_of(self, gps: float) -> float:
        from straingauge.real.select import block_of

        return float(block_of(gps))

    def strain(self, block: float) -> tuple[np.ndarray, float]:
        return self._fetch.fetch_block(block, self.ctx.dets)

    # Phase 4d pipeline (unchanged, by import)
    def sample(self, d: np.ndarray, sky: np.ndarray, row: int) -> tuple[np.ndarray, np.ndarray]:
        from straingauge.robustness.profile import flow_samples_log_q

        seed = flow_seed(row, self.base_seed)
        return flow_samples_log_q(self.ctx.model, d, sky, N_SAMPLES, seed, self.ctx.dev)

    def score(self, d, theta_hat, ra, dec):
        return ev4d.Env.score(self, d, theta_hat, ra, dec)

    def gate(self, d, detector, window):
        return ev4d.gate_datum(d, detector, window, self.ctx.seg, self.scale)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("select", "diagnose", "build", "check", "score"))
    ap.add_argument(
        "--config", type=Path, help="run configuration YAML (Phase 6: configs/phase6_o3b.yaml)"
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--inputs", type=Path, default=None)
    ap.add_argument("--weights", default="data/models/stage_a_weights.pt")
    ap.add_argument("--bank", default="data/kaggle_bank")
    ap.add_argument("--simulator-config", default="configs/phase2.yaml")
    ap.add_argument("--reference-psd", default="data/kaggle_bank/reference_psd/GW190521_074359.npz")
    ap.add_argument("--selection", default=str(ROOT / "docs/results/phase4c/selection.json"))
    ap.add_argument("--constants", default=str(RESULTS / "constants.json"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    a = ap.parse_args(argv)
    cfg = run_config(a.config)
    a.out = a.out or Path(cfg.out)
    a.inputs = a.inputs or Path(cfg.inputs)
    a.base_seed = cfg.base_seed
    extra = {} if a.config is None else {"run_config": dataclasses.asdict(cfg)}
    logging.basicConfig(level=logging.INFO)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "select":
        head = json.loads(Path(a.selection).read_text())["headline"]["rows"]
        rec = stage_select(a.inputs, a.out, head, cfg.catalog_files, cfg.base_seed, extra)
        print(json.dumps({"blocks": len(rec["blocks"]), "arms": {k: v["n"] for k, v in rec["arms"].items()},
                          "download": download_estimate(len(rec["blocks"]))}))  # fmt: skip
        return 0
    if a.stage == "diagnose":
        head = json.loads(Path(a.selection).read_text())["headline"]["rows"]
        res = stage_diagnose(a.inputs, a.out, head, cfg.catalog_files, cfg.base_seed)
        print(json.dumps(res, indent=2))
        return 0
    if a.stage == "score":
        th = score_guards(a.out, a.weights)
        print(json.dumps(stage_score(Env(a), a.out, th, a.arms)))
        return 0
    env = Env(a)
    if a.stage == "build":
        table, rec = load_selection(a.out)
        if len(rec["blocks"]) > 220:
            raise SystemExit(f"STOP (A20): {len(rec['blocks'])} blocks in the union, more than 220")
        print(json.dumps(stage_build(env, a.out, table)))
    else:
        res = stage_check(a.out, env.band)
        print(
            json.dumps(
                {
                    k: {"n": v["n"], "n_nonfinite": v.get("n_nonfinite")}
                    for k, v in res["arms"].items()
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
