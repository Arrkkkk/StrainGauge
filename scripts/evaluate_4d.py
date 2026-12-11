# ruff: noqa: E501
"""Phase 4d evaluation: agreement check, detection scores and mitigations
(BLUEPRINT 14.8.1, 14.8.5, 14.8.6; amendments A1 and A2).

Refuses to run unless ``docs/results/phase4d/thresholds.json`` matches
``thresholds.sha256``, ``thresholds.json`` is committed in HEAD unchanged, and the
weights are the release. It prints only counts, timings and the agreement verdict,
never scores. Outputs are resumable files under ``data/phase4d_eval`` (git-ignored).

Stages (run in this order; each skips files that exist):

``agreement``  14.8.1 item 5. For the 15 headline cells, the ungated contaminated
    samples are recomputed locally (4c flow seeds, same z) and compared with the stored
    Kaggle samples: per row and parameter, |median difference| / clean posterior std
    must be at most 0.01. On failure it writes ``agreement.json`` and exits with code 3;
    nothing downstream runs unless ``--fallback-local`` is given, in which case the clean
    headline samples are also recomputed locally and locally computed samples are used
    for everything (the results must state this).
``scores``     14.8.5. S_A (window, detector), S_B, S_C for all 213 cells and the 1,291
    clean evaluation rows. Contaminated data are rebuilt as the 4c runner builds them.
    Samples: stored Kaggle samples for the headline cells, recomputed (4c seeds, same z)
    for the other 198 cells, stored clean samples for clean rows (14.8.1 item 3).
``mitigate``   14.8.6 on the 15 headline cells: M2 gating of S_A-flagged rows, the
    same gate on the clean data (control), and oracle gating on the blip and
    scattered-light headline cells. M1 needs no flow run; it is computed in the summary.

Example::

    python scripts/evaluate_4d.py agreement --run data/phase4c
    python scripts/evaluate_4d.py scores --run data/phase4c
    python scripts/evaluate_4d.py mitigate --run data/phase4c
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("evaluate_4d")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "phase4d"
WEIGHTS_SHA256 = "e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9"
AGREEMENT_TOL = 0.01  # 14.8.1 item 5, in clean posterior std
N_SAMPLES = 1000
PARAMETERS = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")


class GuardError(RuntimeError):
    """A precondition for running the evaluation is not met."""


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def check_guards(results: Path, weights: str | Path, repo: Path = ROOT) -> dict[str, Any]:
    """Raise :class:`GuardError` unless the thresholds file matches its hash, is
    committed in HEAD without changes, and the weights are the release."""
    th, sh = results / "thresholds.json", results / "thresholds.sha256"
    if not (th.exists() and sh.exists()):
        raise GuardError("thresholds.json or thresholds.sha256 missing")
    if sha256(th) != sh.read_text().split()[0]:
        raise GuardError("thresholds.json does not match thresholds.sha256")
    rel = str(th.resolve().relative_to(repo.resolve()))
    if _git("ls-files", "--error-unmatch", rel, cwd=repo).returncode != 0:
        raise GuardError("thresholds.json is not committed")
    if _git("diff", "--quiet", "HEAD", "--", rel, cwd=repo).returncode != 0:
        raise GuardError("thresholds.json differs from HEAD")
    if sha256(weights) != WEIGHTS_SHA256:
        raise GuardError("weights sha256 differs from the release")
    return json.loads(th.read_text())


def agreement(stored: np.ndarray, local: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """|median(stored) - median(local)| / std(clean), per row and parameter [N, P];
    samples are [N, L, P]."""
    return np.abs(np.median(stored, axis=1) - np.median(local, axis=1)) / clean.std(axis=1)


def save_npz(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


# ---------------------------------------------------------------- the environment
#
# Every stage talks to the data through ``env`` (production: :class:`Env`; tests: a fake):
#   env.cells()                     -> list of design.Cell (213)
#   env.rows(cell)                  -> rows of the cell
#   env.clean_rows()                -> the 1,291 clean evaluation rows
#   env.clean(row)                  -> dict(data [D, F], sky [3], ra, dec, samples [L, P])
#   env.datum(cell, row)            -> contaminated datum [D, F]
#   env.glitch_t(cell, row)         -> whitened glitch series [n_t] in the glitched detector
#   env.stored(cell)                -> stored contaminated samples [N, L, P] or None
#   env.sample(d, sky, row)         -> (samples [L, P], log q [L]) with the 4c flow seed
#   env.log_q(d, sky, theta)        -> log q [L] at given samples
#   env.score(d, theta_hat, ra, dec)-> dict(s_a, s_a_detector, s_a_start, s_a_end, s_b,
#                                      band_ratios, spin_fallback, psi, delta_tc)
#   env.gate(d, detector, window)   -> gated datum [D, F]
#   env.glitch_detector(cell)       -> detector index of a glitch cell


def score_record(env: Any, d: np.ndarray, sky: np.ndarray, ra: float, dec: float,
                 samples: np.ndarray, log_q: np.ndarray) -> dict[str, Any]:  # fmt: skip
    rec = env.score(d, np.median(samples, axis=0), ra, dec)
    rec["s_c"] = float(-np.mean(log_q))
    return rec


def agreement_report(rows: Sequence[int], diff: np.ndarray) -> dict[str, Any]:
    """Reporting only (the rule is ``max(diff) <= AGREEMENT_TOL``): failing rows and
    (row, parameter) pairs, the maximum and where it occurs. ``diff`` is [N, P]."""
    i, j = np.unravel_index(int(np.argmax(diff)), diff.shape)
    over = diff > AGREEMENT_TOL
    return {
        "rows_failing": int(np.sum(over.any(axis=1))),
        "pairs_failing": int(np.sum(over)),
        "max_diff": float(diff[i, j]),
        "worst_row": int(rows[i]),
        "worst_parameter": PARAMETERS[j] if diff.shape[1] == len(PARAMETERS) else int(j),
    }


def stage_agreement(env: Any, out: Path, fallback_local: bool) -> dict[str, Any]:
    """Agreement files per headline cell, then the verdict (``agreement.json``)."""
    worst, by_cell = {}, {}
    for cell in [c for c in env.cells() if c.headline]:
        path = out / "agreement" / f"{cell.name}.npz"
        if not path.exists():
            rows = env.rows(cell)
            stored = env.stored(cell)
            local = np.stack([env.sample(env.datum(cell, r), env.clean(r)["sky"], r)[0]
                              for r in rows])  # fmt: skip
            clean = np.stack([env.clean(r)["samples"] for r in rows])
            save_npz(path, {"rows": rows, "diff": agreement(stored, local, clean)})
        z = np.load(path)
        worst[cell.name] = float(z["diff"].max())
        by_cell[cell.name] = agreement_report(list(z["rows"]), z["diff"])
    n_fail = sum(v > AGREEMENT_TOL for v in worst.values())
    top = max(by_cell, key=lambda k: by_cell[k]["max_diff"])
    verdict = {
        "tolerance": AGREEMENT_TOL,
        "passed": n_fail == 0,
        "cells_failing": n_fail,
        "max_by_cell": worst,
        "fallback_local": bool(fallback_local and n_fail > 0),
        "by_cell": by_cell,
        "totals": {
            "rows_failing": sum(v["rows_failing"] for v in by_cell.values()),
            "pairs_failing": sum(v["pairs_failing"] for v in by_cell.values()),
            "max_diff": by_cell[top]["max_diff"],
            "worst_cell": top,
            "worst_row": by_cell[top]["worst_row"],
            "worst_parameter": by_cell[top]["worst_parameter"],
        },
    }
    (out / "agreement.json").write_text(json.dumps(verdict, indent=2) + "\n")
    return verdict


def stage_scores(env: Any, out: Path, local_everything: bool = False) -> dict[str, int]:
    """Score files: ``scores/clean.npz`` and ``scores/<cell>.npz``."""
    counts = {"files_written": 0, "rows_scored": 0, "spin_fallback_eval": 0}
    jobs: list[tuple[str, Any]] = [("clean", None)] + [(c.name, c) for c in env.cells()]
    for name, cell in jobs:
        path = out / "scores" / f"{name}.npz"
        if path.exists():
            continue
        recs, rows = [], (env.clean_rows() if cell is None else env.rows(cell))
        stored = None if (cell is None or local_everything) else env.stored(cell)
        for j, r in enumerate(rows):
            c = env.clean(r)
            if cell is None:
                d = c["data"]
                if local_everything:
                    smp, lq = env.sample(d, c["sky"], r)
                else:
                    smp = c["samples"]
                    lq = env.log_q(d, c["sky"], smp)
            else:
                d = env.datum(cell, r)
                if stored is not None:
                    smp = np.asarray(stored[j], dtype=np.float64)
                    lq = env.log_q(d, c["sky"], smp)
                else:
                    smp, lq = env.sample(d, c["sky"], r)
            rec = score_record(env, d, c["sky"], c["ra"], c["dec"], smp, lq)
            rec["row"] = r
            recs.append(rec)
        arrays = {k: np.array([x[k] for x in recs]) for k in recs[0]}
        save_npz(path, arrays)
        counts["files_written"] += 1
        counts["rows_scored"] += len(recs)
        counts["spin_fallback_eval"] += int(np.sum(arrays["spin_fallback"]))
    return counts


def stage_mitigate(env: Any, out: Path, thresholds: dict[str, float],
                   local_everything: bool = False) -> dict[str, int]:  # fmt: skip
    """Per headline cell: M2 gated and control samples' M_c shifts and 4c metric inputs,
    and oracle gating for blip and scattered-light cells (``mitigation/<cell>.npz``)."""
    from straingauge.robustness.paired import js_matrix, paired_shift

    counts = {"files_written": 0, "gated_rows": 0, "oracle_rows": 0}
    for cell in [c for c in env.cells() if c.headline]:
        path = out / "mitigation" / f"{cell.name}.npz"
        if path.exists():
            continue
        sc = np.load(out / "scores" / f"{cell.name}.npz")
        rows = list(sc["row"])
        cols: dict[str, list] = {}

        def put(key, v, cols=cols):
            cols.setdefault(key, []).append(v)

        oracle = cell.is_glitch and cell.family in ("blip", "scatter")
        for j, r in enumerate(rows):
            c = env.clean(r)
            clean_smp = env.sample(c["data"], c["sky"], r)[0] if local_everything else c["samples"]
            flagged = bool(sc["s_a"][j] > thresholds["S_A"])
            put("row", r)
            put("flagged_s_a", flagged)
            nan = np.full(clean_smp.shape[-1], np.nan)
            if flagged:
                win = (float(sc["s_a_start"][j]), float(sc["s_a_end"][j]))
                kd = int(sc["s_a_detector"][j])
                g = env.sample(env.gate(env.datum(cell, r), kd, win), c["sky"], r)[0]
                gc = env.sample(env.gate(c["data"], kd, win), c["sky"], r)[0]
                put("shift_gated", paired_shift(clean_smp[None], g[None])[0])
                put("js_gated", js_matrix(clean_smp[None], g[None])[0])
                put("shift_control", paired_shift(clean_smp[None], gc[None])[0])
                put("js_control", js_matrix(clean_smp[None], gc[None])[0])
                put("ranks_gated", env.ranks(g, r))
                put("ranks_control", env.ranks(gc, r))
                counts["gated_rows"] += 1
            else:
                for key in ("shift_gated", "js_gated", "shift_control", "js_control"):
                    put(key, nan)
                put("ranks_gated", np.full(clean_smp.shape[-1], -1))
                put("ranks_control", np.full(clean_smp.shape[-1], -1))
            if oracle:
                from straingauge.robustness.detect import oracle_window

                win = oracle_window(env.glitch_t(cell, r), env.fs)
                kd = env.glitch_detector(cell)
                o = env.sample(env.gate(env.datum(cell, r), kd, win), c["sky"], r)[0]
                put("oracle_window", win)
                put("shift_oracle", paired_shift(clean_smp[None], o[None])[0])
                put("js_oracle", js_matrix(clean_smp[None], o[None])[0])
                put("ranks_oracle", env.ranks(o, r))
                counts["oracle_rows"] += 1
        save_npz(path, {k: np.array(v) for k, v in cols.items()})
        counts["files_written"] += 1
    return counts


# ---------------------------------------------------------------- production wiring


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Env:
    """Production environment on the Phase 4c run directory (see the stage contract)."""

    def __init__(self, run: Path, a: argparse.Namespace) -> None:
        from straingauge.robustness import design as D
        from straingauge.robustness.contamination import row_datum, row_noise
        from straingauge.robustness.glitches import arrival_times, draw_shape, make_glitch
        from straingauge.robustness.glitches import whitened as whitened_glitch
        from straingauge.sim.waveforms import band_frequencies, band_waveform

        self.D = D
        self.rc = _script("run_contamination")
        self.cal = _script("calibrate_4d")
        self.run = Path(run)
        ctx = self.rc.Context(a.weights, a.bank, a.selection, a.simulator_config,
                              a.reference_psd, a.device)  # fmt: skip
        self.ctx = ctx
        self.sigma = self.rc._sigma(ctx)
        w = ctx.sim_cfg["waveform"]
        self.band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], w["delta_f"])
        consts = json.loads(Path(a.constants).read_text())
        self.scale, self.interval = consts["time_scale"], consts["usable_interval_s"]
        self.fs = float(ctx.seg["sample_rate"])
        self._fn = (row_datum, row_noise, arrival_times, draw_shape, make_glitch, whitened_glitch)
        self.profile_kw = {
            "h0_fn": lambda intr: band_waveform(intr, w, self.band).astype(complex),
            "band": self.band, "sigma": self.sigma, "network": ctx.net,
            "t_trigger": ctx.t_trigger, "delta_tc": tuple(ctx.sim_cfg["priors"]["delta_tc"]),
            "chi": tuple(ctx.sim_cfg["priors"]["chi"]), "fs": self.fs,
            "reference_distance": w["reference_distance"],
        }  # fmt: skip
        self._rec: dict[int, dict] = {}
        for k in sorted({ctx.shard_of(r) for r in self.clean_rows()}):
            self._rec.update(self.rc.load_clean_records(self.run / "clean" / f"shard_{k:04d}.npz"))

    def cells(self):
        return self.D.grid_cells() + self.D.identity_cells()

    def rows(self, cell):
        return self.D.rows_of(cell, self.ctx.sel)

    def clean_rows(self):
        return sorted(self.cal.evaluation_rows(self.ctx.sel))

    def clean(self, row):
        c = self._rec[row]
        return {"data": c["data"], "sky": c["sky"], "ra": float(c["ra"]), "dec": float(c["dec"]),
                "samples": c["samples"]}  # fmt: skip

    def glitch_detector(self, cell):
        return list(self.ctx.dets).index(cell.detector)

    def _glitch(self, cell, row):
        _, _, arrival_times, draw_shape, make_glitch, _ = self._fn
        c, ctx = self._rec[row], self.ctx
        kd = self.glitch_detector(cell)
        fam = "blip" if cell.family == "identity_glitch" else cell.family
        shape = draw_shape(fam, cell.detector, row)
        t_arr = arrival_times(ctx.net, np.array([c["ra"]]), np.array([c["dec"]]),
                              ctx.t_trigger, np.array([c["delta_tc"]]))[0, kd]  # fmt: skip
        g = make_glitch(shape, ctx.seg, ctx.t_trigger, t_arr, cell.offset, cell.value,
                        self.sigma[kd])  # fmt: skip
        return g, kd

    def datum(self, cell, row):
        """As ``run_contamination.run_cell`` builds it (identity cells included)."""
        row_datum, row_noise = self._fn[0], self._fn[1]
        c, ctx = self._rec[row], self.ctx
        sig_like = {"segment": ctx.seg, "detectors": ctx.dets, "psd": ctx.psd,
                    "psd_freqs": ctx.psd_freqs}  # fmt: skip
        noise = row_noise(sig_like, c["state"])
        glitch, drift, kd = None, None, None
        if cell.is_glitch:
            glitch, kd = self._glitch(cell, row)
        elif cell.family in ("amplitude", "tilt", "identity_amplitude", "identity_tilt"):
            drift = (cell.family.removeprefix("identity_"), cell.value)
        return row_datum(c["hw"], self.sigma, self.band, ctx.seg, noise, glitch=glitch,
                         glitch_detector=kd, drift=drift)  # fmt: skip

    def glitch_t(self, cell, row):
        from straingauge.robustness.detect import residual_to_time

        whitened_glitch = self._fn[5]
        g, kd = self._glitch(cell, row)
        gw = whitened_glitch(g, self.sigma[kd], self.ctx.seg)
        return residual_to_time(gw, self.ctx.seg, self.scale)

    def stored(self, cell):
        if not cell.headline:
            return None
        with np.load(self.run / "cells" / f"{cell.name}.npz") as z:
            if list(z["rows"]) != self.rows(cell):
                raise ValueError(f"{cell.name}: stored rows differ")
            return z["samples"]

    def sample(self, d, sky, row):
        from straingauge.robustness.profile import flow_samples_log_q

        seed = self.D.torch_seed(self.D.FLOW_CODE, row)
        return flow_samples_log_q(self.ctx.model, d, sky, N_SAMPLES, seed, self.ctx.dev)

    def log_q(self, d, sky, theta):
        from straingauge.robustness.profile import flow_log_q_at

        return flow_log_q_at(self.ctx.model, d, sky, theta, self.ctx.dev)

    def score(self, d, theta_hat, ra, dec):
        from straingauge.robustness import detect
        from straingauge.robustness.profile import profile_residual

        r_w, fit = profile_residual(d, theta_hat, ra, dec, **self.profile_kw)
        r_t = detect.residual_to_time(r_w, self.ctx.seg, self.scale)
        s_a, where = detect.s_a(r_t, self.ctx.seg, self.interval)
        return {"s_a": s_a, "s_a_detector": where["detector"], "s_a_start": where["start"],
                "s_a_end": where["end"], "s_b": detect.s_b(r_w, self.ctx.seg),
                "band_ratios": detect.band_ratios(r_w, self.ctx.seg),
                "spin_fallback": fit["spin_fallback"], "psi": fit["psi"],
                "delta_tc": fit["delta_tc"]}  # fmt: skip

    def gate(self, d, detector, window):
        return gate_datum(d, detector, window, self.ctx.seg, self.scale)

    def ranks(self, samples, row):
        from straingauge.evaluate.calibration import rank_statistics

        c = self._rec[row]
        return rank_statistics(samples[None], c["theta"][None])[0].astype(np.int32)


def gate_datum(d: np.ndarray, detector: int, window: tuple[float, float],
               seg: dict, scale: float) -> np.ndarray:  # fmt: skip
    """M2 gate on one detector of a training-frame datum [D, F]: to the whitened time
    series, gate (window + 0.05 s each side, 0.05 s cosine taper), rfft back."""
    from straingauge.robustness import detect

    x = detect.residual_to_time(d, seg, scale)
    x[detector] = detect.gate_whitened_series(x[detector], window, float(seg["sample_rate"]))
    return detect.time_to_training_frame(x, seg, scale).astype(d.dtype)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("agreement", "scores", "mitigate"))
    ap.add_argument("--run", type=Path, default=Path("data/phase4c"))
    ap.add_argument("--out", type=Path, default=Path("data/phase4d_eval"))
    ap.add_argument("--weights", default="data/models/stage_a_weights.pt")
    ap.add_argument("--bank", default="data/kaggle_bank")
    ap.add_argument("--simulator-config", default="configs/phase2.yaml")
    ap.add_argument("--reference-psd",
                    default="data/kaggle_bank/reference_psd/GW190521_074359.npz")  # fmt: skip
    ap.add_argument("--selection", default="docs/results/phase4c/selection.json")
    ap.add_argument("--constants", default="docs/results/phase4d/constants.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--fallback-local", action="store_true",
        help="14.8.1 item 5 fallback: if the agreement check failed, recompute the clean "
        "headline samples locally and use locally computed samples for everything",
    )  # fmt: skip
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    try:
        th = check_guards(RESULTS, a.weights)
    except GuardError as e:
        print(f"refusing: {e}")
        return 2
    t0 = time.monotonic()
    env = Env(a.run, a)
    ag_path = a.out / "agreement.json"
    if a.stage == "agreement":
        v = stage_agreement(env, a.out, a.fallback_local)
        print(f"agreement: {'PASS' if v['passed'] else 'FAIL'} "
              f"({v['cells_failing']} of {len(v['max_by_cell'])} cells over {AGREEMENT_TOL})")  # fmt: skip
        tot = v["totals"]
        print(f"agreement counts: rows_failing {tot['rows_failing']}, pairs_failing "
              f"{tot['pairs_failing']}, max_diff {tot['max_diff']:.3g} at {tot['worst_cell']} "
              f"row {tot['worst_row']} {tot['worst_parameter']}")  # fmt: skip
        return 0 if v["passed"] or a.fallback_local else 3
    if not ag_path.exists():
        print("refusing: run the agreement stage first")
        return 2
    v = json.loads(ag_path.read_text())
    if not v["passed"] and not a.fallback_local:
        print("refusing: the agreement check failed (see agreement.json); "
              "rerun with --fallback-local to use locally computed samples")  # fmt: skip
        return 3
    local = not v["passed"]
    if a.stage == "scores":
        counts = stage_scores(env, a.out, local)
    else:
        counts = stage_mitigate(env, a.out, th["thresholds"], local)
    counts["seconds"] = round(time.monotonic() - t0, 1)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
