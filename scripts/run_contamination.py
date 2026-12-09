"""Phase 4c: contaminated stage-A posteriors, paired with their clean partners.

Implements the run of BLUEPRINT.md section 14.6 (protocol) with the implementation notes
at its end. Two stages, both resumable:

1. ``clean/shard_<k>.npz`` per Phase 4a shard that holds a selected row: the shard's
   signals are replayed exactly (seed, rows and noise order of Phase 4a), and for each
   needed row it stores the whitened signal, the noise generator state, the clean
   full-route datum, 1,000 clean flow samples (base samples from the row's flow seed),
   the JS floor (against a second clean draw from the row's floor seed), ``log q`` of the
   truth and the clean rank statistics. ``mismatch.json`` holds the C3 mismatch per drift
   setting.
2. ``cells/<name>.npz`` per cell (skipped if present): per-injection paired metrics
   (shift, JS, floor, change of ``log q``), contaminated rank statistics, the
   contaminated-differs-from-clean flag, glitch descriptives (in-segment energy fraction,
   eta, gain-weighted ratio, effective glitch SNR) and wall times. Samples are stored
   (float32) only for headline cells.

``--write-selection`` writes ``docs/results/phase4c/selection.json`` (design, not a
result) from the Phase 4a shards.

Example::

    python scripts/run_contamination.py --weights data/models/stage_a_weights.pt \\
        --bank data/kaggle_bank --out data/phase4c --cells blip_H1_rho20_off+0.00
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from straingauge.evaluate.calibration import out_of_prior_per_injection, rank_statistics
from straingauge.evaluate.injections import prior_theta, replay_shard, shard_seed
from straingauge.evaluate.release import load_release
from straingauge.evaluate.scale import edge_fraction, tarp_references, tarp_statistic, unit_box
from straingauge.robustness import design as D
from straingauge.robustness.contamination import noise_states, row_datum, row_noise
from straingauge.robustness.drift import mismatch
from straingauge.robustness.glitches import (
    arrival_times,
    draw_shape,
    in_segment_fraction,
    make_glitch,
    projection_summary,
    row_space_basis,
    whitened,
)
from straingauge.robustness.paired import js_matrix, paired_shift, shared_z_samples
from straingauge.train import resolve_device

log = logging.getLogger("run_contamination")
ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs" / "results" / "phase4c" / "selection.json"
KAGGLE_OUT = Path("/kaggle/working/phase4c")
PARAMETERS = ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination"]


def write_selection(phase4a: str | Path, path: str | Path = SELECTION) -> dict:
    """Selection (strata, headline rows and the Phase 4a replay settings) from the
    Phase 4a run: ``run.json`` and the shards' ``rows`` and ``snr``."""
    phase4a = Path(phase4a)
    meta = json.loads((phase4a / "run.json").read_text())
    rows, snr = [], []
    for f in sorted(phase4a.glob("shard_*.npz")):
        z = np.load(f)
        rows.append(z["rows"])
        snr.append(z["snr"])
    sel = D.selection(np.concatenate(rows), np.concatenate(snr))
    sel = {
        "protocol": "BLUEPRINT.md section 14.6",
        "phase4a": {
            k: meta[k] for k in ("weights_sha256", "seed", "shard_size", "n", "rows", "parameters")
        },
        **sel,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sel, indent=1) + "\n")
    return sel


def route_stats(samples, truth, bounds, refs, mass) -> dict[str, np.ndarray]:
    return {
        "ranks": rank_statistics(samples, truth).astype(np.int32),
        "out_of_prior": out_of_prior_per_injection(samples, mass),
        "post_std": samples.std(axis=1),
        "edge_fraction": edge_fraction(samples, bounds),
        "tarp": tarp_statistic(unit_box(samples, bounds), unit_box(truth, bounds), refs),
    }


@torch.no_grad()
def log_q_true(model, data, sky, theta, device) -> np.ndarray:
    lp = model.log_prob(
        torch.as_tensor(theta, dtype=torch.float64, device=device),
        torch.as_tensor(data, device=device),
        torch.as_tensor(sky, device=device),
    )
    return lp.double().cpu().numpy()


class Context:
    """Release, selection and per-run constants."""

    def __init__(self, weights, bank, selection, simulator_config, reference_psd, device):
        self.dev = resolve_device(device)
        rel = load_release(
            weights,
            bank,
            simulator_config=simulator_config,
            reference_psd=reference_psd,
            device=self.dev,
        )
        self.model, self.sim_cfg, self.cfg = rel["model"], rel["sim_cfg"], rel["cfg"]
        self.dets, self.psd, self.psd_freqs = rel["detectors"], rel["psd"], rel["psd_freqs"]
        self.t_trigger = rel["t_trigger"]
        self.bank = bank
        self.bounds = np.asarray(rel["payload"]["parameter_bounds"])
        self.mass = tuple(self.sim_cfg["priors"]["component_mass"])
        self.sel = json.loads(Path(selection).read_text())
        p4 = self.sel["phase4a"]
        self.seed, self.shard_size, self.n4a = p4["seed"], p4["shard_size"], p4["n"]
        self.first_row = p4["rows"][0]
        self.prior_std = prior_theta(self.sim_cfg, 100_000, self.seed + 100_000).std(axis=0)
        w = self.model.embedding.projection.weight.detach().double().cpu().numpy()
        self.weight = w  # [D, k, 2F]
        self.bases = [row_space_basis(x) for x in w]
        from straingauge.sim.projection import DetectorNetwork

        self.net = DetectorNetwork(tuple(self.dets), self.t_trigger)
        self.seg = self.sim_cfg["segment"]

    def shard_of(self, row: int) -> int:
        return (row - self.first_row) // self.shard_size


def rss_mb() -> float:
    """Resident set size of this process, MB (psutil, else /proc, else peak RSS)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e3
    except OSError:
        pass
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_clean_records(path: Path) -> dict[int, dict]:
    """Per-row records of one clean shard file. Each array is read once per file and the
    rows are views into it, so memory grows linearly with the rows (reading ``z[key]``
    per row decompresses the whole array again and keeps one full copy per row)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files if key != "replay_s"}
    states = arrays.pop("states")
    rec = {}
    for j, r in enumerate(arrays["rows"].tolist()):
        rec[r] = {key: v[j] for key, v in arrays.items()}
        rec[r]["state"] = json.loads(str(states[j]))
    return rec


def shards_needed(ctx: Context, rows: Sequence[int]) -> dict[int, list[int]]:
    by_shard: dict[int, list[int]] = {}
    for r in sorted(set(rows)):
        by_shard.setdefault(ctx.shard_of(r), []).append(r)
    return by_shard


def ensure_clean_shard(ctx: Context, k: int, need: list[int], out: Path, n_samples: int) -> bool:
    """Write clean shard ``k`` if it lacks rows of ``need``; return True if written."""
    path = out / "clean" / f"shard_{k:04d}.npz"
    have: set[int] = set()
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            have = set(z["rows"].tolist())
    if set(need) <= have:
        return False
    _write_clean_shard(ctx, k, sorted(set(need) | have), path, n_samples)
    _free()
    return True


def clean_stage(
    ctx: Context,
    rows: Sequence[int],
    out: Path,
    n_samples: int,
    isolate: Sequence[str] | None = None,
) -> dict:
    """Write the missing clean shard files; return the clean record per row.

    With ``isolate`` (the command-line arguments of this run), each missing shard is
    written by a fresh subprocess of this script, so peak memory is bounded per shard."""
    (out / "clean").mkdir(parents=True, exist_ok=True)
    rec: dict[int, dict] = {}
    for k, need in sorted(shards_needed(ctx, rows).items()):
        if isolate is not None:
            cmd = [sys.executable, str(Path(__file__).resolve()), *isolate, "--clean-shard", str(k)]
            subprocess.run(cmd, check=True)
        else:
            ensure_clean_shard(ctx, k, need, out, n_samples)
        rec.update(load_clean_records(out / "clean" / f"shard_{k:04d}.npz"))
        print(f"clean shard {k}: RSS {rss_mb():.0f} MB", flush=True)
    return rec


def _write_clean_shard(ctx: Context, k: int, need: list[int], path: Path, n_samples: int):
    t0 = time.monotonic()
    sig = replay_shard(
        ctx.sim_cfg,
        ctx.psd_freqs,
        ctx.psd,
        ctx.dets,
        ctx.t_trigger,
        ctx.bank,
        seed=ctx.seed,
        shard=k,
        shard_size=ctx.shard_size,
        n=ctx.n4a,
        first_row=ctx.first_row,
    )
    s = shard_seed(ctx.seed, k)
    states = noise_states(sig, s + 2)
    refs_all = tarp_references(len(sig["rows"]), ctx.bounds.shape[0], np.random.default_rng(s + 5))
    replay_s = time.monotonic() - t0
    idx = [int(np.searchsorted(sig["rows"], r)) for r in need]
    hw = sig["hw"].numpy()
    out: dict[str, list] = {
        k2: []
        for k2 in (
            "rows",
            "hw",
            "theta",
            "sky",
            "snr",
            "ra",
            "dec",
            "delta_tc",
            "tarp_reference",
            "data",
            "samples",
            "floor",
            "log_q",
            "states",
            "t_datum",
            "t_sample",
        )
    }
    for i, r in zip(idx, need, strict=True):
        t1 = time.monotonic()
        d = row_datum(hw[i], sig["sigma"], sig["band"], ctx.seg, row_noise(sig, states[i]))
        t2 = time.monotonic()
        sky = sig["sky"][i : i + 1]
        smp = shared_z_samples(
            ctx.model, d[None], sky, n_samples, [D.torch_seed(D.FLOW_CODE, r)], ctx.dev
        )
        t3 = time.monotonic()
        alt = shared_z_samples(
            ctx.model, d[None], sky, n_samples, [D.torch_seed(D.FLOOR_CODE, r)], ctx.dev
        )
        e = sig["extrinsic"]
        for key, v in (
            ("rows", r),
            ("hw", hw[i]),
            ("theta", sig["theta"][i]),
            ("sky", sky[0]),
            ("snr", sig["snr"][i]),
            ("ra", e["ra"][i]),
            ("dec", e["dec"][i]),
            ("delta_tc", e["delta_tc"][i]),
            ("tarp_reference", refs_all[i]),
            ("data", d),
            ("samples", smp[0]),
            ("floor", js_matrix(smp, alt)[0]),
            ("log_q", log_q_true(ctx.model, d[None], sky, sig["theta"][i : i + 1], ctx.dev)[0]),
            ("states", json.dumps(states[i])),
            ("t_datum", t2 - t1),
            ("t_sample", t3 - t2),
        ):
            out[key].append(v)
    arrays = {k2: np.array(v) for k2, v in out.items()}
    arrays["replay_s"] = np.array(replay_s)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    log.info(
        "%s: %d rows in %.0f s (replay %.0f s)",
        path.name,
        len(need),
        time.monotonic() - t0,
        replay_s,
    )


def write_mismatch(ctx: Context, rec: dict, out: Path) -> None:
    """C3 mismatch per drift setting, weights from the headline rows present."""
    path = out / "mismatch.json"
    rows = [r for r in ctx.sel["headline"]["rows"] if r in rec]
    if not rows or path.exists():
        return
    hw = np.stack([rec[r]["hw"] for r in rows])  # [N, D, F]
    w = np.mean(np.abs(hw) ** 2, axis=(0, 1))
    from straingauge.sim.waveforms import band_frequencies

    band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], ctx.sim_cfg["waveform"]["delta_f"])
    vals = {f"amplitude_A{a:g}": mismatch(band, w, "amplitude", a) for a in D.AMPLITUDES}
    vals |= {f"tilt_b{b:+.2f}": mismatch(band, w, "tilt", b) for b in D.TILTS}
    path.write_text(
        json.dumps(
            {"n_rows": len(rows), "complete": len(rows) == D.HEADLINE_N, "mismatch": vals}, indent=1
        )
        + "\n"
    )


def run_cell(
    ctx: Context, cell: D.Cell, rows: list[int], rec: dict, path: Path, n_samples: int
) -> None:
    sig_sigma = _sigma(ctx)
    from straingauge.sim.waveforms import band_frequencies

    band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], ctx.sim_cfg["waveform"]["delta_f"])
    kd = list(ctx.dets).index(cell.detector) if cell.detector else None
    cols: dict[str, list] = {}

    def put(key, v):
        cols.setdefault(key, []).append(v)

    for r in rows:
        c = rec[r]
        t0 = time.monotonic()
        sig_like = {
            "segment": ctx.seg,
            "detectors": ctx.dets,
            "psd": ctx.psd,
            "psd_freqs": ctx.psd_freqs,
        }
        noise = row_noise(sig_like, c["state"])
        glitch, drift = None, None
        if cell.is_glitch:
            fam = "blip" if cell.family == "identity_glitch" else cell.family
            shape = draw_shape(fam, cell.detector, r)
            t_arr = arrival_times(
                ctx.net,
                np.array([c["ra"]]),
                np.array([c["dec"]]),
                ctx.t_trigger,
                np.array([c["delta_tc"]]),
            )[0, kd]
            glitch = make_glitch(
                shape, ctx.seg, ctx.t_trigger, t_arr, cell.offset, cell.value, sig_sigma[kd]
            )
            if cell.value > 0:
                gw = whitened(glitch, sig_sigma[kd], ctx.seg)
                for key, v in projection_summary(
                    gw, c["hw"][kd], ctx.bases[kd], ctx.weight[kd]
                ).items():
                    put(key, v)
                put(
                    "in_segment_fraction",
                    in_segment_fraction(shape, ctx.seg, ctx.t_trigger, t_arr, cell.offset),
                )
        elif cell.family in ("amplitude", "tilt", "identity_amplitude", "identity_tilt"):
            drift = (cell.family.removeprefix("identity_"), cell.value)
        d = row_datum(
            c["hw"], sig_sigma, band, ctx.seg, noise, glitch=glitch, glitch_detector=kd, drift=drift
        )
        t1 = time.monotonic()
        sky = c["sky"][None]
        smp = shared_z_samples(
            ctx.model, d[None], sky, n_samples, [D.torch_seed(D.FLOW_CODE, r)], ctx.dev
        )
        t2 = time.monotonic()
        clean = c["samples"][None]
        put("rows", r)
        put("differs", bool(not np.array_equal(d, c["data"])))
        put("shift", paired_shift(clean, smp)[0])
        put("js", js_matrix(clean, smp)[0])
        put("floor", c["floor"])
        put(
            "log_q_change",
            log_q_true(ctx.model, d[None], sky, c["theta"][None], ctx.dev)[0] - c["log_q"],
        )
        for key, v in route_stats(
            smp, c["theta"][None], ctx.bounds, c["tarp_reference"][None], ctx.mass
        ).items():
            put(key, v[0])
        put("t_contaminate", t1 - t0)
        put("t_sample", t2 - t1)
        if cell.headline:
            put("samples", smp[0].astype(np.float32))
    arrays = {k: np.array(v) for k, v in cols.items()}
    arrays["cell"] = np.array(json.dumps(D.cell_dict(cell)))
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def _sigma(ctx: Context) -> np.ndarray:
    from straingauge.data import tukey_power_correction
    from straingauge.sim.waveforms import band_frequencies

    s, w = ctx.seg, ctx.sim_cfg["waveform"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    c = tukey_power_correction(int(s["duration"] * s["sample_rate"]), s["tukey_alpha"])
    S = np.stack([np.interp(band, ctx.psd_freqs, ctx.psd[d]) for d in ctx.dets])
    return np.sqrt(c * S / (4.0 * w["delta_f"]))


def run(
    weights,
    bank,
    out,
    *,
    selection=SELECTION,
    cells=None,
    identity=False,
    n_limit=None,
    n_samples=D.N_SAMPLES,
    simulator_config=None,
    reference_psd=None,
    device="auto",
    isolate: Sequence[str] | None = None,
    clean_shard: int | None = None,
) -> dict:
    """Run the selected cells; return ``{"written": [...], "skipped": [...]}``.

    ``isolate``: build each clean shard in a fresh subprocess (see :func:`clean_stage`).
    ``clean_shard``: only write that clean shard and return (used by the subprocess)."""
    ctx = Context(weights, bank, selection, simulator_config, reference_psd, device)
    out = Path(out)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    chosen = D.select_cells(D.grid_cells(), cells)
    if identity:
        chosen += D.identity_cells()
    if not chosen:
        raise ValueError(f"no cell matches {cells}")
    plan = {c.name: D.rows_of(c, ctx.sel)[:n_limit] for c in chosen}
    rows = sorted({r for v in plan.values() for r in v})
    if clean_shard is not None:
        need = shards_needed(ctx, rows).get(clean_shard, [])
        wrote = bool(need) and ensure_clean_shard(ctx, clean_shard, need, out, n_samples)
        return {"written": [f"clean/shard_{clean_shard:04d}.npz"] if wrote else [], "skipped": []}
    rec = clean_stage(ctx, rows, out, n_samples, isolate)
    write_mismatch(ctx, rec, out)
    written, skipped = [], []
    for c in chosen:
        path = out / "cells" / f"{c.name}.npz"
        if path.exists():
            skipped.append(c.name)
            continue
        t0 = time.monotonic()
        run_cell(ctx, c, plan[c.name], rec, path, n_samples)
        written.append(c.name)
        log.info("%s: %d rows in %.0f s", c.name, len(plan[c.name]), time.monotonic() - t0)
    log.info("written %d cells, skipped %d existing", len(written), len(skipped))
    return {"written": written, "skipped": skipped}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", help="release file from export_model.py")
    ap.add_argument("--bank", help="compressed bank directory (manifest.json)")
    ap.add_argument("--simulator-config", default=None)
    ap.add_argument("--reference-psd", default=None)
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--cells", nargs="*", default=None, help="cell names or name prefixes")
    ap.add_argument("--identity", action="store_true", help="also run the identity cells")
    ap.add_argument("--n-limit", type=int, default=None, help="cap rows per cell (smoke)")
    ap.add_argument("--samples", type=int, default=D.N_SAMPLES)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--write-selection", metavar="PHASE4A_DIR", default=None)
    ap.add_argument(
        "--isolate-shards",
        action="store_true",
        help="build each clean shard in a fresh subprocess (bounds peak memory)",
    )
    ap.add_argument("--clean-shard", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument(
        "--out", default=str(KAGGLE_OUT if KAGGLE_OUT.parent.exists() else "data/phase4c")
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    if args.write_selection:
        write_selection(args.write_selection, args.selection)
        return
    if not args.weights or not args.bank:
        ap.error("--weights and --bank are required")
    sim = args.simulator_config or str(Path(args.bank) / "phase2.yaml")
    run(
        args.weights,
        args.bank,
        args.out,
        selection=args.selection,
        cells=args.cells,
        identity=args.identity,
        n_limit=args.n_limit,
        n_samples=args.samples,
        simulator_config=sim,
        reference_psd=args.reference_psd,
        device=args.device,
        isolate=_child_args(argv) if args.isolate_shards else None,
        clean_shard=args.clean_shard,
    )


def _child_args(argv: Sequence[str] | None) -> list[str]:
    """This run's arguments without ``--isolate-shards`` (for the shard subprocesses)."""
    args = list(sys.argv[1:] if argv is None else argv)
    return [a for a in args if a != "--isolate-shards"]


if __name__ == "__main__":
    main()
