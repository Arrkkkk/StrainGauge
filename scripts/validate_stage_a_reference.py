"""Phase 4b: accuracy of stage-A posteriors against importance-sampled references.

Usage (Kaggle CPU)::

    python scripts/validate_stage_a_reference.py --weights $WEIGHTS/stage_a_weights.pt \\
        --bank $BANK --out /kaggle/working/phase4b

Protocol: BLUEPRINT.md section 14.4 (pre-registered). Rows come from the Phase 4a run
(seed 20261401, 5,000 rows of the held-out test range in shards of 500); their direct-
route data are rebuilt exactly with :func:`straingauge.evaluate.injections.replay_shard`.
``--per-bin`` rows are drawn per optimal-SNR bin with ``--selection-seed`` (recorded in
``selection.json``). Selection on true SNR is acceptable here: each injection is
compared with its own reference.

Per injection: flow samples (``--flow-samples``) and an importance-sampled reference
(:func:`straingauge.evaluate.importance.reference_posterior`) with the escalation
schedule ``--schedule`` (``proposals:psi_points`` steps, stopping at the first that
reaches ``--ess-floor``; injections still below it are flagged unreliable). The first
selected row of each bin also gets a dynesty run (``--dynesty``; ``auto`` runs it when
dynesty is importable) as a cross-check of the reference, after all importance-sampling
runs and in order of increasing SNR, optionally on a worker pool (``--dynesty-workers``).

Outputs, all resumable per injection: ``inj_<row>.npz`` (flow and reference samples and
the record) and, for cross-check rows, ``dyn_<row>.npz`` (dynesty samples and record; an
interrupted dynesty run continues from ``dyn_<row>.ckpt``). A cross-check whose
``inj_<row>.npz`` exists but whose ``dyn_<row>.npz`` does not is run without touching the
importance-sampling file. Finally ``report.json``. Only files named ``.npz`` are
recognised: browsers sometimes rename downloaded ``.npz`` files to ``.zip``, which must be
renamed back before resuming.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from straingauge.evaluate import accuracy
from straingauge.evaluate.importance import normalised_weights, reference_posterior
from straingauge.evaluate.injections import add_noise, replay_shard
from straingauge.evaluate.release import load_release
from straingauge.likelihood import WhitenedLikelihood
from straingauge.sim.projection import DetectorNetwork
from straingauge.sim.stage_a_prior import StageAPrior
from straingauge.sim.waveforms import band_waveform

log = logging.getLogger("validate_stage_a_reference")

NAMES = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
SNR_BINS = (5.0, 8.0, 12.0, 18.0, 25.0, 40.0)
SCHEDULE = ((100_000, 1), (100_000, 8), (100_000, 16), (1_000_000, 16))
KAGGLE_OUT = Path("/kaggle/working/phase4b")


def select_rows(
    snr: np.ndarray, rows: np.ndarray, edges: Sequence[float], per_bin: int, seed: int
) -> list[dict[str, Any]]:
    """``per_bin`` rows per SNR bin, drawn without replacement with ``seed``."""
    rng = np.random.default_rng(seed)
    out = []
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        cand = np.flatnonzero((snr >= lo) & (snr < hi))
        if len(cand) < per_bin:
            raise ValueError(f"only {len(cand)} rows in SNR bin [{lo:g}, {hi:g})")
        for k, i in enumerate(np.sort(rng.choice(cand, per_bin, replace=False))):
            out.append(
                {
                    "row": int(rows[i]),
                    "snr": float(snr[i]),
                    "bin": b,
                    "bin_range": [lo, hi],
                    "cross_check": k == 0,
                }
            )
    return out


def run(
    weights: str | Path,
    bank: str | Path,
    out: str | Path,
    *,
    phase4a_seed: int = 20261401,
    phase4a_n: int = 5000,
    shard_size: int = 500,
    selection_seed: int = 20261402,
    snr_bins: Sequence[float] = SNR_BINS,
    per_bin: int = 4,
    flow_samples: int = 5000,
    schedule: Sequence[tuple[int, int]] = SCHEDULE,
    ess_floor: float = 500.0,
    dynesty_mode: str = "auto",
    dynesty_workers: int = 1,
    nlive: int = 1000,
    dlogz: float = 0.1,
    simulator_config: str | Path | None = None,
    reference_psd: str | Path | None = None,
) -> dict[str, Any]:
    """Run (or resume) the protocol; return the report."""
    rel = load_release(
        weights, bank, simulator_config=simulator_config, reference_psd=reference_psd
    )
    model, sim_cfg, dets = rel["model"], rel["sim_cfg"], rel["detectors"]
    first = rel["test_rows"][0]
    w = sim_cfg["waveform"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    cache: dict[int, dict[str, Any]] = {}

    def shard(k: int) -> dict[str, Any]:
        if k not in cache:
            sig = replay_shard(
                sim_cfg,
                rel["psd_freqs"],
                rel["psd"],
                dets,
                rel["t_trigger"],
                bank,
                seed=phase4a_seed,
                shard=k,
                shard_size=shard_size,
                n=phase4a_n,
                first_row=first,
            )
            sig["direct"] = add_noise(sig, "direct", sig["seed"] + 1).astype(np.complex128)
            cache.clear()  # one shard in memory at a time
            cache[k] = sig
        return cache[k]

    sel_path = out / "selection.json"
    settings = {
        "phase4a_seed": phase4a_seed,
        "phase4a_n": phase4a_n,
        "shard_size": shard_size,
        "selection_seed": selection_seed,
        "snr_bins": list(snr_bins),
        "per_bin": per_bin,
        "flow_samples": flow_samples,
        "schedule": [list(s) for s in schedule],
        "ess_floor": ess_floor,
        "nlive": nlive,
        "dlogz": dlogz,
        "weights_git_commit": rel["payload"]["git_commit"],
    }
    if sel_path.exists():
        saved = json.loads(sel_path.read_text())
        if saved["settings"] != settings:
            raise ValueError(f"{out} holds a run with other settings; use another --out")
        selection = saved["selection"]
    else:
        snr, rows = [], []
        for k in range(-(-phase4a_n // shard_size)):
            s = shard(k)
            snr.append(s["snr"])
            rows.append(s["rows"])
        selection = select_rows(
            np.concatenate(snr), np.concatenate(rows), snr_bins, per_bin, selection_seed
        )
        sel_path.write_text(json.dumps({"settings": settings, "selection": selection}, indent=1))

    if dynesty_mode not in ("auto", "on", "off"):
        raise ValueError(f"dynesty_mode must be auto, on or off, not {dynesty_mode!r}")
    try:  # bound to a private name: the old ``import dynesty`` shadowed the mode argument
        import dynesty as _dynesty  # noqa: F401

        have_dynesty = True
    except ImportError:
        have_dynesty = False
    use_dynesty = dynesty_mode == "on" or (dynesty_mode == "auto" and have_dynesty)
    if dynesty_mode == "on" and not have_dynesty:
        raise ImportError("--dynesty on but dynesty is not installed")
    renamed = sorted(p.name for p in out.glob("*_*.zip"))
    if renamed:
        log.warning("ignoring %s: rename them to .npz to resume", renamed)

    prior = StageAPrior(sim_cfg)
    network = DetectorNetwork(dets, rel["t_trigger"])

    def waveform(intr: np.ndarray) -> np.ndarray:
        band = cache_band[0]
        return np.stack([band_waveform(t, w, band) for t in intr]).astype(complex)

    cache_band: list[np.ndarray] = []

    def injection(row: int) -> tuple[dict[str, Any], int, WhitenedLikelihood]:
        sig = shard((row - first) // shard_size)
        i = row - int(sig["rows"][0])
        cache_band[:] = [sig["band"]]
        lik = WhitenedLikelihood(
            sig["direct"][i],
            sig["band"],
            sig["sigma"],
            network,
            rel["t_trigger"],
            tuple(sim_cfg["priors"]["delta_tc"]),
            reference_distance=w["reference_distance"],
        )
        return sig, i, lik

    for sel in selection:
        path = out / f"inj_{sel['row']}.npz"
        if path.exists():
            continue
        sig, i, lik = injection(sel["row"])
        data = sig["direct"][i]
        sky = sig["sky"][i]
        data_t = torch.as_tensor(data.astype(np.complex64))[None]
        sky_t = torch.as_tensor(sky.astype(np.float32))[None]
        torch.manual_seed(sel["row"])
        flow, _ = model.sample_and_log_prob(flow_samples, data_t, sky_t)
        flow = flow.numpy()
        attempts, ref = [], None
        for step, (n_prop, k_psi) in enumerate(schedule):
            ref = reference_posterior(
                model,
                lik,
                prior,
                waveform,
                data_t,
                sky,
                n=int(n_prop),
                psi_points=int(k_psi),
                rng=np.random.default_rng([sel["row"], step]),
                torch_seed=sel["row"] * 100 + step + 1,
                n_resample=flow_samples,
            )
            attempts.append(
                {
                    "proposals": int(n_prop),
                    "psi_points": int(k_psi),
                    "ess": ref["ess"],
                    "efficiency": ref["efficiency"],
                    "seconds": ref["seconds"],
                }
            )
            log.info(
                "row %d (SNR %.1f): %d proposals, K = %d: ESS %.0f in %.0f s",
                sel["row"],
                sel["snr"],
                n_prop,
                k_psi,
                ref["ess"],
                ref["seconds"],
            )
            if ref["ess"] >= ess_floor:
                break
        wts = normalised_weights(ref["log_w"])
        keep = wts > 0
        rng = np.random.default_rng([sel["row"], 99])
        metrics = accuracy.compare(flow, ref["theta"][keep], NAMES, rng, ref_weights=wts[keep])
        rec: dict[str, Any] = {
            **sel,
            "truth": sig["theta"][i].tolist(),
            "attempts": attempts,
            "ess": ref["ess"],
            "reliable": bool(ref["ess"] >= ess_floor),
            "log_evidence_is": ref["log_evidence"],
            "flow_vs_reference": metrics,
        }
        arrays = {"flow": flow, "reference": ref["samples"], "truth": sig["theta"][i]}
        np.savez(path, record=json.dumps(rec), **arrays)
    cross = sorted((s for s in selection if s["cross_check"]), key=lambda s: s["snr"])
    for sel in cross if use_dynesty else []:
        inj_path, dyn_path = out / f"inj_{sel['row']}.npz", out / f"dyn_{sel['row']}.npz"
        if not inj_path.exists() or dyn_path.exists():
            continue
        from straingauge.evaluate.nested import run_dynesty

        sig, i, lik = injection(sel["row"])
        log.info("row %d (SNR %.1f): dynesty, %d workers", sel["row"], sel["snr"], dynesty_workers)
        dy = run_dynesty(
            lik,
            sim_cfg,
            waveform,
            sig["sky"][i],
            seed=sel["row"],
            nlive=nlive,
            dlogz=dlogz,
            n_samples=flow_samples,
            workers=dynesty_workers,
            checkpoint_file=out / f"dyn_{sel['row']}.ckpt",
        )
        with np.load(inj_path) as f:
            reference, flow = f["reference"], f["flow"]
        rec = {
            "row": sel["row"],
            "snr": sel["snr"],
            "log_evidence": dy["log_evidence"],
            "log_evidence_err": dy["log_evidence_err"],
            "n_calls": dy["n_calls"],
            "seconds": dy["seconds"],
            "workers": dynesty_workers,
            "nlive": nlive,
            "dlogz": dlogz,
            "reference_vs_dynesty": accuracy.compare(
                reference, dy["samples"], NAMES, np.random.default_rng([sel["row"], 98])
            ),
            "flow_vs_dynesty": accuracy.compare(
                flow, dy["samples"], NAMES, np.random.default_rng([sel["row"], 97])
            ),
        }
        log.info("row %d: dynesty %d calls in %.0f s", sel["row"], dy["n_calls"], dy["seconds"])
        np.savez(dyn_path, record=json.dumps(rec), samples=dy["samples"], x=dy["x"])
        (out / f"dyn_{sel['row']}.ckpt").unlink(missing_ok=True)
    report = summarise(out, selection, snr_bins, ess_floor, use_dynesty)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def summarise(
    out: Path,
    selection: Sequence[dict],
    snr_bins: Sequence[float],
    ess_floor: float,
    used_dynesty: bool,
) -> dict[str, Any]:
    """report.json: per-injection records, agreement per SNR bin, flagged injections and
    the reference acceptance test (section 14.4)."""
    recs = []
    for sel in selection:
        path = out / f"inj_{sel['row']}.npz"
        if path.exists():
            recs.append(json.loads(str(np.load(path)["record"])))
    bins = []
    for b, (lo, hi) in enumerate(zip(snr_bins[:-1], snr_bins[1:], strict=True)):
        rb = [r for r in recs if r["bin"] == b and r["reliable"]]
        pairs = [m["agrees"] for r in rb for m in r["flow_vs_reference"].values()]
        bins.append(
            {
                "snr": [lo, hi],
                "n_injections": len([r for r in recs if r["bin"] == b]),
                "n_reliable": len(rb),
                "n_pairs": len(pairs),
                "fraction_agreeing": float(np.mean(pairs)) if pairs else None,
            }
        )
    by_row = {r["row"]: r for r in recs}
    n_cross = sum(1 for s in selection if s["cross_check"])
    cross = []
    for sel in selection:
        path = out / f"dyn_{sel['row']}.npz"
        if sel["cross_check"] and path.exists() and sel["row"] in by_row:
            cross.append(json.loads(str(np.load(path)["record"])))
    cross_ok = [all(m["agrees"] for m in d["reference_vs_dynesty"].values()) for d in cross]
    # section 14.4: accepted only if IS agrees with dynesty on every cross-check row
    accepted = all(cross_ok) if used_dynesty and len(cross) == n_cross > 0 else None
    return {
        "n_injections": len(recs),
        "ess_floor": ess_floor,
        "unreliable": [
            {"row": r["row"], "snr": r["snr"], "ess": r["ess"]} for r in recs if not r["reliable"]
        ],
        "ess": {str(r["row"]): r["ess"] for r in recs},
        "by_snr": bins,
        "cross_check": {
            "dynesty_used": used_dynesty,
            "n_expected": n_cross,
            "n": len(cross),
            "agreeing_injections": int(sum(cross_ok)),
            "reference_accepted": accepted,
            "rows": [
                {
                    "row": d["row"],
                    "snr": d["snr"],
                    "agrees": ok,
                    "n_calls": d["n_calls"],
                    "seconds": d["seconds"],
                    "workers": d["workers"],
                    "reference_vs_dynesty": d["reference_vs_dynesty"],
                }
                for d, ok in zip(cross, cross_ok, strict=True)
            ],
        },
        # descriptive only; not part of the acceptance rule
        "diagnostics": {
            "log_evidence": [
                {
                    "row": d["row"],
                    "is": by_row[d["row"]]["log_evidence_is"],
                    "dynesty": d["log_evidence"],
                    "dynesty_err": d["log_evidence_err"],
                    "is_minus_dynesty": by_row[d["row"]]["log_evidence_is"] - d["log_evidence"],
                }
                for d in cross
            ],
            "flow_vs_dynesty": {str(d["row"]): d["flow_vs_dynesty"] for d in cross},
        },
        "injections": recs,
    }


def headline(report: dict[str, Any]) -> str:
    lines = [f"{'SNR bin':12s} {'inj':>4s} {'reliable':>8s} {'pairs':>6s} {'agreeing':>9s}"]
    for b in report["by_snr"]:
        frac = "-" if b["fraction_agreeing"] is None else f"{b['fraction_agreeing']:.2f}"
        lines.append(
            f"[{b['snr'][0]:g}, {b['snr'][1]:g}){'':4s} {b['n_injections']:4d} "
            f"{b['n_reliable']:8d} {b['n_pairs']:6d} {frac:>9s}"
        )
    cc = report["cross_check"]
    lines.append(
        f"unreliable (ESS < {report['ess_floor']:g}): {[u['row'] for u in report['unreliable']]}"
    )
    lines.append(
        f"dynesty cross-check: used {cc['dynesty_used']}, {cc['agreeing_injections']}"
        f"/{cc['n']} injections agree ({cc['n_expected']} required); "
        f"reference accepted: {cc['reference_accepted']}"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--simulator-config", default=None, help="default: the bank's phase2.yaml")
    ap.add_argument("--reference-psd", default=None)
    ap.add_argument("--per-bin", type=int, default=4)
    ap.add_argument("--selection-seed", type=int, default=20261402)
    ap.add_argument("--flow-samples", type=int, default=5000)
    ap.add_argument("--schedule", default="100000:1,100000:8,100000:16,1000000:16")
    ap.add_argument("--ess-floor", type=float, default=500.0)
    ap.add_argument("--dynesty", choices=("auto", "on", "off"), default="auto")
    ap.add_argument(
        "--dynesty-workers", type=int, default=1, help="likelihood worker processes for dynesty"
    )
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument(
        "--out", default=str(KAGGLE_OUT if KAGGLE_OUT.parent.exists() else "data/phase4b")
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    if args.threads:
        torch.set_num_threads(args.threads)
    schedule = [tuple(int(v) for v in s.split(":")) for s in args.schedule.split(",")]
    t0 = time.monotonic()
    report = run(
        args.weights,
        args.bank,
        args.out,
        per_bin=args.per_bin,
        selection_seed=args.selection_seed,
        flow_samples=args.flow_samples,
        schedule=schedule,
        ess_floor=args.ess_floor,
        dynesty_mode=args.dynesty,
        dynesty_workers=args.dynesty_workers,
        simulator_config=args.simulator_config or str(Path(args.bank) / "phase2.yaml"),
        reference_psd=args.reference_psd,
    )
    print(headline(report))
    print(f"total {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
