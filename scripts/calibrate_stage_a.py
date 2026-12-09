"""Phase 4a: calibration of the stage-A release weights at scale, in resumable shards.

Usage (Kaggle; ``WEIGHTS=/kaggle/input/datasets/rajitagrawall/straingauge-stage-a-weights``)::

    python scripts/calibrate_stage_a.py \\
        --weights $WEIGHTS/stage_a_weights.pt \\
        --bank /kaggle/input/datasets/rajitagrawall/straingauge-bbh-waveform-bank-svd-compressed \\
        --n 5000 --shard-size 500 --seed 20261401 --out /kaggle/working/phase4a

Injections use the intrinsic parameters of the bank rows in the held-out SVD test range
(the export config's ``splits.svd_test``, 55,000-65,000), first ``--n`` rows in order;
the waveforms are regenerated uncompressed. Each injection gets fresh extrinsics and is
evaluated under both noise routes (``direct`` and ``full``, see
:mod:`straingauge.evaluate.injections`) with the same truths. ``ra`` and ``dec`` are
given to the model as known context, as in training.

Each shard of ``--shard-size`` injections is written as ``shard_KKKK.npz`` with, per
route (keys prefixed ``direct_`` / ``full_``): ``ranks`` [n, P] (samples below the
truth), ``out_of_prior`` [n], ``post_mean`` / ``post_std`` [n, P], ``edge_fraction``
[n, P] (samples within 5% of a prior edge) and ``tarp`` [n]; shared: ``rows``,
``theta`` (truths), ``snr``, ``sky``, ``tarp_reference``, ``seeds``, ``prior_std``,
``n_samples``. Raw samples are not saved. Existing shards are skipped, so a rerun
resumes. Shard ``k`` uses seed ``s = seed + 10 k``: extrinsics ``s``, direct noise
``s + 1``, full noise ``s + 2``, posterior sampling ``s + 3`` (direct) and ``s + 4``
(full), TARP references ``s + 5``. Prior widths use ``seed + 100000``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from straingauge.data import load_config
from straingauge.evaluate.calibration import out_of_prior_per_injection, rank_statistics
from straingauge.evaluate.injections import (
    add_noise,
    injection_signals,
    prior_theta,
    shard_seed,
)
from straingauge.evaluate.scale import edge_fraction, tarp_references, tarp_statistic, unit_box
from straingauge.evaluate.stage_a import posterior_samples
from straingauge.models.export import load_export
from straingauge.sim.waveforms import file_sha256, load_compressed_coefficients
from straingauge.train import config_sha256, resolve_device

log = logging.getLogger("calibrate_stage_a")

ROUTES = ("direct", "full")
KAGGLE_OUT = Path("/kaggle/working/phase4a")


def route_summary(
    samples: np.ndarray,
    truth: np.ndarray,
    bounds: np.ndarray,
    references: np.ndarray,
    component_mass: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Per-injection summaries of posterior samples [n, L, P] (no samples kept)."""
    return {
        "ranks": rank_statistics(samples, truth).astype(np.int32),
        "out_of_prior": out_of_prior_per_injection(samples, component_mass),
        "post_mean": samples.mean(axis=1),
        "post_std": samples.std(axis=1),
        "edge_fraction": edge_fraction(samples, bounds),
        "tarp": tarp_statistic(unit_box(samples, bounds), unit_box(truth, bounds), references),
    }


def run(
    weights: str | Path,
    bank: str | Path,
    out: str | Path,
    *,
    n: int = 5000,
    shard_size: int = 500,
    seed: int = 20261401,
    n_samples: int = 1000,
    simulator_config: str | Path | None = None,
    reference_psd: str | Path | None = None,
    device: str = "auto",
    batch: int = 50,
) -> dict:
    """Write the missing shards; return ``{"written": [...], "skipped": [...]}``."""
    dev = resolve_device(device)
    model, payload = load_export(weights, dev)
    cfg = payload["config"]
    sim_cfg = load_config(simulator_config or cfg["simulator_config"])
    if config_sha256(cfg, sim_cfg) != payload["config_sha256"]:
        raise ValueError("simulator config differs from the one the weights were trained with")
    man = json.loads((Path(bank) / "manifest.json").read_text())
    if man["basis_sha256"] != payload["bank_basis_sha256"]:
        raise ValueError("bank basis differs from the one the weights were trained with")
    lo, hi = (int(v) for v in cfg["splits"]["svd_test"])
    if n > hi - lo:
        raise ValueError(f"n = {n} exceeds the {hi - lo} held-out test rows")
    ref = np.load(reference_psd or cfg["reference_psd"])
    dets = tuple(cfg["detectors"])
    psd = {d: ref[d] for d in dets}
    bounds = np.asarray(payload["parameter_bounds"])
    mass = tuple(sim_cfg["priors"]["component_mass"])
    prior_std = prior_theta(sim_cfg, 100_000, seed + 100_000).std(axis=0)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "weights_sha256": file_sha256(weights),
        "model_git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "bank_basis_sha256": payload["bank_basis_sha256"],
        "n": n,
        "shard_size": shard_size,
        "seed": seed,
        "n_samples": n_samples,
        "rows": [lo, lo + n],
        "routes": list(ROUTES),
        "parameters": [
            "chirp_mass",
            "mass_ratio",
            "chi_eff",
            "luminosity_distance",
            "cos_inclination",
        ],
        "parameter_bounds": bounds.tolist(),
    }
    meta_path = out / "run.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old != run_meta:
            raise ValueError(f"{out} holds shards from a different run; use another --out")
    else:
        meta_path.write_text(json.dumps(run_meta, indent=2))

    written, skipped = [], []
    for k in range(-(-n // shard_size)):
        path = out / f"shard_{k:04d}.npz"
        if path.exists():
            skipped.append(path.name)
            continue
        t0 = time.monotonic()
        a, b = lo + k * shard_size, lo + min((k + 1) * shard_size, n)
        params = load_compressed_coefficients(bank, [(a, b)])[0]
        s = shard_seed(seed, k)
        sig = injection_signals(
            sim_cfg, ref["freqs"], psd, dets, float(cfg["t_trigger"]), params, s
        )
        refs = tarp_references(b - a, bounds.shape[0], np.random.default_rng(s + 5))
        rec: dict[str, np.ndarray] = {
            "rows": np.arange(a, b),
            "theta": sig["theta"],
            "snr": sig["snr"],
            "sky": sig["sky"],
            "tarp_reference": refs,
            "seeds": np.array([s, s + 1, s + 2, s + 3, s + 4, s + 5]),
            "prior_std": prior_std,
            "n_samples": np.array(n_samples),
        }
        for i, route in enumerate(ROUTES):
            data = add_noise(sig, route, s + 1 + i)
            torch.manual_seed(s + 3 + i)
            smp = posterior_samples(model, data, sig["sky"], n_samples, batch=batch, device=dev)
            for key, v in route_summary(smp, sig["theta"], bounds, refs, mass).items():
                rec[f"{route}_{key}"] = v
        tmp = path.with_name(path.stem + ".tmp.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **rec)
        tmp.replace(path)
        written.append(path.name)
        log.info("%s: rows %d-%d in %.0f s", path.name, a, b, time.monotonic() - t0)
    log.info("written %d shards, skipped %d existing", len(written), len(skipped))
    return {"written": written, "skipped": skipped}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="release file from export_model.py")
    ap.add_argument("--bank", required=True, help="compressed bank directory (manifest.json)")
    ap.add_argument("--simulator-config", default=None, help="default: the bank's phase2.yaml")
    ap.add_argument("--reference-psd", default=None, help="default: from the weights' config")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261401)
    ap.add_argument("--samples", type=int, default=1000, help="posterior samples each")
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--out", default=str(KAGGLE_OUT if KAGGLE_OUT.parent.exists() else "data/phase4a")
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    sim = args.simulator_config or str(Path(args.bank) / "phase2.yaml")
    run(
        args.weights,
        args.bank,
        args.out,
        n=args.n,
        shard_size=args.shard_size,
        seed=args.seed,
        n_samples=args.samples,
        simulator_config=sim,
        reference_psd=args.reference_psd,
        device=args.device,
    )


if __name__ == "__main__":
    main()
