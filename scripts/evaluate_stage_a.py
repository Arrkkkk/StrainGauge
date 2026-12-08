"""Calibration diagnostic of a stage-A checkpoint on fresh injections.

Usage::

    python scripts/evaluate_stage_a.py --config configs/phase3_smoke.yaml \\
        --checkpoint checkpoints/phase3_smoke/best.pt --n 1000 --samples 1000

Builds the test set from fresh intrinsic draws (separate seed, uncompressed waveforms)
twice: with the direct whitened-noise sampler used in training and through the full
coloured-noise, Tukey-window and whitening pipeline. Writes ``report.json`` and
``pp.png`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from straingauge.data import load_config
from straingauge.evaluate.injections import make_injections
from straingauge.evaluate.stage_a import calibration_report, plot_pp, posterior_samples
from straingauge.models.flow import PosteriorModel
from straingauge.sim.waveforms import band_frequencies
from straingauge.train import parameter_bounds, resolve_device

log = logging.getLogger("evaluate_stage_a")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=1000, help="injections per test set")
    ap.add_argument("--samples", type=int, default=1000, help="posterior samples each")
    ap.add_argument("--seed", type=int, default=20261299, help="test-set seed")
    ap.add_argument("--noise", nargs="+", default=["direct", "full"])
    ap.add_argument("--out", default="outputs/phase3")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")

    cfg = load_config(args.config)
    sim_cfg = load_config(cfg["simulator_config"])
    device = resolve_device(cfg["training"].get("device", "auto"))
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    dets = tuple(cfg["detectors"])
    m = cfg["model"]
    seg, wf = sim_cfg["segment"], sim_cfg["waveform"]
    n_freq = len(band_frequencies(seg["f_min"], seg["f_max"], wf["delta_f"]))
    model = PosteriorModel(parameter_bounds(sim_cfg), len(dets), n_freq, m["embedding"], m["flow"])
    model.load_state_dict(ck["model"])
    model.to(device)
    log.info("checkpoint %s at step %d", args.checkpoint, ck["step"])
    ref = np.load(cfg["reference_psd"])
    psd = {d: ref[d] for d in dets}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports, summary = {}, {"checkpoint_step": int(ck["step"]), "seed": args.seed}
    for route in args.noise:
        t0 = time.monotonic()
        inj = make_injections(
            sim_cfg,
            ref["freqs"],
            psd,
            dets,
            float(cfg["t_trigger"]),
            args.n,
            args.seed,
            noise=route,
        )
        smp = posterior_samples(model, inj["data"], inj["sky"], args.samples, device=device)
        rep = calibration_report(
            smp,
            inj,
            snr_edges=[*cfg["training"]["snr_bins"][:-1], np.inf],
            component_mass=tuple(sim_cfg["priors"]["component_mass"]),
        )
        reports[route] = rep
        summary[route] = {k: rep[k] for k in ("pp", "by_snr", "out_of_prior", "snr_percentiles")}
        pp = rep["pp"]
        log.info(
            "%s noise (%.0f s): %s; inside band: %s; Fisher (descriptive) %.2g; out of prior %.2e",
            route,
            time.monotonic() - t0,
            ", ".join(
                f"{k} KS p {v['ks_pvalue']:.3f} dev {v['max_abs_deviation']:.3f}"
                for k, v in pp["parameters"].items()
            ),
            pp["all_inside_band"],
            pp["fisher_pvalue_descriptive"],
            rep["out_of_prior"]["overall"],
        )
    if {"direct", "full"} <= set(reports):
        d = {
            k: float(
                np.max(
                    np.abs(
                        np.sort(reports["full"]["levels"][:, j])
                        - np.sort(reports["direct"]["levels"][:, j])
                    )
                )
            )
            for j, k in enumerate(reports["direct"]["pp"]["parameters"])
        }
        summary["full_minus_direct_max_quantile_difference"] = d
        log.info("full vs direct noise, max difference of sorted credible levels: %s", d)
    (out / "report.json").write_text(json.dumps(summary, indent=2, default=float))
    plot_pp(reports).savefig(out / "pp.png", dpi=120)
    log.info("wrote %s and %s", out / "report.json", out / "pp.png")


if __name__ == "__main__":
    main()
