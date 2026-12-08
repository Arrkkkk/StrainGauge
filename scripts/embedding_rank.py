"""Captured signal power of the per-detector embedding basis versus rank.

Usage::

    python scripts/embedding_rank.py --config configs/phase3_smoke.yaml

Fits the basis on ``--n-fit`` training rows (each projected once with fresh extrinsics,
so delta_tc covers its full prior range) and reports, on ``--n-held`` held-out
validation rows with independent extrinsics, the fraction of each signal's whitened
power captured at each rank, and the residual SNR^2 summed over detectors.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import numpy as np
import torch

from straingauge.data import load_config
from straingauge.sim.dataset import captured_fraction, fit_signal_basis, sample_extrinsic
from straingauge.train import build_simulators

log = logging.getLogger("embedding_rank")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-fit", type=int, default=50000)
    ap.add_argument("--n-held", type=int, default=5000)
    ap.add_argument("--ranks", type=int, nargs="+", default=[100, 150, 200, 300, 400])
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    cfg = load_config(args.config)
    cfg["splits"]["train"] = [[0, args.n_fit]]
    sim_fit, sim_held = build_simulators(cfg, torch.device("cpu"))
    t0 = time.monotonic()
    vh, ev = fit_signal_basis(
        sim_fit,
        torch.arange(sim_fit.n_rows),
        torch.Generator().manual_seed(args.seed),
        max(args.ranks),
        batch=2500,
    )
    log.info("basis fitted on %d training rows in %.0f s", sim_fit.n_rows, time.monotonic() - t0)
    n = min(args.n_held, sim_held.n_rows)
    ext = sample_extrinsic(
        n, sim_held.distance, sim_held.delta_tc, torch.Generator().manual_seed(args.seed + 1)
    )
    h = sim_held.signals(torch.arange(n), ext).to(torch.complex128)
    power = (h.abs() ** 2).sum(-1)
    for r in args.ranks:
        lost = 1 - captured_fraction(vh, h, r)
        res = (lost * power).sum(-1).numpy()
        parts = [
            f"{d} 1-captured median {lost[:, k].median():.1e} p99 "
            f"{np.percentile(lost[:, k], 99):.1e} max {lost[:, k].max():.1e}"
            for k, d in enumerate(cfg["detectors"])
        ]
        log.info(
            "rank %d: %s; residual SNR^2 p99 %.3f max %.3f",
            r,
            "; ".join(parts),
            np.percentile(res, 99),
            res.max(),
        )
    frac = (ev / ev.sum(-1, keepdim=True)).numpy()
    log.info(
        "eigenvalue fraction at rank %s (first detector): %s",
        args.ranks,
        [f"{frac[0, r - 1]:.1e}" for r in args.ranks],
    )
    snr = power.sum(-1).sqrt().numpy()
    log.info(
        "held-out optimal network SNR: median %.1f, p99 %.1f",
        np.median(snr),
        np.percentile(snr, 99),
    )


if __name__ == "__main__":
    main()
