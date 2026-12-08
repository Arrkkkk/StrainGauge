"""Fit the SVD basis on the waveform bank and report reconstruction mismatch.

Splits the first ``n_train + n_validation + n_test`` bank waveforms in order. The rank
is the smallest meeting both BLUEPRINT.md 8.2 targets (median and 99th percentile) on
the validation split; the held-out test split is then reported under the fitting PSD
(H1 reference), the other reference detector, and an optional comparison PSD (e.g.
O1-like) to show sensitivity to PSD changes. Writes ``basis.npz`` and ``report.json``.

Usage::

    python scripts/build_svd.py --config configs/phase2.yaml \\
        --compare-psd data/reference_psd/GW150914.npz --out data/svd
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from straingauge.data import load_config
from straingauge.sim.waveforms import (
    SVDBasis,
    band_frequencies,
    load_bank,
    mismatch,
    select_rank,
    whitening_weights,
)

logger = logging.getLogger("build_svd")


def _band_psd(path: Path, det: str, band: np.ndarray) -> np.ndarray:
    d = np.load(path)
    return np.interp(band, d["freqs"], d[det])


def _stats(x: np.ndarray) -> dict[str, float]:
    return {
        "median": float(np.median(x)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--compare-psd", help=".npz of a comparison PSD (e.g. O1-like)")
    ap.add_argument("--out", default="data/svd")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    s, w, sv = cfg["segment"], cfg["waveform"], cfg["svd"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    n_tr, n_va, n_te = sv["n_train"], sv["n_validation"], sv["n_test"]
    _, h = load_bank(cfg["bank"]["out_dir"], limit=n_tr + n_va + n_te)
    if len(h) < n_tr + n_va + n_te:
        raise SystemExit(f"bank has {len(h)} waveforms, need {n_tr + n_va + n_te}")
    train, val, test = h[:n_tr], h[n_tr : n_tr + n_va], h[n_tr + n_va :]

    ref = Path(cfg["reference_psd"]["path"])
    dets = cfg["reference_psd"]["detectors"]
    weights = {d: whitening_weights(_band_psd(ref, d, band), w["delta_f"]) for d in dets}
    basis = SVDBasis.fit(train, weights[dets[0]], sv["max_rank"])

    ranks = np.arange(sv["min_rank"], sv["max_rank"] + 1, sv["rank_step"])
    curves = {d: basis.mismatch_curve(val, ranks, weights[d]) for d in dets}
    per_det = {
        d: select_rank(c, ranks, sv["median_mismatch"], sv["p99_mismatch"])
        for d, c in curves.items()
    }
    rank = None if None in per_det.values() else max(per_det.values())
    curve_summary = {
        d: [{"rank": int(r), **_stats(m)} for r, m in zip(ranks, c, strict=True)]
        for d, c in curves.items()
    }
    logger.info("smallest rank meeting targets per reference PSD: %s", per_det)
    if rank is None:
        logger.error("No rank up to %d meets the targets", sv["max_rank"])
        rank = int(ranks[-1])
    basis.rank = rank

    coeffs, norms = basis.compress(test)
    recon = basis.decompress(coeffs, norms)
    report = {
        "rank": rank,
        "targets": {"median": sv["median_mismatch"], "p99": sv["p99_mismatch"]},
        "split": {"train": n_tr, "validation": n_va, "test": n_te},
        "rank_per_reference_psd": per_det,
        "validation_curves": curve_summary,
        "test": {},
        "amplitude_restoration_max_rel_error": None,
    }
    psds = {f"reference_{d}": weights[d] for d in dets}
    if args.compare_psd:
        for d in dets:
            psds[f"compare_{d}"] = whitening_weights(
                _band_psd(Path(args.compare_psd), d, band), w["delta_f"]
            )
    store = sv["store_rank"]
    recon_store = basis.decompress(*basis.compress(test, rank=store))
    report[f"test_rank_{store}"] = {}
    for name, wt in psds.items():
        plain, phase_max = mismatch(test.astype(complex), recon, wt)
        report["test"][name] = {"plain": _stats(plain), "phase_max": _stats(phase_max)}
        logger.info(
            "rank %d test %-12s median %.2e p99 %.2e max %.2e", rank, name, *_stats(plain).values()
        )
        plain_s, _ = mismatch(test.astype(complex), recon_store, wt)
        report[f"test_rank_{store}"][name] = _stats(plain_s)
        logger.info(
            "rank %d test %-12s median %.2e p99 %.2e max %.2e",
            store,
            name,
            *_stats(plain_s).values(),
        )
    # Whitened norm of the reconstruction vs the stored norm (amplitude restoration).
    rec_norm = np.linalg.norm(recon * basis.weights, axis=1)
    report["amplitude_restoration_max_rel_error"] = float(np.max(np.abs(rec_norm / norms - 1)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    basis.save(
        out / "basis.npz",
        store_rank=sv["store_rank"],
        rank=rank,
        reference_psd_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    logger.info("rank %d; wrote %s", rank, out)


if __name__ == "__main__":
    main()
