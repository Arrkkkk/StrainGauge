"""Check that the compressed-shard path reproduces the raw SVD mismatch statistics.

Writes compressed versions of the shards holding the SVD test split (through the same
worker used by the compressed bank), decompresses them at the default and stored
ranks, and compares with the raw bank waveforms under each reference PSD.

Usage::

    python scripts/verify_compressed_bank.py --config configs/phase2.yaml \\
        --basis data/svd/basis.npz --compare-psd data/reference_psd/GW150914.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import h5py
import numpy as np

from straingauge.data import load_config
from straingauge.sim.waveforms import (
    SVDBasis,
    _write_compressed_shard,
    band_frequencies,
    load_bank,
    mismatch,
    whitening_weights,
)

logger = logging.getLogger("verify_compressed_bank")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--compare-psd")
    ap.add_argument("--out", default="data/svd/verify_compressed.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    s, w, sv, b = cfg["segment"], cfg["waveform"], cfg["svd"], cfg["bank"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    lo = sv["n_train"] + sv["n_validation"]
    hi = lo + sv["n_test"]
    size = b["shard_size"]
    shards = range(lo // size, -(-hi // size))
    basis = SVDBasis.load(args.basis)
    store = sv["store_rank"]

    _, raw = load_bank(b["out_dir"], limit=hi)
    raw = raw[lo:hi].astype(complex)
    coeffs, norms = [], []
    with tempfile.TemporaryDirectory(dir=Path(b["out_dir"]).parent) as tmp:
        for k in shards:
            _write_compressed_shard((cfg, k, size, tmp, args.basis, store))
            with h5py.File(Path(tmp) / f"shard_{k:05d}.h5") as f:
                a, z = max(lo - k * size, 0), min(hi - k * size, size)
                coeffs.append(f["coeffs"][a:z])
                norms.append(f["norms"][a:z])
                assert f["coeffs"].dtype == np.complex64
            assert not (Path(tmp) / f"shard_{k:05d}.raw.tmp").exists()
    coeffs, norms = np.concatenate(coeffs), np.concatenate(norms)

    psds = {}
    ref = np.load(cfg["reference_psd"]["path"])
    for d in cfg["reference_psd"]["detectors"]:
        psds[f"reference_{d}"] = whitening_weights(np.interp(band, ref["freqs"], ref[d]), 0.25)
        if args.compare_psd:
            c = np.load(args.compare_psd)
            psds[f"compare_{d}"] = whitening_weights(np.interp(band, c["freqs"], c[d]), 0.25)
    out = {}
    for r in (basis.rank, store):
        rec = basis.decompress(coeffs[:, :r].astype(complex), norms)
        for name, wt in psds.items():
            m, _ = mismatch(raw, rec, wt)
            st = {
                "median": float(np.median(m)),
                "p99": float(np.percentile(m, 99)),
                "max": float(m.max()),
            }
            out[f"rank_{r}_{name}"] = st
            logger.info(
                "compressed path rank %d %-12s median %.2e p99 %.2e max %.2e", r, name, *st.values()
            )
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
