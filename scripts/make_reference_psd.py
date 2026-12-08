"""Estimate fixed reference PSDs from off-source data (BLUEPRINT.md section 8.4).

Writes an ``.npz`` with ``freqs`` and one PSD per detector, plus a JSON sidecar with
the GPS span, estimation settings and the SHA-256 of the ``.npz``. PSDs use the Phase 1
pipeline: median Welch, 4 s segments, 50% overlap, Tukey(alpha) window matched to the
analysis segment. They are *not* multiplied by the window power correction; whitening
applies it.

Usage::

    python scripts/make_reference_psd.py --config configs/phase2.yaml
    python scripts/make_reference_psd.py --config configs/phase2.yaml --event GW150914 \\
        --out data/reference_psd/GW150914.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from straingauge.data import estimate_psd, event_gps, fetch_strain, load_config, off_source_window

logger = logging.getLogger("make_reference_psd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--event", help="override reference_psd.event")
    ap.add_argument("--out", help="override reference_psd.path")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    rp, seg = cfg["reference_psd"], cfg["segment"]
    event = args.event or rp["event"]
    out = Path(args.out or rp["path"])
    t = event_gps(event)
    start, end = off_source_window(
        t, before=seg["before"], duration=rp["off_source_duration"], gap=rp["gap"]
    )
    fs = seg["sample_rate"]
    psds = {}
    for det in rp["detectors"]:
        ts = fetch_strain(det, start, end, sample_rate=fs)
        freqs, psds[det] = estimate_psd(
            ts.value, fs, seg_len=seg["duration"], window=("tukey", seg["tukey_alpha"])
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, freqs=freqs, **psds)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "event": event,
        "gps_start": start,
        "gps_end": end,
        "detectors": list(rp["detectors"]),
        "sample_rate": fs,
        "welch": {
            "seg_len": seg["duration"],
            "overlap": 0.5,
            "average": "median",
            "window": ["tukey", seg["tukey_alpha"]],
        },
        "window_power_correction_applied": False,
        "sha256": digest,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.info("Wrote %s (sha256 %s)", out, digest)


if __name__ == "__main__":
    main()
