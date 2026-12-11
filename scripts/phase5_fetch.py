"""Phase 5 fetch layer (BLUEPRINT.md 14.10 item 2): run inside a Kaggle notebook only.

Produces the inputs of :func:`straingauge.real.select.select_rows` and writes only
small JSON files; strain is never written. Not unit-tested locally (it needs the
network). Data: GWOSC (CC BY 4.0; GWOSC and the LVK) and Gravity Spy (Zenodo record
5649212). If the record, file names, columns or strain format differ from the
2026-12-11 verification in the Phase 5 implementation notes, it stops (STOP 7).

Stages:
  catalog   download H1_O3a.csv and L1_O3a.csv, check the columns
  events    GWOSC confirmed-event GPS times
  dq        CBC_CAT1 passing segments per detector over O3a
  nan       NaN intervals per detector for a list of 4,096 s blocks (strain is fetched
            in memory, scanned and discarded)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

ZENODO = "https://zenodo.org/records/5649212/files/{name}?download=1"
FILES = ("H1_O3a.csv", "L1_O3a.csv")
REQUIRED = ("event_time", "ifo", "peak_time", "peak_time_ns", "start_time", "start_time_ns",
            "duration", "peak_frequency", "central_freq", "bandwidth", "channel", "amplitude",
            "snr", "q_value", "gravityspy_id", "ml_label", "ml_confidence")  # fmt: skip
O3A = (1238166018, 1253977218)  # GPS span of O3a (GWOSC)
DETECTORS = ("H1", "L1")
FS = 4096
BLOCK = 4096


class StopCondition(RuntimeError):
    """BLUEPRINT 14.10 item 8, STOP condition 7."""


def fetch_catalog(out: Path) -> None:
    import urllib.request

    for name in FILES:
        path = out / name
        urllib.request.urlretrieve(ZENODO.format(name=name), path)
        header = path.open().readline().strip().split(",")
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise StopCondition(f"STOP condition 7: {name} lacks columns {missing}")
    logging.info("catalogues in %s", out)


def fetch_events(out: Path) -> None:
    from gwosc.datasets import event_gps, find_datasets

    names = find_datasets(type="events", segment=O3A)
    gps = sorted({float(event_gps(n)) for n in names})
    (out / "events.json").write_text(json.dumps({"segment": O3A, "gps": gps}) + "\n")


def fetch_dq(out: Path) -> None:
    from gwosc.timeline import get_segments

    seg = {d: [list(map(float, s)) for s in get_segments(f"{d}_CBC_CAT1", *O3A)] for d in DETECTORS}
    (out / "dq.json").write_text(json.dumps(seg) + "\n")


def fetch_nan(out: Path, blocks: list[float]) -> None:
    from gwpy.timeseries import TimeSeries

    res: dict[str, list[list[float]]] = {d: [] for d in DETECTORS}
    for b in blocks:
        for d in DETECTORS:
            ts = TimeSeries.fetch_open_data(d, b, b + BLOCK, sample_rate=FS)
            if float(ts.sample_rate.value) != FS:
                raise StopCondition(f"STOP condition 7: {d} strain at {ts.sample_rate}")
            bad = ~np.isfinite(ts.value)
            if bad.any():
                edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
                t0 = float(ts.t0.value)
                res[d] += [[t0 + a / FS, t0 + e / FS] for a, e in edges.reshape(-1, 2)]
            del ts
    (out / "nan.json").write_text(json.dumps({"blocks": blocks, "nan": res}) + "\n")


def fetch_block(block: float, detectors=DETECTORS) -> tuple[np.ndarray, float]:
    """Strain [D, 4096 * 4096] of one 4,096 s block, in memory only (never written)."""
    from gwpy.timeseries import TimeSeries

    out = []
    for d in detectors:
        ts = TimeSeries.fetch_open_data(d, block, block + BLOCK, sample_rate=FS)
        if float(ts.sample_rate.value) != FS or float(ts.t0.value) != float(block):
            raise StopCondition(
                f"STOP condition 7: {d} block {block}: rate {ts.sample_rate}, t0 {ts.t0}"
            )
        if len(ts) != FS * BLOCK:
            raise StopCondition(f"STOP condition 7: {d} block {block} has {len(ts)} samples")
        out.append(np.asarray(ts.value, float))
    return np.stack(out), float(block)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("catalog", "events", "dq", "nan"))
    ap.add_argument("--out", type=Path, default=Path("phase5_inputs"))
    ap.add_argument("--blocks", type=Path, help="JSON list of block start GPS (stage nan)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "catalog":
        fetch_catalog(a.out)
    elif a.stage == "events":
        fetch_events(a.out)
    elif a.stage == "dq":
        fetch_dq(a.out)
    else:
        fetch_nan(a.out, [float(b) for b in json.loads(a.blocks.read_text())])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
