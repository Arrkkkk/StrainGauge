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
  verify    (Phase 6) metadata only: the GWOSC run's GPS span matches the run
            configuration and the run lists the configured strain dataset with the same
            span; no data file is opened

``--config`` (Phase 6, BLUEPRINT 14.12) takes the catalogue files and the GPS span from
a run configuration; without it they are the Phase 5 (O3a) values.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


# Retries (added 2026-12-14 after a GWOSC read timeout in notebook 08a run 4). A retry
# repeats the identical request; it never changes what is read.
RETRY_WAITS = (30, 60, 120, 240, 300)  # s between attempts: 6 attempts in all
REQUEST_TIMEOUT = 120  # s, per request (gwpy fetch_open_data and the catalogue download)
_TRANSIENT_TEXT = (
    "timed out",
    "connection",
    "temporarily unavailable",
    "remote end closed",
    "reset by peer",
    "failed to get data from any source",
)
_TRANSIENT_HTTP = re.compile(r"(http|status)\D{0,12}(429|5\d\d)\b", re.IGNORECASE)


def is_transient(exc: BaseException) -> bool:
    """Whether ``exc`` is a network failure worth repeating: a timeout, a connection
    error, HTTP 429 or 5xx, or gwpy's "failed to get data from any source" (gwpy wraps
    the underlying error in its message, e.g. "No data found ..., last error: The read
    operation timed out")."""
    import urllib.error

    if isinstance(exc, (TypeError, AttributeError, KeyError, NameError, StopCondition)):
        return False  # programming errors and STOP conditions are never retried
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)):
        return True
    try:
        import requests

        if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
            return True
        if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
            code = exc.response.status_code
            return code == 429 or 500 <= code < 600
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(s in msg for s in _TRANSIENT_TEXT) or bool(_TRANSIENT_HTTP.search(str(exc)))


def with_retry(
    fn: Callable[[], Any],
    what: str,
    waits: tuple[float, ...] = RETRY_WAITS,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Call ``fn()`` (one network request) up to ``len(waits) + 1`` times, waiting
    ``waits[k]`` s after failure k, for transient errors only (:func:`is_transient`).
    Every retry is logged with ``what`` (e.g. block and detector), the attempt and the
    error. Other errors, and the last transient one, are raised unchanged."""
    for attempt in range(1, len(waits) + 2):
        try:
            return fn()
        except Exception as exc:
            if attempt > len(waits) or not is_transient(exc):
                raise
            wait = waits[attempt - 1]
            n = len(waits) + 1
            name = type(exc).__name__
            logging.warning(
                "retry %s: attempt %d/%d failed (%s: %s); waiting %g s",
                what,
                attempt,
                n,
                name,
                exc,
                wait,
            )
            sleep(wait)
    raise AssertionError("unreachable")


def open_data(detector: str, start: float, end: float):
    """One GWOSC strain read, retried on network failures: the identical call each time
    (same detector, GPS span and sample rate; request timeout 120 s)."""
    from gwpy.timeseries import TimeSeries

    return with_retry(
        lambda: TimeSeries.fetch_open_data(
            detector, start, end, sample_rate=FS, timeout=REQUEST_TIMEOUT
        ),
        f"{detector} [{start}, {end})",
    )


def download(url: str, path: Path) -> None:
    """One file download, retried on network failures; written to ``path`` only when
    complete (a failed attempt leaves no partial file)."""
    import shutil
    import urllib.request

    tmp = path.with_name(path.name + ".part")

    def get() -> None:
        with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)

    with_retry(get, url)


def fetch_catalog(out: Path, files=FILES) -> None:
    for name in files:
        path = out / name
        download(ZENODO.format(name=name), path)
        header = path.open().readline().strip().split(",")
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise StopCondition(f"STOP condition 7: {name} lacks columns {missing}")
    logging.info("catalogues in %s", out)


def fetch_events(out: Path, span=O3A) -> None:
    from gwosc.datasets import event_gps, find_datasets

    span = tuple(span)
    names = with_retry(lambda: find_datasets(type="events", segment=span), "GWOSC event list")
    gps = sorted({float(with_retry(lambda n=n: event_gps(n), f"event {n}")) for n in names})
    (out / "events.json").write_text(json.dumps({"segment": span, "gps": gps}) + "\n")


def fetch_dq(out: Path, span=O3A) -> None:
    from gwosc.timeline import get_segments

    seg = {}
    for d in DETECTORS:
        segs = with_retry(lambda d=d: get_segments(f"{d}_CBC_CAT1", *span), f"{d} CBC_CAT1")
        seg[d] = [list(map(float, s)) for s in segs]
    (out / "dq.json").write_text(json.dumps(seg) + "\n")


def fetch_nan(out: Path, blocks: list[float]) -> None:
    res: dict[str, list[list[float]]] = {d: [] for d in DETECTORS}
    for b in blocks:
        for d in DETECTORS:
            ts = open_data(d, b, b + BLOCK)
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
    out = []
    for d in detectors:
        ts = open_data(d, block, block + BLOCK)
        if float(ts.sample_rate.value) != FS or float(ts.t0.value) != float(block):
            raise StopCondition(
                f"STOP condition 7: {d} block {block}: rate {ts.sample_rate}, t0 {ts.t0}"
            )
        if len(ts) != FS * BLOCK:
            raise StopCondition(f"STOP condition 7: {d} block {block} has {len(ts)} samples")
        out.append(np.asarray(ts.value, float))
    return np.stack(out), float(block)


def verify_dataset(run: str, dataset: str, span, api=None) -> dict:
    """Metadata only (no strain or catalogue file): STOP 7 unless the GWOSC run ``run``
    spans ``span`` and lists the strain dataset ``dataset``, whose span also equals ``span``.

    Uses ``gwosc.api.v2.fetch_run`` (the run's metadata) and ``fetch_json`` on the run's
    ``datasets_url``; ``api`` replaces that module in tests. Returns what was checked.
    """
    if api is None:
        from gwosc.api import v2 as api

    want = tuple(int(x) for x in span)
    meta = with_retry(lambda: api.fetch_run(run), f"GWOSC run {run}")
    got_run = (int(meta["gps_start"]), int(meta["gps_end"]))
    if got_run != want:
        raise StopCondition(
            f"STOP condition 7: run {run} spans {got_run}, the configuration {want}"
        )
    listed = with_retry(lambda: api.fetch_json(meta["datasets_url"]), f"GWOSC {run} datasets")
    names = {d["name"]: d for d in listed.get("results", [])}
    if dataset not in names:
        raise StopCondition(
            f"STOP condition 7: run {run} has no dataset {dataset} (found {sorted(names)})"
        )
    d = names[dataset]
    got_ds = (int(d["gps_start"]), int(d["gps_end"]))
    if got_ds != want:
        raise StopCondition(
            f"STOP condition 7: dataset {dataset} spans {got_ds}, the configuration {want}"
        )
    res = {"run": run, "run_gps": list(got_run), "dataset": dataset, "dataset_gps": list(got_ds),
           "datasets_in_run": sorted(names), "duration_s": d.get("duration")}  # fmt: skip
    print(json.dumps(res))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("catalog", "events", "dq", "nan", "verify"))
    ap.add_argument("--config", type=Path, help="run configuration YAML (Phase 6)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--blocks", type=Path, help="JSON list of block start GPS (stage nan)")
    a = ap.parse_args(argv)
    from straingauge.real.config import PHASE5_O3A, load_run_config

    cfg = PHASE5_O3A if a.config is None else load_run_config(a.config)
    a.out = a.out or Path(cfg.inputs)
    logging.basicConfig(level=logging.INFO)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "catalog":
        fetch_catalog(a.out, cfg.catalog_files)
    elif a.stage == "events":
        fetch_events(a.out, cfg.gps)
    elif a.stage == "dq":
        fetch_dq(a.out, cfg.gps)
    elif a.stage == "verify":
        verify_dataset(cfg.run, cfg.gwosc_dataset, cfg.gps)
    else:
        fetch_nan(a.out, [float(b) for b in json.loads(a.blocks.read_text())])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
