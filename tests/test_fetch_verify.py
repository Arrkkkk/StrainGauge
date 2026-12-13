"""The fetch layer's metadata-only verify stage, with the gwosc API mocked (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from straingauge.real.config import load_run_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch", ROOT / "scripts" / "phase5_fetch.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
SPAN = (1256655618, 1269363618)


class FakeApi:
    """Stand-in for gwosc.api.v2: records every call; serves no data file."""

    def __init__(self, run_span=SPAN, datasets=None):
        self.calls = []
        self.run_span = run_span
        self.datasets = (
            datasets
            if datasets is not None
            else [
                {"name": "O3b_16KHZ_R1", "gps_start": SPAN[0], "gps_end": SPAN[1]},
                {"name": "O3b_4KHZ_R1", "gps_start": SPAN[0], "gps_end": SPAN[1], "duration": 4096},
            ]
        )

    def fetch_run(self, run):
        self.calls.append(("fetch_run", run))
        if run != "O3b":
            raise ValueError(f"Run '{run}' not found.")
        url = "https://gwosc.org/api/v2/runs/O3b/datasets?format=json"
        start, end = self.run_span
        return {"name": run, "gps_start": start, "gps_end": end, "datasets_url": url}

    def fetch_json(self, url):
        self.calls.append(("fetch_json", url))
        assert url.endswith("/runs/O3b/datasets?format=json")
        return {"results": self.datasets}


def test_verify_uses_the_run_name_and_lists_the_dataset():
    cfg = load_run_config(ROOT / "configs" / "phase6_o3b.yaml")
    api = FakeApi()
    res = fetch.verify_dataset(cfg.run, cfg.gwosc_dataset, cfg.gps, api=api)
    assert api.calls[0] == ("fetch_run", "O3b")  # the run, not the dataset name
    assert [c[0] for c in api.calls] == ["fetch_run", "fetch_json"]  # metadata only
    assert res["dataset"] == "O3b_4KHZ_R1" and res["dataset_gps"] == list(SPAN)


def test_verify_stops_on_missing_dataset_or_span_mismatch():
    with pytest.raises(fetch.StopCondition, match="no dataset O3b_4KHZ_R1"):
        fetch.verify_dataset("O3b", "O3b_4KHZ_R1", SPAN, api=FakeApi(datasets=[]))
    with pytest.raises(fetch.StopCondition, match="run O3b spans"):
        fetch.verify_dataset("O3b", "O3b_4KHZ_R1", SPAN, api=FakeApi(run_span=(1, 2)))
    bad = [{"name": "O3b_4KHZ_R1", "gps_start": SPAN[0] + 1, "gps_end": SPAN[1]}]
    with pytest.raises(fetch.StopCondition, match="dataset O3b_4KHZ_R1 spans"):
        fetch.verify_dataset("O3b", "O3b_4KHZ_R1", SPAN, api=FakeApi(datasets=bad))


def test_configs_name_gwosc_runs():
    assert load_run_config(ROOT / "configs" / "phase5_o3a.yaml").run == "O3a"
    assert load_run_config(ROOT / "configs" / "phase6_o3b.yaml").run == "O3b"
