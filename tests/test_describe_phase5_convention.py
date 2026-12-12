"""Post hoc per-band variance table (scripts/describe_phase5_convention.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dc", ROOT / "scripts" / "describe_phase5_convention.py"
)
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def test_table_rows_and_columns():
    chk = {
        "band_edges_hz": [20.0, 40.0, 80.0],
        "arms": {"R0": {"variance_median": [[1.2, 1.0], [1.3, 0.9]]}, "R1": {"n": 0}},
    }
    out = dc.table(chk).splitlines()
    assert out[0] == "| Arm | Detector | 20–40 Hz | 40–80 Hz |"
    assert (
        out[2] == "| R0 | 0 | 1.200 | 1.000 |"
        and out[3] == "| R0 | 1 | 1.300 | 0.900 |"
        and len(out) == 4
    )
