# ruff: noqa: E501
"""README Phase 5 table renderer (scripts/render_readme.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rr", ROOT / "scripts" / "render_readme.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def _arm(n, a, b, ung, gat, rows):
    return {"n": n, "tpr_S_A": a, "tpr_S_B": b,
            "ungated": {"median_abs_bias": {"chirp_mass": ung}},
            "m2": {"gated_rows": rows, "gated": {"median_abs_bias": {"chirp_mass": gat}}}}  # fmt: skip


SUMMARY = {"arms": {"R0": _arm(10, 0.1, 0.2, 0.6561, 1.254, 1), "R1": _arm(10, 0.5, 0.4, 0.661, 0.68, 5),
                    "R2-blip": _arm(7, 1.0, 0.5891, 2.366, 0.861, 7), "R2-scatter": _arm(10, 0.9, 1.0, 1.293, 1.234, 9)}}  # fmt: skip


def test_table_and_write(tmp_path):
    rows = rr.table(SUMMARY).splitlines()
    assert rows[2] == "| R0 simulated noise | 10 | 0.100 | 0.200 | 0.656 | 1.25 (1) |"
    assert rows[4] == "| R2-blip | 7 | 1.000 | 0.589 | 2.37 | 0.861 (7) |" and len(rows) == 6
    p = tmp_path / "README.md"
    p.write_text(f"a\n{rr.BEGIN}\nold\n{rr.END}\nb\n")
    rr.write(rr.table(SUMMARY), p)
    t = p.read_text()
    assert (
        "old" not in t
        and t.startswith("a\n")
        and t.endswith(f"{rr.END}\nb\n")
        and "| R1 real clean noise |" in t
    )
    p.write_text("no markers")
    with pytest.raises(ValueError):
        rr.write("x", p)
