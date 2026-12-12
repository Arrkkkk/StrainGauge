# ruff: noqa: E501
"""Render the README Phase 5 table from docs/results/phase5/summary.json.

Writes the table between the readme phase 5 markers in README.md. Every number comes
from summary.json; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- BEGIN GENERATED: readme phase 5 -->"
END = "<!-- END GENERATED: readme phase 5 -->"
LABELS = {
    "R0": "R0 simulated noise",
    "R1": "R1 real clean noise",
    "R2-blip": "R2-blip",
    "R2-scatter": "R2-scatter",
}


def _mc(m: Mapping[str, Any]) -> float:
    return m["median_abs_bias"]["chirp_mass"]


def table(summary: Mapping[str, Any]) -> str:
    lines = [
        "| Arm | n | S_A flag rate | S_B flag rate | M_c bias, ungated | M_c bias, M2-gated (rows gated) |",
        "|---|---|---|---|---|---|",
    ]
    for arm, label in LABELS.items():
        a = summary["arms"][arm]
        m2 = a["m2"]
        lines.append(
            f"| {label} | {a['n']} | {a['tpr_S_A']:.3f} | {a['tpr_S_B']:.3f} | "
            f"{_mc(a['ungated']):.3g} | {_mc(m2['gated']):.3g} ({m2['gated_rows']}) |"
        )
    return "\n".join(lines)


def write(block: str, path: Path) -> None:
    t = path.read_text()
    if t.count(BEGIN) != 1 or t.count(END) != 1:
        raise ValueError(f"{path}: readme phase 5 markers missing or repeated")
    i, j = t.index(BEGIN) + len(BEGIN), t.index(END)
    path.write_text(t[:i] + "\n" + block + "\n" + t[j:])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", type=Path, default=ROOT / "docs/results/phase5/summary.json")
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    a = ap.parse_args(argv)
    write(table(json.loads(a.summary.read_text())), a.readme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
