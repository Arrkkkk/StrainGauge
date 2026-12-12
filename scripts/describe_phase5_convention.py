"""Phase 5 per-band whitened variances per arm, from check.json (post hoc, descriptive).

Written after the Phase 5 results were seen. It prints the median per-band whitened
variance per arm and detector as a markdown table. Descriptive, not tested (06a
completion note in the Phase 5 implementation notes); no tolerance is applied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def table(check: dict) -> str:
    edges = check["band_edges_hz"]
    bands = [f"{edges[k]:.0f}–{edges[k + 1]:.0f} Hz" for k in range(len(edges) - 1)]
    lines = ["| Arm | Detector | " + " | ".join(bands) + " |", "|---|---|" + "---|" * len(bands)]
    for arm, v in check["arms"].items():
        for d, row in enumerate(v.get("variance_median", [])):
            lines.append(f"| {arm} | {d} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("check", type=Path, nargs="?", default=Path("docs/results/phase5/check.json"))
    a = ap.parse_args(argv)
    print(table(json.loads(a.check.read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
