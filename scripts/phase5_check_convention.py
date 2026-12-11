"""Phase 5 non-scoring convention check (BLUEPRINT.md 14.10 item 5).

Descriptive diagnostics of a datum only: shapes, finiteness and the whitened per-band
variance per real/imaginary component (1 for unit-variance whitened noise). No flow, no
residual and no detection or posterior score. The bands are the 8 log-spaced bands of
20 to 512 Hz.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

N_BANDS = 8


def check_datum(
    data: np.ndarray, band: np.ndarray, f_min: float = 20.0, f_max: float = 512.0
) -> dict[str, Any]:
    """Diagnostics of a whitened datum [D, F] on the band frequencies [F] (Hz)."""
    data = np.asarray(data)
    edges = np.geomspace(f_min, f_max, N_BANDS + 1)
    idx = np.clip(np.searchsorted(edges, band, side="right") - 1, 0, N_BANDS - 1)
    var = []
    for d in data:
        p = np.abs(d.astype(complex)) ** 2 / 2.0
        var.append([float(p[idx == k].mean()) for k in range(N_BANDS)])
    return {
        "shape": list(data.shape),
        "n_band": int(len(band)),
        "finite": bool(np.all(np.isfinite(data))),
        "band_edges_hz": edges.tolist(),
        "variance_per_component": var,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datum", type=Path, help="npz with 'data' [D, F] and 'band' [F]")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    z: Mapping[str, np.ndarray] = np.load(a.datum)
    res = check_datum(z["data"], z["band"])
    text = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
