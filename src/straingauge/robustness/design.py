"""Phase 4c design (BLUEPRINT.md section 14.6): cells, row selection and seeds.

Cells
-----
Every cell is a contamination setting applied to a set of rows:

- glitch cells: family (``blip`` or ``scatter``), glitched detector, strength ``rho_g``
  and offset (glitch centre minus the merger arrival time in the glitched detector, s);
- drift cells: ``amplitude`` (``S_true = A S_train``) or ``tilt``
  (``S_true = S_train (f / 100 Hz)^beta``), both detectors;
- identity cells (``rho_g = 0``, ``A = 1``, ``beta = 0``): implementation tests only.

Row sets are the three SNR strata (first 200 rows of each, in row order) or the
headline ensemble (the first 1,000 rows). Cell names are labels only.

Seeds
-----
The glitch shape (morphology, phases, amplitudes, arch spacings, f0) is a deterministic
function of (base seed 20261501, family code, glitched-detector code, row) only: the
same shape is rescaled across strengths and shifted across offsets. Its four streams
(``SHAPE_STREAMS``) are children of ``SeedSequence([BASE_SEED, family, detector, row])``.
Flow base samples use ``SeedSequence([BASE_SEED, FLOW_CODE, row])`` (the same for the
clean and every contaminated datum of a row) and the JS-floor draw
``SeedSequence([BASE_SEED, FLOOR_CODE, row])``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

BASE_SEED = 20261501
FAMILY_CODES = {"blip": 1, "scatter": 2}
DETECTOR_CODES = {"H1": 1, "L1": 2}
SHAPE_STREAMS = ("morphology", "phase", "amplitude", "spacing")
FLOW_CODE = 9001
FLOOR_CODE = 9002

STRENGTHS = (5.0, 10.0, 20.0, 50.0)
OFFSETS = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5)
STRATA = ((8.0, 12.0), (18.0, 25.0), (25.0, 40.0))
PER_STRATUM = 200
HEADLINE_N = 1000
AMPLITUDES = (0.8, 0.9, 1.1, 1.25, 1.5)
TILTS = (-0.5, -0.25, 0.25, 0.5)
HEADLINE_GLITCH = ((20.0, 0.0), (50.0, 0.0))  # (rho_g, offset) per glitch family
GRID_DETECTOR = "H1"
REPLICATE_DETECTOR = "L1"
N_SAMPLES = 1000


@dataclass(frozen=True)
class Cell:
    """One contamination setting on one row set.

    ``family``: ``blip``, ``scatter``, ``amplitude``, ``tilt`` or ``identity_*``;
    ``value``: ``rho_g`` (glitches), ``A`` (amplitude) or ``beta`` (tilt);
    ``rows``: ``"stratum:<k>"`` or ``"headline"``.
    """

    name: str
    family: str
    value: float
    rows: str
    detector: str | None = None
    offset: float | None = None

    @property
    def headline(self) -> bool:
        return self.rows == "headline"

    @property
    def is_glitch(self) -> bool:
        return self.family in FAMILY_CODES or self.family == "identity_glitch"


def stratum_label(k: int) -> str:
    lo, hi = STRATA[k]
    return f"snr{lo:g}-{hi:g}"


def _rows_label(rows: str) -> str:
    return "headline" if rows == "headline" else stratum_label(int(rows.split(":")[1]))


def glitch_cell(family: str, detector: str, rho: float, offset: float, rows: str) -> Cell:
    name = f"{family}_{detector}_rho{rho:g}_off{offset:+.2f}_{_rows_label(rows)}"
    return Cell(name, family, float(rho), rows, detector, float(offset))


def drift_cell(family: str, value: float, rows: str) -> Cell:
    tag = f"A{value:g}" if family == "amplitude" else f"b{value:+.2f}"
    return Cell(f"{family}_{tag}_{_rows_label(rows)}", family, float(value), rows)


def grid_cells() -> list[Cell]:
    """All pre-registered cells: 168 glitch and 27 drift stratum cells, 4 glitch and 9
    drift headline cells, and 2 L1 replicate headline cells."""
    strata = [f"stratum:{k}" for k in range(len(STRATA))]
    cells = [
        glitch_cell(f, GRID_DETECTOR, r, o, s)
        for f in FAMILY_CODES
        for r in STRENGTHS
        for o in OFFSETS
        for s in strata
    ]
    cells += [drift_cell("amplitude", a, s) for a in AMPLITUDES for s in strata]
    cells += [drift_cell("tilt", b, s) for b in TILTS for s in strata]
    cells += [
        glitch_cell(f, GRID_DETECTOR, r, o, "headline")
        for f in FAMILY_CODES
        for r, o in HEADLINE_GLITCH
    ]
    cells += [drift_cell("amplitude", a, "headline") for a in AMPLITUDES]
    cells += [drift_cell("tilt", b, "headline") for b in TILTS]
    cells += [glitch_cell(f, REPLICATE_DETECTOR, 20.0, 0.0, "headline") for f in FAMILY_CODES]
    return cells


def identity_cells(rows: str = "stratum:1") -> list[Cell]:
    """Implementation tests: rho_g = 0 (blip shape, H1), A = 1, beta = 0."""
    lab = _rows_label(rows)
    return [
        Cell(f"identity_glitch_{lab}", "identity_glitch", 0.0, rows, GRID_DETECTOR, 0.0),
        Cell(f"identity_amplitude_{lab}", "identity_amplitude", 1.0, rows),
        Cell(f"identity_tilt_{lab}", "identity_tilt", 0.0, rows),
    ]


def select_cells(cells: Sequence[Cell], patterns: Iterable[str] | None) -> list[Cell]:
    """Cells whose name equals or starts with one of ``patterns`` (all if None)."""
    if not patterns:
        return list(cells)
    pats = list(patterns)
    return [c for c in cells if any(c.name == p or c.name.startswith(p) for p in pats)]


def selection(rows: np.ndarray, snr: np.ndarray) -> dict[str, Any]:
    """Strata (first ``PER_STRATUM`` rows of each, in row order, by true optimal SNR) and
    the headline ensemble (first ``HEADLINE_N`` rows), from the Phase 4a rows and SNRs."""
    order = np.argsort(rows, kind="stable")
    rows, snr = np.asarray(rows)[order], np.asarray(snr)[order]
    strata = []
    for k, (lo, hi) in enumerate(STRATA):
        r = rows[(snr >= lo) & (snr < hi)][:PER_STRATUM]
        if len(r) < PER_STRATUM:
            raise ValueError(f"stratum {stratum_label(k)} has only {len(r)} rows")
        strata.append({"label": stratum_label(k), "snr": [lo, hi], "rows": r.tolist()})
    return {"strata": strata, "headline": {"rows": rows[:HEADLINE_N].tolist()}}


def rows_of(cell: Cell, sel: Mapping[str, Any]) -> list[int]:
    if cell.headline:
        return list(sel["headline"]["rows"])
    return list(sel["strata"][int(cell.rows.split(":")[1])]["rows"])


def shape_rngs(family: str, detector: str, row: int) -> dict[str, np.random.Generator]:
    """Independent generators for the shape draw of (family, detector, row)."""
    ss = np.random.SeedSequence(
        [BASE_SEED, FAMILY_CODES[family], DETECTOR_CODES[detector], int(row)]
    )
    return {k: np.random.default_rng(c) for k, c in zip(SHAPE_STREAMS, ss.spawn(4), strict=True)}


def torch_seed(code: int, row: int) -> int:
    """64-bit torch seed from ``SeedSequence([BASE_SEED, code, row])``."""
    return int(np.random.SeedSequence([BASE_SEED, code, int(row)]).generate_state(1, np.uint64)[0])


def cell_dict(cell: Cell) -> dict[str, Any]:
    return asdict(cell)
