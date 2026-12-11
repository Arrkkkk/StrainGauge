"""Phase 5 row selection (BLUEPRINT.md 14.10, items 3 and 4; amendments 1 to 6).

Pure and network-free. All inputs are plain arguments: Gravity Spy catalogues as
column mappings (a ``pandas.DataFrame`` or a dict of arrays with the Gravity Spy column
names), GWOSC confirmed-event GPS times, per-detector CBC_CAT1 passing segments and
per-detector NaN intervals. :func:`select_rows` returns the selection table and a
JSON-serialisable record; :class:`StopCondition` is raised for STOP condition 3.

Interpretations fixed here (also recorded in the Phase 5 implementation notes):

- "Within 2 s of the peak" (isolation) compares catalogue ``peak_time`` values.
- The 8 s window of a glitch is ``[peak - 4, peak + 4]``; it must lie inside one
  selected 4,096 s block, inside a CBC_CAT1 segment of each detector and outside every
  NaN interval. "Within 30 s of a confirmed event" means an event in
  ``[window start - 30, window end + 30]``.
- Block eligibility counts use the class rules before isolation and data-quality
  exclusions. Blocks are added in descending order of the summed count of the two
  classes (ties: earlier block first) until each class has at least 1,200.
- R1 windows are 8 s windows; "no catalogue entry within 8 s" means no catalogue
  ``peak_time`` (any class, any detector, any confidence) within 8 s of the window
  edges. Accepted windows do not overlap and their gaps are at least 8 s. Centres are
  drawn uniformly over the selected blocks with one generator, in draw order, until
  the target or the attempt cap is reached.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

BASE_SEED = 20261701
SEED_R1 = 9002
SEED_PERMUTATION = 9003
CLASS_ID = {"blip": 0, "scatter": 1}
LABEL = {"blip": "Blip", "scatter": "Scattered_Light"}
MIN_CONFIDENCE = 0.9
SNR_RANGE = (10.0, 100.0)
BLIP_MAX_DURATION = 0.5  # s
ISOLATION_SNR = 10.0
ISOLATION_DT = 2.0  # s
HALF_WINDOW = 4.0  # s (8 s window)
EVENT_EXCLUSION = 30.0  # s
R1_CLEAR = 8.0  # s
R1_GAP = 8.0  # s
BLOCK = 4096.0  # s
MIN_PER_CLASS_BLOCKS = 1200
N_TARGET = 1000
N_MIN = 300  # STOP condition 3
R1_MAX_ATTEMPTS_PER_ROW = 1000


class StopCondition(RuntimeError):
    """A frozen STOP condition of BLUEPRINT 14.10 item 8."""


def _col(cat: Mapping[str, Any], name: str) -> np.ndarray:
    return np.asarray(cat[name])


TIME_MODE = "combined"  # provisional until amendment A13 fixes the definition


def glitch_time(cat: Mapping[str, Any], which: str = "peak", mode: str = TIME_MODE) -> np.ndarray:
    """GPS time (s) of every catalogue entry; the only way glitch times are read.

    ``which`` is ``"peak"`` or ``"start"``. ``mode="combined"`` (provisional default)
    gives ``<which>_time + 1e-9 * <which>_time_ns``; ``mode="seconds"`` gives
    ``<which>_time`` alone. Amendment A13 fixes the definition after the catalogue
    columns are checked with :func:`check_time_columns`.
    """
    base = _col(cat, f"{which}_time").astype(np.float64)
    if mode == "seconds":
        return base
    if mode == "combined":
        return base + 1e-9 * _col(cat, f"{which}_time_ns").astype(np.float64)
    raise ValueError(f"unknown time mode {mode!r}")


def check_time_columns(cat: Mapping[str, Any]) -> dict[str, Any]:
    """Whether ``peak_time`` and ``start_time`` are integer-valued, and how
    ``event_time`` compares with the seconds-only and combined peak times (s)."""
    out: dict[str, Any] = {"n": int(len(_col(cat, "peak_time")))}
    for w in ("peak", "start"):
        v = _col(cat, f"{w}_time").astype(np.float64)
        out[f"{w}_time_integer_valued"] = bool(np.all(v == np.floor(v)))
        ns = _col(cat, f"{w}_time_ns").astype(np.float64)
        out[f"{w}_time_ns_range"] = [float(ns.min()), float(ns.max())]
    ev = _col(cat, "event_time").astype(np.float64)
    for mode in ("seconds", "combined"):
        d = ev - glitch_time(cat, "peak", mode)
        out[f"event_time_minus_peak_{mode}"] = {
            "median": float(np.median(d)), "max_abs": float(np.max(np.abs(d)))
        }  # fmt: skip
    return out


def class_mask(cat: Mapping[str, Any], cls: str, ifo: str = "H1") -> np.ndarray:
    """Class rules of item 4 (label, confidence, detector, SNR, blip duration)."""
    snr = _col(cat, "snr").astype(float)
    m = (
        (_col(cat, "ml_label") == LABEL[cls])
        & (_col(cat, "ml_confidence").astype(float) > MIN_CONFIDENCE)
        & (_col(cat, "ifo") == ifo)
        & (snr >= SNR_RANGE[0])
        & (snr <= SNR_RANGE[1])
    )
    if cls == "blip":
        m &= _col(cat, "duration").astype(float) <= BLIP_MAX_DURATION
    return m


def block_of(t: np.ndarray | float) -> np.ndarray:
    """Start GPS of the 4,096 s GWOSC block containing ``t``."""
    return np.floor(np.asarray(t, float) / BLOCK) * BLOCK


def select_blocks(peaks: Mapping[str, np.ndarray], need: int = MIN_PER_CLASS_BLOCKS) -> list[float]:
    """Smallest greedy set of blocks with at least ``need`` class-eligible glitches per class."""
    starts = np.unique(np.concatenate([block_of(p) for p in peaks.values()]))
    counts = {c: np.array([np.sum(block_of(p) == b) for b in starts]) for c, p in peaks.items()}
    total = sum(counts.values())
    order = sorted(range(len(starts)), key=lambda i: (-total[i], starts[i]))
    chosen, have = [], dict.fromkeys(peaks, 0)
    for i in order:
        if all(v >= need for v in have.values()):
            break
        chosen.append(float(starts[i]))
        for c in peaks:
            have[c] += int(counts[c][i])
    if not all(v >= need for v in have.values()):
        raise StopCondition(f"fewer than {need} class-eligible glitches in some class: {have}")
    return sorted(chosen)


def _inside_any(a: float, b: float, segs: Sequence[Sequence[float]]) -> bool:
    return any(s <= a and b <= e for s, e in segs)


def _overlaps_any(a: float, b: float, segs: Sequence[Sequence[float]]) -> bool:
    return any(s < b and a < e for s, e in segs)


def window_rules(
    a: float,
    b: float,
    blocks: Sequence[float],
    dq: Mapping[str, Sequence[Sequence[float]]],
    nan: Mapping[str, Sequence[Sequence[float]]],
    events: np.ndarray,
) -> str | None:
    """First failed window rule of ``[a, b]`` or None: block, dq, nan, event."""
    if not any(s <= a and b <= s + BLOCK for s in blocks):
        return "block"
    if not all(_inside_any(a, b, dq[d]) for d in dq):
        return "dq"
    if any(_overlaps_any(a, b, nan.get(d, ())) for d in dq):
        return "nan"
    if np.any((events >= a - EVENT_EXCLUSION) & (events <= b + EVENT_EXCLUSION)):
        return "event"
    return None


def isolated(i: int, peak: np.ndarray, snr: np.ndarray) -> bool:
    """No other entry (any detector, class, confidence) with snr >= 10 within 2 s."""
    near = (np.abs(peak - peak[i]) <= ISOLATION_DT) & (snr >= ISOLATION_SNR)
    near[i] = False
    return not near.any()


def permute(peaks: np.ndarray, class_id: int) -> np.ndarray:
    """Indices of ``peaks`` sorted by GPS time, then permuted.

    The permutation uses ``SeedSequence([20261701, 9003, class_id])``.
    """
    order = np.argsort(peaks, kind="stable")
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, SEED_PERMUTATION, class_id]))
    return order[rng.permutation(len(order))]


def draw_r1(
    blocks: Sequence[float],
    all_peaks: np.ndarray,
    dq: Mapping[str, Sequence[Sequence[float]]],
    nan: Mapping[str, Sequence[Sequence[float]]],
    events: np.ndarray,
    n: int = N_TARGET,
) -> tuple[np.ndarray, dict[str, int]]:
    """R1 window centres [<= n] in draw order and the rejection counts per rule."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, SEED_R1]))
    blocks = np.asarray(sorted(blocks), float)
    peaks = np.sort(np.asarray(all_peaks, float))
    acc: list[float] = []
    rej = {"block": 0, "dq": 0, "nan": 0, "event": 0, "catalog": 0, "spacing": 0}
    for _ in range(n * R1_MAX_ATTEMPTS_PER_ROW):
        if len(acc) >= n:
            break
        u = rng.uniform(0.0, len(blocks) * BLOCK)
        c = blocks[int(u // BLOCK)] + u % BLOCK
        a, b = c - HALF_WINDOW, c + HALF_WINDOW
        rule = window_rules(a, b, blocks, dq, nan, events)
        if rule is None:
            lo, hi = np.searchsorted(peaks, [a - R1_CLEAR, b + R1_CLEAR])
            if hi > lo:
                rule = "catalog"
            elif any(abs(c - x) < 2 * HALF_WINDOW + R1_GAP for x in acc):
                rule = "spacing"
        if rule is None:
            acc.append(float(c))
        else:
            rej[rule] += 1
    return np.array(acc), rej


def select_rows(
    catalogs: Sequence[Mapping[str, Any]],
    events: Sequence[float],
    dq: Mapping[str, Sequence[Sequence[float]]],
    nan: Mapping[str, Sequence[Sequence[float]]],
    headline_rows: Sequence[int],
    n_target: int = N_TARGET,
    min_per_class: int = MIN_PER_CLASS_BLOCKS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Selection table (one dict per arm row) and the JSON record.

    Parameters
    ----------
    catalogs : sequence of column mappings
        Gravity Spy H1 and L1 catalogues (columns ``ifo``, ``peak_time``, ``start_time``,
        ``duration``, ``snr``, ``ml_label``, ``ml_confidence``, ``gravityspy_id``).
    events : GWOSC confirmed-event GPS times (s).
    dq : detector -> CBC_CAT1 passing segments [(start, end), ...] (GPS s).
    nan : detector -> NaN intervals [(start, end), ...] (GPS s).
    headline_rows : the 4c headline rows in selection order.

    Raises
    ------
    StopCondition
        When an arm has fewer than 300 rows (STOP condition 3) or block selection
        cannot reach 1,200 per class.
    """
    cols = (
        "ifo",
        "peak_time",
        "peak_time_ns",
        "start_time",
        "start_time_ns",
        "duration",
        "snr",
        "ml_label",
        "ml_confidence",
        "gravityspy_id",
    )
    cat = {k: np.concatenate([_col(c, k) for c in catalogs]) for k in cols}
    peak, snr = glitch_time(cat, "peak"), cat["snr"].astype(float)
    start_t = glitch_time(cat, "start")
    events = np.asarray(events, float)
    cand = {c: np.flatnonzero(class_mask(cat, c)) for c in CLASS_ID}
    blocks = select_blocks({c: peak[i] for c, i in cand.items()}, min_per_class)
    table: list[dict[str, Any]] = []
    record: dict[str, Any] = {"blocks": blocks, "arms": {}}
    rows = [int(r) for r in headline_rows]
    for c, idx in cand.items():
        counts = {
            "class_eligible": int(len(idx)),
            "block": 0,
            "isolation": 0,
            "dq": 0,
            "nan": 0,
            "event": 0,
        }
        keep = []
        for i in idx:
            a, b = peak[i] - HALF_WINDOW, peak[i] + HALF_WINDOW
            if not any(s <= a and b <= s + BLOCK for s in blocks):
                counts["block"] += 1
                continue
            if not isolated(i, peak, snr):
                counts["isolation"] += 1
                continue
            rule = window_rules(a, b, blocks, dq, nan, events)
            if rule is not None:
                counts[rule] += 1
                continue
            keep.append(i)
        keep = np.array(keep, int)
        chosen = keep[permute(peak[keep], CLASS_ID[c])][:n_target] if len(keep) else keep
        counts["eligible"] = int(len(keep))
        arm = f"R2-{c}"
        record["arms"][arm] = {"n": int(min(len(chosen), len(rows))), "counts": counts}
        for row, i in zip(rows, chosen, strict=False):
            table.append({
                "arm": arm, "row": row, "target_gps": float(peak[i]),
                "gravityspy_id": str(cat["gravityspy_id"][i]), "omicron_snr": float(snr[i]),
                "start_time": float(start_t[i]), "duration": float(cat["duration"][i]),
            })  # fmt: skip
    centres, rej = draw_r1(blocks, peak, dq, nan, events, n_target)
    record["arms"]["R1"] = {
        "n": int(min(len(centres), len(rows))),
        "counts": {"accepted": int(len(centres)), **{f"rejected_{k}": v for k, v in rej.items()}},
    }
    for row, c in zip(rows, centres, strict=False):
        table.append({"arm": "R1", "row": row, "target_gps": float(c)})
    record["arms"]["R0"] = {"n": int(min(n_target, len(rows)))}
    for row in rows[:n_target]:
        table.append({"arm": "R0", "row": row, "target_gps": None})
    short = {a: v["n"] for a, v in record["arms"].items() if v["n"] < N_MIN}
    if short:
        raise StopCondition(f"STOP condition 3: fewer than {N_MIN} rows in {short}")
    return table, record
