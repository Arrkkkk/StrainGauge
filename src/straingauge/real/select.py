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
- Block selection follows amendment A20 (:func:`select_blocks_a20`): each class has its
  own block set, ranked by its post-exclusion count (class rules, isolation, DQ, event);
  the Blip set is the first 150 blocks, the scatter set reaches 1,100 rows within 60
  blocks, and the union holds at most 220 blocks. :func:`select_blocks` is the
  superseded A10 rule, kept for reference and no longer used by the selection.
- R1 windows are 8 s windows; "no catalogue entry within 8 s" means no catalogue
  ``peak_time`` (any class, any detector, any confidence) within 8 s of the window
  edges. Accepted windows do not overlap and their gaps are at least 8 s. Centres are
  drawn uniformly over the union of the selected blocks with one generator, in draw order, until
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
A20_BLIP_BLOCKS = 150
A20_SCATTER_MIN_ROWS = 1100
A20_SCATTER_MAX_BLOCKS = 60
A20_UNION_CAP = 220
N_MIN = 300  # STOP condition 3
R1_MAX_ATTEMPTS_PER_ROW = 1000


class StopCondition(RuntimeError):
    """A frozen STOP condition of BLUEPRINT 14.10 item 8.

    ``record`` holds the selection record (with its funnel) when the stop is raised by
    :func:`select_rows` after every arm was counted, so the caller can write it.
    """

    def __init__(
        self, message: str, record: dict[str, Any] | None = None, table: list | None = None
    ) -> None:
        super().__init__(message)
        self.record = record
        self.table = table


def _col(cat: Mapping[str, Any], name: str) -> np.ndarray:
    return np.asarray(cat[name])


TIME_MODE = "combined"  # amendment A13


def glitch_time(cat: Mapping[str, Any], which: str = "peak", mode: str = TIME_MODE) -> np.ndarray:
    """GPS time (s) of every catalogue entry; the only way glitch times are read.

    ``which`` is ``"peak"`` or ``"start"``. ``mode="combined"`` (the default, fixed by
    amendment A13) gives ``<which>_time + 1e-9 * <which>_time_ns``; ``mode="seconds"``
    gives ``<which>_time`` alone and is kept only for :func:`check_time_columns`.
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


def class_funnel(cat: Mapping[str, Any], cls: str, ifo: str = "H1") -> dict[str, int]:
    """Entries remaining after each class rule of item 4, in the order of
    :func:`class_mask` (diagnostic only; the selection uses :func:`class_mask`)."""
    snr = _col(cat, "snr").astype(float)
    steps = [
        ("ml_label", _col(cat, "ml_label") == LABEL[cls]),
        ("ml_confidence", _col(cat, "ml_confidence").astype(float) > MIN_CONFIDENCE),
        ("ifo", _col(cat, "ifo") == ifo),
        ("omicron_snr", (snr >= SNR_RANGE[0]) & (snr <= SNR_RANGE[1])),
    ]
    if cls == "blip":
        steps.append(("duration", _col(cat, "duration").astype(float) <= BLIP_MAX_DURATION))
    m = np.ones(len(snr), bool)
    out = {"catalogue": int(len(snr))}
    for name, s in steps:
        m &= s
        out[f"after_{name}"] = int(m.sum())
    return out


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


def permute(peaks: np.ndarray, class_id: int, base_seed: int = BASE_SEED) -> np.ndarray:
    """Indices of ``peaks`` sorted by GPS time, then permuted.

    The permutation uses ``SeedSequence([base_seed, 9003, class_id])``; ``base_seed`` is
    20261701 in Phase 5 and 20261801 in Phase 6 (14.12 (c)).
    """
    order = np.argsort(peaks, kind="stable")
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, SEED_PERMUTATION, class_id]))
    return order[rng.permutation(len(order))]


def draw_r1(
    blocks: Sequence[float],
    all_peaks: np.ndarray,
    dq: Mapping[str, Sequence[Sequence[float]]],
    nan: Mapping[str, Sequence[Sequence[float]]],
    events: np.ndarray,
    n: int = N_TARGET,
    base_seed: int = BASE_SEED,
) -> tuple[np.ndarray, dict[str, int]]:
    """R1 window centres [<= n] in draw order and the rejection counts per rule
    (``SeedSequence([base_seed, 9002])``)."""
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, SEED_R1]))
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


def post_exclusion(
    cat: Mapping[str, Any],
    cls: str,
    peak: np.ndarray,
    snr: np.ndarray,
    dq: Mapping[str, Sequence[Sequence[float]]],
    events: np.ndarray,
) -> np.ndarray:
    """Mask over the catalogue: class rules, isolation (A7), DQ and the event exclusion
    (A9), with no block restriction (A20 ranking counts; A8 and NaN come later)."""
    idx = np.flatnonzero(class_mask(cat, cls))
    ok = _n_isolated(peak, snr, idx, np.arange(len(peak)))
    a, b = peak[idx] - HALF_WINDOW, peak[idx] + HALF_WINDOW
    if dq:
        ok &= np.all([_inside_segments(a, b, dq[d]) for d in dq], axis=0)
    ev = np.sort(np.asarray(events, float))
    ok &= np.searchsorted(ev, a - EVENT_EXCLUSION, "left") == np.searchsorted(
        ev, b + EVENT_EXCLUSION, "right"
    )
    m = np.zeros(len(peak), bool)
    m[idx[ok]] = True
    return m


def select_blocks_a20(
    post_peaks: Mapping[str, np.ndarray],
    blip_blocks: int = A20_BLIP_BLOCKS,
    scatter_min_rows: int = A20_SCATTER_MIN_ROWS,
    scatter_max_blocks: int = A20_SCATTER_MAX_BLOCKS,
    union_cap: int = A20_UNION_CAP,
) -> dict[str, Any]:
    """Per-class block sets of amendment A20 and its clarifications.

    Blocks are ranked per class by that class's post-exclusion count (ties: earlier
    block first). Blip set: the first ``blip_blocks`` (all, if fewer hold a Blip).
    Scatter set: blocks in ranked order until the cumulative count is at least
    ``scatter_min_rows``; STOP if not reached within ``scatter_max_blocks``. The union
    may hold at most ``union_cap`` blocks (STOP otherwise). Raises
    :class:`StopCondition` with a partial record.
    """
    sets: dict[str, list[float]] = {}
    info: dict[str, Any] = {}
    for c, p in post_peaks.items():
        bl = block_of(np.asarray(p, float))
        starts, counts = np.unique(bl, return_counts=True)
        order = sorted(range(len(starts)), key=lambda i: (-counts[i], starts[i]))
        cum = np.cumsum(counts[order]) if len(order) else np.array([], int)
        if c == "blip":
            k = min(blip_blocks, len(order))
        else:
            hit = np.flatnonzero(cum >= scatter_min_rows)
            k = int(hit[0] + 1) if len(hit) else None
            if k is None or k > scatter_max_blocks:
                info[c] = {
                    "blocks": None,
                    "rows_at_cap": int(cum[min(scatter_max_blocks, len(cum)) - 1])
                    if len(cum)
                    else 0,
                }
                raise StopCondition(
                    f"A20: scatter set does not reach {scatter_min_rows} rows "
                    f"within {scatter_max_blocks} blocks",
                    {"block_selection": info},
                )
        sets[c] = sorted(float(starts[i]) for i in order[:k])
        info[c] = {"blocks": k, "post_exclusion_rows_in_set": int(cum[k - 1]) if k else 0}
    union = sorted(set().union(*sets.values()))
    info["union_blocks"] = len(union)
    if len(union) > union_cap:
        raise StopCondition(
            f"A20: {len(union)} blocks in the union, more than {union_cap}",
            {"block_selection": info},
        )
    return {"sets": sets, "union": union, "info": info}


def select_rows(
    catalogs: Sequence[Mapping[str, Any]],
    events: Sequence[float],
    dq: Mapping[str, Sequence[Sequence[float]]],
    nan: Mapping[str, Sequence[Sequence[float]]],
    headline_rows: Sequence[int],
    n_target: int = N_TARGET,
    blip_blocks: int = A20_BLIP_BLOCKS,
    scatter_min_rows: int = A20_SCATTER_MIN_ROWS,
    scatter_max_blocks: int = A20_SCATTER_MAX_BLOCKS,
    union_cap: int = A20_UNION_CAP,
    base_seed: int = BASE_SEED,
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
    base_seed : base seed of the glitch permutation and the R1 draw (Phase 5:
        20261701; Phase 6: 20261801). Nothing else depends on the run.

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
    post = {c: peak[post_exclusion(cat, c, peak, snr, dq, events)] for c in CLASS_ID}
    sel = select_blocks_a20(post, blip_blocks, scatter_min_rows, scatter_max_blocks, union_cap)
    blocks, own = sel["union"], sel["sets"]
    table: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "blocks": blocks,
        "blocks_by_class": own,
        "block_selection": sel["info"],
        "arms": {},
        "funnel": {},
    }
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
            if not any(s <= a and b <= s + BLOCK for s in own[c]):  # A8 on the class's own set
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
        chosen = keep[permute(peak[keep], CLASS_ID[c], base_seed)][:n_target] if len(keep) else keep
        counts["eligible"] = int(len(keep))
        arm = f"R2-{c}"
        left = int(len(idx))
        funnel = {**class_funnel(cat, c), "class_eligible": left}
        for rule in ("block", "isolation", "dq", "nan", "event"):
            left -= counts[rule]
            funnel[f"after_{rule}"] = left
        funnel["assigned"] = int(min(len(chosen), len(rows)))
        record["funnel"][arm] = funnel
        record["arms"][arm] = {"n": int(min(len(chosen), len(rows))), "counts": counts}
        for row, i in zip(rows, chosen, strict=False):
            table.append({
                "arm": arm, "row": row, "target_gps": float(peak[i]),
                "gravityspy_id": str(cat["gravityspy_id"][i]), "omicron_snr": float(snr[i]),
                "start_time": float(start_t[i]), "duration": float(cat["duration"][i]),
            })  # fmt: skip
    centres, rej = draw_r1(blocks, peak, dq, nan, events, n_target, base_seed)
    record["arms"]["R1"] = {
        "n": int(min(len(centres), len(rows))),
        "counts": {"accepted": int(len(centres)), **{f"rejected_{k}": v for k, v in rej.items()}},
    }
    for row, c in zip(rows, centres, strict=False):
        table.append({"arm": "R1", "row": row, "target_gps": float(c)})
    f1, left = {"accepted": int(len(centres))}, int(len(centres)) + sum(rej.values())
    f1["draws"] = left
    for rule in ("block", "dq", "nan", "event", "catalog", "spacing"):
        left -= rej[rule]
        f1[f"after_{rule}"] = left
    f1["assigned"] = int(min(len(centres), len(rows)))
    record["funnel"]["R1"] = f1
    record["arms"]["R0"] = {"n": int(min(n_target, len(rows)))}
    for row in rows[:n_target]:
        table.append({"arm": "R0", "row": row, "target_gps": None})
    short = {a: v["n"] for a, v in record["arms"].items() if v["n"] < N_MIN}
    if short:
        raise StopCondition(f"STOP condition 3: fewer than {N_MIN} rows in {short}", record, table)
    return table, record


# ---------------------------------------------------------------- diagnostics (not used)


def _n_isolated(peak: np.ndarray, snr: np.ndarray, idx: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Mask over ``idx``: no entry of ``pool`` (indices) other than itself with snr >= 10
    within 2 s (vectorised :func:`isolated` restricted to ``pool``)."""
    q = pool[snr[pool] >= ISOLATION_SNR]
    t = np.sort(peak[q])
    lo = np.searchsorted(t, peak[idx] - ISOLATION_DT, side="left")
    hi = np.searchsorted(t, peak[idx] + ISOLATION_DT, side="right")
    self_in = np.isin(idx, q).astype(int)
    return (hi - lo - self_in) == 0


def _inside_segments(a: np.ndarray, b: np.ndarray, segs: Sequence[Sequence[float]]) -> np.ndarray:
    s = np.asarray(sorted(segs), float).reshape(-1, 2)
    if not len(s):
        return np.zeros(len(a), bool)
    j = np.searchsorted(s[:, 0], a, side="right") - 1
    ok = j >= 0
    jj = np.clip(j, 0, None)
    return ok & (b <= s[jj, 1]) & (a >= s[jj, 0])


def diagnose(
    catalogs: Sequence[Mapping[str, Any]],
    events: Sequence[float],
    dq: Mapping[str, Sequence[Sequence[float]]],
    table: Sequence[Mapping[str, Any]] | None,
    need: int = MIN_PER_CLASS_BLOCKS,
) -> dict[str, Any]:
    """Descriptive funnel without the block restriction, an H1-only isolation
    sensitivity, the blocks holding assigned rows, and an alternative block ranking by
    post-isolation, post-DQ counts. Reported only; nothing here is used by the selection."""
    cols = ("ifo", "peak_time", "peak_time_ns", "snr", "ml_label", "ml_confidence", "duration")
    cat = {k: np.concatenate([_col(c, k) for c in catalogs]) for k in cols}
    peak, snr = glitch_time(cat, "peak"), cat["snr"].astype(float)
    ev = np.sort(np.asarray(events, float))
    every = np.arange(len(peak))
    h1 = np.flatnonzero(cat["ifo"] == "H1")
    out: dict[str, Any] = {
        "note": "diagnostic only; not used by the selection",
        "no_block_restriction": {},
        "isolation_h1_only": {},
    }
    post: dict[str, np.ndarray] = {}
    clean: dict[str, np.ndarray] = {}
    for c in CLASS_ID:
        idx = np.flatnonzero(class_mask(cat, c))
        iso = _n_isolated(peak, snr, idx, every)
        a, b = peak[idx] - HALF_WINDOW, peak[idx] + HALF_WINDOW
        dqok = (
            np.all([_inside_segments(a, b, dq[d]) for d in dq], axis=0)
            if dq
            else np.ones(len(idx), bool)
        )
        lo = np.searchsorted(ev, a - EVENT_EXCLUSION, side="left")
        hi = np.searchsorted(ev, b + EVENT_EXCLUSION, side="right")
        evok = hi == lo
        out["no_block_restriction"][f"R2-{c}"] = {
            "class_eligible": int(len(idx)),
            "after_isolation": int(iso.sum()),
            "after_dq": int((iso & dqok).sum()),
            "after_event": int((iso & dqok & evok).sum()),
        }
        out["isolation_h1_only"][f"R2-{c}"] = {
            "class_eligible": int(len(idx)),
            "after_isolation": int(_n_isolated(peak, snr, idx, h1).sum()),
        }
        post[c] = peak[idx][iso & dqok]
        clean[c] = peak[idx][iso & dqok & evok]
    if table is not None:
        blocks = {
            arm: sorted({float(block_of(r["target_gps"])) for r in table if r["arm"] == arm})
            for arm in ("R2-blip", "R2-scatter", "R1")
        }
        out["assigned_blocks"] = {
            **{a: len(v) for a, v in blocks.items()},
            "union": len(set().union(*blocks.values())),
        }
    else:
        out["assigned_blocks"] = None
    starts = (
        np.unique(np.concatenate([block_of(p) for p in post.values()]))
        if any(len(p) for p in post.values())
        else np.array([])
    )
    cnt = {c: np.array([np.sum(block_of(p) == s) for s in starts]) for c, p in post.items()}
    total = sum(cnt.values()) if starts.size else np.array([])
    order = sorted(range(len(starts)), key=lambda i: (-total[i], starts[i]))
    have, n = dict.fromkeys(CLASS_ID, 0), 0
    for i in order:
        if all(v >= need for v in have.values()):
            break
        n += 1
        for c in CLASS_ID:
            have[c] += int(cnt[c][i])
    out["alternative_ranking_post_isolation_dq"] = {
        "need": need,
        "blocks": n,
        "after_isolation_dq": have,
        "reached": all(v >= need for v in have.values()),
    }
    out["cumulative"] = cumulative_curve(clean)
    return out


CURVE_B = (30, 60, 100, 125, 150, 200, 250, 300, 400)
CURVE_BLIP_TARGETS = (300, 500, 800, 1000)
GB_PER_BLOCK_DETECTOR = 0.13  # unverified (A19)


def _ranked(starts: np.ndarray, key: np.ndarray) -> np.ndarray:
    return np.array(sorted(range(len(starts)), key=lambda i: (-key[i], starts[i])), int)


def cumulative_curve(
    clean: Mapping[str, np.ndarray], b_values: Sequence[int] = CURVE_B
) -> dict[str, Any]:
    """Cumulative post-isolation, post-DQ, post-event counts over ranked blocks
    (diagnostic only). ``clean`` maps class -> peak times of the surviving entries."""
    pk = {c: np.asarray(clean.get(c, []), float) for c in CLASS_ID}
    starts = (
        np.unique(np.concatenate([block_of(v) for v in pk.values()]))
        if any(len(v) for v in pk.values())
        else np.array([])
    )
    cnt = {c: np.array([np.sum(block_of(v) == s) for s in starts], int) for c, v in pk.items()}

    def curve(order: np.ndarray) -> dict[str, Any]:
        cb, cs = np.cumsum(cnt["blip"][order]), np.cumsum(cnt["scatter"][order])

        def at(b: int) -> tuple[int, int]:
            k = min(b, len(order))
            return (int(cb[k - 1]), int(cs[k - 1])) if k else (0, 0)

        def first(cond: np.ndarray) -> int | None:
            j = np.flatnonzero(cond)
            return int(j[0] + 1) if len(j) else None

        return {
            "points": [
                {
                    "blocks": b,
                    "blip": at(b)[0],
                    "scatter": at(b)[1],
                    "download_gb_per_pass_unverified": round(b * 2 * GB_PER_BLOCK_DETECTOR, 2),
                }
                for b in b_values
            ],
            "smallest_blocks_for_blip": {str(n): first(cb >= n) for n in CURVE_BLIP_TARGETS},
            "_cb": cb,
            "_cs": cs,
            "_first": first,
        }

    by_blip = curve(_ranked(starts, cnt["blip"])) if starts.size else None
    by_sum = curve(_ranked(starts, cnt["blip"] + cnt["scatter"])) if starts.size else None
    out: dict[str, Any] = {
        "note": "diagnostic only; download per pass = B x 2 detectors x 0.13 GB (unverified, A19)",
        "n_blocks_with_any": int(starts.size),
        "totals": {c: int(len(v)) for c, v in pk.items()},
    }
    for name, cv in (("ranked_by_blip", by_blip), ("ranked_by_sum", by_sum)):
        if cv is None:
            out[name] = None
            continue
        if name == "ranked_by_sum":
            b = cv["_first"]((cv["_cb"] >= 300) & (cv["_cs"] >= 1000))
            cv["smallest_blocks_for_300_blip_and_1000_scatter"] = b
            cv["download_gb_per_pass_unverified_at_that_b"] = (
                None if b is None else round(b * 2 * GB_PER_BLOCK_DETECTOR, 2)
            )
        out[name] = {k: v for k, v in cv.items() if not k.startswith("_")}
    return out
