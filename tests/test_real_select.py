# ruff: noqa: E501
"""Phase 5 selection logic (straingauge.real.select) on planted synthetic catalogues."""

from __future__ import annotations

import numpy as np
import pytest

from straingauge.real import select as S

B0 = 1238163456.0  # a 4,096 s block start (multiple of 4096)
BLOCKS = [B0, B0 + 4096.0]


def catalogue(n_blip=320, n_scatter=320, extra=()):
    """H1 blips and scatters, 80 per class per block over four blocks, 12 s apart."""
    rows = []
    for k in range(n_blip + n_scatter):
        blip = k < n_blip
        j = k if blip else k - n_blip
        p = B0 + (j // 80) * 4096.0 + (20.0 if blip else 1000.0) + 12.0 * (j % 80)
        rows.append(dict(ifo="H1", peak_time=p, start_time=p - 0.1, duration=0.2 if blip else 2.0,
                         snr=20.0, ml_label="Blip" if blip else "Scattered_Light",
                         ml_confidence=0.95, gravityspy_id=f"g{k}"))  # fmt: skip
    rows += list(extra)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


END = B0 + 4 * 4096.0
DQ = {"H1": [(B0, END)], "L1": [(B0, END)]}
HEAD = list(range(55000, 56000))


def run(cat, events=(), dq=DQ, nan=None, need=300):
    return S.select_rows([cat], events, dq, nan or {}, HEAD, min_per_class=need)


def test_class_rules_planted():
    cat = catalogue(1, 0, extra=[
        dict(ifo="H1", peak_time=B0 + 5000.0, start_time=0, duration=0.6, snr=20.0, ml_label="Blip", ml_confidence=0.95, gravityspy_id="long"),
        dict(ifo="H1", peak_time=B0 + 5100.0, start_time=0, duration=0.2, snr=20.0, ml_label="Blip", ml_confidence=0.9, gravityspy_id="conf"),
        dict(ifo="L1", peak_time=B0 + 5200.0, start_time=0, duration=0.2, snr=20.0, ml_label="Blip", ml_confidence=0.95, gravityspy_id="l1"),
        dict(ifo="H1", peak_time=B0 + 5300.0, start_time=0, duration=0.2, snr=9.9, ml_label="Blip", ml_confidence=0.95, gravityspy_id="snr"),
        dict(ifo="H1", peak_time=B0 + 5400.0, start_time=0, duration=0.2, snr=100.0, ml_label="Blip", ml_confidence=0.95, gravityspy_id="snr100"),
        dict(ifo="H1", peak_time=B0 + 5500.0, start_time=0, duration=9.0, snr=50.0, ml_label="Scattered_Light", ml_confidence=0.95, gravityspy_id="sc"),
    ])  # fmt: skip
    ids = cat["gravityspy_id"]
    assert set(ids[S.class_mask(cat, "blip")]) == {"g0", "snr100"}
    assert set(ids[S.class_mask(cat, "scatter")]) == {"sc"}


def test_each_exclusion_rule_and_record():
    p = catalogue()["peak_time"]
    neighbour = dict(ifo="L1", peak_time=p[10] + 1.5, start_time=0, duration=0.1, snr=10.0,
                     ml_label="Koi_Fish", ml_confidence=0.1, gravityspy_id="nb")  # fmt: skip
    quiet = dict(ifo="L1", peak_time=p[1] + 1.5, start_time=0, duration=0.1, snr=9.0,
                 ml_label="Koi_Fish", ml_confidence=0.1, gravityspy_id="q")  # fmt: skip
    cat = catalogue(extra=[neighbour, quiet])
    dq = {"H1": [(B0, p[20] - 1.0), (p[20] + 1.0, END)], "L1": DQ["L1"]}
    nan = {"L1": [(p[30] + 3.9, p[30] + 3.95)]}
    events = [p[0] - 4.0 - 29.0]
    table, rec = run(cat, events, dq, nan)
    c = rec["arms"]["R2-blip"]["counts"]
    assert (c["isolation"], c["dq"], c["nan"], c["event"]) == (1, 1, 1, 1)
    ids = {r["gravityspy_id"] for r in table if r["arm"] == "R2-blip"}
    assert not ids & {"g0", "g10", "g20", "g30"}
    assert "g1" in ids  # a neighbour with snr 9 does not exclude
    assert c["eligible"] == 316 and rec["arms"]["R2-blip"]["n"] == 316
    assert rec["blocks"] == [B0 + k * 4096.0 for k in range(4)]


def test_determinism_and_assignment_order():
    t1, r1 = run(catalogue())
    t2, r2 = run(catalogue())
    assert t1 == t2 and r1 == r2
    blip = [r for r in t1 if r["arm"] == "R2-blip"]
    assert [r["row"] for r in blip] == HEAD[: len(blip)]
    peaks = catalogue()["peak_time"][:320]
    expect = peaks[S.permute(peaks, 0)]
    assert [r["target_gps"] for r in blip] == expect.tolist()
    # sorted by GPS first: the input order does not matter
    shuffled = peaks[::-1]
    assert shuffled[S.permute(shuffled, 0)].tolist() == expect.tolist()
    assert not np.array_equal(S.permute(peaks, 0), S.permute(peaks, 1))


def test_r1_windows_rules():
    cat = catalogue()
    table, rec = run(cat)
    c = np.array([r["target_gps"] for r in table if r["arm"] == "R1"])
    assert rec["arms"]["R1"]["n"] == len(c) >= 300
    gaps = np.diff(np.sort(c))
    assert gaps.min() >= 16.0  # 8 s windows, gaps >= 8 s
    peaks = cat["peak_time"]
    assert all(np.min(np.abs(peaks - x)) > 12.0 for x in c)  # 4 s half window + 8 s clear
    assert all(any(b <= x - 4 and x + 4 <= b + 4096 for b in rec["blocks"]) for x in c)


def test_stop_below_300():
    with pytest.raises(S.StopCondition, match="STOP condition 3"):
        run(catalogue(n_blip=320, n_scatter=299), need=299)


def test_block_selection_descending_counts():
    peaks = {"blip": np.array([B0 + 1, B0 + 4097, B0 + 4098, B0 + 8193]),
             "scatter": np.array([B0 + 4099, B0 + 8194, B0 + 8195, B0 + 8196])}  # fmt: skip
    assert S.select_blocks(peaks, need=2) == [B0 + 4096, B0 + 8192]
    with pytest.raises(S.StopCondition):
        S.select_blocks(peaks, need=5)
