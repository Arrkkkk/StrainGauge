# ruff: noqa: E501
"""Phase 5 selection logic (straingauge.real.select) on planted synthetic catalogues."""

from __future__ import annotations

import json
from pathlib import Path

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
    for r in rows:
        r.setdefault("peak_time_ns", 0)
        r.setdefault("start_time_ns", 0)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


END = B0 + 4 * 4096.0
DQ = {"H1": [(B0, END)], "L1": [(B0, END)]}
HEAD = list(range(55000, 56000))


def run(cat, events=(), dq=DQ, nan=None, need=300, blip_blocks=4):
    """A20 selection on the synthetic catalogue: the Blip set is the first ``blip_blocks``
    blocks and the scatter set reaches ``need`` post-exclusion rows."""
    return S.select_rows(
        [cat], events, dq, nan or {}, HEAD, blip_blocks=blip_blocks, scatter_min_rows=need
    )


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


def test_glitch_time_and_time_columns():
    cat = {"peak_time": np.array([100.0, 200.0]), "peak_time_ns": np.array([250_000_000, 0]),
           "start_time": np.array([99.0, 199.5]), "start_time_ns": np.array([900_000_000, 0]),
           "event_time": np.array([100.25, 200.0])}  # fmt: skip
    np.testing.assert_allclose(S.glitch_time(cat), [100.25, 200.0])
    np.testing.assert_allclose(S.glitch_time(cat, "start"), [99.9, 199.5])
    np.testing.assert_allclose(S.glitch_time(cat, mode="seconds"), [100.0, 200.0])
    r = S.check_time_columns(cat)
    assert r["peak_time_integer_valued"] and not r["start_time_integer_valued"]
    assert r["event_time_minus_peak_combined"]["max_abs"] < 1e-9
    assert r["event_time_minus_peak_seconds"]["max_abs"] == 0.25


def test_selection_uses_the_combined_time():
    cat = catalogue()
    cat["peak_time_ns"] = np.full(len(cat["peak_time"]), 500_000_000)
    table, _ = run(cat)
    blip = [r for r in table if r["arm"] == "R2-blip"]
    assert all(r["target_gps"] % 1.0 == 0.5 for r in blip)


def test_oracle_start_uses_the_combined_start_time():
    cat = catalogue()
    cat["start_time_ns"] = np.full(len(cat["start_time"]), 300_000_000)
    cat["start_time"] = np.floor(cat["start_time"])
    table, _ = run(cat)
    blip = [r for r in table if r["arm"] == "R2-blip"]
    assert blip and all(abs(r["start_time"] % 1.0 - 0.3) < 1e-6 for r in blip)


def _entry(p, gid, label="Blip", ifo="H1", snr=20.0, dur=0.2, conf=0.95):
    return dict(ifo=ifo, peak_time=float(np.floor(p)), peak_time_ns=int(round((p % 1) * 1e9)),
                start_time=float(np.floor(p - 0.1)), start_time_ns=0, duration=dur, snr=snr,
                ml_label=label, ml_confidence=conf, gravityspy_id=gid)  # fmt: skip


def test_funnel_known_answers_per_rule():
    """One planted loss per rule; the funnel must show exactly that loss at that step."""
    p = catalogue()["peak_time"]
    extra = [
        _entry(B0 + 5000.0, "long", dur=0.6),  # duration
        _entry(B0 + 5046.0, "loud", snr=100.5),  # omicron snr above 100
        _entry(B0 + 5100.0, "edge100", snr=100.0),  # snr 100 is inside [10, 100]
        _entry(B0 + 4096.0 - 2.0, "crosses"),  # 8 s window crosses the block end
        _entry(B0 + 8 * 4096.0 + 50.0, "unselected"),  # in a block that is never selected
        _entry(p[10] + 1.9, "nb", label="Tomte", ifo="L1", snr=10.0, conf=0.1),  # isolation
        _entry(p[11] + 0.0, "dup", label="Koi_Fish", ifo="H1", snr=12.0, conf=0.2),  # isolation
    ]
    cat = catalogue(extra=[{**e} for e in extra])
    dq = {"H1": [(B0, p[20] - 1.0), (p[20] + 1.0, END)], "L1": DQ["L1"]}
    nan = {"L1": [(p[30] + 3.9, p[30] + 3.95)]}
    events = [p[0] - 4.0 - 29.9]
    table, rec = run(cat, events, dq, nan)
    f = rec["funnel"]["R2-blip"]
    assert f["after_ml_label"] == 320 + 7 - 2  # Tomte and Koi_Fish are other labels
    assert f["after_duration"] == f["class_eligible"] == 320 + 3  # minus long and loud
    assert f["class_eligible"] - f["after_block"] == 2  # crosses, unselected
    assert f["after_block"] - f["after_isolation"] == 2  # p[10] (L1, low confidence) and p[11]
    assert f["after_isolation"] - f["after_dq"] == 1
    assert f["after_dq"] - f["after_nan"] == 1
    assert f["after_nan"] - f["after_event"] == 1
    assert f["after_event"] == rec["arms"]["R2-blip"]["counts"]["eligible"] == 320 + 3 - 7
    ids = {r["gravityspy_id"] for r in table if r["arm"] == "R2-blip"}
    assert "edge100" in ids and not ids & {
        "long",
        "loud",
        "crosses",
        "unselected",
        "g10",
        "g11",
        "g20",
        "g30",
        "g0",
    }
    r1 = rec["funnel"]["R1"]
    assert r1["after_spacing"] == r1["accepted"] and r1["assigned"] == rec["arms"]["R1"]["n"]


def test_a20_rows_restricted_to_own_set_and_r1_to_union():
    """Scatter set of two blocks (150 rows), Blip set of four: each class keeps only rows in
    its own set; R1 is drawn from the union."""
    cat = catalogue(n_blip=320, n_scatter=320)  # 80 per class in each of four blocks
    with pytest.raises(S.StopCondition, match="STOP condition 3") as e:  # 160 scatter < 300
        run(cat, need=150)
    rec, table = e.value.record, e.value.table
    assert rec["blocks_by_class"]["scatter"] == [B0, B0 + 4096.0]  # ties: earlier block first
    assert rec["blocks_by_class"]["blip"] == [B0 + k * 4096.0 for k in range(4)]
    assert rec["blocks"] == rec["blocks_by_class"]["blip"]  # the union
    f = rec["funnel"]["R2-scatter"]
    assert f["class_eligible"] == 320 and f["after_block"] == 160
    sc = [r["target_gps"] for r in table if r["arm"] == "R2-scatter"]
    assert len(sc) == 160 and all(S.block_of(x) in (B0, B0 + 4096.0) for x in sc)
    r1 = [r["target_gps"] for r in table if r["arm"] == "R1"]
    assert r1 and all(any(b <= x - 4 and x + 4 <= b + 4096 for b in rec["blocks"]) for x in r1)
    assert rec["block_selection"]["union_blocks"] == 4


def _peaks(counts, offset=10.0):
    return np.concatenate(
        [B0 + k * 4096.0 + offset + np.arange(n) * 3.0 for k, n in enumerate(counts)]
    )


def test_a20_blip_150_rule_and_fewer_case():
    counts = [1 + (k % 7) for k in range(200)]  # 200 blocks, 1 to 7 blips each
    sel = S.select_blocks_a20({"blip": _peaks(counts), "scatter": _peaks([600, 600])})
    order = sorted(range(200), key=lambda k: (-counts[k], k))[:150]
    assert sel["sets"]["blip"] == sorted(B0 + k * 4096.0 for k in order)
    assert sel["info"]["blip"] == {
        "blocks": 150,
        "post_exclusion_rows_in_set": sum(counts[k] for k in order),
    }
    few = S.select_blocks_a20({"blip": _peaks([3, 0, 5]), "scatter": _peaks([1100])})
    assert few["sets"]["blip"] == [B0, B0 + 2 * 4096.0]  # fewer than 150 blocks: all of them


def test_a20_scatter_1100_rule_and_stops():
    sel = S.select_blocks_a20({"blip": _peaks([1]), "scatter": _peaks([300, 500, 400, 100])})
    assert sel["sets"]["scatter"] == [B0, B0 + 4096.0, B0 + 2 * 4096.0]  # 500 + 400 + 300 = 1,200
    assert sel["info"]["scatter"]["post_exclusion_rows_in_set"] == 1200
    with pytest.raises(S.StopCondition, match="1100 rows within 2 blocks") as e:
        S.select_blocks_a20(
            {"blip": _peaks([1]), "scatter": _peaks([300, 500, 400])}, scatter_max_blocks=2
        )
    assert e.value.record["block_selection"]["scatter"]["rows_at_cap"] == 900
    with pytest.raises(S.StopCondition, match="scatter set does not reach"):
        S.select_blocks_a20({"blip": _peaks([1]), "scatter": _peaks([500, 500])})
    with pytest.raises(S.StopCondition, match="more than 2"):
        S.select_blocks_a20(
            {"blip": _peaks([1, 0, 0, 1]), "scatter": _peaks([0, 1100])}, union_cap=2
        )
    assert S.select_blocks_a20({"blip": _peaks([1, 1]), "scatter": _peaks([1100])}, union_cap=2)[
        "union"
    ] == [B0, B0 + 4096.0]


def test_funnel_written_when_stop_is_raised(tmp_path):
    import csv
    import importlib.util as iu

    spec = iu.spec_from_file_location(
        "p5run", Path(__file__).resolve().parents[1] / "scripts" / "phase5_run.py"
    )
    p5 = iu.module_from_spec(spec)
    spec.loader.exec_module(p5)
    with pytest.raises(S.StopCondition) as e:
        run(catalogue(n_blip=320, n_scatter=299), need=299)
    assert e.value.record["funnel"]["R2-scatter"]["assigned"] == 299
    # the runner's select stage writes record.json before re-raising
    inputs = tmp_path / "in"
    inputs.mkdir()
    cat = catalogue(n_blip=320, n_scatter=299)
    cat["event_time"] = cat["peak_time"]
    keys = list(cat)
    h1 = [{k: cat[k][i] for k in keys} for i in range(len(cat["ifo"]))]
    l1 = [{**h1[0], "ifo": "L1", "snr": 5.0, "peak_time": B0 + 4000.0, "gravityspy_id": "q"}]
    for name, rows in (("H1_O3a.csv", h1), ("L1_O3a.csv", l1)):
        with (inputs / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    (inputs / "events.json").write_text(json.dumps({"gps": []}))
    (inputs / "dq.json").write_text(json.dumps({k: [list(v[0])] for k, v in DQ.items()}))
    orig = S.select_rows
    S.select_rows = lambda *a, **k: orig(*a, **{**k, "scatter_min_rows": 299, "blip_blocks": 4})
    try:
        with pytest.raises(S.StopCondition):
            p5.stage_select(inputs, tmp_path / "out", HEAD)
    finally:
        S.select_rows = orig
    rec = json.loads((tmp_path / "out" / "selection" / "record.json").read_text())
    assert "STOP condition 3" in rec["stopped"] and rec["funnel"]["R2-scatter"]["assigned"] == 299
    assert not (tmp_path / "out" / "selection" / "table.json").exists()


def test_diagnose_known_answers():
    p = catalogue()["peak_time"]
    extra = [
        _entry(
            p[10] + 1.5, "l1nb", label="Tomte", ifo="L1", snr=10.0, conf=0.1
        ),  # L1-only neighbour
        _entry(p[11] + 1.0, "h1nb", label="Koi_Fish", ifo="H1", snr=11.0, conf=0.2),  # H1 neighbour
        _entry(B0 + 8 * 4096.0 + 50.0, "far"),  # outside every selected block
    ]
    cat = catalogue(extra=extra)
    dq = {"H1": [(B0, p[20] - 1.0), (p[20] + 1.0, B0 + 9 * 4096.0)], "L1": [(B0, B0 + 9 * 4096.0)]}
    events = [p[0] - 4.0 - 29.9]
    table, _ = S.select_rows([cat], events, dq, {}, HEAD, blip_blocks=4, scatter_min_rows=300)
    d = S.diagnose([cat], events, dq, table, need=150)
    b = d["no_block_restriction"]["R2-blip"]
    assert b == {"class_eligible": 321, "after_isolation": 319, "after_dq": 318, "after_event": 317}
    assert (
        d["isolation_h1_only"]["R2-blip"]["after_isolation"] == 320
    )  # the L1 neighbour no longer counts
    assert d["no_block_restriction"]["R2-scatter"]["after_event"] == 320
    assert d["assigned_blocks"] == {"R2-blip": 4, "R2-scatter": 4, "R1": 4, "union": 4}
    alt = d["alternative_ranking_post_isolation_dq"]
    assert alt == {
        "need": 150,
        "blocks": 2,
        "after_isolation_dq": {"blip": 160, "scatter": 160},
        "reached": True,
    }
    # the vectorised isolation used here equals the selection's isolated()
    allc = {k: np.asarray(v) for k, v in cat.items()}
    pk, sn = S.glitch_time(allc), allc["snr"].astype(float)
    idx = np.flatnonzero(S.class_mask(allc, "blip"))
    fast = S._n_isolated(pk, sn, idx, np.arange(len(pk)))
    assert fast.tolist() == [S.isolated(i, pk, sn) for i in idx]
    assert S.diagnose([cat], events, dq, None, need=150)["assigned_blocks"] is None


def test_cumulative_curve_known_answers():
    blip_n, scat_n = (500, 300, 0, 100), (0, 400, 600, 100)
    clean = {
        "blip": np.concatenate([B0 + k * 4096.0 + 10 + np.arange(n) for k, n in enumerate(blip_n)]),
        "scatter": np.concatenate(
            [B0 + k * 4096.0 + 2000 + np.arange(n) for k, n in enumerate(scat_n)]
        ),
    }
    c = S.cumulative_curve(clean, b_values=(1, 2, 3, 4, 10))
    pts = [(p["blocks"], p["blip"], p["scatter"]) for p in c["ranked_by_blip"]["points"]]
    assert pts == [(1, 500, 0), (2, 800, 400), (3, 900, 500), (4, 900, 1100), (10, 900, 1100)]
    assert c["ranked_by_blip"]["smallest_blocks_for_blip"] == {
        "300": 1,
        "500": 1,
        "800": 2,
        "1000": None,
    }
    s = c["ranked_by_sum"]
    assert [(p["blip"], p["scatter"]) for p in s["points"][:4]] == [
        (300, 400),
        (300, 1000),
        (800, 1000),
        (900, 1100),
    ]
    assert s["smallest_blocks_for_300_blip_and_1000_scatter"] == 2
    assert s["download_gb_per_pass_unverified_at_that_b"] == 0.52
    assert c["ranked_by_blip"]["points"][1]["download_gb_per_pass_unverified"] == 0.52
    # ties: earlier block first
    tie = S.cumulative_curve(
        {"blip": np.array([B0 + 4096.0 + 5, B0 + 5]), "scatter": np.array([])}, b_values=(1,)
    )
    assert tie["n_blocks_with_any"] == 2 and tie["ranked_by_blip"]["points"][0]["blip"] == 1
