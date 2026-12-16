# ruff: noqa: E501
"""Phase 6 scripts on synthetic fixtures: phase6_analyse (14.12 (d), (e), (g)) and
phase6_posthoc_o3a (14.12 (h)). No real data, no flow."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = _script("phase6_analyse")
ph = _script("phase6_posthoc_o3a")
ph5 = _script("phase5_post_hoc")
TH = json.loads((ROOT / "docs/results/phase4d/thresholds.json").read_text())["thresholds"]
B = 4096.0
HI = {k: v + 5.0 for k, v in TH.items()}  # flagged score
LO = {k: v - 0.5 for k, v in TH.items()}  # unflagged score


NF = 1969  # 20-512 Hz at 0.25 Hz (configs/phase2.yaml)
TOP = an.band_grid() >= np.geomspace(20, 512, 9)[7]  # L1 top band bins, by its own edges


def _data(n, rng, line=None, noise=True):
    """Whitened datums [n, 2, NF], unit variance per component; ``line`` rows get an
    L1 top-band variance of 1000 (a synthetic line). ``noise=False``: zeros, for arms
    whose B1 values are not checked (keeps the fixture small)."""
    if not noise:
        return np.zeros((n, 2, NF), np.complex64)
    d = (rng.normal(size=(n, 2, NF)) + 1j * rng.normal(size=(n, 2, NF))).astype(np.complex64)
    if line is not None:
        d[np.ix_(np.flatnonzero(line), [1], np.flatnonzero(TOP))] *= np.sqrt(1000.0)
    return d


def _arm(run, arm, gps, fa, fb, rng, oracle=False, row0=55000, line=None):
    n = len(gps)
    fa, fb = np.asarray(fa, bool), np.asarray(fb, bool)
    theta = rng.normal(size=(n, 5))
    std = np.full((n, 5), 1.0)
    med = theta + rng.normal(2.0, 1.0, size=(n, 5))
    gmed = np.where(fa[:, None], theta + rng.normal(0.5, 1.0, size=(n, 5)), np.nan)
    omed = theta + rng.normal(0.2, 1.0, size=(n, 5)) if oracle else np.full((n, 5), np.nan)
    rows = np.arange(row0, row0 + n)
    sc = dict(row=rows, s_a=np.where(fa, HI["S_A"], LO["S_A"]), s_b=np.where(fb, HI["S_B"], LO["S_B"]),
              s_c=np.where(rng.random(n) < 0.1, HI["S_C"], LO["S_C"]) + rng.random(n) * 0.1,
              s_a_start=rng.uniform(0, 4, n), s_a_detector=rng.integers(0, 2, n), theta=theta,
              ungated_median=med, ungated_std=std, gated_median=gmed, gated_std=np.where(fa[:, None], std, np.nan),
              oracle_median=omed, oracle_std=std, omicron_snr=np.full(n, 15.0))  # fmt: skip
    sc["s_a"] = sc["s_a"] + rng.random(n) * 0.1
    sc["s_b"] = sc["s_b"] + rng.random(n) * 0.1
    for s, k in (("S_A", "a"), ("S_B", "b"), ("S_C", "c")):
        sc[f"flag_{k}"] = sc[f"s_{k}"] > TH[s]
    for sub, z in (
        ("scores", sc),
        (
            "datums",
            {
                "row": rows,
                "target_gps": np.asarray(gps, float),
                "data": _data(n, rng, line, arm in ("R1", "R2-scatter")),
            },
        ),
    ):
        (run / sub).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run / sub / f"{arm}_{row0}.npz", **z)
    return [
        {"arm": arm, "row": int(r), "target_gps": None if not np.isfinite(g) else float(g)}
        for r, g in zip(rows, gps, strict=True)
    ]


def make_run(tmp_path, n_blip_clean=60, n_scat_clean=60, blip_flag_clean=0.9, seed=0):
    """R1: 10 clean bins (6 windows, no S_A flag), 10 bad bins (6, all flagged), one
    mixed bin with exactly 4 windows, one bin with 3 windows; R2 rows in clean, bad and
    no-R1 bins; R0 without GPS."""
    rng = np.random.default_rng(seed)
    run = tmp_path / "phase6"
    clean, bad = range(100, 110), range(200, 210)
    r1_gps = [b * B + 10 * k for b in clean for k in range(6)] + [
        b * B + 10 * k for b in bad for k in range(6)
    ]
    r1_fa = [False] * 60 + [True] * 60
    r1_gps += [300 * B + 10 * k for k in range(4)] + [400 * B + 10 * k for k in range(3)]
    r1_fa += [True, True, False, False] + [True, False, False]
    r1_fb = rng.random(len(r1_gps)) < 0.3
    table = _arm(run, "R1", r1_gps, r1_fa, r1_fb, rng)
    bg = (
        [clean[k % 10] * B + 1 + k for k in range(n_blip_clean)]
        + [bad[k % 10] * B + 1 + k for k in range(40)]
        + [900 * B + k for k in range(5)]
    )
    bfa = list(rng.random(n_blip_clean) < blip_flag_clean) + [True] * 45
    table += _arm(run, "R2-blip", bg, bfa, rng.random(len(bg)) < 0.5, rng, oracle=True)
    sg = [clean[k % 10] * B + 2 + k for k in range(n_scat_clean)] + [
        bad[k % 10] * B + 2 + k for k in range(30)
    ]
    line = np.arange(len(sg)) % 3 == 0  # every third scatter row carries the L1 line
    sfb = np.where(line, True, rng.random(len(sg)) < 0.5)  # line rows always S_B-flagged
    table += _arm(run, "R2-scatter", sg, rng.random(len(sg)) < 0.8, sfb, rng, line=line)
    table += _arm(run, "R0", [np.nan] * 30, rng.random(30) < 0.02, rng.random(30) < 0.02, rng)
    sel = run / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    (sel / "table.json").write_text(json.dumps(table))
    counts = {a: sum(r["arm"] == a for r in table) for a in an.ARMS}
    (sel / "record.json").write_text(
        json.dumps({"blocks": [], "arms": {a: {"n": n} for a, n in counts.items()}})
    )
    (run / "check.json").write_text(json.dumps({"all_finite": True}))
    return run


# ---------------------------------------------------------------- phase6_analyse


def test_status_edge_cases():
    r1_gps = np.array([B * 1 + k for k in range(4)] + [B * 2 + k for k in range(3)], float)
    r1_fa = np.array([False, False, False, False, True, True, True])
    st, table = an.status_of_rows(r1_gps, r1_fa, np.array([B + 50, 2 * B + 50, 3 * B + 50]))
    assert table[1.0]["n_R1"] == 4 and table[1.0]["status"] == "clean"  # exactly 4 windows counts
    assert table[2.0]["status"] == "R1_n<4"  # 3 windows: no status, not clean
    assert list(st) == ["clean", "R1_n<4", "no_R1"]  # no R1 window: not clean
    # cutoffs are strict: rate exactly 0.1 is mixed, exactly 0.9 is mixed
    g = np.array([B * 5 + k for k in range(10)], float)
    for k, want in ((1, "mixed"), (9, "mixed"), (0, "clean"), (10, "bad")):
        f = np.arange(10) < k
        assert an.status_of_rows(g, f, g[:1])[0][0] == want


def test_f2_ddof0_and_p_formula(monkeypatch):
    bins = np.repeat([1.0, 2.0, 3.0, 4.0], 5)
    flags = np.array([1] * 5 + [0] * 5 + [1, 1, 0, 0, 0] + [1, 0, 0, 0, 0], bool)
    r = an.test_f2(bins, flags)
    rates = np.array([1.0, 0.0, 0.4, 0.2])
    assert r["observed_variance"] == pytest.approx(np.var(rates, ddof=0))
    assert r["observed_variance"] != pytest.approx(np.var(rates, ddof=1))
    assert r["p"] == (1 + r["n_shuffles_ge_observed"]) / 2001
    assert r["n_shuffles"] == 2000 and r["n_bins"] == 4
    # p is never 0 and is computed from the seeded generator: deterministic
    assert r == an.test_f2(bins, flags) and r["p"] >= 1 / 2001
    # bins with fewer than 4 windows are left out
    r2 = an.test_f2(
        np.concatenate([bins, [9.0, 9.0, 9.0]]), np.concatenate([flags, [True, True, True]])
    )
    assert (
        r2["n_bins"] == 4
        and r2["n_rows"] == 20
        and r2["observed_variance"] == r["observed_variance"]
    )


def test_f2_constant_flags_p_is_one():
    r = an.test_f2(np.repeat([1.0, 2.0], 5), np.zeros(10, bool))
    assert r["observed_variance"] == 0.0 and r["n_shuffles_ge_observed"] == 2000 and r["p"] == 1.0


def test_f1_and_clean_binomial_branches():
    f1 = an.test_f1(np.array([True] * 100 + [False] * 200))
    assert f1["tested"] and f1["alternative"] == "greater" and f1["p0"] == 0.05 and f1["reject_h0"]
    assert f1["alpha"] == 0.01
    under = an.test_clean_binomial(np.ones(49, bool), 0.5)
    assert (
        not under["tested"]
        and not under["reject_h0"]
        and under["note"] == "underpowered, not tested"
    )
    ok = an.test_clean_binomial(np.ones(50, bool), 0.5)
    assert ok["tested"] and ok["n"] == 50 and ok["reject_h0"]


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_f5_branches_and_zero_handling():
    nt = an.test_f5(-np.ones(99))
    assert not nt["tested"] and not nt["reject_h0"] and "fewer than 100" in nt["note"]
    u = np.concatenate([-np.ones(80), np.zeros(30)])
    r = an.test_f5(u)
    assert r["tested"] and r["n_flagged"] == 110 and r["n_effective"] == 80 and r["reject_h0"]
    z = an.test_f5(np.zeros(120))  # every u is 0: wilcox drops all; no rejection
    assert z["tested"] and z["n_effective"] == 0 and not z["reject_h0"]


def test_analyse_end_to_end(tmp_path):
    run = make_run(tmp_path)
    s = an.analyse(run)
    t = s["tests"]
    assert set(t) == {"F1", "F2", "F3", "F4", "F5", "alpha"} and t["alpha"] == 0.01
    assert t["F3"]["n"] == 60 and t["F4"]["n"] == 60  # clean-bin rows only
    assert t["F1"]["n"] == 127  # every R1 row
    assert t["F2"]["n_bins"] == 21  # 20 bins of 6 and the bin of exactly 4
    assert t["F5"]["n_flagged"] == int(np.sum(ph5.load_arm(run, "scores", "R2-blip")["flag_a"]))
    assert s["descriptive"]["bins_by_status"] == {"clean": 10, "mixed": 1, "bad": 10, "R1_n<4": 1}
    assert "no_R1" in s["descriptive"]["arms"]["R2-blip"]
    assert s["inputs"]["thresholds_sha256"] == an.SHA_THRESHOLDS
    assert s["inputs"]["selection_4c_sha256"] == an.SHA_SELECTION_4C
    assert "R0" in s["r0_note"]


def test_analyse_underpowered_clean_arms(tmp_path):
    s = an.analyse(make_run(tmp_path, n_blip_clean=20, n_scat_clean=49))
    assert s["tests"]["F3"]["note"] == s["tests"]["F4"]["note"] == "underpowered, not tested"


def test_stored_flags_must_match_thresholds(tmp_path):
    run = make_run(tmp_path)
    f = run / "scores" / "R1_55000.npz"
    z = dict(np.load(f))
    z["flag_a"] = ~z["flag_a"]
    np.savez(f, **z)
    with pytest.raises(an.GuardError, match="flag_a"):
        an.analyse(run)


def test_render_is_generated_block(tmp_path):
    s = an.analyse(make_run(tmp_path))
    s["code"] = {"commit": "abcdef1234"}
    block = an.render(json.loads(json.dumps(s, allow_nan=True)))
    assert block.startswith(an.BEGIN) and block.endswith(an.END)
    for k in ("F1", "F2", "F3", "F4", "F5", "descriptive"):
        assert k in block


# ---------------------------------------------------------------- phase6_posthoc_o3a


def o3a_inputs(tmp_path):
    """A Phase 5-like run with matching summary.json and post_hoc.json."""
    run = make_run(tmp_path)
    summary = {"arms": {}}
    for a in ph.ARMS:
        z = ph5.load_arm(run, "scores", a)
        u = ph5.mc_bias(z["ungated_median"], z["ungated_std"], z["theta"])
        summary["arms"][a] = {"tpr_S_A": float(np.mean(z["s_a"] > TH["S_A"])), "tpr_S_B": float(np.mean(z["s_b"] > TH["S_B"])),
                              "ungated": {"median_abs_bias": {"chirp_mass": float(np.median(u))}}}  # fmt: skip
    post_hoc = json.loads(json.dumps(ph5.analyse(run, TH, summary), allow_nan=True))
    return run, summary, post_hoc


def test_wilson_known_values():
    w = ph.wilson(5, 10)
    assert (
        w["rate"] == 0.5
        and w["lo"] == pytest.approx(0.2366, abs=1e-4)
        and w["hi"] == pytest.approx(0.7634, abs=1e-4)
    )
    assert ph.wilson(0, 20)["lo"] == 0.0 and ph.wilson(20, 20)["hi"] == 1.0
    assert ph.wilson(0, 0)["rate"] is None


def test_roc_points_and_auc():
    pos, neg = np.array([3.0, 2.0, 2.0, 1.0]), np.array([2.0, 0.0, 0.0])
    r = ph.roc(pos, neg)
    assert r["fpr"][0] == r["tpr"][0] == 0.0 and r["fpr"][-1] == r["tpr"][-1] == 1.0
    assert np.trapezoid(r["tpr"], r["fpr"]) == pytest.approx(r["auc"])


def test_posthoc_end_to_end_and_bootstrap_determinism(tmp_path):
    run, summary, post_hoc = o3a_inputs(tmp_path)
    r = ph.analyse(run, TH, summary, post_hoc)
    assert r["label"].startswith("POST HOC")
    assert len(r["sensitivity_grid"]) == 9
    base = [
        c
        for c in r["sensitivity_grid"]
        if (c["clean_below"], c["bad_above"], c["bin_s"]) == ph.BASELINE
    ]
    assert len(base) == 1 and base[0]["permutation"] == post_hoc["permutation"]
    assert set(r["flag_rates_wilson"]["R2-blip"]) >= {"all", "clean", "bad", "no_R1"}
    assert set(r["median_bias"]["R2-blip"]["all"]) >= {"ungated", "gated", "oracle", "m2_change"}
    assert "oracle" not in r["median_bias"]["R1"]["all"]
    # the no_R1 blip group has 5 rows: skipped and listed
    assert {"arm": "R2-blip", "group": "no_R1", "rows": "group", "n": 5} in r["bootstrap_skipped"]
    assert "ci95" not in r["median_bias"]["R2-blip"]["no_R1"]["ungated"]["chirp_mass"]
    assert "ci95" in r["median_bias"]["R2-blip"]["all"]["ungated"]["chirp_mass"]
    roc_c = r["roc"]["R2-blip"]["clean_bins"]
    assert roc_c["S_A"]["circular"] and not roc_c["S_B"]["circular"]
    assert not r["roc"]["R2-blip"]["overall"]["S_A"]["circular"]
    assert roc_c["S_A"]["n_neg"] == 60 and r["roc"]["R2-blip"]["overall"]["S_A"]["n_neg"] == 127
    # bootstrap is deterministic with the fixed seed
    r2 = ph.analyse(run, TH, summary, post_hoc)
    assert json.dumps(r, allow_nan=True) == json.dumps(r2, allow_nan=True)


def test_bootstrap_depends_on_seed(tmp_path, monkeypatch):
    run, summary, post_hoc = o3a_inputs(tmp_path)
    # medians of resamples take few distinct values, so compare every interval at once
    a = json.dumps(ph.analyse(run, TH, summary, post_hoc)["median_bias"], allow_nan=True)
    monkeypatch.setattr(ph, "BOOT_SEED", 1)
    b = json.dumps(ph.analyse(run, TH, summary, post_hoc)["median_bias"], allow_nan=True)
    assert a != b


def test_posthoc_guard_summary_mismatch(tmp_path):
    run, summary, post_hoc = o3a_inputs(tmp_path)
    summary["arms"]["R1"]["tpr_S_A"] += 0.01
    with pytest.raises(ph.GuardError, match="flag rates"):
        ph.analyse(run, TH, summary, post_hoc)
    run, summary, post_hoc = o3a_inputs(tmp_path / "b")
    summary["arms"]["R2-blip"]["ungated"]["median_abs_bias"]["chirp_mass"] += 0.01
    with pytest.raises(ph.GuardError, match="M_c bias"):
        ph.analyse(run, TH, summary, post_hoc)


def test_posthoc_guard_post_hoc_mismatch(tmp_path):
    run, summary, post_hoc = o3a_inputs(tmp_path)
    post_hoc["permutation"]["p"] = 0.5
    with pytest.raises(ph.GuardError, match="post_hoc.json"):
        ph.analyse(run, TH, summary, post_hoc)


def test_baseline_cell_guard(tmp_path):
    run, summary, post_hoc = o3a_inputs(tmp_path)
    r = ph.analyse(run, TH, summary, post_hoc)
    base = next(
        c
        for c in r["sensitivity_grid"]
        if (c["clean_below"], c["bad_above"], c["bin_s"]) == ph.BASELINE
    )
    ph.check_baseline(base, post_hoc)
    for mutate in (lambda c: c["bins_by_status"].update(clean=0),
                   lambda c: c["permutation"].update(observed_variance=0.0),
                   lambda c: c["arms"]["R2-blip"]["clean"].update(n=1),
                   lambda c: c["arms"]["R1"].pop("mixed")):  # fmt: skip
        c = json.loads(json.dumps(base))
        mutate(c)
        with pytest.raises(ph.GuardError, match="baseline cell"):
            ph.check_baseline(c, post_hoc)


# ---------------------------------------------------------------- Amendment B1


def test_b1_band_is_the_check_stage_top_band():
    _, info = an.l1_top_band_variance(_data(1, np.random.default_rng(0)), an.band_grid())
    assert info["band_index"] == 7 and info["detector"] == "L1"
    assert info["band_hz"] == pytest.approx([341.3815, 512.0], abs=1e-3)


def test_b1_matches_check_datum_and_separates_line_rows(tmp_path):
    run = make_run(tmp_path)
    s = an.analyse(run)
    b1 = s["amendment_B1"]
    dm = ph5.load_arm(run, "datums", "R2-scatter")
    cc = _script("phase5_check_convention")
    want = [cc.check_datum(d, an.band_grid())["variance_per_component"][1][7] for d in dm["data"]]
    got, _ = an.l1_top_band_variance(dm["data"], an.band_grid())
    assert np.array_equal(got, want)  # the check stage's computation, reused
    n = len(dm["row"])
    n_line = int(np.sum(np.arange(n) % 3 == 0))
    v = b1["variance"]
    assert v["R2-scatter"]["fraction_above_10"] == pytest.approx(n_line / n)
    assert v["R1"]["fraction_above_10"] == 0.0 and 0.8 < v["R1"]["median"] < 1.2
    assert sum(x["n"] for x in b1["variance_by_block_R2-scatter"].values()) == n
    r = b1["S_B_flag_rate"]["R2-scatter"]
    assert r["all"]["L1_line"]["n"] == n_line and r["all"]["L1_line"]["rate"] == 1.0
    assert r["all"]["L1_line"]["n"] + r["all"]["other"]["n"] == n
    assert r["clean"]["L1_line"]["n"] + r["clean"]["other"]["n"] == s["tests"]["F4"]["n"]
    assert b1["S_B_flag_rate"]["R1"]["all"]["L1_line"]["n"] == 0
    assert "not recorded" in b1["S_B_dominant_detector_band"]


def test_b1_leaves_the_frozen_tests_unchanged(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    with_b1 = an.analyse(run)
    monkeypatch.setattr(an, "amendment_b1", lambda *a, **k: {})
    assert an.analyse(run)["tests"] == with_b1["tests"]


def test_b1_wilson():
    w = an.wilson(5, 10)
    assert w["ci95"] == pytest.approx([0.2366, 0.7634], abs=1e-4)
    assert an.wilson(0, 0)["rate"] is None


# ---------------------------------------------------------------- rendering rules


def test_render_p_underflow_and_f2_floor(tmp_path):
    s = an.analyse(make_run(tmp_path))
    s["code"] = {"commit": "037f707"}
    s["tests"]["F1"]["p"] = 0.0
    s["tests"]["F2"].update(n_shuffles=2000, n_shuffles_ge_observed=0, p=1 / 2001)
    out = an.render(s)
    f1 = next(x for x in out.splitlines() if x.startswith("- F1"))
    assert "p = below 1e-300 (floating-point underflow)" in f1 and "p = 0;" not in f1
    f2 = next(x for x in out.splitlines() if x.startswith("- F2"))
    assert "none of 2000 shuffles reached the observed value; p = 1/2001" in f2


def test_render_rules_leave_other_values_alone():
    assert an.fmt_p(2.8e-45) == "2.8e-45" and an.fmt_p(None) == "—"
    f2 = {"n_shuffles": 2000, "n_shuffles_ge_observed": 7, "p": 8 / 2001}
    assert an.f2_text(f2) == "7 of 2000 shuffles >= observed, p = 0.004"


def test_post_hoc_json_is_strict_and_nan_matches_null():
    """post_hoc.json holds null, not NaN; the reproduction check treats the two as equal."""
    text = (ROOT / "docs/results/phase5/post_hoc.json").read_text()

    def reject(c):
        raise ValueError(c)

    json.loads(text, parse_constant=reject)
    assert ph5.nan_to_none({"a": [float("nan"), 1.0]}) == {"a": [None, 1.0]}
    assert ph._same({"x": float("nan")}, {"x": None})
    assert not ph._same({"x": 0.0}, {"x": None})
