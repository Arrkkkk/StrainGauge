"""Phase 4c contamination: design, glitches, drift, paired metrics (BLUEPRINT.md 14.6).

All tests are offline, on synthetic data, the analytic PSD of ``conftest`` and a small
untrained flow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import T_TRIGGER, analytic_psd  # noqa: E402

from straingauge.data import load_config, tukey_power_correction
from straingauge.data.whiten import inner_product
from straingauge.evaluate.injections import (
    add_noise,
    fresh_intrinsics,
    injection_signals,
    to_training_frame,
)
from straingauge.robustness import design as D
from straingauge.robustness import paired as PM
from straingauge.robustness.contamination import noise_states, row_datum, row_noise
from straingauge.robustness.drift import apply_drift, mismatch, psd_ratio
from straingauge.robustness.glitches import (
    arrival_times,
    draw_shape,
    glitch_norm,
    in_segment_fraction,
    make_glitch,
    projection_summary,
    segment_times,
)
from straingauge.sim.noise import coloured_noise
from straingauge.sim.projection import DetectorNetwork
from straingauge.sim.waveforms import band_frequencies

ROOT = Path(__file__).resolve().parents[1]
DETS = ("H1", "L1")


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(ROOT / "configs" / "phase2.yaml")
    s, w = cfg["segment"], cfg["waveform"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    c = tukey_power_correction(int(s["duration"] * s["sample_rate"]), s["tukey_alpha"])
    freqs = np.linspace(0, 2048, 8193)
    psd = {"H1": analytic_psd(freqs), "L1": 1.3 * analytic_psd(freqs * 1.05)}
    S = np.stack([np.interp(band, freqs, psd[d]) for d in DETS])
    sigma = np.sqrt(c * S / (4.0 * w["delta_f"]))
    sig = injection_signals(cfg, freqs, psd, DETS, T_TRIGGER, fresh_intrinsics(cfg, 4, 3), 11)
    return {
        "cfg": cfg,
        "seg": s,
        "band": band,
        "sigma": sigma,
        "sig": sig,
        "freqs": freqs,
        "psd": psd,
    }


def tiny_model():
    from straingauge.models.flow import PosteriorModel

    torch.manual_seed(0)
    bounds = [(15.0, 60.0), (0.125, 1.0), (-0.9, 0.9), (100.0, 2000.0), (-1.0, 1.0)]
    return PosteriorModel(
        bounds,
        2,
        16,
        {"rank": 4, "width": 16, "blocks": 1, "out_features": 8},
        {"transforms": 2, "bins": 4, "hidden": [16]},
    )


# ----------------------------------------------------------------------------- design


def test_grid_counts():
    cells = D.grid_cells()
    strat = [c for c in cells if not c.headline]
    assert sum(c.is_glitch for c in strat) == 168
    assert sum(not c.is_glitch for c in strat) == 27
    head = [c for c in cells if c.headline]
    assert len(head) == 4 + 9 + 2
    assert len({c.name for c in cells}) == len(cells)


def test_selection_strata_and_headline():
    rows = np.arange(100, 3100)
    snr = np.random.default_rng(0).uniform(5, 45, rows.size)
    sel = D.selection(rows[::-1], snr[::-1])  # order of input does not matter
    assert sel["headline"]["rows"] == rows[:1000].tolist()
    for st, (lo, hi) in zip(sel["strata"], D.STRATA, strict=True):
        r = np.array(st["rows"])
        assert len(r) == 200 and np.all(np.diff(r) > 0)
        assert np.all((snr[r - 100] >= lo) & (snr[r - 100] < hi))
        assert r[-1] == rows[(snr >= lo) & (snr < hi)][199]


def test_seed_function_deterministic_and_distinct():
    a = draw_shape("scatter", "H1", 55020)
    b = draw_shape("scatter", "H1", 55020)
    for k in ("centres", "f0", "phase", "amplitude"):
        np.testing.assert_array_equal(a[k], b[k])
    for other in (draw_shape("scatter", "H1", 55021), draw_shape("scatter", "L1", 55020)):
        assert not np.array_equal(a["phase"], other["phase"])
    assert draw_shape("blip", "H1", 1)["phase"][0] != draw_shape("blip", "H1", 2)["phase"][0]
    seeds = {D.torch_seed(c, r) for c in (D.FLOW_CODE, D.FLOOR_CODE) for r in range(50)}
    assert len(seeds) == 100
    assert D.torch_seed(D.FLOW_CODE, 7) == D.torch_seed(D.FLOW_CODE, 7)


def test_shape_draw_ranges():
    for r in range(200):
        b = draw_shape("blip", "H1", r)
        assert b["f0"][0] in (60.0, 150.0, 300.0) and b["q"][0] in (3.0, 10.0)
        np.testing.assert_allclose(b["sigma_t"], b["q"] / (2 * np.pi * b["f0"]))
        s = draw_shape("scatter", "H1", r)
        n = len(s["centres"])
        assert n in (2, 3) and np.all(s["sigma_t"] == 0.4) and np.ptp(s["f0"]) == 0
        assert 15 <= s["f0"][0] <= s["f_max"] and s["f_max"] in (25.0, 40.0, 60.0)
        gaps = np.diff(s["centres"])
        assert np.all((gaps >= 0.7) & (gaps <= 1.2))
        assert s["centres"][0] + s["centres"][-1] == pytest.approx(0, abs=1e-12)
        assert np.all((s["amplitude"] >= 0.5) & (s["amplitude"] <= 1))


# ---------------------------------------------------------------------------- glitches


@pytest.mark.parametrize("family", ["blip", "scatter"])
def test_rho_normalisation(setup, family):
    """rho_g = sqrt(<g_w, g_w>) of the in-segment windowed whitened glitch, with the
    pipeline's own to_training_frame and inner_product."""
    shape = draw_shape(family, "H1", 3)
    for off, rho in ((0.0, 20.0), (-2.0, 5.0), (0.5, 50.0)):
        g = make_glitch(
            shape, setup["seg"], T_TRIGGER, T_TRIGGER + 0.01, off, rho, setup["sigma"][0]
        )
        gw = to_training_frame(g[None], setup["sigma"][0], setup["seg"])[0]
        assert abs(np.sqrt(inner_product(gw, gw)) - rho) < 1e-10
        assert abs(glitch_norm(g, setup["sigma"][0], setup["seg"]) - rho) < 1e-10


@pytest.mark.parametrize("det", [0, 1])
def test_glitch_timing(setup, det):
    """Peak at merger arrival (per detector and row) + offset, to one sample."""
    fs = setup["seg"]["sample_rate"]
    net = DetectorNetwork(DETS, T_TRIGGER)
    ra, dec, dtc = np.array([0.3, 2.0]), np.array([0.5, -0.7]), np.array([0.04, -0.07])
    t_arr = arrival_times(net, ra, dec, T_TRIGGER, dtc)
    for i in range(2):
        shape = dict(draw_shape("blip", DETS[det], i))
        shape["phase"] = np.zeros(1)
        shape["f0"], shape["sigma_t"] = np.array([150.0]), np.array([10 / (2 * np.pi * 150)])
        for off in (-0.5, 0.0, 0.25):
            g = make_glitch(
                shape, setup["seg"], T_TRIGGER, t_arr[i, det], off, 10.0, setup["sigma"][det]
            )
            t = segment_times(setup["seg"], T_TRIGGER)
            assert abs(t[np.argmax(g)] - (t_arr[i, det] + off)) <= 1.0 / fs


def test_arrival_times_per_detector_and_row():
    net = DetectorNetwork(DETS, T_TRIGGER)
    ra, dec, dtc = np.array([0.3, 2.0]), np.array([0.5, -0.7]), np.array([0.04, -0.07])
    t = arrival_times(net, ra, dec, T_TRIGGER, dtc)
    tc = torch.tensor(T_TRIGGER + dtc, dtype=torch.float64)
    ref = net.time_delays(torch.tensor(ra), torch.tensor(dec), tc).numpy()
    # absolute GPS times ~1.2e9 s carry float64 spacing ~2.4e-7 s (one sample: 2.4e-4 s)
    np.testing.assert_allclose(t - (T_TRIGGER + dtc)[:, None], ref, atol=1e-6)
    assert abs(t[0, 0] - t[0, 1]) > 1e-4 and abs(t[0, 0] - t[1, 0]) > 1e-4


def test_same_shape_across_strengths_and_offsets(setup):
    """Strength rescales and offset shifts the same shape (sample-aligned offsets)."""
    s, sg = setup["seg"], setup["sigma"][0]
    shape = draw_shape("blip", "H1", 42)
    t0 = T_TRIGGER - 0.5
    a = make_glitch(shape, s, T_TRIGGER, t0, 0.0, 20.0, sg)
    np.testing.assert_allclose(
        make_glitch(shape, s, T_TRIGGER, t0, 0.0, 50.0, sg), 2.5 * a, rtol=1e-12, atol=1e-30
    )
    b = make_glitch(shape, s, T_TRIGGER, t0, 0.25, 20.0, sg)
    k = int(0.25 * s["sample_rate"])
    corr = np.dot(a[:-k], b[k:]) / np.sqrt(np.dot(a[:-k], a[:-k]) * np.dot(b[k:], b[k:]))
    assert corr == pytest.approx(1.0, abs=1e-9)


def test_in_segment_fraction(setup):
    s = setup["seg"]
    start = T_TRIGGER - s["before"]
    shape = {
        "centres": np.zeros(1),
        "f0": np.array([30.0]),
        "sigma_t": np.array([0.4]),
        "phase": np.zeros(1),
        "amplitude": np.ones(1),
    }
    # centred on the segment start: half the (symmetric) energy is inside
    assert in_segment_fraction(shape, s, T_TRIGGER, start, 0.0) == pytest.approx(0.5, abs=2e-3)
    assert in_segment_fraction(shape, s, T_TRIGGER, T_TRIGGER - 1, 0.0) == pytest.approx(1.0)
    assert in_segment_fraction(shape, s, T_TRIGGER, start - 5, 0.0) < 1e-6


def test_eta_identity_and_random():
    rng = np.random.default_rng(1)
    F, k = 300, 30
    g = rng.normal(size=F) + 1j * rng.normal(size=F)
    h = rng.normal(size=F) + 1j * rng.normal(size=F)
    eye = np.eye(2 * F)
    assert projection_summary(g, h, eye, eye)["eta"] == pytest.approx(1.0)
    w = rng.normal(size=(k, 2 * F))
    q = np.linalg.qr(w.T)[0]
    etas = [
        projection_summary(rng.normal(size=F) + 1j * rng.normal(size=F), h, q, w)["eta"]
        for _ in range(400)
    ]
    # mean of a Beta(k/2, F - k/2) variable is k / 2F; 400 draws: se ~ 0.0009
    assert np.mean(etas) == pytest.approx(k / (2 * F), abs=0.005)


# ------------------------------------------------------------------------------- drift


def test_drift_filter_matches_redrawn_noise(setup):
    """Recolouring a draw equals drawing the same random numbers with S_true."""
    s = setup["seg"]
    fs, n = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    f = np.fft.rfftfreq(n, 1 / fs)
    base = analytic_psd(f)
    clean = coloured_noise(f, base, n, fs, np.random.default_rng(5))
    for fam, v in (("amplitude", 1.25), ("amplitude", 0.8), ("tilt", 0.5), ("tilt", -0.25)):
        true = base * psd_ratio(f, fam, v)
        ref = coloured_noise(f, true, n, fs, np.random.default_rng(5))
        np.testing.assert_allclose(
            apply_drift(clean, fs, fam, v), ref, rtol=1e-9, atol=1e-12 * np.abs(ref).max()
        )
    assert apply_drift(clean, fs, "amplitude", 1.0) is clean
    assert apply_drift(clean, fs, "tilt", 0.0) is clean


def test_mismatch_values():
    band = np.linspace(20, 512, 100)
    w = np.ones_like(band)
    assert mismatch(band, w, "amplitude", 1.5) == pytest.approx(np.log(1.5))
    assert mismatch(band, w, "amplitude", 0.8) == pytest.approx(abs(np.log(0.8)))
    w = np.zeros_like(band)
    w[np.argmin(abs(band - 200))] = 1
    f = band[np.argmin(abs(band - 200))]
    assert mismatch(band, w, "tilt", -0.5) == pytest.approx(0.5 * np.log(f / 100))


# ------------------------------------------------------------------ data and identity


def test_clean_rebuild_is_bitwise_phase4a(setup):
    sig = setup["sig"]
    ref = add_noise(sig, "full", 77)
    st = noise_states(sig, 77)
    hw = sig["hw"].numpy()
    got = np.stack(
        [
            row_datum(hw[i], sig["sigma"], sig["band"], sig["segment"], row_noise(sig, st[i]))
            for i in range(len(hw))
        ]
    )
    np.testing.assert_array_equal(got, ref)


def test_identity_cells(setup):
    """rho_g = 0, A = 1, beta = 0: datum bitwise equal; paired metrics exactly zero."""
    sig, s = setup["sig"], setup["seg"]
    hw = sig["hw"].numpy()
    st = noise_states(sig, 5)
    model = tiny_model()
    for i in range(2):
        n = row_noise(sig, st[i])
        clean = row_datum(hw[i], sig["sigma"], sig["band"], s, n)
        g = make_glitch(
            draw_shape("blip", "H1", i), s, T_TRIGGER, T_TRIGGER, 0.0, 0.0, sig["sigma"][0]
        )
        assert not g.any()
        variants = [
            row_datum(hw[i], sig["sigma"], sig["band"], s, n, glitch=g, glitch_detector=0),
            row_datum(hw[i], sig["sigma"], sig["band"], s, n, drift=("amplitude", 1.0)),
            row_datum(hw[i], sig["sigma"], sig["band"], s, n, drift=("tilt", 0.0)),
        ]
        sky = sig["sky"][i : i + 1].astype(np.float32)
        a = PM.shared_z_samples(model, clean[None, :, :16], sky, 200, [D.torch_seed(9001, i)])
        for v in variants:
            np.testing.assert_array_equal(v, clean)
            b = PM.shared_z_samples(model, v[None, :, :16], sky, 200, [D.torch_seed(9001, i)])
            assert np.all(PM.paired_shift(a, b) == 0)
            assert np.all(PM.js_matrix(a, b) == 0)


def test_shared_z_same_seed_same_samples_and_independent_seeds():
    model = tiny_model()
    rng = np.random.default_rng(0)
    d = (rng.normal(size=(1, 2, 16)) + 1j * rng.normal(size=(1, 2, 16))).astype(np.complex64)
    sky = np.array([[0.4, 0.2]], dtype=np.float32)
    a = PM.shared_z_samples(model, d, sky, 2000, [123])
    np.testing.assert_array_equal(a, PM.shared_z_samples(model, d, sky, 2000, [123]))
    b = PM.shared_z_samples(model, d, sky, 2000, [124])
    assert not np.array_equal(a, b)
    # independent draws: sample correlation ~ N(0, 1/sqrt(2000)) -> |r| < 0.1 (4.5 sigma)
    for j in range(5):
        assert abs(np.corrcoef(a[0, :, j], b[0, :, j])[0, 1]) < 0.1
    # contaminated context, same seed: base samples are shared (same model.sample law)
    d2 = d * 1.5
    c = PM.shared_z_samples(model, d2, sky, 2000, [123])
    assert np.corrcoef(a[0, :, 0], c[0, :, 0])[0, 1] > 0.5


# ----------------------------------------------------------------------- paired metrics


def test_paired_shift_of_shifted_gaussian():
    rng = np.random.default_rng(2)
    clean = rng.normal(size=(3, 1000, 2))
    cont = clean + np.array([0.5, -1.0])
    np.testing.assert_allclose(
        PM.paired_shift(clean, cont), np.array([0.5, -1.0]) / clean.std(axis=1), rtol=1e-12
    )


def test_js_floor_behaviour():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(20, 1000, 1)), rng.normal(size=(20, 1000, 1))
    floor = PM.js_matrix(a, b)
    assert np.all(PM.js_matrix(a, a) == 0)
    # two 1,000-sample draws of one law with 50 bins: JS a few 1e-2 bits at most
    assert np.all(floor > 0) and np.all(floor < 0.06)
    far = PM.js_matrix(a, a + 3.0)
    assert np.all(far > PM.js_threshold(floor))
    np.testing.assert_array_equal(PM.js_threshold(np.array([0.001, 0.01])), [0.01, 0.03])


def test_robust_cell_rule_and_breakdown():
    names = list(PM.PRIMARY) + list(PM.SECONDARY)
    rng = np.random.default_rng(4)
    floor = np.full((200, 5), 0.02)
    small = rng.normal(0, 0.05, (200, 5))
    ok = PM.cell_summary(small, np.zeros((200, 5)), floor, names)
    assert ok["robust"]
    big = small.copy()
    big[:, 0] += 0.5
    assert not PM.cell_summary(big, np.zeros((200, 5)), floor, names)["robust"]
    js = np.zeros((200, 5))
    js[:30, 1] = 1.0  # 15% above max(3 x floor, 0.01) on d_L
    assert not PM.cell_summary(small, js, floor, names)["robust"]
    js[:30, 1], js[:30, 2] = 0.0, 1.0  # secondary parameters do not decide
    assert PM.cell_summary(small, js, floor, names)["robust"]
    # CI rule: median |shift| small but mean shift CI outside +-0.2
    skew = np.where(np.arange(200)[:, None] < 60, 1.0, 0.0) * np.array([1, 0, 0, 0, 0])
    assert not PM.cell_summary(skew, np.zeros((200, 5)), floor, names)["robust"]
    br = PM.breakdown([20, 5, 50, 10], [False, True, False, True])
    assert br["breakdown"] == 20 and br["below"] == 10 and br["above"] == 50
    assert PM.breakdown([5, 10], [True, True])["note"] == "not reached at the largest strength"
    assert PM.breakdown([5, 10, 20], [True, False, True])["breakdown"] == 10  # no monotonicity


def test_confirmatory_helpers():
    rng = np.random.default_rng(5)
    a = rng.normal(0.5, 0.2, 600)
    c1 = PM.test_c1(a, rng.normal(0, 0.05, 600))
    assert c1["reject"] and c1["alpha"] == 0.0125 and c1["n"] == 600
    assert not PM.test_c1(rng.normal(0, 0.05, 600), a)["reject"]
    names = list(PM.PRIMARY) + list(PM.SECONDARY)
    sh = rng.normal(0, 0.05, (600, 5))
    sh[:, 0] += 1.0
    assert PM.test_c2(sh, names, "chirp_mass")["reject"]
    assert not PM.test_c2(sh, names, "luminosity_distance")["reject"]
    m = np.arange(9.0)
    c3 = PM.test_c3(m, 2 * m + 1)
    assert c3["rho"] == pytest.approx(1.0) and c3["reject"] and c3["n"] == 9
    assert not PM.test_c3(m, -m)["reject"]


def test_t_interval_and_max_pp_deviation():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    lo, hi = PM.t_interval(x)
    # t_{0.975, 3} = 3.182446; se = 1.290994 / 2
    assert lo == pytest.approx(2.5 - 3.182446 * 0.645497, abs=1e-5)
    assert hi == pytest.approx(2.5 + 3.182446 * 0.645497, abs=1e-5)
    assert PM.max_pp_deviation(np.full(100, 0.5)) == pytest.approx(0.5, abs=0.01)


def test_write_selection_from_phase4a_shards(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "run_contamination", ROOT / "scripts" / "run_contamination.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = {
        "weights_sha256": "x",
        "seed": 1,
        "shard_size": 1500,
        "n": 3000,
        "rows": [100, 3100],
        "parameters": ["a"],
    }
    (tmp_path / "run.json").write_text(json.dumps(meta))
    snr = np.random.default_rng(0).uniform(5, 45, 3000)
    for k in range(2):
        sl = slice(1500 * k, 1500 * (k + 1))
        np.savez(tmp_path / f"shard_{k:04d}.npz", rows=np.arange(100, 3100)[sl], snr=snr[sl])
    sel = mod.write_selection(tmp_path, tmp_path / "selection.json")
    assert sel == json.loads((tmp_path / "selection.json").read_text())
    assert sel["phase4a"]["seed"] == 1 and sel["headline"]["rows"][0] == 100
    assert [len(s["rows"]) for s in sel["strata"]] == [200, 200, 200]


def _runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_contamination", ROOT / "scripts" / "run_contamination.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_clean_records_matches_per_row_reads_with_linear_memory(tmp_path):
    """Same values as the per-row ``z[key][j]`` reads of commit 0af150e, but every row
    is a view into one array per key (memory linear in the rows, not quadratic)."""
    import json

    rng = np.random.default_rng(0)
    n = 40
    arrays = {
        "rows": np.arange(1000, 1000 + n),
        "hw": rng.normal(size=(n, 2, 30)) + 1j * rng.normal(size=(n, 2, 30)),
        "samples": rng.normal(size=(n, 50, 5)),
        "log_q": rng.normal(size=n),
        "states": np.array([json.dumps({"i": i}) for i in range(n)]),
        "replay_s": np.array(1.5),
    }
    path = tmp_path / "shard_0000.npz"
    np.savez(path, **arrays)
    rec = _runner().load_clean_records(path)
    z = np.load(path)
    bases = set()
    for j, r in enumerate(arrays["rows"].tolist()):
        for key in ("rows", "hw", "samples", "log_q"):
            old = z[key][j]
            assert np.array_equal(rec[r][key], old) and rec[r][key].dtype == old.dtype
            if isinstance(rec[r][key], np.ndarray) and rec[r][key].base is not None:
                bases.add(id(rec[r][key].base))
        assert rec[r]["state"] == {"i": j}
        assert "states" not in rec[r] and "replay_s" not in rec[r]
    assert len(bases) <= 2  # hw and samples: one array each, shared by all rows


WEIGHTS = ROOT / "data" / "models" / "stage_a_weights.pt"
BANK = ROOT / "data" / "kaggle_bank"


@pytest.mark.skipif(not (WEIGHTS.exists() and BANK.exists()), reason="needs local weights")
def test_isolated_shards_give_identical_outputs(tmp_path):
    """--isolate-shards writes byte-identical arrays; identity cells exactly zero."""
    mod = _runner()
    common = ["--weights", str(WEIGHTS), "--bank", str(BANK), "--reference-psd",
              str(BANK / "reference_psd" / "GW190521_074359.npz"), "--device", "cpu",
              "--n-limit", "3", "--samples", "20", "--identity", "--cells",
              "blip_H1_rho20_off+0.00_snr8-12", "amplitude_A1.25_snr25-40"]  # fmt: skip
    mod.main([*common, "--out", str(tmp_path / "a")])
    mod.main([*common, "--isolate-shards", "--out", str(tmp_path / "b")])
    times = {"t_datum", "t_sample", "t_contaminate", "replay_s"}
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.npz"))
    assert files == sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*.npz"))
    for f in files:
        za, zb = np.load(tmp_path / "a" / f), np.load(tmp_path / "b" / f)
        for k in set(za.files) - times:
            assert za[k].dtype == zb[k].dtype and np.array_equal(za[k], zb[k]), (f, k)
    for f in (tmp_path / "b" / "cells").glob("identity_*.npz"):
        z = np.load(f)
        assert not z["differs"].any()
        for k in ("shift", "js", "log_q_change"):
            assert np.all(z[k] == 0)
