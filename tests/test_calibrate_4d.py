"""Phase 4d calibration mechanics on a synthetic fixture (fake flow and rows)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from test_profile import BAND, inject, kw

ROOT = Path(__file__).resolve().parents[1]
SEL = json.loads((ROOT / "docs" / "results" / "phase4c" / "selection.json").read_text())
CONSTS = json.loads((ROOT / "docs" / "results" / "phase4d" / "constants.json").read_text())
SEG = {"sample_rate": 4096, "duration": 4.0, "before": 3.0, "f_min": 20.0, "f_max": 512.0}


def _script():
    path = ROOT / "scripts" / "calibrate_4d.py"
    spec = importlib.util.spec_from_file_location("calibrate_4d", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cal4d = _script()


def fake_env():
    def sampler(d, sky, n, seed):
        rng = np.random.default_rng(seed)
        base = np.array([30.0, 0.6, 0.1, 800.0, 0.2])
        return base + 0.01 * rng.standard_normal((n, 5)), -rng.random(n)

    return {
        "sampler": sampler, "seg": SEG, "scale": CONSTS["time_scale"],
        "interval": CONSTS["usable_interval_s"], "profile": kw(),
    }  # fmt: skip


class FakeRows:
    def __init__(self):
        self.calls = 0

    def __call__(self, rows):
        for r in rows:
            self.calls += 1
            rng = np.random.default_rng(r)
            _, ra, dec, _, _, h = inject(rng)
            noise = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
            yield {"row": r, "data": h + noise, "sky": np.zeros(3), "ra": ra, "dec": dec}


def test_calibration_rows_count_and_disjoint():
    cal = cal4d.calibration_rows(SEL)
    ev = cal4d.evaluation_rows(SEL)
    assert len(cal) == 3709 and len(ev) == 1291
    assert not set(cal) & ev
    assert set(cal) | ev == set(range(55000, 60000))


def test_overlap_raises(tmp_path):
    ev_row = sorted(cal4d.evaluation_rows(SEL))[0]
    with pytest.raises(ValueError, match="evaluation rows"):
        cal4d.check_disjoint([ev_row], SEL)
    with pytest.raises(ValueError, match="evaluation rows"):
        cal4d.run_scores([ev_row], tmp_path, FakeRows(), fake_env(), SEL)
    with pytest.raises(ValueError, match="expected"):
        cal4d.calibration_rows(SEL, expected=3708)


def test_resumable_shards(tmp_path):
    cal = cal4d.calibration_rows(SEL)[:5]
    src = FakeRows()
    p1 = cal4d.run_scores(cal, tmp_path, src, fake_env(), SEL, shard_size=2)
    assert len(p1) == 3 and src.calls == 5
    before = cal4d.load_scores(p1)
    p1[1].unlink()
    p2 = cal4d.run_scores(cal, tmp_path, src, fake_env(), SEL, shard_size=2)
    assert src.calls == 7  # only the missing shard is recomputed
    s = cal4d.load_scores(p2)
    for key in before:  # deterministic apart from the wall time
        if key != "t_row":
            np.testing.assert_array_equal(s[key], before[key])
    assert list(s["row"]) == cal and np.all(np.isfinite(s["s_a"]))
    with pytest.raises(ValueError, match="different rows"):
        cal4d.run_scores(cal[1:], tmp_path, src, fake_env(), SEL, shard_size=2)


def test_flow_seed_is_seedsequence():
    s = np.random.SeedSequence([20261601, 9001, 55001]).generate_state(1, np.uint64)[0]
    assert cal4d.flow_seed(55001) == int(s)


def test_thresholds_known_percentiles(tmp_path):
    cal = list(range(1001))
    x = np.arange(1001, dtype=float)
    scores = {"row": np.array(cal), "s_a": x, "s_b": x[::-1].copy(), "s_c": x,
              "spin_fallback": np.zeros(1001, bool)}  # fmt: skip
    res = cal4d.thresholds(scores, cal)
    assert res["thresholds"] == {"S_A": 995.0, "S_B": 995.0, "S_C": 990.0}
    # S_A flags rows 996..1000, S_B (reversed) flags rows 0..4 -> union 10 / 1001
    assert res["summary"]["union_fpr_s_a_or_s_b"] == pytest.approx(10 / 1001)
    path = cal4d.write_thresholds(res, cal, {"x": "y"}, tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert (tmp_path / "thresholds.sha256").read_text().split()[0] == digest
    doc = json.loads(path.read_text())
    assert doc["calibration_rows_sha256"] == cal4d.rows_hash(cal)
    assert doc["n_rows"] == 1001 and doc["percentile_method"].startswith("numpy.percentile")
    with pytest.raises(ValueError, match="exactly"):
        cal4d.thresholds(scores, cal[:-1])


def test_weights_guard(tmp_path):
    fake = tmp_path / "w.pt"
    fake.write_bytes(b"not the release")
    with pytest.raises(SystemExit, match="refusing"):
        cal4d.main(["thresholds", "--weights", str(fake)])


WEIGHTS = ROOT / "data" / "models" / "stage_a_weights.pt"
BANK = ROOT / "data" / "kaggle_bank"


@pytest.mark.skipif(not (WEIGHTS.exists() and BANK.exists()), reason="needs local weights")
def test_flow_samples_match_shared_z_samples():
    """The z-space sampler gives exactly the 4c shared-z samples for the same seed, and a
    finite log q per sample (synthetic datum; no calibration or evaluation row)."""
    from straingauge.evaluate.release import load_release
    from straingauge.robustness.paired import shared_z_samples
    from straingauge.robustness.profile import flow_samples_log_q

    rel = load_release(
        WEIGHTS, BANK, simulator_config=ROOT / "configs" / "phase2.yaml",
        reference_psd=BANK / "reference_psd" / "GW190521_074359.npz",
    )  # fmt: skip
    rng = np.random.default_rng(np.random.SeedSequence([20261601, 7105, 0]))
    d = (rng.standard_normal((2, BAND.size)) + 1j * rng.standard_normal((2, BAND.size))).astype(
        np.complex64
    )
    sky = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    seed = cal4d.flow_seed(1)
    ref = shared_z_samples(rel["model"], d[None], sky[None], 50, [seed])[0]
    smp, lq = flow_samples_log_q(rel["model"], d, sky, 50, seed)
    np.testing.assert_array_equal(smp, ref)
    assert lq.shape == (50,) and np.all(np.isfinite(lq))


@pytest.mark.skipif(not (WEIGHTS.exists() and BANK.exists()), reason="needs local weights")
def test_log_q_at_stored_samples_matches_sampler():
    """S_C from stored samples (flow_log_q_at) equals the sampler's log q (synthetic datum)."""
    from straingauge.evaluate.release import load_release
    from straingauge.robustness.profile import flow_log_q_at, flow_samples_log_q

    rel = load_release(
        WEIGHTS, BANK, simulator_config=ROOT / "configs" / "phase2.yaml",
        reference_psd=BANK / "reference_psd" / "GW190521_074359.npz",
    )  # fmt: skip
    rng = np.random.default_rng(np.random.SeedSequence([20261601, 7106, 0]))
    d = (rng.standard_normal((2, BAND.size)) + 1j * rng.standard_normal((2, BAND.size))).astype(
        np.complex64
    )
    sky = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    smp, lq = flow_samples_log_q(rel["model"], d, sky, 200, cal4d.flow_seed(2))
    again = flow_log_q_at(rel["model"], d, sky, smp)
    np.testing.assert_allclose(again, lq, rtol=0, atol=2e-3)  # float32 round trip through the logit
