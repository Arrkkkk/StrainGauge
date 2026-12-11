# ruff: noqa: E501
"""Phase 5 runner and summary on synthetic data (no network, no flow, no real strain)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = _script("phase5_run")
sm = _script("summarise_phase5")
F, P = 40, 5
TH = {"S_A": 1.0, "S_B": 1.0, "S_C": 100.0}


def table(n=6):
    rows = list(range(55000, 55000 + n))
    t = [{"arm": "R0", "row": r, "target_gps": None} for r in rows]
    t += [
        {"arm": "R1", "row": r, "target_gps": 4096.0 * (1 + k % 2) + 100 + k}
        for k, r in enumerate(rows)
    ]
    t += [{"arm": "R2-blip", "row": r, "target_gps": 4096.0 + 200 + k, "start_time": 4096.0 + 199.9 + k,
           "duration": 0.2, "omicron_snr": 15.0 + 10 * k, "gravityspy_id": f"b{k}"} for k, r in enumerate(rows)]  # fmt: skip
    t += [{"arm": "R2-scatter", "row": r, "target_gps": 8192.0 + 300 + k, "start_time": 0.0,
           "duration": 3.0, "omicron_snr": 60.0, "gravityspy_id": f"s{k}"} for k, r in enumerate(rows)]  # fmt: skip
    return t


class FakeEnv:
    """Deterministic stand-in: no flow, no strain, no Phase 4d physics."""

    def __init__(self):
        self.blocks = []

    def injection(self, row):
        return {"hw": np.zeros((2, F), complex), "theta": np.full(P, row % 7, float),
                "sky": np.array([0.1, 0.2]), "ra": 0.1, "dec": 0.2, "delta_tc": 0.0}  # fmt: skip

    def r0(self, inj, row):
        return np.full((2, F), 0.5 + 0j, np.complex64)

    def block_of(self, gps):
        return float(np.floor(gps / 4096) * 4096)

    def strain(self, block):
        self.blocks.append(block)
        return np.zeros((2, 8)), block

    def real(self, inj, strain, t0, target):
        return {
            "data": np.full((2, F), 2.0 + 0j, np.complex64),
            "segment_start": target - 3.0,
            "h1_arrival": target,
        }

    def sample(self, d, sky, row):
        rng = np.random.default_rng(row)
        shift = float(np.abs(d).mean())
        return (row % 7) + shift + rng.standard_normal((50, P)), np.zeros(50)

    def score(self, d, theta_hat, ra, dec):
        m = float(np.abs(d).mean())
        return {"s_a": m, "s_a_detector": 0, "s_a_start": 1.0, "s_a_end": 1.1, "s_b": 0.0,
                "band_ratios": np.zeros(8), "spin_fallback": False, "psi": 0.0, "delta_tc": 0.0}  # fmt: skip

    def gate(self, d, detector, window):
        return d * 0.25


def _setup(tmp_path, n=6):
    out = tmp_path / "p5"
    t = table(n)
    env = FakeEnv()
    run.stage_build(env, out, t)
    (out / "selection").mkdir(parents=True)
    (out / "selection" / "table.json").write_text(json.dumps(t))
    rec = {
        "blocks": [4096.0, 8192.0],
        "arms": {a: {"n": 300} for a in run.ARMS},
    }  # record as for a full run
    (out / "selection" / "record.json").write_text(json.dumps(rec))
    return out, t, env


def test_build_streams_each_block_once_and_resumes(tmp_path):
    out, t, env = _setup(tmp_path)
    assert sorted(env.blocks) == [4096.0, 8192.0]
    assert len(env.blocks) == len(set(env.blocks))  # each block read once
    z = run.load_arm(out, "datums", "R2-blip")
    assert z["row"].tolist() == [r["row"] for r in t if r["arm"] == "R2-blip"]
    np.testing.assert_allclose(
        z["oracle_window"][0], [2.9, 3.1]
    )  # catalogue start minus segment start
    assert not list((out / "datums").glob("*.tmp*"))
    env2 = FakeEnv()
    c = run.stage_build(env2, out, t)
    assert c["files_written"] == 0 and env2.blocks == []  # resumable: nothing rebuilt


def _repo(tmp_path, commit=True):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k, v in (
        ("user.name", "t"),
        ("user.email", "t@example.com"),
        ("core.hooksPath", "/dev/null"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), "config", k, v], check=True)
    res = tmp_path / "res"
    res.mkdir()
    th = res / "thresholds.json"
    th.write_text(json.dumps({"thresholds": TH}) + "\n")
    (res / "thresholds.sha256").write_text(
        hashlib.sha256(th.read_bytes()).hexdigest() + "  thresholds.json\n"
    )
    if commit:
        subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
        subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "x"], check=True)
    return res


def test_score_guards_refuse(tmp_path, monkeypatch):
    out, t, _ = _setup(tmp_path)
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    monkeypatch.setattr(run.ev4d, "WEIGHTS_SHA256", hashlib.sha256(b"weights").hexdigest())
    repo = tmp_path / "repo"
    repo.mkdir()
    res = _repo(repo)
    with pytest.raises(run.GuardError, match="check.json missing"):
        run.score_guards(out, w, res, repo)
    (out / "check.json").write_text(json.dumps({"all_finite": False}))
    with pytest.raises(run.GuardError, match="non-finite"):
        run.score_guards(out, w, res, repo)
    (out / "check.json").write_text(json.dumps({"all_finite": True}))
    assert run.score_guards(out, w, res, repo) == TH
    rec = json.loads((out / "selection" / "record.json").read_text())
    rec["arms"]["R1"]["n"] = 299
    (out / "selection" / "record.json").write_text(json.dumps(rec))
    with pytest.raises(run.GuardError, match="below 300"):
        run.score_guards(out, w, res, repo)
    with pytest.raises(run.GuardError, match="weights"):
        run.score_guards(out, _other(tmp_path), res, repo)
    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    with pytest.raises(run.GuardError, match="not committed"):
        run.score_guards(out, w, _repo(repo2, commit=False), repo2)
    th = res / "thresholds.json"
    th.write_text(json.dumps({"thresholds": {"S_A": 9.0}}))
    with pytest.raises(run.GuardError, match="sha256"):
        run.score_guards(out, w, res, repo)


def _other(tmp_path):
    p = tmp_path / "other.pt"
    p.write_bytes(b"other")
    return p


def test_score_stage_resumable_and_m2_oracle(tmp_path):
    out, t, _ = _setup(tmp_path)
    c1 = run.stage_score(FakeEnv(), out, TH)
    assert c1["files_written"] == 4 and c1["rows"] == 24
    c2 = run.stage_score(FakeEnv(), out, TH)
    assert c2["files_written"] == 0
    r0 = run.load_arm(out, "scores", "R0")
    assert not r0["flag_a"].any() and np.isnan(r0["gated_median"]).all()  # 0.5 below 1.0
    blip = run.load_arm(out, "scores", "R2-blip")
    assert blip["flag_a"].all() and np.isfinite(blip["gated_median"]).all()
    assert np.isfinite(blip["oracle_median"]).all()
    sc = run.load_arm(out, "scores", "R2-scatter")
    assert np.isnan(sc["oracle_median"]).all()  # oracle for blip rows only (A4)
    assert run.flow_seed(1) != run.flow_seed(2)
    assert run.flow_seed(7) == int(
        np.random.SeedSequence([20261701, 9001, 7]).generate_state(1, np.uint64)[0]
    )


def test_e_tests_known_answers():
    f = np.zeros(1000, bool)
    f[:30] = True  # 3% < 5%
    e1 = sm.test_e1(f)
    assert e1["k"] == 30 and e1["reject_h0"] and e1["alternative"] == "less"
    f[:70] = True  # 7% > 5%
    assert not sm.test_e1(f)["reject_h0"]
    g = np.zeros(400, bool)
    g[:260] = True
    assert sm.test_e2(g)["reject_h0"] and sm.test_e3(g)["reject_h0"]
    g[:] = False
    g[:200] = True
    assert not sm.test_e2(g)["reject_h0"]
    with pytest.raises(ValueError, match="< 300"):
        sm.test_e2(np.ones(299, bool))
    # E4: u sign and the 100-row rule
    truth, std = np.zeros(150), np.ones(150)
    u = sm.e4_u(np.full(150, 0.5), np.full(150, 2.0), std, truth)
    assert np.all(u == -1.5)
    rng = np.random.default_rng(0)
    e4 = sm.test_e4(-1.0 + 0.1 * rng.standard_normal(150), 1000)
    assert e4["testable"] and e4["reject_h0"] and e4["n_effective"] == 150
    assert not sm.test_e4(1.0 + 0.1 * rng.standard_normal(150), 1000)["reject_h0"]
    nt = sm.test_e4(-np.ones(99), 1000)
    assert not nt["testable"] and not nt["reject_h0"]
    with pytest.raises(ValueError):
        sm.test_e4(-np.ones(150), 299)


def test_m1_retained_and_strata_r2_only():
    assert sm.m1_retained(np.array([1, 0, 0, 0], bool), np.array([0, 1, 0, 0], bool)) == 0.5
    s = np.array([10.0, 19.99, 20.0, 49.9, 50.0, 100.0])
    m = sm.strata_masks("R2-blip", s)
    assert [v.tolist() for v in m.values()] == [
        [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
    ]
    assert sm.strata_masks("R1", s) == {} and sm.strata_masks("R0", s) == {}


def test_manifest_and_analyse(tmp_path, monkeypatch):
    out, t, _ = _setup(tmp_path, n=6)
    with pytest.raises(sm.ManifestError, match="check.json"):
        sm.check_manifest(out)
    (out / "check.json").write_text(json.dumps({"all_finite": True}))
    with pytest.raises(sm.ManifestError, match="scores of R0"):
        sm.check_manifest(out)
    run.stage_score(FakeEnv(), out, TH)
    assert "thresholds_sha256" in sm.check_manifest(out)
    (out / "scores" / "x.tmp.npz").write_bytes(b"")
    with pytest.raises(sm.ManifestError, match="temporary"):
        sm.check_manifest(out)
    (out / "scores" / "x.tmp.npz").unlink()
    monkeypatch.setattr(sm, "N_MIN", 1)
    s = sm.analyse(out)
    assert set(s["tests"]) == {"E1", "E2", "E3", "E4", "alpha"}
    assert s["tests"]["E4"]["testable"] is False  # 6 flagged rows < 100
    assert s["arms"]["R0"]["strata"] == {} and len(s["arms"]["R2-blip"]["strata"]) == 3
    block = sm.blueprint_block(s, "abcdef0123")
    assert block.startswith(sm.BEGIN) and block.endswith(sm.END)
    bp = tmp_path / "bp.md"
    bp.write_text("x\n\n## 15. Risks and Mitigations\n")
    sm.write_blueprint(block, bp)
    sm.write_blueprint(block, bp)
    text = bp.read_text()
    assert text.count(sm.BEGIN) == 1 and "### 14.11 Phase 5 results (measured)" in text
