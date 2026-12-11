"""Phase 4d evaluation and summary mechanics on synthetic fixtures (no real data)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev4d = _script("evaluate_4d")
sm4d = _script("summarise_4d")
SEG = {"sample_rate": 4096, "duration": 4.0, "before": 3.0, "f_min": 20.0, "f_max": 512.0}
CONSTS = json.loads((ROOT / "docs" / "results" / "phase4d" / "constants.json").read_text())


# ---------------------------------------------------------------- guards


def _repo(tmp_path, commit=True, tamper=False):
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
    th.write_text('{"thresholds": {"S_A": 1.0}}\n')
    (res / "thresholds.sha256").write_text(
        hashlib.sha256(th.read_bytes()).hexdigest() + "  thresholds.json\n"
    )
    if commit:
        subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
        subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "x"], check=True)
    if tamper:
        th.write_text('{"thresholds": {"S_A": 2.0}}\n')
    return res


def test_guards_refuse(tmp_path, monkeypatch):
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    monkeypatch.setattr(ev4d, "WEIGHTS_SHA256", hashlib.sha256(b"weights").hexdigest())
    good = tmp_path / "good"
    good.mkdir()
    ev4d.check_guards(_repo(good), w, repo=good)  # passes
    t1 = tmp_path / "tamper"
    t1.mkdir()
    with pytest.raises(ev4d.GuardError, match="sha256"):
        ev4d.check_guards(_repo(t1, tamper=True), w, repo=t1)
    t2 = tmp_path / "uncommitted"
    t2.mkdir()
    with pytest.raises(ev4d.GuardError, match="not committed"):
        ev4d.check_guards(_repo(t2, commit=False), w, repo=t2)
    w.write_bytes(b"other")
    with pytest.raises(ev4d.GuardError, match="weights"):
        ev4d.check_guards(good / "res", w, repo=good)


def test_guards_refuse_changed_after_commit(tmp_path, monkeypatch):
    """A committed file edited together with its hash file is still refused."""
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    monkeypatch.setattr(ev4d, "WEIGHTS_SHA256", hashlib.sha256(b"weights").hexdigest())
    repo = tmp_path / "r"
    repo.mkdir()
    res = _repo(repo)
    th = res / "thresholds.json"
    th.write_text('{"thresholds": {"S_A": 3.0}}\n')
    (res / "thresholds.sha256").write_text(hashlib.sha256(th.read_bytes()).hexdigest() + "\n")
    with pytest.raises(ev4d.GuardError, match="differs from HEAD"):
        ev4d.check_guards(res, w, repo=repo)


# ---------------------------------------------------------------- fake environment


@dataclass(frozen=True)
class FakeCell:
    name: str
    family: str
    headline: bool
    detector: str | None = "H1"

    @property
    def is_glitch(self):
        return self.family in ("blip", "scatter", "identity_glitch")


class FakeEnv:
    """Synthetic data: datum = clean + planted shift; the 'flow' adds the datum mean."""

    fs = 4096.0

    def __init__(self, n=6, plant=0.0, stored_offset=0.0, plant_at=None):
        self._rows = list(range(100, 100 + n))
        self.plant, self.stored_offset = plant, stored_offset
        self.plant_at = plant_at  # (row, parameter index, offset) in the stored samples
        self.calls = 0

    def cells(self):
        return [
            FakeCell("blip_head", "blip", True),
            FakeCell("tilt_strat", "tilt", False, None),
            FakeCell("identity_glitch_x", "identity_glitch", False),
        ]

    def rows(self, cell):
        return self._rows

    def clean_rows(self):
        return self._rows

    def _rng(self, row, k=0):
        return np.random.default_rng([20261601, 7201, row, k])

    def clean(self, row):
        d = self._rng(row).standard_normal((2, 8)) + 0j
        return {
            "data": d,
            "sky": np.zeros(3),
            "ra": 0.1,
            "dec": 0.2,
            "samples": self.sample(d, None, row)[0],
        }

    def datum(self, cell, row):
        d = self.clean(row)["data"].copy()
        if cell.family in ("blip", "tilt"):
            d[0] += 1.0
        return d

    def glitch_t(self, cell, row):
        g = np.zeros(16384)
        g[8000:8100] = 1.0
        return g

    def glitch_detector(self, cell):
        return 0

    def stored(self, cell):
        if not cell.headline:
            return None
        out = np.stack(
            [self.sample(self.datum(cell, r), None, r)[0] + self.stored_offset for r in self._rows]
        )
        if self.plant_at is not None:
            r, j, off = self.plant_at
            out[self._rows.index(r), :, j] += off
        return out

    def sample(self, d, sky, row):
        self.calls += 1
        z = self._rng(row, 1).standard_normal((50, 5))
        return z + float(np.real(d).mean()), -0.5 * np.sum(z**2, axis=1)

    def log_q(self, d, sky, theta):
        return -0.5 * np.sum((theta - float(np.real(d).mean())) ** 2, axis=1)

    def score(self, d, theta_hat, ra, dec):
        s = float(np.abs(d).sum())
        return {
            "s_a": s,
            "s_a_detector": 0,
            "s_a_start": 1.0,
            "s_a_end": 1.05,
            "s_b": s / 10,
            "band_ratios": np.ones((2, 8)),
            "spin_fallback": False,
            "psi": 0.0,
            "delta_tc": 0.0,
        }

    def gate(self, d, detector, window):
        g = d.copy()
        g[detector] = 0.0
        return g

    def ranks(self, samples, row):
        return np.full(5, 25, dtype=np.int32)


def test_agreement_passes_and_fails(tmp_path):
    v = ev4d.stage_agreement(FakeEnv(), tmp_path / "ok", fallback_local=False)
    assert v["passed"] and v["cells_failing"] == 0
    bad = ev4d.stage_agreement(FakeEnv(stored_offset=0.5), tmp_path / "bad", fallback_local=False)
    assert not bad["passed"] and bad["cells_failing"] == 1 and not bad["fallback_local"]
    fb = ev4d.stage_agreement(FakeEnv(stored_offset=0.5), tmp_path / "fb", fallback_local=True)
    assert fb["fallback_local"] is True


def test_agreement_report_locates_planted_discrepancy(tmp_path):
    env = FakeEnv(plant_at=(103, 3, 0.3))  # one row, luminosity distance
    v = ev4d.stage_agreement(env, tmp_path, fallback_local=False)
    c = v["by_cell"]["blip_head"]
    assert not v["passed"] and v["cells_failing"] == 1
    assert c["rows_failing"] == 1 and c["pairs_failing"] == 1
    assert c["worst_row"] == 103 and c["worst_parameter"] == "luminosity_distance"
    assert c["max_diff"] == pytest.approx(v["max_by_cell"]["blip_head"]) and c["max_diff"] > 0.01
    assert v["totals"] == {
        "rows_failing": 1, "pairs_failing": 1, "max_diff": c["max_diff"],
        "worst_cell": "blip_head", "worst_row": 103, "worst_parameter": "luminosity_distance",
    }  # fmt: skip
    ok = ev4d.stage_agreement(FakeEnv(), tmp_path / "ok", fallback_local=False)
    assert ok["passed"] and ok["totals"]["rows_failing"] == 0 and ok["totals"]["pairs_failing"] == 0


def test_agreement_function():
    rng = np.random.default_rng([20261601, 7202])
    clean = rng.standard_normal((3, 400, 5))
    a = clean + 0.005
    assert ev4d.agreement(a, clean, clean).max() < 0.01
    assert ev4d.agreement(a + 0.05, clean, clean).max() > 0.01


def test_scores_resumable_and_sources(tmp_path):
    env = FakeEnv()
    c1 = ev4d.stage_scores(env, tmp_path)
    assert c1["files_written"] == 4 and c1["rows_scored"] == 24
    calls = env.calls
    c2 = ev4d.stage_scores(env, tmp_path)
    assert c2["files_written"] == 0 and env.calls == calls  # nothing recomputed
    (tmp_path / "scores" / "tilt_strat.npz").unlink()
    c3 = ev4d.stage_scores(env, tmp_path)
    assert c3["files_written"] == 1
    # identity cell = clean data, so its scores equal the clean scores
    z, c = (
        np.load(tmp_path / "scores" / "identity_glitch_x.npz"),
        np.load(tmp_path / "scores" / "clean.npz"),
    )
    np.testing.assert_array_equal(z["s_a"], c["s_a"])


def test_mitigation_gates_flagged_rows_and_control_uses_same_window(tmp_path):
    env = FakeEnv()
    ev4d.stage_scores(env, tmp_path)
    sc = np.load(tmp_path / "scores" / "blip_head.npz")
    th = {"S_A": float(np.median(sc["s_a"])), "S_B": 1e9, "S_C": 1e9}
    seen = []
    orig = env.gate

    def spy(d, detector, window):
        seen.append((detector, window))
        return orig(d, detector, window)

    env.gate = spy
    ev4d.stage_mitigate(env, tmp_path, th)
    mt = np.load(tmp_path / "mitigation" / "blip_head.npz")
    fl = mt["flagged_s_a"]
    assert fl.sum() == np.sum(sc["s_a"] > th["S_A"]) and 0 < fl.sum() < len(fl)
    assert np.all(np.isnan(mt["shift_gated"][~fl])) and np.all(np.isfinite(mt["shift_gated"][fl]))
    # per flagged row: gated datum then control with the identical window and detector,
    # then the oracle gate (blip cell)
    gated = [s for s in seen if s[1] == (1.0, 1.05)]
    assert len(gated) == 2 * fl.sum()
    assert all(gated[2 * i] == gated[2 * i + 1] for i in range(int(fl.sum())))
    assert "shift_oracle" in mt and len(mt["oracle_window"]) == len(fl)


def test_gate_datum_zero_width_identity():
    rng = np.random.default_rng([20261601, 7203])
    F = CONSTS["n_band_bins"]
    d = rng.standard_normal((2, F)) + 1j * rng.standard_normal((2, F))
    g = ev4d.gate_datum(d, 1, (2.0, 2.0), SEG, CONSTS["time_scale"])
    np.testing.assert_allclose(g, d, atol=1e-10)
    g2 = ev4d.gate_datum(d, 1, (2.0, 2.1), SEG, CONSTS["time_scale"])
    np.testing.assert_allclose(g2[0], d[0], atol=1e-10)  # other detector untouched
    assert not np.allclose(g2[1], d[1])


# ---------------------------------------------------------------- summary metrics


def test_tpr_auc_fpr():
    assert sm4d.tpr(np.array([1, 2, 3, 4.0]), 2.5) == 0.5
    pos, neg = np.array([3.0, 4.0, 5.0]), np.array([1.0, 2.0, 5.0])
    assert sm4d.auc_paired(pos, neg) == pytest.approx((1 + 1 + 0.5) / 3)
    assert sm4d.auc_unpaired(pos, neg) == pytest.approx((2 + 2 + 2.5) / 9)
    f = sm4d.fpr_by_stratum(
        np.array([1.0, 5.0, 6.0, 0.0]), [10, 11, 12, 13], {"a": [10, 11], "b": [12, 13]}, 4.0
    )
    assert f == {"a": {"n": 2, "fpr": 0.5}, "b": {"n": 2, "fpr": 0.5}}


def test_d1_d3_exact_binomial():
    from scipy import stats

    d1 = sm4d.test_d1(850, 1000)
    assert d1["p"] == pytest.approx(stats.binomtest(850, 1000, 0.8, alternative="greater").pvalue)
    assert d1["reject_h0"] and not sm4d.test_d1(800, 1000)["reject_h0"]
    d3 = sm4d.test_d3(20, 1291)
    assert d3["p"] == pytest.approx(stats.binomtest(20, 1291, 0.03, alternative="less").pvalue)
    assert d3["reject_h0"] and not sm4d.test_d3(39, 1291)["reject_h0"]
    with pytest.raises(ValueError, match="1,000"):
        sm4d.test_d1(85, 100)
    with pytest.raises(ValueError, match="1,291"):
        sm4d.test_d3(20, 1290)


def test_d2_unflagged_rule():
    gated = np.array([0.1, 0.1, 9.0, 9.0])
    ungated = np.array([1.0, -2.0, 4.0, -6.0])
    flagged = np.array([True, True, False, False])
    u = sm4d.d2_u(gated, ungated, flagged)
    np.testing.assert_allclose(u, [0.1 - 0.5, 0.1 - 1.0, 2.0, 3.0])  # unflagged: 0.5 |shift|
    fl = np.zeros(1000, bool)
    fl[:600] = True
    u2 = np.where(fl, -1.0, 0.5)
    u2[-10:] = 0.0  # zeros are dropped by zero_method="wilcox"
    r = sm4d.test_d2(u2, fl)
    assert r["reject_h0"] and r["n"] == 1000 and r["n_effective"] == 990
    assert r["median_u_flagged"] == -1.0 and r["median_u_unflagged"] == 0.5
    assert r["n_flagged"] == 600
    assert not sm4d.test_d2(np.full(1000, 0.5), np.zeros(1000, bool))["reject_h0"]
    with pytest.raises(ValueError, match="1,000"):
        sm4d.test_d2(np.full(30, -1.0), np.ones(30, bool))


def test_m1_retained_fractions():
    n = 10
    flag = np.zeros(n, bool)
    flag[:3] = True
    flag_clean = np.zeros(n, bool)
    flag_clean[0] = True
    shift = np.zeros((n, 5))
    shift[:3, 0] = 5.0  # the flagged rows carry the shift
    cont = {
        "shift": shift,
        "js": np.zeros((n, 5)),
        "floor": np.full((n, 5), 0.01),
        "ranks": np.full((n, 5), 500),
    }
    r = sm4d.m1(flag, flag_clean, cont, np.full((n, 5), 500), 1000)
    assert r["retained_fraction_contaminated"] == 0.7 and r["retained_fraction_clean"] == 0.9
    assert r["contaminated_retained"]["median_abs_shift"]["chirp_mass"] == 0.0
    assert r["contaminated_retained"]["n"] == 7


def test_manifest_refuses_incomplete(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    th = res / "thresholds.json"
    th.write_text("{}")
    (res / "thresholds.sha256").write_text(hashlib.sha256(th.read_bytes()).hexdigest())
    ev = tmp_path / "ev"
    env = FakeEnv()
    cells = env.cells()
    with pytest.raises(sm4d.ManifestError, match="agreement.json missing"):
        sm4d.check_manifest(ev, res, cells, env.rows, env.clean_rows())
    ev4d.stage_agreement(env, ev, False)
    ev4d.stage_scores(env, ev)
    with pytest.raises(sm4d.ManifestError, match="mitigation/blip_head.npz missing"):
        sm4d.check_manifest(ev, res, cells, env.rows, env.clean_rows())
    ev4d.stage_mitigate(env, ev, {"S_A": 0.0, "S_B": 1e9, "S_C": 1e9})
    assert sm4d.check_manifest(ev, res, cells, env.rows, env.clean_rows())["score_files"] == 4
    (res / "thresholds.sha256").write_text("0" * 64)
    with pytest.raises(sm4d.ManifestError, match="thresholds"):
        sm4d.check_manifest(ev, res, cells, env.rows, env.clean_rows())


def test_blueprint_block_markers(tmp_path):
    s = {
        "agreement": {"passed": True},
        "fallback_local_used": False,
        "identity": {"pipeline_check_passed": True},
        "confirmatory": {
            "D1": sm4d.test_d1(850, 1000),
            "D2": sm4d.test_d2(np.full(1000, -1.0), np.ones(1000, bool)),
            "D3": sm4d.test_d3(20, 1291),
        },
        "detection": {
            "c": {f"{k}_{n}": 0.5 for k in ("tpr", "auc_paired") for n in ("S_A", "S_B", "S_C")}
        },
        "fpr_clean_by_stratum": {n: {"g": {"n": 3, "fpr": 0.0}} for n in ("S_A", "S_B", "S_C")},
        "mitigation": {
            "c": {
                "m1": {
                    "retained_fraction_contaminated": 0.5,
                    "retained_fraction_clean": 1.0,
                    "contaminated_retained": {"n": 0},
                },
                "m2": {
                    "gated_rows": 0,
                    "gated": {"n": 0},
                    "ungated_same_rows": {"n": 0},
                    "control_cost": {"n": 0},
                },
            }
        },
        "spin_fallback_rows": {"clean": 0, "c": 0},
    }
    block = sm4d.blueprint_block(s, "abcdef1234")
    assert block.startswith(sm4d.BEGIN) and block.rstrip().endswith(sm4d.END)
    bp = tmp_path / "BP.md"
    bp.write_text("x\n\n## 15. Risks and Mitigations\n")
    sm4d.write_blueprint(block, bp)
    sm4d.write_blueprint(block, bp)  # idempotent: replaced in place
    t = bp.read_text()
    assert t.count(sm4d.BEGIN) == 1 and t.count(sm4d.HEADING) == 1
    assert t.index(sm4d.HEADING) < t.index("## 15.")
