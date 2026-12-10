"""Phase 4c summariser on a synthetic run directory with planted effects.

The fixture writes a complete run directory in the layout of ``run_contamination.py``
(10 clean shards, the 213 pre-registered cell names, ``mismatch.json``) for a small
synthetic selection. Posteriors are Gaussian and exactly calibrated for the clean data;
cells carry planted shifts, independent redraws (null) or overconfidence.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from straingauge.data import load_config
from straingauge.evaluate.calibration import out_of_prior_per_injection, rank_statistics
from straingauge.evaluate.scale import edge_fraction, tarp_statistic, unit_box
from straingauge.robustness import design as D
from straingauge.robustness import paired as PM
from straingauge.train import parameter_bounds

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination"]
L = 200  # samples per posterior
SD = np.array([1.0, 0.04, 0.05, 60.0, 0.08])  # posterior widths
MC, Q, DL = 0, 1, 3


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _script("summarise_contamination")


def _selection():
    rng = np.random.default_rng(1)
    strata = [
        {
            "label": D.stratum_label(k),
            "snr": list(D.STRATA[k]),
            "rows": sorted(rng.choice(400, 60, replace=False).tolist()),
        }
        for k in range(3)
    ]
    return {
        "phase4a": {
            "seed": 20261401,
            "shard_size": 40,
            "n": 400,
            "rows": [0, 400],
            "parameters": NAMES,
            "weights_sha256": "x",
        },
        "strata": strata,
        "headline": {"rows": list(range(300))},
    }


def _plan(cell: D.Cell):
    """Planted effect per cell: ('shift', delta[5]) | ('null',) | ('narrow', factor)."""
    if cell.family.startswith("identity"):
        return ("same",)
    stratum = not cell.headline
    if stratum and cell.family == "blip" and cell.value == 20 and cell.offset == 0:
        return ("shift", np.array([0.5, 0, 0, 0, 0]))
    if stratum and cell.family == "scatter" and cell.value == 20 and cell.offset == 0:
        return ("shift", np.array([0.6, 0.1, 0.1, 0, 0.1]))
    if cell.family in D.FAMILY_CODES and cell.value == 50 and not cell.headline:
        return ("shift", np.array([0.5, 0, 0, 0.5, 0]))
    if cell.family in ("amplitude", "tilt") and cell.headline:
        return ("narrow", None)
    return ("null",)


MISMATCH = {f"amplitude_A{a:g}": abs(np.log(a)) for a in D.AMPLITUDES}
MISMATCH |= {f"tilt_b{b:+.2f}": 0.3 * abs(b) + 0.01 * i for i, b in enumerate(D.TILTS)}


def _route(smp, theta, refs, bounds, mass):
    return {
        "ranks": rank_statistics(smp, theta).astype(np.int32),
        "out_of_prior": out_of_prior_per_injection(smp, mass),
        "post_std": smp.std(axis=1),
        "edge_fraction": edge_fraction(smp, bounds),
        "tarp": tarp_statistic(unit_box(smp, bounds), unit_box(theta, bounds), refs),
    }


def build_run(path: Path, cfg) -> dict:
    sel = _selection()
    bounds = np.array(parameter_bounds(cfg))
    mass = tuple(cfg["priors"]["component_mass"])
    rng = np.random.default_rng(2)
    rows = sorted(set(sel["headline"]["rows"]).union(*[s["rows"] for s in sel["strata"]]))
    n = 400
    theta = np.column_stack(
        [
            rng.uniform(25, 35, n),
            rng.uniform(0.4, 0.9, n),
            rng.uniform(-0.5, 0.5, n),
            rng.uniform(600, 1400, n),
            rng.uniform(-0.7, 0.7, n),
        ]
    )
    mu = theta + SD * rng.normal(size=(n, 5))  # truth ~ N(mu, SD): calibrated
    z1, z2 = rng.normal(size=(n, L, 5)), rng.normal(size=(n, L, 5))
    clean = mu[:, None] + SD * z1
    alt = mu[:, None] + SD * z2
    refs = rng.uniform(size=(n, 5))
    floor = PM.js_matrix(clean, alt)
    (path / "clean").mkdir(parents=True)
    (path / "cells").mkdir()
    for k in range(10):
        rk = [r for r in rows if r // 40 == k]
        np.savez(
            path / "clean" / f"shard_{k:04d}.npz",
            rows=np.array(rk),
            theta=theta[rk],
            snr=np.full(len(rk), 20.0),
            samples=clean[rk],
            tarp_reference=refs[rk],
            floor=floor[rk],
            log_q=np.zeros(len(rk)),
        )
    mx = max(MISMATCH.values())
    for c in S.expected_cells():
        r = np.array(D.rows_of(c, sel))
        kind = _plan(c)
        if kind[0] in ("same",):
            cont = clean[r]
        elif kind[0] == "shift":
            cont = clean[r] + kind[1] * clean[r].std(axis=1, keepdims=True)
        elif kind[0] == "null":
            cont = mu[r][:, None] + SD * rng.normal(size=(len(r), L, 5))
        else:
            f = 1 - 0.7 * MISMATCH[c.name.removesuffix("_headline")] / mx
            cont = mu[r][:, None] + f * SD * z1[r]
        rec = {
            "rows": r,
            "differs": np.full(len(r), kind[0] != "same"),
            "shift": PM.paired_shift(clean[r], cont),
            "js": PM.js_matrix(clean[r], cont),
            "floor": floor[r],
            "log_q_change": np.zeros(len(r)) if kind[0] == "same" else rng.normal(size=len(r)),
            **_route(cont, theta[r], refs[r], bounds, mass),
            "cell": np.array(json.dumps(D.cell_dict(c))),
        }
        if c.is_glitch and c.value > 0:
            for k in S.GLITCH_DESCRIPTIVES:
                rec[k] = rng.uniform(size=len(r))
        np.savez(path / "cells" / f"{c.name}.npz", **rec)
    (path / "mismatch.json").write_text(
        json.dumps({"n_rows": 300, "complete": True, "mismatch": MISMATCH})
    )
    sp = path / "selection.json"
    sp.write_text(json.dumps(sel))
    return {"selection": sp, "sel": sel}


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "phase2.yaml")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, cfg):
    p = tmp_path_factory.mktemp("phase4c")
    info = build_run(p / "run", cfg)
    return p / "run", info


@pytest.fixture(scope="module")
def summary(run_dir, tmp_path_factory):
    run, info = run_dir
    out = tmp_path_factory.mktemp("out")
    bp = out / "BLUEPRINT.md"
    bp.write_text("# x\n\n### 14.6 y\n\ntext\n\n## 15. Risks and Mitigations\n")
    s = S.run(run, out, selection=info["selection"], n_sim=500, blueprint=True, blueprint_path=bp)
    return s, out, bp


def test_manifest_and_provenance(summary):
    s, out, _ = summary
    m = s["manifest"]
    assert (
        m["clean_shards"],
        m["cells"],
        m["stratum_cells"],
        m["headline_cells"],
        m["identity_cells"],
    ) == (10, 213, 195, 15, 3)
    assert all(v["datum_equal_and_zero"] for v in m["identity_checks"].values())
    j = json.loads((out / "summary.json").read_text())
    assert len(j["inputs_sha256"]) == 10 + 213 + 1 + 1
    assert all(len(v) == 64 for v in j["inputs_sha256"].values())
    assert "commit" in j["code"]
    for f in (
        "median_shift_chirp_mass.png",
        "median_shift_luminosity_distance.png",
        "pp_headline_chirp_mass.png",
        "c3_drift.png",
        "blueprint_block.md",
    ):
        assert (out / f).exists()


def test_planted_shift_recovered(summary):
    s = summary[0]["cells"]
    c = s["blip_H1_rho20_off+0.00_snr8-12"]["parameters"]
    assert c["chirp_mass"]["median_abs_shift"] == pytest.approx(0.5, abs=1e-9)
    assert c["chirp_mass"]["mean_shift"] == pytest.approx(0.5, abs=1e-9)
    assert c["mass_ratio"]["median_abs_shift"] == pytest.approx(0.0, abs=1e-12)
    assert not s["blip_H1_rho20_off+0.00_snr8-12"]["robust"]


def test_null_cell_no_shift_and_js_near_floor(summary):
    c = summary[0]["cells"]["blip_H1_rho5_off-2.00_snr18-25"]
    for p in ("chirp_mass", "luminosity_distance"):
        v = c["parameters"][p]
        assert v["median_abs_shift"] < 0.2
        lo, hi = v["mean_shift_ci95"]
        assert -0.2 < lo < hi < 0.2
        # independent redraw of the same posterior: JS is at the floor's level
        assert v["js_exceed_fraction"] <= 0.10
    assert c["robust"]


def test_rank_statistics_detect_planted_miscalibration(summary):
    h = summary[0]["headline_rank_statistics"]
    worst = h["amplitude_A1.5_headline"]  # largest mismatch: posterior 0.3x too narrow
    assert worst["pp_overall"]["clean"]["chirp_mass"]["inside_band"]
    assert not worst["pp_overall"]["contaminated"]["chirp_mass"]["inside_band"]
    assert worst["mc_max_pp_increase"] > 0.1
    calm = h["blip_H1_rho20_off+0.00_headline"]  # null redraw on the headline rows
    assert calm["pp_overall"]["contaminated"]["chirp_mass"]["inside_band"]


def test_confirmatory_directions(summary):
    t = summary[0]["confirmatory"]
    assert t["alpha"] == pytest.approx(0.0125)
    assert t["C1"]["reject"] and t["C1"]["n"] == 180  # 3 synthetic strata of 60
    assert t["C2a"]["reject"]
    assert not t["C2b"]["reject"]  # no planted d_L shift
    assert t["C3"]["n"] == 9 and t["C3"]["rho"] > 0.8 and t["C3"]["reject"]


def test_breakdown_and_blueprint_block(summary):
    s, out, bp = summary
    b = {(x["family"], x["stratum"], x["offset"], x["parameter"]): x for x in s["breakdown"]}
    assert len(b) == 2 * 3 * 7 * 2
    assert b[("blip", "snr8-12", -2.0, "luminosity_distance")]["breakdown"] == 50
    assert b[("blip", "snr8-12", 0.0, "chirp_mass")]["breakdown"] == 20
    text = bp.read_text()
    assert S.BEGIN in text and S.END in text and S.HEADING in text
    assert text.index(S.HEADING) < text.index("## 15. Risks")
    block = (out / "blueprint_block.md").read_text()
    S.write_blueprint(block.strip(), bp)  # replacing is idempotent
    assert bp.read_text().count(S.BEGIN) == 1


@pytest.mark.parametrize("damage", ["missing_cell", "tmp", "identity", "shard", "mismatch"])
def test_manifest_refuses_incomplete(run_dir, tmp_path, cfg, damage):
    run, info = run_dir
    bad = tmp_path / "run"
    shutil.copytree(run, bad)
    if damage == "missing_cell":
        (bad / "cells" / "tilt_b+0.50_snr25-40.npz").unlink()
    elif damage == "tmp":
        (bad / "cells" / "x.tmp.npz").write_bytes(b"")
    elif damage == "identity":
        f = bad / "cells" / "identity_tilt_snr18-25.npz"
        z = dict(np.load(f))
        z["shift"] = z["shift"] + 1e-9
        np.savez(f, **z)
    elif damage == "shard":
        (bad / "clean" / "shard_0009.npz").unlink()
    else:
        (bad / "mismatch.json").write_text(json.dumps({"complete": False, "mismatch": {}}))
    with pytest.raises(S.ManifestError):
        S.verify_manifest(bad, info["sel"])


def test_robust_rule_boundaries():
    names = NAMES
    n = 200
    floor = np.full((n, 5), 0.01)  # threshold max(0.03, 0.01) = 0.03
    base = np.zeros((n, 5))
    # median |shift| exactly 0.2 with a tight interval: robust (rule is <=)
    sh = base.copy()
    sh[:, MC] = 0.2
    sh[:, DL] = np.where(np.arange(n) % 2 == 0, 0.2, -0.2)
    assert PM.cell_summary(sh, np.zeros((n, 5)), floor, names)["parameters"]["chirp_mass"][
        "median_abs_shift"
    ] == pytest.approx(0.2)
    # mean exactly 0.2 has an interval reaching above 0.2 only if it has spread
    sh2 = base.copy()
    sh2[:, MC] = 0.2 + np.where(np.arange(n) % 2 == 0, 0.01, -0.01)
    assert not PM.cell_summary(sh2, np.zeros((n, 5)), floor, names)["robust"]
    sh3 = base.copy()
    sh3[:, MC] = 0.19
    assert PM.cell_summary(sh3, np.zeros((n, 5)), floor, names)["robust"]
    # JS exceedance exactly 10% robust, 10.5% not; equal to threshold is not exceeding
    js = np.zeros((n, 5))
    js[:20, DL] = 0.031
    assert PM.cell_summary(base, js, floor, names)["robust"]
    js[20, DL] = 0.031
    assert not PM.cell_summary(base, js, floor, names)["robust"]
    js[:, DL] = 0.03
    assert PM.cell_summary(base, js, floor, names)["robust"]
