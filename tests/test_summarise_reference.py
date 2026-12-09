"""Phase 4b summariser on a small synthetic report (no samples, no network)."""

from __future__ import annotations

import json

import pytest
from test_calibration_scale import _script

pytest.importorskip("matplotlib")

NAMES = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")


def _pair(shift, ratio, js, floor=0.004):
    from straingauge.evaluate import accuracy

    ok = (
        abs(shift) <= accuracy.SHIFT_MAX
        and accuracy.STD_RATIO_RANGE[0] <= ratio <= accuracy.STD_RATIO_RANGE[1]
        and js <= max(3 * floor, accuracy.JS_MIN)
    )
    return {
        "js": js,
        "js_floor": floor,
        "median_shift": shift,
        "std_ratio": ratio,
        "overlap_50": 0.9,
        "overlap_90": 0.9,
        "agrees": ok,
    }


def _report():
    good, wide, shifted = _pair(0.05, 1.0, 0.005), _pair(0.1, 1.5, 0.02), _pair(-0.5, 1.1, 0.03)
    injections, rows = [], []
    specs = [  # row, snr, bin, cross-check, per-parameter metrics
        (1, 6.0, 0, True, [good, wide, shifted, good, good]),
        (2, 7.0, 0, False, [shifted, good, good, good, wide]),
        (3, 20.0, 1, True, [good, good, wide, good, good]),
        (4, 30.0, 1, False, [wide, shifted, shifted, good, good]),
    ]
    for row, snr, b, cc, ms in specs:
        injections.append(
            {
                "row": row,
                "snr": snr,
                "bin": b,
                "bin_range": [[5, 8], [18, 40]][b],
                "cross_check": cc,
                "truth": [0.0] * 5,
                "attempts": [],
                "ess": 1000.0 * row,
                "reliable": True,
                "log_evidence_is": 10.0 * row,
                "flow_vs_reference": dict(zip(NAMES, ms, strict=True)),
            }
        )
        if cc:
            rows.append(
                {
                    "row": row,
                    "snr": snr,
                    "agrees": True,
                    "n_calls": 10,
                    "seconds": 1.0,
                    "workers": 1,
                    "reference_vs_dynesty": {p: good for p in NAMES},
                }
            )
    by_snr = [
        {"snr": s, "n_injections": 2, "n_reliable": 2, "n_pairs": 10, "fraction_agreeing": None}
        for s in ([5, 8], [18, 40])
    ]
    return {
        "n_injections": 4,
        "ess_floor": 500.0,
        "unreliable": [],
        "ess": {str(i["row"]): i["ess"] for i in injections},
        "by_snr": by_snr,
        "cross_check": {
            "dynesty_used": True,
            "n_expected": 2,
            "n": 2,
            "agreeing_injections": 2,
            "reference_accepted": True,
            "rows": rows,
        },
        "diagnostics": {
            "log_evidence": [
                {
                    "row": r["row"],
                    "is": 10.0 * r["row"],
                    "dynesty": 10.0 * r["row"] + 0.1,
                    "dynesty_err": 0.05,
                    "is_minus_dynesty": -0.1,
                }
                for r in rows
            ],
            "flow_vs_dynesty": {str(r["row"]): {p: good for p in NAMES} for r in rows},
        },
        "injections": injections,
    }


def test_summary_figures_readme_and_blueprint(tmp_path, capsys):
    summ = _script("summarise_reference")
    out = tmp_path / "phase4b"
    out.mkdir()
    (out / "report.json").write_text(json.dumps(_report()))
    (out / "selection.json").write_text("{}")
    bp = tmp_path / "BLUEPRINT.md"
    bp.write_text(f"intro\n{summ.BEGIN}\nold\n{summ.END}\noutro\n")
    s = summ.write_outputs(out, blueprint=bp)
    assert "marginals.png skipped" in capsys.readouterr().out
    fr = s["flow_vs_reference"]
    assert (fr["overall"]["k"], fr["overall"]["n"]) == (12, 20)
    assert fr["per_parameter"]["luminosity_distance"]["k"] == 4
    assert [b["k"] for b in fr["per_snr_bin"]] == [6, 6]
    lo, hi = fr["overall"]["ci"]
    assert 0 < lo < 12 / 20 < hi < 1
    ex = s["exploratory"]
    assert ex["label"].startswith("EXPLORATORY")
    assert ex["failed_criterion_counts_total"] == {"shift": 4, "std_ratio": 4, "js": 8}
    assert ex["flow_wider_than_reference"]["k"] == 8  # the 4 wide (1.5) and 4 shifted (1.1) pairs
    assert ex["spearman_shift_chirp_mass_vs_chi_eff"]["n"] == 4
    b = ex["flow_vs_is_against_flow_vs_dynesty"]
    assert (b["n_pairs"], b["both_agree"], b["agree_vs_dynesty_only"]) == (10, 7, 3)
    acc = s["reference_acceptance"]
    assert acc["accepted"] is True and acc["max_abs_ln_z_difference"] == pytest.approx(0.1)
    for f in ("agreement.png", "shift_and_std_ratio.png", "cross_check.png", "README.md"):
        assert (out / f).stat().st_size > 0
    assert not (out / "marginals.png").exists()
    readme = (out / "README.md").read_text()
    assert summ.sha256(out / "report.json") in readme and "marginals.png" in readme
    text = bp.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n") and "old" not in text
    assert "12/20" in text and "EXPLORATORY" in text
    summ.write_outputs(out, blueprint=bp)  # idempotent
    assert bp.read_text() == text
