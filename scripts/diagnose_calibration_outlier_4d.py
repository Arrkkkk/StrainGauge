"""Phase 4d: descriptive diagnosis of the largest calibration S_A (calibration rows only).

Writes ``docs/results/phase4d/calibration_outlier.json``: the counts of calibration rows
above 2x and 3x the S_A threshold, and for the row with the largest S_A its window and
detector, the profile fit against the injected extrinsics, the flow median against the
truth, the residual and signal power, and the input-projection loss of 14.5.1
(``scripts/analyse_input_projection.py``). No definition, threshold or window changes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cal", type=Path, default=Path("data/phase4d_cal"))
    ap.add_argument(
        "--out", type=Path, default=Path("docs/results/phase4d/calibration_outlier.json")
    )
    a = ap.parse_args(argv)
    cal4d, proj = _script("calibrate_4d"), _script("analyse_input_projection")
    from straingauge.evaluate.injections import replay_shard
    from straingauge.evaluate.release import load_release
    from straingauge.robustness.glitches import row_space_basis
    from straingauge.robustness.profile import profile_residual

    s = cal4d.load_scores(sorted(a.cal.glob("cal_*.npz")))
    th = json.loads((ROOT / "docs/results/phase4d/thresholds.json").read_text())["thresholds"]
    i = int(np.argmax(s["s_a"]))
    row = int(s["row"][i])
    args = SimpleNamespace(
        weights="data/models/stage_a_weights.pt", bank="data/kaggle_bank",
        simulator_config="configs/phase2.yaml",
        reference_psd="data/kaggle_bank/reference_psd/GW190521_074359.npz",
        constants="docs/results/phase4d/constants.json",
        selection="docs/results/phase4c/selection.json", device="cpu", rows=None,
    )  # fmt: skip
    sel = json.loads(Path(args.selection).read_text())
    if row not in cal4d.calibration_rows(sel):
        raise SystemExit("not a calibration row")
    env, rows_source, _ = cal4d.production_env(args)
    ri = next(iter(rows_source([row])))
    smp, _ = env["sampler"](ri["data"], ri["sky"], cal4d.N_SAMPLES, cal4d.flow_seed(row))
    med = np.median(smp, axis=0)
    r, fit = profile_residual(ri["data"], med, ri["ra"], ri["dec"], **env["profile"])
    rel = load_release(args.weights, args.bank, simulator_config=args.simulator_config,
                       reference_psd=args.reference_psd)  # fmt: skip
    p4 = sel["phase4a"]
    k = (row - p4["rows"][0]) // p4["shard_size"]
    sig = replay_shard(
        rel["sim_cfg"], rel["psd_freqs"], rel["psd"], rel["detectors"], rel["t_trigger"],
        args.bank, seed=p4["seed"], shard=k, shard_size=p4["shard_size"], n=p4["n"],
        first_row=p4["rows"][0],
    )  # fmt: skip
    j = int(np.searchsorted(sig["rows"], row))
    hw = sig["hw"].numpy()[j]
    ext = {key: float(v[j]) for key, v in sig["extrinsic"].items()}
    w = rel["model"].embedding.projection.weight.detach().double().cpu().numpy()
    bases = [row_space_basis(x) for x in w]
    loss = proj.snr_before_after(hw[None], bases)
    out = {
        "note": "descriptive, calibration rows only; no definition, threshold or window changes",
        "s_a_threshold": th["S_A"],
        "rows_above_2x_threshold": int(np.sum(s["s_a"] > 2 * th["S_A"])),
        "rows_above_3x_threshold": int(np.sum(s["s_a"] > 3 * th["S_A"])),
        "largest_five_s_a": np.sort(s["s_a"])[-5:].tolist(),
        "row": row,
        "s_a": float(s["s_a"][i]),
        "s_a_detector": rel["detectors"][int(s["s_a_detector"][i])],
        "s_a_window_s": [float(s["s_a_start"][i]), float(s["s_a_end"][i])],
        "s_b": float(s["s_b"][i]),
        "network_snr": float(sig["snr"][j]),
        "truth": dict(zip(cal4d_names(), sig["theta"][j].tolist(), strict=True)),
        "flow_median": dict(zip(cal4d_names(), med.tolist(), strict=True)),
        "flow_std": dict(zip(cal4d_names(), smp.std(axis=0).tolist(), strict=True)),
        "fit": fit,
        "true_extrinsics": {
            "polarization": ext["polarization"],
            "phase_mod_pi": ext["phase"] % np.pi,
            "delta_tc": ext["delta_tc"],
        },  # fmt: skip
        "delta_tc_at_prior_edge": bool(abs(abs(fit["delta_tc"]) - 0.1) < 1.0 / 4096),
        "residual_power": float(np.sum(np.abs(r) ** 2)),
        "true_signal_power": float(np.sum(np.abs(hw) ** 2)),
        "noise_power_at_truth": float(np.sum(np.abs(ri["data"] - hw) ** 2)),
        "expected_noise_power": 2 * hw.size,
        "input_projection": {key: float(v[0]) for key, v in loss.items()},
    }
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


def cal4d_names() -> list[str]:
    return ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination"]


if __name__ == "__main__":
    raise SystemExit(main())
