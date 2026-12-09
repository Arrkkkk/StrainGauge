"""Write a weights-only release file from a stage-A training checkpoint.

Usage::

    python scripts/export_model.py --checkpoint data/models/best.pt \\
        --config configs/phase3_kaggle.yaml \\
        --simulator-config data/kaggle_bank/phase2.yaml \\
        --git-commit c2bb114504cb46cb691de45029976bf83f0eb1a3 \\
        --out data/models/stage_a_weights.pt \\
        --validate-config local_phase3.yaml

``--config`` must be the config the checkpoint was trained with: its SHA-256 (with the
simulator config) has to match the checkpoint. ``--simulator-config`` replaces the
``simulator_config`` path for loading only (the hash depends on its contents, not its
path). With ``--validate-config`` (the same run config with local bank paths) the export
is reloaded on CPU and the validation NLL is recomputed on the full validation set.
The release file contains no optimiser state (see ``straingauge.models.export``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from straingauge.data import load_config
from straingauge.models.export import export_payload, load_export, save_export
from straingauge.sim.waveforms import band_frequencies
from straingauge.train import _load_inputs, config_sha256, evaluate_nll, parameter_bounds


def export(
    checkpoint: str | Path,
    config: str | Path,
    out: str | Path,
    git_commit: str,
    simulator_config: str | Path | None = None,
) -> dict:
    """Check the config hash, write the release file and return its summary."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = load_config(config)
    sim_cfg = load_config(simulator_config or cfg["simulator_config"])
    digest = config_sha256(cfg, sim_cfg)
    if digest != ck["meta"]["config_sha256"]:
        raise ValueError(
            f"config {config} hashes to {digest}, checkpoint has {ck['meta']['config_sha256']}"
        )
    s, w = sim_cfg["segment"], sim_cfg["waveform"]
    n_freq = len(band_frequencies(s["f_min"], s["f_max"], w["delta_f"]))
    payload = export_payload(
        ck, cfg, parameter_bounds(sim_cfg), len(cfg["detectors"]), n_freq, git_commit
    )
    sha, size = save_export(payload, out)
    return {"path": str(out), "sha256": sha, "bytes": size, "step": payload["step"]}


def validate(export_path: str | Path, local_config: str | Path) -> dict:
    """Reload the export on CPU and recompute the validation NLL (training val seed)."""
    model, payload = load_export(export_path, "cpu")
    cfg = load_config(local_config)
    _, sim_val, meta, _, _ = _load_inputs(cfg, torch.device("cpu"))
    for key, mine in (
        ("bank_manifest_sha256", meta["bank_manifest_sha256"]),
        ("bank_basis_sha256", meta["basis_sha256"]),
    ):
        if payload[key] != mine:
            raise ValueError(f"local bank {key} {mine} differs from the export's {payload[key]}")
    t = payload["config"]["training"]
    bins = [float(b) for b in t["snr_bins"]]
    res = evaluate_nll(model, sim_val, int(t["val_size"]), int(t["val_seed"]), 2000, bins)
    return {"val_nll": res["nll"], "n": res["n"], "by_snr": res["by_snr"]}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--simulator-config", default=None)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--validate-config", default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    info = export(args.checkpoint, args.config, args.out, args.git_commit, args.simulator_config)
    print(f"wrote {info['path']} (step {info['step']})")
    print(f"sha256 {info['sha256']}")
    print(f"size {info['bytes']} bytes ({info['bytes'] / 2**20:.1f} MiB)")
    if args.validate_config:
        res = validate(args.out, args.validate_config)
        print(f"reloaded on CPU: validation NLL {res['val_nll']:.4f} (n = {res['n']})")
        print(json.dumps(res["by_snr"]))


if __name__ == "__main__":
    main(sys.argv[1:])
