"""Open a stage-A release file together with the bank and reference PSDs it was trained
with, checking the config and bank-basis hashes (used by the Phase 4 scripts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_release(
    weights: str | Path,
    bank: str | Path,
    *,
    simulator_config: str | Path | None = None,
    reference_psd: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load the model and its inputs; raise if the simulator config or the bank basis
    differ from those of training.

    Returns ``model``, ``payload``, ``cfg`` (training config), ``sim_cfg``, ``detectors``,
    ``psd_freqs`` (Hz), ``psd`` (dict of one-sided PSDs, 1/Hz), ``t_trigger`` (GPS s)
    and ``test_rows`` (the held-out ``[lo, hi)`` bank range).
    """
    from ..data import load_config
    from ..models.export import load_export
    from ..train import config_sha256

    model, payload = load_export(weights, device)
    cfg = payload["config"]
    sim_cfg = load_config(simulator_config or cfg["simulator_config"])
    if config_sha256(cfg, sim_cfg) != payload["config_sha256"]:
        raise ValueError("simulator config differs from the one the weights were trained with")
    man = json.loads((Path(bank) / "manifest.json").read_text())
    if man["basis_sha256"] != payload["bank_basis_sha256"]:
        raise ValueError("bank basis differs from the one the weights were trained with")
    ref = np.load(reference_psd or cfg["reference_psd"])
    dets = tuple(cfg["detectors"])
    return {
        "model": model,
        "payload": payload,
        "cfg": cfg,
        "sim_cfg": sim_cfg,
        "detectors": dets,
        "psd_freqs": ref["freqs"],
        "psd": {d: ref[d] for d in dets},
        "t_trigger": float(cfg["t_trigger"]),
        "test_rows": tuple(int(v) for v in cfg["splits"]["svd_test"]),
    }
