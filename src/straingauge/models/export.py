"""Weights-only release files for a trained stage-A posterior model.

A training checkpoint (``best.pt``) carries the optimiser, scheduler, scaler and RNG
states needed to resume. A release file keeps only what inference needs:

- ``model``: the full model state dict (embedding, flow and the parameter-map buffers);
- ``standardisation``: the parameter-map logit mean and std (also in ``model``);
- ``parameter_bounds``, ``n_detectors``, ``n_freq``, ``model_config``: enough to rebuild
  :class:`~straingauge.models.flow.PosteriorModel` without the bank;
- ``embedding_basis``: the trained per-detector projection weights ``[D, 2r, 2F]`` (the
  SVD-initialised basis after training; also in ``model``);
- ``config``, ``config_sha256``, ``bank_manifest_sha256``, ``bank_basis_sha256``,
  ``git_commit``, ``step``, ``val_nll``, ``val_by_snr``, ``init_report``.

Only tensors and plain Python containers are stored, so the file loads with
``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .flow import PosteriorModel

FORMAT = "straingauge-stage-a-weights"
VERSION = 1


def _plain(x: Any) -> Any:
    """Recursively convert to types ``torch.load(weights_only=True)`` accepts."""
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)  # inf in SNR bin edges
    if hasattr(x, "item") and not isinstance(x, torch.Tensor):
        return x.item()  # numpy scalars
    return x


def export_payload(
    checkpoint: Mapping[str, Any],
    config: Mapping[str, Any],
    bounds: Sequence[tuple[float, float]],
    n_detectors: int,
    n_freq: int,
    git_commit: str,
) -> dict[str, Any]:
    """Build the release dictionary from a loaded training checkpoint.

    Parameters
    ----------
    checkpoint : mapping
        As written by :meth:`straingauge.train.Trainer.save`.
    config : mapping
        The full run config (YAML contents) the checkpoint was trained with.
    bounds : sequence of (lo, hi)
        Stage-A prior support (``straingauge.train.parameter_bounds``).
    n_detectors, n_freq : int
    git_commit : str
        Commit of the code that trained the model.
    """
    state = {k: v.detach().cpu().clone() for k, v in checkpoint["model"].items()}
    last = checkpoint["history"][-1] if checkpoint["history"] else {}
    meta = checkpoint["meta"]
    return {
        "format": FORMAT,
        "version": VERSION,
        "model": state,
        "standardisation": {
            "mean": checkpoint["standardisation"]["mean"].cpu().clone(),
            "std": checkpoint["standardisation"]["std"].cpu().clone(),
        },
        "embedding_basis": state["embedding.projection.weight"].clone(),
        "parameter_bounds": [[float(lo), float(hi)] for lo, hi in bounds],
        "n_detectors": int(n_detectors),
        "n_freq": int(n_freq),
        "model_config": _plain(copy.deepcopy(config["model"])),
        "config": _plain(copy.deepcopy(dict(config))),
        "config_sha256": meta["config_sha256"],
        "bank_manifest_sha256": meta["bank_manifest_sha256"],
        "bank_basis_sha256": meta["basis_sha256"],
        "git_commit": str(git_commit),
        "step": int(checkpoint["step"]),
        "val_nll": float(checkpoint["best"]),
        "val_by_snr": _plain(last.get("val_by_snr", [])),
        "init_report": _plain(checkpoint.get("init_report", {})),
    }


def save_export(payload: Mapping[str, Any], path: str | Path) -> tuple[str, int]:
    """Atomically write ``payload``; return its SHA-256 and size in bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(payload), tmp)
    tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_size


def load_export(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[PosteriorModel, dict[str, Any]]:
    """Rebuild the model from a release file. Returns ``(model in eval mode, payload)``."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format") != FORMAT or payload.get("version") != VERSION:
        raise ValueError(f"{path} is not a {FORMAT} v{VERSION} file")
    mc = payload["model_config"]
    model = PosteriorModel(
        [tuple(b) for b in payload["parameter_bounds"]],
        payload["n_detectors"],
        payload["n_freq"],
        mc["embedding"],
        mc["flow"],
    )
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, payload
