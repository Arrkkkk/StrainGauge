"""Stage-A training loop with exact resume (BLUEPRINT.md section 10).

Usage::

    python -m straingauge.train --config configs/phase3_smoke.yaml

Data are simulated on the fly (:class:`straingauge.sim.dataset.StageASimulator`), so an
"epoch" is ``steps_per_epoch`` optimiser steps. A checkpoint is written at the end of
every epoch, every ``checkpoint_minutes`` of wall-clock time and when the per-session
time limit ``session_hours`` is reached; a rerun with the same config resumes from it.

A checkpoint stores the model (including the parameter standardisation buffers), the
optimiser, scheduler and gradient-scaler states, the training generator and the global
torch RNG states, the step, the validation history, and the SHA-256 of the config, the
bank manifest and the bank basis. Resuming refuses a checkpoint whose hashes differ.

Everything is logged to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models.flow import PosteriorModel, count_parameters
from .sim.dataset import StageASimulator, fit_signal_basis

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- config


def check_splits(splits: Mapping[str, Any]) -> None:
    """Raise if the train and validation bank ranges overlap each other or the
    reserved SVD test range (BLUEPRINT.md section 8.2 held-out waveforms)."""

    def overlap(a: Sequence[int], b: Sequence[int]) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    train, val, test = splits["train"], splits["validation"], splits["svd_test"]
    for name, ranges in (("train", train), ("validation", val)):
        for r in ranges:
            if not r[0] < r[1]:
                raise ValueError(f"empty {name} range {r}")
            if overlap(r, test):
                raise ValueError(f"{name} range {r} overlaps the SVD test range {test}")
    for a in train:
        for b in val:
            if overlap(a, b):
                raise ValueError(f"train range {a} overlaps validation range {b}")


def config_sha256(cfg: Mapping[str, Any], sim_cfg: Mapping[str, Any]) -> str:
    """SHA-256 of the training config and the simulator config's hashed blocks."""
    from .sim.waveforms import config_hash

    blob = json.dumps({"train": cfg, "simulator": config_hash(sim_cfg)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def parameter_bounds(sim_cfg: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Prior support of the stage-A parameters (``STAGE_A_KEYS`` order)."""
    p = sim_cfg["priors"]
    return [
        tuple(p["chirp_mass"]),
        tuple(p["mass_ratio"]),
        tuple(p["chi"]),
        tuple(p["luminosity_distance"]),
        (-1.0, 1.0),
    ]


def lr_lambda(step: int, total: int, warmup: int, floor: float) -> float:
    """Linear warm-up to 1, then cosine decay to ``floor`` at ``total`` steps."""
    if step < warmup:
        return (step + 1) / warmup
    t = min((step - warmup) / max(total - warmup, 1), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


# --------------------------------------------------------------------------- trainer


class Trainer:
    """Optimisation, validation and checkpointing for one stage-A run.

    Parameters
    ----------
    cfg : mapping
        The ``training`` block of the config (see ``configs/phase3_smoke.yaml``).
    model : PosteriorModel
    sim_train, sim_val : StageASimulator
        Simulators over the train and validation bank rows.
    checkpoint_dir : path
    meta : mapping
        Hashes stored in and checked against checkpoints.
    """

    def __init__(
        self,
        cfg: Mapping[str, Any],
        model: PosteriorModel,
        sim_train: StageASimulator,
        sim_val: StageASimulator,
        checkpoint_dir: str | Path,
        meta: Mapping[str, str],
    ) -> None:
        self.cfg = dict(cfg)
        self.model = model
        self.sim_train, self.sim_val = sim_train, sim_val
        self.dir = Path(checkpoint_dir)
        self.meta = dict(meta)
        self.device = next(model.parameters()).device
        self.amp = bool(cfg.get("amp", False))
        self.opt = torch.optim.AdamW(
            model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
        )
        total = int(cfg["steps"])
        warmup = max(1, int(round(float(cfg["warmup_fraction"]) * total)))
        floor = float(cfg.get("min_lr_fraction", 0.0))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_lambda(s, total, warmup, floor)
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.gen = torch.Generator(self.device).manual_seed(int(cfg["seed"]))
        self.step = 0
        self.best = math.inf
        self.history: list[dict[str, Any]] = []
        self.init_report: dict[str, Any] = {}

    # ---------------------------------------------------------------- initialisation

    def initialise(self, init_cfg: Mapping[str, Any]) -> dict[str, Any]:
        """Fit the parameter standardisation and the SVD embedding initialisation.

        Both use dedicated seeds and training rows only. Returns (and logs) the spline
        bound check: the fraction of standardised targets with ``|z| > bound``.
        """
        g = torch.Generator(self.device).manual_seed(int(init_cfg["seed"]))
        theta = self.sim_train.sample_theta(int(init_cfg["n_standardisation"]), g)
        self.model.params.fit(theta)
        z, _ = self.model.params(self.sim_train.sample_theta(len(theta), g))
        bound = float(init_cfg["spline_bound"])
        outside = (z.abs() > bound).double().mean(0).cpu().numpy()
        report: dict[str, Any] = {
            "spline_bound": bound,
            "z_min": z.min(0).values.cpu().numpy().round(3).tolist(),
            "z_max": z.max(0).values.cpu().numpy().round(3).tolist(),
            "fraction_outside_bound": outside.tolist(),
        }
        log.info(
            "standardised logit range per parameter: min %s, max %s; fraction outside +-%.0f: %s",
            report["z_min"],
            report["z_max"],
            bound,
            [f"{v:.1e}" for v in outside],
        )
        n_fit = min(int(init_cfg["n_basis"]), self.sim_train.n_rows)
        rows = torch.randperm(self.sim_train.n_rows, generator=g, device=self.device)[:n_fit]
        rank = self.model.embedding.projection.weight.shape[1] // 2
        t0 = time.monotonic()
        vh, ev = fit_signal_basis(
            self.sim_train, rows, g, rank, batch=int(init_cfg.get("basis_batch", 2000))
        )
        self.model.embedding.projection.init_from_basis(vh)
        log.info(
            "embedding basis: rank %d per detector from %d training rows (%.0f s); "
            "smallest eigenvalue fraction %s",
            rank,
            n_fit,
            time.monotonic() - t0,
            [f"{v:.1e}" for v in (ev[:, -1] / ev.sum(-1)).cpu().numpy()],
        )
        report.update({"basis_rank": rank, "basis_rows": n_fit})
        self.init_report = report
        return report

    def log_snr_distribution(self, n_batches: int = 10) -> np.ndarray:
        """Log percentiles of the optimal network SNR of training data (separate seed)."""
        g = torch.Generator(self.device).manual_seed(int(self.cfg["seed"]) + 1)
        b = int(self.cfg["batch_size"])
        snr = torch.cat([self.sim_train.sample(b, g, noise=False)["snr"] for _ in range(n_batches)])
        q = np.percentile(snr.cpu().numpy(), [1, 10, 50, 90, 99])
        edges = self.cfg["snr_bins"]
        counts = np.histogram(snr.cpu().numpy(), bins=[*edges[:-1], np.inf])[0]
        log.info(
            "training optimal network SNR (with c), %d draws: p1 %.1f, p10 %.1f, median "
            "%.1f, p90 %.1f, p99 %.1f; fraction per bin %s: %s",
            len(snr),
            *q,
            edges,
            np.round(counts / len(snr), 3).tolist(),
        )
        return snr.cpu().numpy()

    # ---------------------------------------------------------------- steps

    def train_step(self) -> tuple[float, float]:
        """One optimiser step; returns ``(loss, gradient norm before clipping)``."""
        self.model.train()
        batch = self.sim_train.sample(int(self.cfg["batch_size"]), self.gen)
        loss = -self.model.log_prob(batch["theta"], batch["data"], batch["sky"], amp=self.amp)
        loss = loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {self.step}")
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        gnorm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), float(self.cfg["grad_clip"])
        )
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self.step += 1
        return loss.item(), gnorm.item()

    def evaluate_nll(self, sim: StageASimulator, n: int, seed: int) -> dict[str, Any]:
        """Mean NLL on a fixed set (see :func:`evaluate_nll`)."""
        return evaluate_nll(
            self.model, sim, n, seed, int(self.cfg["val_batch"]), self.cfg["snr_bins"]
        )

    def validate(self) -> dict[str, Any]:
        """Validation and train-subset NLL with the same procedure; logs the gap."""
        n = int(self.cfg["val_size"])
        val = self.evaluate_nll(self.sim_val, n, int(self.cfg["val_seed"]))
        trn = self.evaluate_nll(self.sim_train, n, int(self.cfg["val_seed"]) + 1)
        rec = {
            "step": self.step,
            "val_nll": val["nll"],
            "train_nll": trn["nll"],
            "gap": trn["nll"] - val["nll"],
            "val_by_snr": val["by_snr"],
            "lr": self.sched.get_last_lr()[0],
        }
        self.history.append(rec)
        log.info(
            "step %d: val NLL %.4f, train-subset NLL %.4f, train - val gap %+.4f (n = %d each)",
            self.step,
            val["nll"],
            trn["nll"],
            rec["gap"],
            val["n"],
        )
        log.info(
            "  val NLL by SNR: %s",
            ", ".join(
                f"[{b['snr'][0]:g}, {b['snr'][1]:g}) n={b['n']} {b['nll']:.3f}"
                if b["nll"] is not None
                else f"[{b['snr'][0]:g}, {b['snr'][1]:g}) n=0"
                for b in val["by_snr"]
            ),
        )
        return rec

    # ---------------------------------------------------------------- checkpoints

    def state(self) -> dict[str, Any]:
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "generator": self.gen.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": cuda,
            "step": self.step,
            "best": self.best,
            "history": self.history,
            "init_report": self.init_report,
            "standardisation": {
                "mean": self.model.params.mean.cpu(),
                "std": self.model.params.std.cpu(),
            },
            "meta": self.meta,
            "training_config": self.cfg,
        }

    def save(self, name: str) -> Path:
        """Atomically write ``checkpoint_dir/name``."""
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        tmp.replace(path)
        return path

    def load(self, path: str | Path) -> None:
        """Restore a checkpoint; refuse one written for other inputs."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        for k, v in self.meta.items():
            if ck["meta"].get(k) != v:
                raise ValueError(f"checkpoint {path} has {k} {ck['meta'].get(k)}, expected {v}")
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.gen.set_state(ck["generator"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        self.step, self.best = int(ck["step"]), float(ck["best"])
        self.history, self.init_report = list(ck["history"]), dict(ck["init_report"])

    # ---------------------------------------------------------------- loop

    def run(self, max_steps: int | None = None) -> str:
        """Train until ``steps`` (or ``max_steps`` more steps, or the session limit).

        Returns the stop reason: ``"done"``, ``"max_steps"`` or ``"session_limit"``.
        """
        c = self.cfg
        total, per_epoch = int(c["steps"]), int(c["steps_per_epoch"])
        val_every, log_every = int(c["val_every"]), int(c["log_every"])
        timer = float(c["checkpoint_minutes"]) * 60.0
        limit = float(c["session_hours"]) * 3600.0 - float(c.get("session_margin_minutes", 10)) * 60
        start = last_ck = time.monotonic()
        stop_at = total if max_steps is None else min(total, self.step + int(max_steps))
        losses: list[float] = []
        t_log = time.monotonic()
        while self.step < stop_at:
            loss, gnorm = self.train_step()
            losses.append(loss)
            if self.step % log_every == 0:
                dt = time.monotonic() - t_log
                log.info(
                    "step %d/%d: loss %.4f (mean of last %d), grad norm %.2f, lr %.2e, "
                    "%.0f examples/s",
                    self.step,
                    total,
                    float(np.mean(losses[-log_every:])),
                    log_every,
                    gnorm,
                    self.sched.get_last_lr()[0],
                    log_every * int(c["batch_size"]) / dt,
                )
                t_log = time.monotonic()
            if self.step % val_every == 0 or self.step == total:
                rec = self.validate()
                if rec["val_nll"] < self.best:
                    self.best = rec["val_nll"]
                    self.save("best.pt")
            now = time.monotonic()
            if self.step % per_epoch == 0 or now - last_ck > timer:
                self.save("last.pt")
                last_ck = now
            if now - start > limit and self.step < stop_at:
                self.save("last.pt")
                log.info("session limit reached at step %d; rerun to resume", self.step)
                return "session_limit"
        self.save("last.pt")
        return "done" if self.step >= total else "max_steps"


@torch.no_grad()
def evaluate_nll(
    model: PosteriorModel,
    sim: StageASimulator,
    n: int,
    seed: int,
    batch: int,
    snr_bins: Sequence[float],
) -> dict[str, Any]:
    """Mean NLL on a fixed set: the first ``n`` rows of ``sim`` in order, extrinsics
    and noise from ``seed`` (identical every call). Also stratified by SNR.

    The model is put in eval mode. ``snr_bins`` are bin edges; the last is replaced by
    infinity. Returns ``{"nll", "n", "by_snr"}``.
    """
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device).manual_seed(seed)
    nll, snr = [], []
    for i in range(0, min(n, sim.n_rows), batch):
        rows = torch.arange(i, min(i + batch, n, sim.n_rows), device=device)
        b = sim.sample(len(rows), g, rows=rows)
        nll.append(-model.log_prob(b["theta"], b["data"], b["sky"]))
        snr.append(b["snr"])
    nll_np, snr_np = torch.cat(nll).cpu().numpy(), torch.cat(snr).cpu().numpy()
    edges = [*snr_bins[:-1], np.inf]
    idx = np.digitize(snr_np, edges[1:-1])
    by_bin = [
        {
            "snr": [edges[k], edges[k + 1]],
            "n": int(np.sum(idx == k)),
            "nll": float(np.mean(nll_np[idx == k])) if np.any(idx == k) else None,
        }
        for k in range(len(edges) - 1)
    ]
    return {"nll": float(np.mean(nll_np)), "n": len(nll_np), "by_snr": by_bin}


# --------------------------------------------------------------------------- build


def build_simulators(
    cfg: Mapping[str, Any], device: torch.device
) -> tuple[StageASimulator, StageASimulator]:
    """Train and validation simulators from the config's bank, PSDs and splits."""
    return _load_inputs(cfg, device)[:2]


def _load_inputs(
    cfg: Mapping[str, Any], device: torch.device
) -> tuple[StageASimulator, StageASimulator, dict[str, str], Any, int]:
    from .data import load_config, tukey_power_correction
    from .sim.projection import DetectorNetwork
    from .sim.waveforms import (
        SVDBasis,
        band_frequencies,
        file_sha256,
        load_compressed_coefficients,
    )

    sim_cfg = load_config(cfg["simulator_config"])
    check_splits(cfg["splits"])
    s, w, p = sim_cfg["segment"], sim_cfg["waveform"], sim_cfg["priors"]
    bank = Path(cfg["bank"]["dir"])
    man = json.loads((bank / "manifest.json").read_text())
    basis_path = Path(cfg["bank"]["basis"])
    meta = {
        "config_sha256": config_sha256(cfg, sim_cfg),
        "bank_manifest_sha256": file_sha256(bank / "manifest.json"),
        "basis_sha256": file_sha256(basis_path),
    }
    if man["basis_sha256"] != meta["basis_sha256"]:
        raise ValueError("bank manifest was written with a different basis")
    basis = SVDBasis.load(basis_path)
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    ref = np.load(cfg["reference_psd"])
    dets = tuple(cfg["detectors"])
    psd = np.stack([np.interp(band, ref["freqs"], ref[d]) for d in dets])
    c = tukey_power_correction(int(s["duration"] * s["sample_rate"]), s["tukey_alpha"])
    network = DetectorNetwork(dets, float(cfg["t_trigger"]), device=device)
    rank = int(cfg["bank"]["rank"])

    def simulator(ranges: Sequence[Sequence[int]]) -> StageASimulator:
        params, coeffs, norms = load_compressed_coefficients(
            bank, [tuple(r) for r in ranges], rank=rank
        )
        kw = {"device": device}
        return StageASimulator(
            torch.tensor(coeffs, **kw),
            torch.tensor(norms, **kw),
            torch.tensor(params, **kw),
            torch.tensor(basis.vh, **kw),
            torch.tensor(basis.weights, **kw),
            torch.tensor(psd, **kw),
            torch.tensor(band, **kw),
            network,
            float(cfg["t_trigger"]),
            c,
            w["delta_f"],
            tuple(p["luminosity_distance"]),
            tuple(p["delta_tc"]),
            reference_distance=w["reference_distance"],
        )

    sim_train, sim_val = simulator(cfg["splits"]["train"]), simulator(cfg["splits"]["validation"])
    return sim_train, sim_val, meta, sim_cfg, len(band)


def build(cfg: Mapping[str, Any], device: torch.device) -> tuple[Trainer, bool]:
    """Load the bank and PSDs, build simulators, model and trainer, and resume from
    ``checkpoint_dir/last.pt`` when it exists. Returns ``(trainer, resumed)``."""
    sim_train, sim_val, meta, sim_cfg, n_freq = _load_inputs(cfg, device)
    dets = tuple(cfg["detectors"])
    rank = int(cfg["bank"]["rank"])
    log.info(
        "bank rows: train %d, validation %d (rank %d); SVD test range %s unused",
        sim_train.n_rows,
        sim_val.n_rows,
        rank,
        cfg["splits"]["svd_test"],
    )
    torch.manual_seed(int(cfg["training"]["seed"]))
    m = cfg["model"]
    model = PosteriorModel(parameter_bounds(sim_cfg), len(dets), n_freq, m["embedding"], m["flow"])
    model.to(device)
    log.info(
        "parameters: embedding projection %d, embedding MLP %d, flow %d, total %d",
        count_parameters(model.embedding.projection),
        count_parameters(model.embedding) - count_parameters(model.embedding.projection),
        count_parameters(model.flow),
        count_parameters(model),
    )
    trainer = Trainer(cfg["training"], model, sim_train, sim_val, cfg["checkpoint_dir"], meta)
    last = Path(cfg["checkpoint_dir"]) / "last.pt"
    if last.exists():
        trainer.load(last)
        log.info("resumed from %s at step %d", last, trainer.step)
        return trainer, True
    trainer.initialise(cfg["init"])
    trainer.log_snr_distribution()
    return trainer, False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main(argv: Sequence[str] | None = None) -> None:
    from .data import load_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )
    cfg = load_config(args.config)
    device = resolve_device(cfg["training"].get("device", "auto"))
    torch.set_num_threads(int(cfg["training"].get("cpu_threads", torch.get_num_threads())))
    log.info("device %s, torch %s", device, torch.__version__)
    trainer, _ = build(cfg, device)
    reason = trainer.run(args.max_steps)
    log.info("stopped (%s) at step %d; best val NLL %.4f", reason, trainer.step, trainer.best)


if __name__ == "__main__":
    main()
