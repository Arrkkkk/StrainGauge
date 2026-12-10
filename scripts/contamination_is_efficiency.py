"""Phase 4c IS efficiency on the headline cells (BLUEPRINT.md 14.6.2, item 5).

DESCRIPTIVE ONLY, NOT A CONFIRMATORY TEST. The whitened Gaussian likelihood is not valid
for glitched data, so no reference accuracy is claimed; the efficiency (ESS / proposals)
only describes how well the flow covers that likelihood.

For each headline cell and each of the first 20 headline rows, the contaminated datum is
rebuilt exactly as in ``scripts/run_contamination.py`` (clean signal and noise from the
clean shard records, glitch or drift as in the cell) and
:func:`straingauge.evaluate.importance.reference_posterior` runs with the flow as
proposal: 10^5 proposals, K = 1 (one psi per proposal), no escalation, the training-PSD
likelihood. Proposal seeds: ``SeedSequence([20261501, 9003, row])`` for numpy and
:func:`straingauge.robustness.design.torch_seed` (code 9003) for torch, the same for every
cell of a row. One output file per cell (``<cell>.npz``), skipped if present; run locally.

Example::

    python scripts/contamination_is_efficiency.py --run data/phase4c \\
        --weights data/models/stage_a_weights.pt --bank data/kaggle_bank \\
        --reference-psd data/kaggle_bank/reference_psd/GW190521_074359.npz \\
        --out data/phase4c_is
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from straingauge.evaluate.importance import reference_posterior
from straingauge.likelihood import WhitenedLikelihood
from straingauge.robustness import design as D
from straingauge.robustness.contamination import row_datum, row_noise
from straingauge.robustness.glitches import arrival_times, draw_shape, make_glitch
from straingauge.sim.stage_a_prior import StageAPrior
from straingauge.sim.waveforms import band_frequencies, band_waveform

log = logging.getLogger("contamination_is_efficiency")
ROOT = Path(__file__).resolve().parents[1]
NOTE = "descriptive only; not a confirmatory test"
N_ROWS = 20
N_PROPOSALS = 100_000
PSI_POINTS = 1
IS_CODE = 9003


def _runner():
    spec = importlib.util.spec_from_file_location(
        "run_contamination", ROOT / "scripts" / "run_contamination.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cell_datum(ctx, cell: D.Cell, row: int, rec, sigma, band) -> np.ndarray:
    """Contaminated datum [D, F] of ``row`` in ``cell``, built as the runner builds it."""
    sig_like = {
        "segment": ctx.seg,
        "detectors": ctx.dets,
        "psd": ctx.psd,
        "psd_freqs": ctx.psd_freqs,
    }
    noise = row_noise(sig_like, rec["state"])
    glitch, drift, kd = None, None, None
    if cell.is_glitch:
        kd = list(ctx.dets).index(cell.detector)
        shape = draw_shape(cell.family, cell.detector, row)
        t_arr = arrival_times(
            ctx.net,
            np.array([rec["ra"]]),
            np.array([rec["dec"]]),
            ctx.t_trigger,
            np.array([rec["delta_tc"]]),
        )[0, kd]
        glitch = make_glitch(
            shape, ctx.seg, ctx.t_trigger, t_arr, cell.offset, cell.value, sigma[kd]
        )
    else:
        drift = (cell.family, cell.value)
    return row_datum(
        rec["hw"], sigma, band, ctx.seg, noise, glitch=glitch, glitch_detector=kd, drift=drift
    )


def efficiency_rows(efficiency: Sequence[float]) -> dict[str, float]:
    e = np.asarray(efficiency, float)
    return {"n": int(len(e)), "median": float(np.median(e)), "min": float(e.min())}


def run(
    run_dir,
    weights,
    bank,
    out,
    *,
    selection=None,
    simulator_config=None,
    reference_psd=None,
    device="cpu",
    n_rows=N_ROWS,
    n_proposals=N_PROPOSALS,
    cells=None,
) -> dict:
    rc = _runner()
    selection = selection or rc.SELECTION
    ctx = rc.Context(weights, bank, selection, simulator_config, reference_psd, device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(
        f"Phase 4c IS efficiency on headline cells: {NOTE}.\n"
        f"{n_proposals} proposals, K = {PSI_POINTS}, no escalation, first {n_rows} rows.\n"
    )
    rows = list(ctx.sel["headline"]["rows"])[:n_rows]
    rec = {}
    for k in sorted({ctx.shard_of(r) for r in rows}):
        rec.update(rc.load_clean_records(Path(run_dir) / "clean" / f"shard_{k:04d}.npz"))
    sigma = rc._sigma(ctx)
    w = ctx.sim_cfg["waveform"]
    band = band_frequencies(ctx.seg["f_min"], ctx.seg["f_max"], w["delta_f"])
    prior = StageAPrior(ctx.sim_cfg)

    def waveform(intr: np.ndarray) -> np.ndarray:
        return np.stack([band_waveform(t, w, band) for t in intr]).astype(complex)

    chosen = [c for c in D.select_cells(D.grid_cells(), cells) if c.headline]
    written, skipped = [], []
    for c in chosen:
        path = out / f"{c.name}.npz"
        if path.exists():
            skipped.append(c.name)
            continue
        res = {"rows": [], "ess": [], "efficiency": [], "seconds": []}
        for r in rows:
            t0 = time.monotonic()
            d = cell_datum(ctx, c, r, rec[r], sigma, band)
            lik = WhitenedLikelihood(
                d,
                band,
                sigma,
                ctx.net,
                ctx.t_trigger,
                tuple(ctx.sim_cfg["priors"]["delta_tc"]),
                reference_distance=w["reference_distance"],
            )
            ref = reference_posterior(
                ctx.model,
                lik,
                prior,
                waveform,
                torch.as_tensor(d)[None].to(ctx.dev),
                rec[r]["sky"],
                n=n_proposals,
                psi_points=PSI_POINTS,
                rng=np.random.default_rng([D.BASE_SEED, IS_CODE, r]),
                torch_seed=D.torch_seed(IS_CODE, r),
                n_resample=1000,
            )
            for key, v in (
                ("rows", r),
                ("ess", ref["ess"]),
                ("efficiency", ref["efficiency"]),
                ("seconds", time.monotonic() - t0),
            ):
                res[key].append(v)
        arrays = {k: np.array(v) for k, v in res.items()}
        arrays["note"] = np.array(NOTE)
        arrays["settings"] = np.array(
            json.dumps({"proposals": n_proposals, "psi_points": PSI_POINTS, "rows": n_rows})
        )
        tmp = path.with_name(path.stem + ".tmp.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        written.append(c.name)
        log.info("%s: %d rows (%s)", c.name, len(rows), NOTE)
    return {"written": written, "skipped": skipped, "note": NOTE}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="output directory of run_contamination.py")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--simulator-config", default=None)
    ap.add_argument("--reference-psd", default=None)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="data/phase4c_is")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    log.info("IS efficiency: %s", NOTE)
    sim = args.simulator_config or str(Path(args.bank) / "phase2.yaml")
    run(
        args.run,
        args.weights,
        args.bank,
        args.out,
        selection=args.selection,
        simulator_config=sim,
        reference_psd=args.reference_psd,
        device=args.device,
        cells=args.cells,
    )


if __name__ == "__main__":
    main()
