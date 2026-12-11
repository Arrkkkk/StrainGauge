# ruff: noqa: E501
"""Phase 4d: supplementary diagnosis of the identity-cell pipeline check (descriptive).

Does NOT replace anything and does not change the frozen verdict (14.8.5 item 3 failed).
For the three identity cells:

(i)  the maximum |identity datum - clean datum| (whitened, frequency domain) over the
     cell's rows, i.e. whether the datum construction reproduces the clean datum;
(ii) the cells scored a second time from the stored clean samples (same
     ``profile_residual``, S_A, S_B and S_C code as ``scripts/evaluate_4d.py``), written
     to ``data/phase4d_eval/identity_supplement`` (outside the manifest), and the maximum
     |score - clean score|.

Writes ``docs/results/phase4d/identity_diagnosis.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTE = "supplementary and descriptive; it does not change the frozen identity-check verdict (FAIL)"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ev4d = _script("evaluate_4d")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=Path("data/phase4c"))
    ap.add_argument("--eval", type=Path, default=Path("data/phase4d_eval"))
    ap.add_argument(
        "--out", type=Path, default=Path("docs/results/phase4d/identity_diagnosis.json")
    )
    ap.add_argument("--weights", default="data/models/stage_a_weights.pt")
    ap.add_argument("--bank", default="data/kaggle_bank")
    ap.add_argument("--simulator-config", default="configs/phase2.yaml")
    ap.add_argument("--reference-psd", default="data/kaggle_bank/reference_psd/GW190521_074359.npz")
    ap.add_argument("--selection", default="docs/results/phase4c/selection.json")
    ap.add_argument("--constants", default="docs/results/phase4d/constants.json")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    ev4d.check_guards(ev4d.RESULTS, a.weights)
    env = ev4d.Env(a.run, a)
    clean = np.load(a.eval / "scores" / "clean.npz")
    cidx = {int(r): i for i, r in enumerate(clean["row"])}
    sup = a.eval / "identity_supplement"
    out = {"note": NOTE, "cells": {}}
    for cell in env.D.identity_cells():
        rows = env.rows(cell)
        datum_diff = max(
            float(np.max(np.abs(env.datum(cell, r) - env.clean(r)["data"]))) for r in rows
        )
        recs = []
        for r in rows:
            c = env.clean(r)
            d = env.datum(cell, r)
            smp = c["samples"]
            rec = ev4d.score_record(
                env, d, c["sky"], c["ra"], c["dec"], smp, env.log_q(d, c["sky"], smp)
            )
            rec["row"] = r
            recs.append(rec)
        arrays = {k: np.array([x[k] for x in recs]) for k in recs[0]}
        ev4d.save_npz(sup / f"{cell.name}.npz", arrays)
        idx = [cidx[int(r)] for r in rows]
        frozen = np.load(a.eval / "scores" / f"{cell.name}.npz")
        out["cells"][cell.name] = {
            "n_rows": len(rows),
            "max_abs_datum_difference": datum_diff,
            "max_abs_score_difference_stored_clean_samples": {
                k: float(np.max(np.abs(arrays[k] - clean[k][idx]))) for k in ("s_a", "s_b", "s_c")
            },
            "max_abs_score_difference_frozen_run": {
                k: float(np.max(np.abs(frozen[k] - clean[k][idx]))) for k in ("s_a", "s_b", "s_c")
            },
        }
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
