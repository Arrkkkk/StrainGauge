# Phase 4c results: contamination of stage A

Pre-registered protocol: BLUEPRINT.md section 14.6, with its clarifications and
implementation notes. The run itself (`clean/`, `cells/`, `mismatch.json`) is large and
is not committed. It is the Kaggle output of `notebooks/05_contamination_at_scale.ipynb`
at commit `fbda486`, kept locally in `data/phase4c/` (git-ignored).

## Files

| File | What it is | Written by |
|---|---|---|
| `selection.json` | Design, not a result: the three SNR strata (first 200 rows of each, in row order), the headline ensemble (first 1,000 rows) and the Phase 4a replay settings | `scripts/run_contamination.py --write-selection` |
| `summary.json` | The pre-registered analysis: the manifest check, identity cells as implementation checks, per-cell summaries, breakdown strengths, headline rank statistics against clean, the confirmatory tests C1, C2a, C2b and C3, the mismatch, glitch descriptives and (if given) the descriptive IS efficiency. Also the sha256 of every input file and the code commit | `scripts/summarise_contamination.py` |
| `median_shift_chirp_mass.png`, `median_shift_luminosity_distance.png` | Median \|paired shift\| (clean posterior std) by strength and offset, per glitch family and SNR stratum | `scripts/summarise_contamination.py` |
| `pp_headline_chirp_mass.png` | Chirp-mass P-P deviation, clean against contaminated, for the 15 headline cells | `scripts/summarise_contamination.py` |
| `c3_drift.png` | C3: mismatch against the increase of the chirp-mass maximum \|P-P deviation\| (n = 9 settings) | `scripts/summarise_contamination.py` |
| `blueprint_block.md` | The generated BLUEPRINT.md section 14.7 block (every number comes from `summary.json`) | `scripts/summarise_contamination.py` |

The IS-efficiency outputs (`data/phase4c_is/<cell>.npz`) are descriptive only, are not a
confirmatory test, and are not committed.

## Regenerate

1. IS efficiency (descriptive; local; resumable; first 20 headline rows of each headline
   cell, 10^5 proposals, K = 1, no escalation):

   ```bash
   python scripts/contamination_is_efficiency.py --run data/phase4c \
       --weights data/models/stage_a_weights.pt --bank data/kaggle_bank \
       --reference-psd data/kaggle_bank/reference_psd/GW190521_074359.npz \
       --out data/phase4c_is
   ```

2. Summary, figures and the BLUEPRINT.md section 14.7 block. The script refuses to run if
   the manifest check fails:

   ```bash
   python scripts/summarise_contamination.py --run data/phase4c \
       --is-efficiency data/phase4c_is --out docs/results/phase4c --blueprint
   ```

   Leave out `--blueprint` to write `blueprint_block.md` only, without changing BLUEPRINT.md.
