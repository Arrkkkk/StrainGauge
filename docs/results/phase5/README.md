# Phase 5 real-data test: how to run it on Kaggle

The protocol is BLUEPRINT.md 14.10, frozen on 2026-12-11, together with its implementation notes. This folder will receive `summary.json` and `blueprint_block.md` from notebook 06b.

Data come from two sources:
- strain from the Gravitational Wave Open Science Center (GWOSC), a service of the LIGO Scientific Collaboration, the Virgo Collaboration and KAGRA (LVK), under CC BY 4.0;
- glitch labels from the Gravity Spy O3a release (Zenodo record 5649212).

Strain is never stored in the repository.

## Notebook 06a: `notebooks/06a_phase5_prepare.ipynb`

1. Create a Kaggle notebook from the file.
2. Settings: **Internet on**. A GPU is not needed.
3. Attach the datasets **straingauge-bbh-waveform-bank-svd-compressed** and **straingauge-stage-a-weights**.
4. In the first code cell, set `REF` to the pushed commit hash.
5. Run all cells. The notebook prints:
   - the time-column check (the input to amendment A13);
   - the number of selected blocks and the estimated download. It stops above 60 blocks (A10).
6. Save a version. The output folder `phase5` (datums, selection and `check.json`) is the input of 06b.

## Notebook 06b: `notebooks/06b_phase5_score.ipynb`

1. Create a Kaggle notebook from the file.
2. Settings: **GPU on** and **Internet on** (for the repository clone).
3. Attach the output of 06a and the same two datasets.
4. Set `REF` to the same commit as in 06a.
5. Run all cells.
   - The score stage refuses to run unless the weights and thresholds hashes match, `thresholds.json` is committed, `check.json` reports every datum finite, and every arm has at least 300 rows.
   - The score stage is resumable: attach the previous version's output to continue.
6. Copy `phase5_results/summary.json` and `blueprint_block.md` into this folder.
