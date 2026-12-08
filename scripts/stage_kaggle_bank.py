"""Stage the compressed waveform bank as a Kaggle Dataset folder.

Shards are hard-linked (no extra disk); the manifest, SVD basis, reference PSDs and a
copy of the config are copied; a README.md dataset card is written from the manifest
and the SVD report, so every number in it is measured.

Usage::

    python scripts/stage_kaggle_bank.py --config configs/phase2.yaml --out data/kaggle_bank
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

from straingauge.data import load_config
from straingauge.sim.waveforms import config_hash, file_sha256

logger = logging.getLogger("stage_kaggle_bank")
REPO_URL = "https://github.com/Arrkkkk/StrainGauge"
KAGGLE_OWNER = "rajitagrawall"
KAGGLE_SLUG = "straingauge-bbh-waveform-bank-svd-compressed"
KAGGLE_MOUNT = f"/kaggle/input/datasets/{KAGGLE_OWNER}/{KAGGLE_SLUG}"
PSD_EVENTS = ("GW190521_074359", "GW150914")


def _row(name: str, s: dict) -> str:
    return f"| {name} | {s['median']:.2e} | {s['p99']:.2e} | {s['max']:.2e} |"


def dataset_card(man: dict, report: dict, cfg: dict) -> str:
    """README.md text for the dataset."""
    seg, w = cfg["segment"], cfg["waveform"]
    r = man["svd_index_ranges"]
    psd_names = {
        "reference_H1": "O3a H1 (GW190521_074359 off-source)",
        "reference_L1": "O3a L1 (GW190521_074359 off-source)",
        "compare_H1": "O1 H1 (GW150914 off-source)",
        "compare_L1": "O1 L1 (GW150914 off-source)",
    }
    low = report["rank"]
    store = man["rank_stored"]
    rows_low = "\n".join(_row(psd_names[k], v["plain"]) for k, v in report["test"].items())
    rows_store = "\n".join(_row(psd_names[k], v) for k, v in report[f"test_rank_{store}"].items())
    v = man["versions"]
    return f"""# StrainGauge compressed IMRPhenomD waveform bank

A bank of {man["n"]:,} binary black hole waveforms for amortized gravitational-wave
inference, stored as SVD coefficients. Part of the StrainGauge project: {REPO_URL}

## Contents

- **Waveforms.** {man["n"]:,} independent draws of the intrinsic parameters
  (chirp mass, mass ratio q = m2/m1, aligned spins chi1z, chi2z) from the StrainGauge
  prior. Each is the IMRPhenomD aligned-spin (2,2)-mode plus polarisation h+ at
  inclination 0, coalescence phase 0 and {w["reference_distance"]:g} Mpc, on
  {seg["f_min"]:g}-{seg["f_max"]:g} Hz with df = {w["delta_f"]} Hz
  ({man["frequency_grid"]["n_bins"]:,} bins), computed with PyCBC `get_fd_waveform`
  from f_lower = {w["f_lower"]:g} Hz. Masses are detector-frame solar masses.
- **Storage.** {len(man["shards"])} HDF5 shards of {man["shard_size"]:,} waveforms
  (`shard_00000.h5` ... ). Each shard holds `params` (float64, [n, 4]: chirp_mass,
  mass_ratio, chi1z, chi2z), `coeffs` (complex64, [n, {store}]: SVD coefficients to
  rank {store}) and `norms` (float64, [n]: whitened norm of each waveform).
- `manifest.json`: bank size, seeds, shard list, basis SHA-256, stored and default
  rank, SVD index ranges, config hash and package versions.
- `svd/basis.npz`: the SVD basis ({store} vectors), its whitening weights and
  singular values.
- `reference_psd/`: the one-sided Welch PSDs (H1, L1) used for whitening and
  validation, with JSON sidecars (GPS span, settings, SHA-256).
- `phase2.yaml`: the configuration that produced the bank
  (SHA-256 of its prior/waveform/segment blocks: `{man["config_sha256"]}`).

Shard i draws its parameters from `numpy.random.default_rng([{man["seed"]}, i])`, so
the bank is reproducible shard by shard.

## Conventions

- h_x = -i h+ exactly at zero inclination for the (2,2) mode, so one complex series
  per waveform carries the full intrinsic dependence.
- Merger time: coalescence at t = 0 (PyCBC frequency-domain convention); a time shift
  t0 is applied as h(f) exp(-2 pi i f t0).
- Polarisations for inclination iota and coalescence phase phi_c, with h0 the stored
  waveform:

      h+ = h0 (1 + cos^2 iota) / 2 exp(+2 i phi_c)
      hx = -i h0 cos(iota) exp(+2 i phi_c)

  (verified against PyCBC to ~1e-15; see `straingauge.sim.projection`).
- Distance scaling: h proportional to 1 / d_L.
- Fourier convention d(f) = dt * FFT(d); whitening d_w = d / sqrt(c S_n / (4 df)).

## SVD

- Basis fitted on bank indices {r["train"][0]:,}-{r["train"][1] - 1:,}, after whitening
  with the O3a H1 reference PSD and normalising each waveform to unit norm. Rank chosen
  on validation indices {r["validation"][0]:,}-{r["validation"][1] - 1:,}; mismatch
  reported on test indices {r["test"][0]:,}-{r["test"][1] - 1:,}.
- **Default rank {man["default_rank"]}.** Minimum rank meeting the targets (median
  mismatch < 1e-4 and 99th percentile < 1e-3 under both O3a reference PSDs):
  {man["min_rank_meeting_targets"]}.
- Mismatch 1 - <h, h_rec> / sqrt(<h, h><h_rec, h_rec>) on the {r["test"][1] - r["test"][0]:,}
  test waveforms:

Rank {low}:

| PSD | median | 99th percentile | max |
|---|---|---|---|
{rows_low}

Rank {store}:

| PSD | median | 99th percentile | max |
|---|---|---|---|
{rows_store}

## Loading

```python
from straingauge.sim.waveforms import SVDBasis, load_compressed_bank

d = "{KAGGLE_MOUNT}"
basis = SVDBasis.load(f"{{d}}/svd/basis.npz")
# rank defaults to the manifest's default_rank ({man["default_rank"]})
params, h = load_compressed_bank(d, basis, indices=slice(0, 1000))
# params: [1000, 4] (chirp_mass, mass_ratio, chi1z, chi2z)
# h: [1000, {man["frequency_grid"]["n_bins"]}] complex, h+ at iota = 0, phi_c = 0, 1 Mpc
```

Install the package with `pip install git+{REPO_URL}`.

## Versions

Produced with Python {v["python"]}, numpy {v["numpy"]}, PyCBC {v["pycbc"]},
LALSuite {v["lalsuite"]}, h5py {v["h5py"]}, straingauge {v["straingauge"]}.

## Licence and attribution

The waveforms are synthetic and released under CC BY 4.0. The reference PSDs are
derived from strain data obtained from the Gravitational Wave Open Science Center
(GWOSC, https://gwosc.org), a service of the LIGO Laboratory, the LIGO Scientific
Collaboration, the Virgo Collaboration and KAGRA, released under CC BY 4.0; please
credit GWOSC and the LVK when using them. Code: {REPO_URL}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/kaggle_bank")
    ap.add_argument("--svd-dir", default="data/svd")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    bank = Path(cfg["bank"]["compressed_out_dir"])
    man = json.loads((bank / "manifest.json").read_text())
    if man["config_sha256"] != config_hash(cfg):
        raise SystemExit("manifest config_sha256 does not match the config")
    basis = Path(args.svd_dir) / "basis.npz"
    if man["basis_sha256"] != file_sha256(basis):
        raise SystemExit("manifest basis_sha256 does not match the basis file")

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    (out / "svd").mkdir(parents=True)
    (out / "reference_psd").mkdir()
    for name in man["shards"]:
        os.link(bank / name, out / name)
    shutil.copy2(bank / "manifest.json", out / "manifest.json")
    shutil.copy2(basis, out / "svd" / "basis.npz")
    psd_dir = Path(cfg["reference_psd"]["path"]).parent
    for ev in PSD_EVENTS:
        for ext in (".npz", ".json"):
            shutil.copy2(psd_dir / f"{ev}{ext}", out / "reference_psd" / f"{ev}{ext}")
    shutil.copy2(args.config, out / "phase2.yaml")
    report = json.loads((Path(args.svd_dir) / "report.json").read_text())
    (out / "README.md").write_text(dataset_card(man, report, cfg))
    logger.info("Staged %s", out)


if __name__ == "__main__":
    main()
