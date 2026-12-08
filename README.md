# StrainGauge

Robustness of amortized gravitational-wave parameter estimation to non-Gaussian detector noise.

StrainGauge builds a neural posterior estimation pipeline for aligned-spin binary black hole
signals in the two LIGO detectors, then measures how its posteriors degrade under real
detector glitches and PSD drift, and develops a diagnostic for untrustworthy posteriors.

**Status:** Phase 1 (signal-processing foundations).

## Install

```bash
pip install -e ".[dev]"        # core + tests
pip install -e ".[ml,pe,dev]"  # everything
```

## Usage

```bash
make test          # all tests (some download data from GWOSC)
make test-offline  # tests that need no internet
make lint
```

## Notebooks

- [Gravitational-wave signal processing from scratch](https://www.kaggle.com/code/rajitagrawall/gravitational-wave-signal-processing-from-scratch) (Phase 1)

## Datasets

- [StrainGauge BBH waveform bank (SVD-compressed)](https://www.kaggle.com/datasets/rajitagrawall/straingauge-bbh-waveform-bank-svd-compressed/data) (Phase 2): 500,000 IMRPhenomD aligned-spin waveforms, complex64 SVD coefficients to rank 100

## Data and acknowledgement

This research uses data obtained from the Gravitational Wave Open Science Center
(GWOSC, https://gwosc.org), a service of the LIGO Laboratory, the LIGO Scientific
Collaboration, the Virgo Collaboration and KAGRA (the LVK). Data are released under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0).

- R. Abbott et al. (LVK), "Open data from the third observing run of LIGO, Virgo, KAGRA
  and GEO", ApJS 267, 29 (2023).
- R. Abbott et al. (LIGO Scientific and Virgo Collaborations), "Open data from the first
  and second observing runs of Advanced LIGO and Advanced Virgo", SoftwareX 13, 100658 (2021).
