# StrainGauge — Project Blueprint: Robustness of Amortized Gravitational-Wave Parameter Estimation to Non-Gaussian Detector Noise

**Repository:** `straingauge`  **Python package:** `straingauge`
**Author:** Rajit Agrawal
**Version:** 1.0 (December 2026)
**Status:** Planning complete, implementation not started

---

## 1. Abstract

Neural posterior estimation (NPE) with normalizing flows can infer the source parameters of a binary black hole (BBH) merger from gravitational-wave strain data in seconds. Classical stochastic samplers take hours to days for the same task. However, NPE networks are trained on simulated signals in idealised, stationary Gaussian noise. Real LIGO–Virgo data contains transient non-Gaussian artefacts ("glitches"), and its noise power spectral density (PSD) drifts over an observing run.

This project builds an NPE pipeline for aligned-spin BBH signals in the two LIGO detectors. It validates the pipeline's calibration on simulations and on real O3 events. It then systematically measures how posterior accuracy and calibration degrade under real glitches and PSD mismatch. Finally, it develops an out-of-distribution (OOD) detector that flags when an amortized posterior should not be trusted, and it evaluates at least one mitigation strategy. All code is released on GitHub, and the work is presented as three Kaggle notebooks with a published dataset and model.

## 2. Motivation and Prior Work

- **Classical inference.** LVK parameter estimation uses stochastic sampling of a Gaussian likelihood (e.g. LALInference, bilby with dynesty). This approach is accurate but costly.
- **Amortized inference.** Dax et al. (2021, 2023) introduced DINGO, an NPE method that matches classical posteriors. DINGO-IS adds importance sampling for correction and a quality measure.
- **Gap addressed.** The literature has not systematically characterised NPE posterior *bias and coverage* under real glitch morphologies at controlled time offsets and under PSD drift. Practical, cheap trust diagnostics are also underdeveloped. This project does **not** claim to improve on DINGO's accuracy. Its contribution is a robustness characterisation and a diagnostic.

## 3. Research Questions and Hypotheses

| ID | Question | Hypothesis |
|---|---|---|
| RQ1 | Can a compact NPE trained within free Kaggle compute produce calibrated posteriors for aligned-spin BBHs? | Yes, for a reduced parameter set. The P-P plot stays within the 3σ band. |
| RQ2 | How do glitch class and glitch–merger time offset affect posterior bias and coverage? | Bias is largest for glitches overlapping the merger in time and frequency (e.g. Blip). Low-frequency scattered light mainly biases chirp mass and distance. |
| RQ3 | How sensitive is a fixed-PSD network to PSD drift? | Coverage degrades roughly with the mismatch between training and true PSD over the sensitive band. |
| RQ4 | Can cheap diagnostics detect untrustworthy posteriors? | A combination of importance-sampling efficiency, residual Gaussianity and embedding density achieves AUROC ≥ 0.9 for loud glitches. |
| RQ5 | Does a mitigation (glitch augmentation, gating or PSD conditioning) restore calibration? | Glitch augmentation reduces bias at a small cost in clean-data precision. |

## 4. Scope

**In scope**
- BBH signals, waveform approximant `IMRPhenomD` (aligned spins, dominant (2,2) mode)
- Detectors H1 and L1, O3 data
- 4-second analysis segments, 20–512 Hz
- Reduced inference set in stage A, full aligned-spin set in stage B

**Out of scope (unless time remains)**
- Precession and higher-order modes (IMRPhenomXPHM)
- Virgo, KAGRA, O4 data
- Binary neutron stars and neutron star–black hole systems, tidal effects
- Detector calibration uncertainty marginalisation
- Cosmological mass redshifting: masses are treated as detector-frame masses throughout

## 5. Data Sources

| Source | Content | Access | Licence |
|---|---|---|---|
| GWOSC | O1/O3 strain (4096 Hz), event GPS times | `gwosc`, `gwpy.TimeSeries.fetch_open_data` | CC BY 4.0 |
| GWTC-2.1 / GWTC-3 data releases (Zenodo) | Official posterior samples | `pesummary` | CC BY 4.0 |
| Gravity Spy (Zenodo release) | O3 glitch times and class labels | CSV download | Per release terms |
| Self-generated | Waveform bank (SVD-compressed) | Published as a Kaggle Dataset | Project licence |

Every notebook and the README must cite GWOSC and the LVK as the data source.

## 6. Conventions (binding)

These conventions are the most common source of silent bugs. Every function must follow them, and tests must check them.

1. **Fourier transform:** d̃(f) = Δt · FFT(d), where Δt = 1/f_s, T = segment length and Δf = 1/T.
2. **PSD:** one-sided S_n(f), estimated with Welch's method (median averaging, 4 s segments, 50% overlap) from off-source data. **The Welch window must be identical to the analysis-segment window, Tukey(α = 0.1).** A PSD estimated with a lower-leakage window (e.g. Hann) than the segment window lets strong spectral lines leak into neighbouring bins of the segment spectrum without appearing in the PSD; this inflated the whitened variance by up to ~2,000× in single bins in Phase 1 (see §6.1).
3. **Whitening:** d_w(f) = d̃(f) / sqrt(c · S_n(f) / (4Δf)), where c = mean(w²) is the window power correction (c = 0.9375 for Tukey α = 0.1). Each real and imaginary component of whitened noise then has unit variance. This is the same role as bilby's window factor.
4. **Noise-weighted inner product:** ⟨a, b⟩ = 4 Re Σ_f a*(f) b(f) / S_n(f) · Δf = Σ_f Re(a_w* b_w).
5. **Log-likelihood:** log L(θ) = −½ Σ_f |d_w − h_w(θ)|² + const.
6. **Optimal SNR:** ρ_opt = sqrt(⟨h, h⟩). Network SNR is the root-sum-square over detectors.
7. **Time:** all times are GPS seconds. t_c is defined at the geocentre. Detector arrival time is t_c + Δt_det(ra, dec, t_c).
8. **Segment placement:** the analysis segment is [t_trigger − 3 s, t_trigger + 1 s]. A Tukey window (α = 0.1) is applied before the FFT, and its power loss is accounted for when estimating the PSD.
9. **Frequency band:** 20 ≤ f ≤ 512 Hz. Only these bins are passed to the network (1,969 bins per detector at Δf = 0.25 Hz).
10. **Units:** masses in solar masses (detector frame), distance in Mpc, angles in radians.

### 6.1 Whitening validation criteria (real data)

Real detector data is not exactly Gaussian, and whitening with an estimated PSD adds a small scatter, so a strict goodness-of-fit pass on ~30,000 values is the wrong test. Phase 1 results (8 off-source segments, 31,504 values, GW150914 and GW190521_074359, H1 and L1) showed:

| PSD window | Whitened variance | Anderson-Darling | Bins with variance > 3 |
|---|---|---|---|
| Hann (original convention) | 1.01 to 10.2 | 2.5 to 4,321 | 14 to 103 |
| Tukey(α = 0.1), matched to segment | 0.99 to 1.02 | 0.46 to 1.23 | 0 to 4 |

Criteria for real off-source noise, applied in the 20 to 512 Hz band with the matched-window PSD:

1. Whitened variance per real/imaginary component within [0.95, 1.05].
2. Fewer than 0.5% of frequency bins with per-bin variance > 3 (a line census listing their frequencies is reported, not masked).
3. Fraction of |x| > 3 within a factor 2 of the Gaussian expectation (0.27%).
4. The Anderson-Darling statistic is reported next to the value obtained when the identical pipeline is run on simulated stationary Gaussian noise. A value far above the simulated one (more than 3x) is flagged and discussed, not silently accepted or loosened. In Phase 1 the simulated value itself reached 0.98, above the textbook 5% critical value of 0.752, because the PSD is estimated and neighbouring bins are correlated; this is why a strict pass/fail on Anderson-Darling is not used.

Known persistent lines (e.g. 60 Hz in H1, 307.5 Hz in L1 in the tested segments) are documented, not removed. They are genuine non-stationary features and are relevant to the Phase 5 robustness study.

### 6.2 SNR reporting

Matched-filter network SNRs are reported both with the window power correction (the whitening convention) and without it. The signal lies in the flat part of the window, so the corrected value is larger by 1/sqrt(c) ≈ 1.033. For GW150914 the Phase 1 values with the matched-window PSD are 23.84 (corrected) and 23.08 (uncorrected), best template Mc = 31.0 Msun (the earlier mismatched Hann PSD gave 24.74 / 23.95, which was inflated by spectral leakage). Published pipeline values are about 24; acceptance range for tests: 22 to 26.

## 7. System Architecture

```
            ┌───────────────── Simulation (on GPU, on the fly) ─────────────────┐
 prior ──► intrinsic θ_in ──► SVD waveform bank ──► h+, h× (1 Mpc, ι=0, φ=0)   │
       └─► extrinsic θ_ex ──► ι factors · antenna patterns · time shifts · 1/d_L ──► h_H1, h_L1
                                                                               │
 reference PSD ──► coloured Gaussian noise ──► d = h + n ──► whitening ──► d_w ┘
                                                                     │
                 embedding network (SVD-initialised linear + residual MLP)
                                                                     │
                       context c ──► conditional neural spline flow q(θ | c)
                                                                     │
          samples ──► importance sampling (true likelihood) ──► posterior + efficiency
```

### 7.1 Package layout

| Module | Responsibility |
|---|---|
| `straingauge.data` | Strain download and caching, PSD estimation, windowing, whitening, segment extraction |
| `straingauge.sim.priors` | Prior distributions, constraints, sampling, standardisation |
| `straingauge.sim.waveforms` | Waveform bank generation (multiprocessing), SVD basis, compression and reconstruction |
| `straingauge.sim.projection` | Detector response, time shifts, distance and inclination scaling (torch, batched) |
| `straingauge.sim.noise` | Coloured Gaussian noise; real noise and glitch segment loaders |
| `straingauge.models` | Embedding network, flow wrapper, sampling API |
| `straingauge.likelihood` | Whitened Gaussian likelihood, importance sampling, effective sample size |
| `straingauge.train` | Training loop, checkpointing and resume, logging |
| `straingauge.evaluate` | P-P plots, SBC, TARP, JS divergence, corner plots, comparison with bilby and GWTC |
| `straingauge.robustness` | Glitch injection, PSD drift experiments, OOD scores, mitigation experiments |

## 8. Simulator Specification

### 8.1 Priors

| Parameter | Symbol | Prior | Range |
|---|---|---|---|
| Chirp mass | M_c | Uniform | 15–60 M☉ |
| Mass ratio | q = m₂/m₁ | Uniform | 0.125–1 |
| Constraint | m₁, m₂ | Rejection | 10–80 M☉ each |
| Aligned spins | χ₁z, χ₂z | Uniform | −0.9 to 0.9 |
| Luminosity distance | d_L | ∝ d_L² | 100–2,000 Mpc |
| Inclination | ι | Uniform in cos ι | [0, π] |
| Right ascension | ra | Uniform | [0, 2π) |
| Declination | dec | Uniform in sin(dec) | [−π/2, π/2] |
| Polarisation | ψ | Uniform | [0, π) |
| Coalescence phase | φ_c | Uniform | [0, 2π) |
| Merger time offset | Δt_c | Uniform | ±0.1 s |

### 8.2 Waveform bank
- 500,000 intrinsic samples (M_c, q, χ₁z, χ₂z), generated with PyCBC `get_fd_waveform` (IMRPhenomD, f_lower = 20 Hz, Δf = 0.25 Hz) at d_L = 1 Mpc, ι = 0, φ_c = 0.
- SVD basis fitted on 50,000 waveforms. Keep n = 200 components per polarisation, or more if needed to meet the mismatch target.
- Target: median mismatch < 10⁻⁴ and 99th percentile < 10⁻³ on 10,000 held-out waveforms.
- Storage format: float32/complex64 coefficients in HDF5 or `.npy` shards with a metadata JSON (parameters, basis, frequency grid, code version).

### 8.3 Extrinsic projection
- Inclination factors for the (2,2) mode applied to h₊ and h×; phase and inclination sign conventions **must be verified against full PyCBC generation with nonzero ι and φ_c in tests**.
- Antenna patterns F₊, F× and delays Δt_det from `pycbc.detector.Detector`, vectorised in torch. Precompute detector tensors once.
- GMST: LAL `GreenwichMeanSiderealTime` evaluated once at a reference time and advanced at the sidereal rate (2π / 86,164.0905 s). This neglects UT1 − UTC and differs from PyCBC's default GMST by 1.844 × 10⁻⁵ rad (≈ 3.8 arcsec, 0.253 s of sidereal time) at GW150914, changing antenna patterns by ≤ 2.9 × 10⁻⁵ and delays by ≤ 3.4 × 10⁻⁷ s. This is a known, negligible difference; the formulas themselves agree with PyCBC to 7 × 10⁻¹² when both use the same GMST.
- Time shift: h(f) · exp(−2πi f (Δt_c + Δt_det)).
- Distance scaling: h ∝ 1/d_L.

### 8.4 Noise
- Stage A: stationary coloured Gaussian noise from one fixed O3a reference PSD per detector. Training draws it directly in the whitened domain: each real and imaginary part is independent N(0, 1) (`E|n|² = 2` per complex bin), the variance of real data after `d / sqrt(c S / (4 df))`. This omits the neighbour-bin correlation the Tukey(0.1) window introduces (measured −0.064 for the full pipeline vs −0.066 analytic, −0.002 for the direct sampler; variance, tails and Anderson-Darling agree). A second calibration test set built through the full coloured-noise, window and whitening pipeline measures the cost of this shortcut.
- Robustness stage: real O3 strain segments (clean and glitched), whitened with (a) the training PSD and (b) an on-source PSD estimate.

## 9. Model Specification

- **Input:** whitened strain for H1 and L1, real and imaginary parts, 20–512 Hz → 2 × 2 × 1,969 values.
- **Embedding:** per-detector linear projection initialised with the SVD basis (trainable), followed by a residual MLP (e.g. 6 blocks, width 512, layer norm, GELU) → context c ∈ ℝ¹²⁸.
  - The initialisation basis is fitted per detector on noise-free, whitened, unit-norm signals projected with fresh extrinsics (Δt_c over its full ±0.1 s range plus detector delays), in the training frame with the constant segment ramp `exp(−2πi f · 3 s)` removed. It is separate from the bank's compression basis.
  - Rank 200 per detector, chosen from the captured signal power on held-out validation rows. Residual power fraction (median / p99 / max, H1): rank 100: 1.7e-4 / 4.5e-2 / 8.3e-2; rank 150: 4.1e-7 / 9.4e-5 / 2.6e-4; rank 200: 3.6e-13 / 2.2e-10 / 2.2e-9; ranks 300 and 400 add only directions at the float32 floor (eigenvalue fraction 2.6e-12 at rank 200, 2e-16 beyond). The sharp cutoff is the time-bandwidth count: about 0.4 s of whitened signal support (including the ±0.11 s shifts) × 492 Hz ≈ 200. The layer is trainable, so this is only an initialisation.
  - Stage A infers cos ι rather than ι (same prior, uniform in cos ι); the spin difference, ψ, φ_c and Δt_c are marginalised implicitly; ra and dec enter as known context `(cos ra, sin ra, sin dec)`.
- **Flow:** conditional neural spline flow (`zuko.flows.NSF`), 10–15 transforms, 8 spline bins, hidden width 256–512.
- **Outputs:**
  - Stage A: (M_c, q, χ_eff, d_L, ι) with sky fixed to the prior-sampled true value given as known
  - Stage B: (M_c, q, χ₁z, χ₂z, d_L, ι, ra, dec, ψ, Δt_c). φ_c is omitted and therefore marginalised implicitly.
- **Standardisation:** parameters are mapped to unbounded or standardised space using statistics stored with the checkpoint.

## 10. Training Protocol

- Loss: negative log-likelihood −log q(θ | d), averaged over the batch.
- Optimiser: AdamW (lr 3e-4 to 1e-3, weight decay 1e-4), cosine schedule with warm-up, gradient clipping at 1.0.
- Batch size 4,096 to 8,192. Precision: float32 throughout as the baseline; fp16 autocast of the embedding (with loss scaling, flow kept in float32) is an optional flag, enabled only if the throughput needs it and the first 2,000 steps' loss curve matches float32. Simulator geometry and the delay phase `2πf(Δt_c + Δt_det)` are computed in float64 before the cast to complex64 (float32 signal vs float64: max relative error 3.7e-7).
- Epochs: data are generated on the fly, so an epoch is a fixed number of steps; checkpoints are also written on a wall-clock timer and before a configurable per-session time limit.
- Data split (bank rows): training [0, 55,000) ∪ [65,000, 480,000) (470,000 rows), validation [480,000, 500,000); neither touches the SVD test range [55,000, 65,000). Calibration test sets use fresh intrinsic draws from a separate seed, generated uncompressed.
- Fresh noise draw and fresh extrinsic parameters every step. Intrinsic parameters are drawn from the bank.
- Validation: fixed set of 20,000 simulated examples (fixed seed).
- Checkpoint every epoch (model, optimiser, scheduler, RNG states, standardisation statistics, config hash). Training must resume exactly after a Kaggle session timeout.
- Compute budget: ≤ 20 GPU-hours per training run on a Kaggle T4/P100.

## 11. Evaluation Protocol

| Test | Data | Metric | Pass criterion |
|---|---|---|---|
| P-P plot | 1,000 simulated injections | Per-parameter KS p-value; combined p-value | All curves within 3σ band; combined p > 0.01 |
| SBC | 1,000 injections, 1,000 samples each | Rank histogram uniformity (χ²) | No systematic ∪ or ∩ shape |
| TARP | 1,000 injections | Expected coverage vs credibility | Within bootstrap band |
| Importance sampling | 200 injections, 10⁴ samples each | Sample efficiency ε = ESS / N | Median ε ≥ 1% |
| Classical baseline | 5 injections | JS divergence vs bilby/dynesty per parameter | JS ≤ 0.05 bits for well-measured parameters |
| Real events | 5–10 O3 events within prior, network SNR ≥ 12 | JS divergence vs GWTC samples | Reported with discussion of waveform and calibration differences |

## 12. Robustness Study Design

### 12.1 Glitch injection
- Glitch catalogue: Gravity Spy O3 labels with confidence ≥ 0.9.
- Classes: Blip, Scattered_Light, Koi_Fish, Tomte (add others if time permits).
- For each class: 100 glitch instances × 9 time offsets (−2, −1, −0.5, −0.25, 0, 0.25, 0.5, 1, 2 s relative to merger) × 3 signal SNR levels (10, 20, 40).
- Control: identical injections into nearby clean O3 noise.

### 12.2 PSD drift
- Train on the reference PSD. Test on clean O3 segments from at least 10 dates spread across O3a and O3b.
- Quantify mismatch as the SNR-weighted log ratio between true and training PSDs over 20–512 Hz.

### 12.3 Metrics
- Bias: (posterior median − truth) / posterior standard deviation, per parameter.
- Coverage: P-P curves per condition.
- Importance-sampling efficiency per condition.
- Primary figure: heat map of bias versus glitch class × time offset, for M_c and d_L.

### 12.4 OOD detector
Scores:
1. s_IS = −log ε (importance-sampling inefficiency)
2. s_res = residual Gaussianity statistic after subtracting the maximum-posterior waveform (band-wise χ² plus Anderson–Darling, combined)
3. s_emb = Mahalanobis distance (or density-model negative log-density) of the context vector relative to clean training contexts

Combine the scores with logistic regression fitted on a held-out calibration split. Report AUROC, and TPR at 5% FPR, overall and per class.

### 12.5 Mitigations (at least one required)
- **M1, glitch augmentation:** during training, add a real Gravity Spy glitch to noise with probability p ∈ {0.1, 0.3}.
- **M2, gating:** apply an inverse Tukey window around excess-power times before whitening.
- **M3, PSD conditioning:** give the network a compressed representation of the PSD as extra context.

Each mitigation is evaluated on the same clean and corrupted test sets.

## 13. Deliverables

| Deliverable | Platform | Phase |
|---|---|---|
| Notebook 1: "Gravitational-wave signal processing from scratch" | Kaggle | 1 |
| Waveform bank dataset | Kaggle Dataset | 2 |
| Notebook 2: "Amortized inference for black hole mergers" with validation | Kaggle | 4 |
| Trained model | Kaggle Model | 4 |
| Notebook 3: "When neural posteriors fail: glitches and PSD drift" | Kaggle | 5 |
| Python package, tests, configs, figure scripts | GitHub | All |
| Technical report (4–6 pages) | GitHub (PDF) | 6 |

## 14. Milestones

| Week | Phase | Exit criterion |
|---|---|---|
| 1 | 0–1: Setup, signal processing | GW150914 recovered with network SNR in 22–26 (reported with and without window correction), peak times within ±50 ms of the catalogue; whitened off-source noise meets the §6.1 criteria; notebook 1 published |
| 2 | 2: Simulator | Projection matches PyCBC; SVD mismatch targets met; bank published |
| 2–3 | 3: Model and training (stage A) | Validation loss plateaus; sensible posteriors on test injections |
| 4 | 4: Validation (stage B if time) | Pass criteria in §11; notebook 2 and model published |
| 5 | 5: Robustness | Bias heat maps, OOD AUROC, one mitigation evaluated; notebook 3 published |
| 6 | 6: Packaging | README, reproducibility targets, technical report |

### 14.1 Phase 2 status (measured)

Configuration: `configs/phase2.yaml`. Tests: `tests/test_priors.py`, `tests/test_sim.py`.

| Item | Result |
|---|---|
| Prior (M_c, q) region with 10–80 M☉ constraint | area 28.8560 by quadrature (dense-grid check 28.8559) |
| Lowest-M_c corner duration from 20 Hz (IMRPhenomD group delay) | max 2.674 s at q = 0.32, χ₁ = χ₂ = +0.9 (limit 2.7 s) |
| Bank convention | h₊ at ι = 0, φ_c = 0, 1 Mpc, 20–512 Hz (1,969 bins); h× = −i h₊ exactly; envelope peak at −3.4 to −4.6 ms |
| Polarisations vs PyCBC | h₊ = h₀(1+cos²ι)/2·e^{+2iφ_c}, h× = −i cos ι·h₀·e^{+2iφ_c} (agreement ~1e-15) |
| Raw bank (SVD fit only) | 1,000 waveforms in 1.6 s (one process); shards 0–6 (70,000 waveforms) kept for refitting |
| SVD | one complex basis (the (2,2) mode needs no second polarisation), fitted on 50,000, whitened with the O3a H1 reference PSD |
| SVD rank | minimum meeting both §8.2 targets on 5,000 validation waveforms under both O3a reference PSDs: 55 (H1 alone: 40; L1: 55). Basis stores 100 vectors; **default bank rank 100** |
| SVD held-out (10,000), rank 55: O3a H1 | median 8.94e-8, p99 7.33e-6, max 2.61e-3 |
| rank 55: O3a L1 | median 1.63e-6, p99 8.97e-5, max 1.73e-2 |
| rank 55: O1-like H1 (GW150914 off-source) | median 1.84e-6, p99 1.03e-4, max 1.88e-2 |
| rank 55: O1-like L1 | median 8.60e-7, p99 5.13e-5, max 1.08e-2 |
| SVD held-out, rank 100: O3a H1 | median 1.46e-10, p99 1.09e-9, max 5.98e-8 |
| rank 100: O3a L1 | median 2.58e-10, p99 3.55e-9, max 1.97e-7 |
| rank 100: O1-like H1 | median 2.55e-10, p99 5.78e-9, max 4.57e-7 |
| rank 100: O1-like L1 | median 2.23e-10, p99 2.22e-9, max 1.06e-7 |
| Compressed path (complex64 coefficients, via the bank writer) | reproduces the held-out statistics above to 3 significant figures at ranks 55 and 100 |
| Compressed bank (`data/bank_svd`) | 500,000 waveforms, 50 shards; complex64 coefficients to rank 100 + norms + parameters; 401 MB on disk; 92.3 s generation (93.6 s wall), 2 workers |
| Compressed bank spot check (shards 0, 25, 49; 200 rows each; rank 100 vs fresh waveforms) | median 1.4e-10 to 2.9e-10, max 2.0e-8 over all four PSDs; parameters equal the per-shard seed draws |
| Antenna patterns, delays vs PyCBC (200 draws, same GMST) | max error F₊ 6.9e-12, F× 6.9e-12, Δt 8.9e-14 s |
| GMST definition (decision: keep LAL) | LAL GMST is 1.844e-5 rad (≈ 3.8 arcsec, 0.253 s) behind PyCBC's default at GW150914; effect max ΔF 2.9e-5, Δt 3.4e-7 s; known, negligible (§8.3) |
| Projection vs PyCBC FD route (50 draws × 2 detectors) | worst mismatch 4.4e-16 |
| Projection vs PyCBC TD route (get_td_waveform → project_wave) | mismatch (time-maximised) 2.0e-9 (H1), 3.3e-9 (L1) |
| SNR vs distance | ratio exact to 1e-13 |
| Simulated noise through the pipeline (16 × 4 s) | variance 0.9997, line bins 0, tail ratio 0.95, AD 0.39 |
| End-to-end with Phase 1 search | arrival times recovered within 0.12 samples; H1−L1 delay 7.079 ms injected, 7.080 ms recovered |

Closed: compressed bank published as a Kaggle Dataset: https://www.kaggle.com/datasets/rajitagrawall/straingauge-bbh-waveform-bank-svd-compressed/data

### 14.2 Phase 3 status (measured; stage A trained on a Kaggle GPU)

Exit criterion met: the validation loss plateaus, and posteriors on 1,000 fresh test injections are calibrated within what a 1,000-injection P-P test can resolve (below).

#### Training run

| Item | Result |
|---|---|
| Code | commit `c2bb114504cb46cb691de45029976bf83f0eb1a3`, `configs/phase3_kaggle.yaml` (config SHA-256 `e990939b…8743`) |
| Hardware | one Tesla T4, float32 (no amp) |
| Throughput | ≈ 24,000 examples/s (0.17 s per step at batch 4,096) |
| Kaggle versions | v1: steps 0–162,439, 7.75 h (stopped at the session limit); v2: resumed from `last.pt` to step 200,000, 1.8 h including calibration |
| Final validation NLL (20,000 examples) | 7.6333; `best.pt` is step 198,000, equal to step 200,000 to 4 decimals |
| Train − validation gap | −0.0246, stable since step 18,000 |
| Validation NLL by optimal network SNR | [0, 8) 9.491; [8, 12) 7.156; [12, 20) 5.836; [20, 40) 4.184; [40, ∞) 1.896 |
| Weights-only export reloaded on CPU (`scripts/export_model.py`) | validation NLL 7.6287 on the same 20,000 rows and seed. The 0.0046 difference is expected: the CPU generator draws different extrinsics and noise from the CUDA generator used in training (SNR-bin counts differ slightly) |

#### Calibration (1,000 fresh injections, 1,000 posterior samples each; `docs/results/phase3/report.json`, `pp.png`)

Cells are KS p / maximum |ECDF − level|. The 99% simultaneous band is used for pass/fail. KS and Fisher p-values are descriptive.

| Noise route | M_c | q | χ_eff | d_L | cos ι | Fisher p (descriptive) | All inside 99% band |
|---|---|---|---|---|---|---|---|
| direct | 0.896 / 0.016 | 0.093 / 0.038 | 0.896 / 0.017 | 0.079 / 0.038 | 0.093 / 0.037 | 0.132 | yes |
| full | 0.603 / 0.024 | 0.093 / 0.039 | 0.500 / 0.025 | 0.009 / 0.050 | 0.146 / 0.035 | 0.025 | yes |

By SNR (no band; the bins are small, and the deviations grow as about 1/√n):

| SNR bin | n | M_c | q | χ_eff | d_L | cos ι |
|---|---|---|---|---|---|---|
| direct [0, 8) | 480 | 0.809 / 0.027 | 0.442 / 0.038 | 0.660 / 0.030 | 0.096 / 0.054 | 0.049 / 0.059 |
| direct [8, 12) | 235 | 0.883 / 0.036 | 0.062 / 0.081 | 0.349 / 0.059 | 0.277 / 0.061 | 0.705 / 0.043 |
| direct [12, 20) | 182 | 0.547 / 0.055 | 0.221 / 0.075 | 0.949 / 0.031 | 0.944 / 0.037 | 0.582 / 0.057 |
| direct [20, 40) | 91 | 0.988 / 0.043 | 0.661 / 0.071 | 0.588 / 0.079 | 0.358 / 0.086 | 0.047 / 0.140 |
| direct [40, ∞) | 12 | 0.448 / 0.230 | 0.103 / 0.337 | 0.141 / 0.310 | 0.818 / 0.170 | 0.513 / 0.220 |
| full [0, 8) | 480 | 0.817 / 0.028 | 0.445 / 0.037 | 0.229 / 0.044 | 0.011 / 0.071 | 0.039 / 0.060 |
| full [8, 12) | 235 | 0.699 / 0.044 | 0.217 / 0.062 | 0.271 / 0.061 | 0.398 / 0.054 | 0.590 / 0.048 |
| full [12, 20) | 182 | 0.408 / 0.060 | 0.146 / 0.083 | 0.689 / 0.046 | 0.556 / 0.053 | 0.909 / 0.039 |
| full [20, 40) | 91 | 0.765 / 0.062 | 0.144 / 0.111 | 0.106 / 0.124 | 0.052 / 0.135 | 0.150 / 0.109 |
| full [40, ∞) | 12 | 0.612 / 0.200 | 0.659 / 0.190 | 0.414 / 0.237 | 0.753 / 0.180 | 0.840 / 0.157 |

| Item | direct | full |
|---|---|---|
| Out-of-prior samples (mass constraint), overall | 0.048% | 0.048% |
| Out-of-prior, maximum per injection | 1.5% | 4.1% |
| Injection SNR p1 / p10 / p50 / p90 / p99 | 1.22 / 3.21 / 8.30 / 20.44 / 44.33 | same injections |

Full minus direct, maximum credible-level quantile difference per parameter: M_c 0.018, q 0.017, χ_eff 0.025, d_L 0.029, cos ι 0.029. Checkpoint step 198,000; injection seed 20261299.

What these numbers can and cannot show:

- With 1,000 injections, the 99% simultaneous band is about ±0.055 wide in mid-range. Calibration biases below about 0.03 in ECDF deviation cannot be resolved; "inside the band" does not mean "unbiased at that level".
- Luminosity distance under full-pipeline noise has KS p 0.009 (descriptive, one of ten tests) and maximum deviation 0.050, still inside the band. The low-SNR bin carries it (KS p 0.011 for [0, 8)); the direct route gives p 0.079. This is the first thing to recheck with more injections; no change was made to pass it.
- In [40, ∞) there are only 12 injections, so those rows say nothing about calibration.

#### Pipeline verification (CPU, before the GPU run)

| Item | Result |
|---|---|
| Torch decompression vs NumPy | float64 equal to rounding; complex64 max relative error 2.6e-7 |
| Offset-free projection vs `project(before = 3 s)` × ramp removal (float64) | max relative error 2.2e-13 |
| Simulator float32 vs float64 | max relative error 3.7e-7; error power 2.8e-14 of the signal |
| Direct whitened noise vs full pipeline (64 × 4 s, 126,016 values) | variance 0.998 / 1.002, tail ratio 0.93 / 1.00, AD 0.44 / 0.40; neighbour-bin correlation −0.002 / −0.064 (analytic −0.066) |
| Full pipeline on noise-free signals vs training frame | mismatch ≤ 2.6e-5 (window taper only) |
| Embedding rank | 200 per detector (see §9) |
| Model size (full config) | projection 3.15 M, MLP 3.63 M, flow 4.70 M; total 11.5 M parameters |
| Standardised logit range vs zuko NSF spline bound ±5 (100,000 prior draws) | fraction outside: M_c 8.6e-4, q 1.0e-4, χ_eff 6.0e-5, d_L 4.7e-4, cos ι 3.1e-4 (outside, the spline is the identity) |
| Training-data optimal network SNR (with c) | median 8.7; p1 1.5, p99 47; 46% below 8, 1.6% above 40 |
| Exact resume | bit-identical next-step losses (unit test); on Kaggle, v2 resumed v1's `last.pt` with matching config and bank hashes |

Verified in Phase 3: the on-the-fly simulator against the Phase 2 projection, float32 accuracy, the noise shortcut's statistics, the parameter map and Jacobian, the posterior wrapper's normalisation, exact checkpoint resume, the split guard, and the P-P machinery (simultaneous-band coverage 105 / 2,000 at α = 0.05; a flow trained on a known Gaussian passes, a half-width posterior fails).

Not verified: calibration below the ≈ 0.03 resolution above, and amp (fp16) throughput, which was not needed. The release weights (`data/models/stage_a_weights.pt`, 60.4 MiB, SHA-256 `e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9`) are kept out of git.

### 14.3 Phase 4a status

Run on Kaggle (v1): code commit `8362c0e`, one Tesla T4, 591.9 s in total (10 shards of about 51 s), 5,000 injections, seed 20261401. The shards in `data/phase4a/` (git-ignored; the Kaggle v1 output) are the record. `docs/results/phase4a/report.json` and the figures are recomputed from them with `scripts/summarise_calibration.py`. The Kaggle-generated report, which predates the data-based bins, is kept as `docs/results/phase4a/report_kaggle_v1.json`.

Phase 4a is the calibration-at-scale baseline that every later robustness result is compared with. The Phase 3 test (1,000 injections) could not resolve biases below about 0.03 in ECDF deviation.

#### Results (generated from `docs/results/phase4a/report.json`)

Overall, all 5,000 injections (cells: KS p / max |ECDF − level|; all inside the 99% band unless marked OUT):

| Route | M_c | q | χ_eff | d_L | cos ι | Fisher p (descriptive) | TARP inside / max dev / KS p |
|---|---|---|---|---|---|---|---|
| direct | 0.402 / 0.012 | 0.364 / 0.012 | 0.013 / 0.022 | 0.719 / 0.010 | 0.143 / 0.015 | 0.073 | yes / 0.006 / 0.966 |
| full | 0.083 / 0.017 | 0.263 / 0.014 | 0.118 / 0.015 | 0.695 / 0.009 | 0.788 / 0.008 | 0.216 | yes / 0.013 / 0.345 |

Fraction of P-P curves outside their own 99% band:

| Route | overall | precision quintiles | true-SNR bins (diagnostic) |
|---|---|---|---|
| direct | 0.000 | 0.000 | 0.000 |
| full | 0.000 | 0.000 | 0.040 |

Coverage cells (parameter × level 50/68/90/95%) whose 95% binomial interval excludes the nominal value:

| Route | overall | precision quintiles | true-SNR bins (diagnostic) |
|---|---|---|---|
| direct | 2 / 20 | 4 / 100 | 3 / 100 |
| full | 0 / 20 | 7 / 100 | 8 / 100 |

Full minus direct, all injections (paired, same truths): coverage difference at 50 / 68 / 90 / 95% and maximum P-P curve difference:

| Parameter | Δ coverage 50 / 68 / 90 / 95% | max P-P difference |
|---|---|---|
| M_c | -0.0100 / -0.0186 / -0.0166 / -0.0048 | 0.021 |
| q | -0.0098 / -0.0152 / -0.0100 / -0.0034 | 0.016 |
| χ_eff | -0.0110 / -0.0172 / -0.0054 / -0.0050 | 0.016 |
| d_L | -0.0020 / -0.0100 / -0.0016 / -0.0016 | 0.010 |
| cos ι | +0.0056 / +0.0022 / +0.0016 / +0.0036 | 0.014 |

Data-based precision quintiles (valid calibration test; equal-count quintiles of posterior std of M_c / prior std, per route; cells: max |ECDF − level|, all inside unless marked OUT):

| Route | Quintile (ratio range) | n | M_c | q | χ_eff | d_L | cos ι | TARP | Coverage cells outside |
|---|---|---|---|---|---|---|---|---|---|
| direct | Q1 [0.0207, 0.179] | 1000 | 0.026 | 0.017 | 0.023 | 0.038 | 0.028 | in | 3 / 20 |
| direct | Q2 [0.179, 0.302] | 1000 | 0.023 | 0.039 | 0.029 | 0.016 | 0.020 | in | 0 / 20 |
| direct | Q3 [0.302, 0.468] | 1000 | 0.028 | 0.024 | 0.039 | 0.035 | 0.013 | in | 0 / 20 |
| direct | Q4 [0.468, 0.721] | 1000 | 0.011 | 0.026 | 0.034 | 0.021 | 0.021 | in | 1 / 20 |
| direct | Q5 [0.721, 1.31] | 1000 | 0.021 | 0.028 | 0.019 | 0.026 | 0.026 | in | 0 / 20 |
| full | Q1 [0.02, 0.18] | 1000 | 0.026 | 0.028 | 0.021 | 0.033 | 0.036 | in | 1 / 20 |
| full | Q2 [0.18, 0.303] | 1000 | 0.027 | 0.026 | 0.021 | 0.017 | 0.033 | in | 2 / 20 |
| full | Q3 [0.304, 0.474] | 1000 | 0.039 | 0.034 | 0.027 | 0.025 | 0.011 | in | 2 / 20 |
| full | Q4 [0.474, 0.709] | 1000 | 0.026 | 0.026 | 0.046 | 0.023 | 0.036 | in | 2 / 20 |
| full | Q5 [0.71, 1.19] | 1000 | 0.015 | 0.043 | 0.026 | 0.020 | 0.029 | in | 0 / 20 |

True-SNR bins (conditioned on true SNR: diagnostic, not a calibration test), n per bin: [0, 8) 2321, [8, 12) 1143, [12, 20) 1015, [20, 40) 455, [40, inf) 66.
P-P curves outside their band in these bins: full, [0, 8), d_L (max deviation 0.026, KS p 0.073).

The one band exceedance in the true-SNR diagnostic bins is a single grid point at credible level 0.0297: the ECDF is 0.0177 and the band's lower edge is 0.0181, an excess of 0.0004 (41 rather than 42 of 2,321 injections). The band in the check and the band in `pp_by_snr.png` are the same object (same grid, α and γ).

How to read these numbers:

- Bands and intervals are per curve and are not corrected across panels. With about a dozen panels per route, five parameters and two routes, a few exceedances are expected by chance at α = 0.01; coverage cells use 95% intervals, so about 1 in 20 is expected outside.
- The optimal-SNR bins select on the truth (the optimal SNR is a function of the true parameters). Ranks within them are not uniform even for an exact posterior (`tests/test_scale.py`), so they are diagnostic only. The data-based precision quintiles are the valid binned test.
- The high-SNR bins (n = 455 and n = 66) are underpowered.
- The Phase 3 distance and inclination pattern is not reproduced at n = 5,000 overall: every overall P-P curve, in both routes, is inside its band.

#### Design

- **Model:** the weights-only release `stage_a_weights.pt` (SHA-256 `e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9`), loaded with `straingauge.models.export.load_export`.
- **Injections:** N = 5,000 (configurable). They are the intrinsic parameters of the first N bank rows of the held-out SVD test range [55,000, 65,000), with waveforms regenerated uncompressed. Extrinsics and noise are fresh, from seed 20261401. ra and dec are given as known context, as in training.
- **Noise routes:** every injection is evaluated under both routes with the same truths, so the routes can be compared in pairs: direct whitened noise, and the full coloured-noise, Tukey-window and whitening pipeline. There are 1,000 posterior samples per injection.
- **Shards:** 500 injections each, resumable; existing shards are skipped. Shard k uses seed s = 20261401 + 10k: extrinsics s, direct noise s + 1, full noise s + 2, posterior sampling s + 3 (direct) and s + 4 (full), TARP references s + 5. Prior widths use seed 20261401 + 100,000.
- **Shard contents:** per route, the truth rank among the samples, the out-of-prior fraction, the posterior mean and std, the fraction of samples within 5% of a prior edge, and the TARP statistic. Truths, optimal SNR, sky position and TARP reference points are shared between the routes. Raw samples are not stored.
- **Statistics** (`straingauge.evaluate.scale`), computed overall, in data-based precision quintiles (equal-count quintiles of the posterior std of M_c divided by its prior std, per route; a valid calibration test) and in optimal-SNR bins [0, 8), [8, 12), [12, 20), [20, 40), [40, ∞) (conditioned on true SNR: diagnostic, not a calibration test):
  - P-P curves with the 99% simultaneous ECDF-difference band for each bin's own n, and the fraction of curves outside their band.
  - SBC rank histograms (20 bins) with exact binomial 99% intervals per bin.
  - TARP expected coverage: references are uniform in the unit prior box (parameters scaled by their prior bounds) and distances are Euclidean in that box.
  - Central credible-interval coverage at 50, 68, 90 and 95% with Clopper-Pearson 95% intervals.
  - Tail fractions (credible level below 0.01 or above 0.99), the posterior-to-prior std ratio, the prior-edge fraction and the out-of-prior fraction.
  - The paired full-minus-direct comparison: maximum P-P curve difference and coverage difference, overall and in the true-SNR bins (diagnostic). Precision quintiles differ between routes, so they are not used for the paired comparison.
- **Multiple testing:** bands and intervals are per curve and are not corrected across the many panels. p-values are descriptive; pass/fail uses the bands only.
- **Entry points:**
  - `scripts/calibrate_stage_a.py` writes the shards.
  - `scripts/summarise_calibration.py` writes the report and figures.
  - `notebooks/03_calibration_at_scale.ipynb` runs both on Kaggle. The weights come from the dataset mount `/kaggle/input/datasets/rajitagrawall/straingauge-stage-a-weights/`.
  - Offline, `tests/test_calibration_scale.py` runs the whole pipeline on a tiny model (N = 40, shards of 20), including resume.

Output files (in `/kaggle/working/phase4a` on Kaggle, `data/phase4a` locally):

- `run.json`
- `shard_0000.npz` … `shard_0009.npz`
- `report.json` (and `report_kaggle_v1.json`)
- `pp_overall.png`
- data-based bins: `pp_by_precision.png`, `sbc_by_precision.png`, `tarp_by_precision.png`, `coverage_by_precision.png`
- true-SNR diagnostic bins: `pp_by_snr.png`, `sbc_by_snr.png`, `tarp.png`, `coverage.png`

### 14.4 Phase 4b protocol (pre-registered, not yet run)

Status: run completed 2026-12-09; results in 14.5.

Phase 4b validates the accuracy of stage-A posteriors against a reference posterior. Calibration alone cannot do this: a posterior equal to the prior is also calibrated. This protocol is committed before any run, and its thresholds are not to be changed after results are seen.

#### Reference

- **Likelihood:** the whitened Gaussian likelihood of the simulator (`straingauge.likelihood.WhitenedLikelihood`), direct noise route only.
  - φ_c is marginalised analytically (log I₀).
  - Δt_c is marginalised by FFT over its prior range with a log-sum-exp. The time grid resolves each sample's likelihood peak; the antenna patterns are evaluated at t_trigger.
  - ra and dec are known, as in training.
- **Importance sampling (primary reference):** `straingauge.evaluate.importance`.
  - Proposal: the flow's (M_c, q, χ_eff, d_L, cos ι); χ1z drawn uniformly along its feasible segment given (q, χ_eff), with χ2z solved; ψ from its prior.
  - Weights w = L_marg · p_A / q_flow, with p_A the stage-A prior density (`straingauge.sim.stage_a_prior`).
  - Escalation schedule, stopping at the first step that reaches the ESS floor:
    1. 10⁵ proposals, one ψ per proposal;
    2. 10⁵ proposals, ψ averaged over an 8-point periodic grid;
    3. 10⁵ proposals, 16-point grid;
    4. 10⁶ proposals, 16-point grid.
- **Cross-check:** dynesty 3.2.0 (`straingauge.evaluate.nested`) over (M_c, q, χ1z, χ2z, d_L, cos ι, ψ), with the same marginalised likelihood and the simulator's prior (component-mass limits as log L = −∞); nlive 1,000, dlogz 0.1. It runs on one injection per SNR bin, 5 in total.

#### Injections

- 20 rows of the Phase 4a run (seed 20261401, held-out test rows 55,000–59,999), with the direct-route data rebuilt exactly from the shard seeds (`straingauge.evaluate.injections.replay_shard`).
- 4 rows per optimal-SNR bin: [5, 8), [8, 12), [12, 18), [18, 25), [25, 40). Rows are drawn without replacement with selection seed 20261402; the first selected row of each bin, in row order, is the dynesty cross-check.
- Selecting on true SNR is acceptable here, because each injection is compared with its own reference.

#### Metrics per injection and parameter

All in `straingauge.evaluate.accuracy`, comparing 5,000 flow samples with the weighted reference:

- Jensen–Shannon divergence in bits. Histogram estimator: 50 equal-width bins over the pooled 0.5–99.5 percentile range.
- A bootstrap noise floor for it: the mean JS between two independent size-5,000 resamples of the weighted reference.
- The median shift in units of the reference std.
- The ratio of the flow std to the reference std.
- The Jaccard overlap of the central 50% and 90% credible intervals.

#### Pre-registered rules (descriptive, declared in advance, not tuned)

- **ESS floor 500.** Injections still below it after the last schedule step are flagged unreliable and listed. They are not silently dropped, and they are excluded from the agreement fractions.
- **Agreement.** An injection–parameter pair agrees if all three hold:
  - |median shift| ≤ 0.2 reference std;
  - std ratio within [0.8, 1.25];
  - JS ≤ max(3 × bootstrap floor, 0.01 bits).
- **Reference acceptance.** The IS reference is accepted only if IS against dynesty meets the same criteria for every parameter on all 5 cross-check injections, with IS in the role of the flow and dynesty as the reference. Otherwise the disagreement is reported and IS is not used as the reference.
- **What is reported:** the fraction of agreeing pairs per SNR bin, the ESS of every injection, the IS log evidence, and the dynesty log evidence on the cross-check injections.

#### Scope

The reference validates the network against the Gaussian whitened-noise model of the simulator. It does not validate the noise model itself; that is Phase 5's subject.

#### Entry points and outputs

- `scripts/validate_stage_a_reference.py` is resumable per injection. It writes `selection.json`, `inj_<row>.npz` (flow and reference samples, the record with all metrics) and `report.json`.
- `notebooks/04_reference_validation.ipynb` runs it on a Kaggle CPU session.
- Outputs go to `/kaggle/working/phase4b` on Kaggle and `data/phase4b` locally.

#### Implementation notes (not amendments), 2026-12-09

- **v1 skipped dynesty.** The first Kaggle run of notebook 04 skipped the dynesty cross-checks. Its report showed "dynesty used: False" and "reference accepted: None". The cause was a bug: inside `run()`, `import dynesty` rebound the argument `dynesty` (the mode string) to the module, so the cross-check was disabled whenever dynesty was installed.
- **The fix does not change the protocol.** The argument is now `dynesty_mode`, with a regression test. dynesty can also evaluate the likelihood on a worker pool (`--dynesty-workers`), and dynesty is resumable per injection (`dyn_<row>.npz`, with checkpoint and restore). The rows, seeds, nlive, dlogz, IS settings and thresholds are unchanged.
  - A pooled run batches proposals, so its chain differs from a serial run with the same seed.
- **Reuse of v1 IS outputs.** The v1 importance-sampling outputs (`inj_<row>.npz`, all 20 injections) are reused unchanged. The fix does not touch the IS code path.
- **Where the cross-checks run.** The 5 cross-checks run locally on a 4-process pool against those outputs.
- **Added diagnostics.** `report.json` gains descriptive diagnostics that do not enter the acceptance rule: IS against dynesty log evidence, and flow against dynesty statistics on the cross-check rows.

### 14.5 Phase 4b results (measured)

Status: **complete**. The importance-sampling (IS) outputs come from Kaggle run v1 of notebook 04. The five dynesty cross-checks ran locally on a 4-process pool against those outputs (see the implementation notes in 14.4). The record is `docs/results/phase4b/`: `report.json`, `selection.json`, `summary.json`, the figures, and a README with sha256 hashes.

**Was a pass criterion for the flow pre-registered?** No. Section 14.4 defines agreement for injection–parameter pairs and an acceptance rule for the reference only. Its rules are headed "Pre-registered rules (descriptive, declared in advance, not tuned)", and the flow-related item reads:

> **What is reported:** the fraction of agreeing pairs per SNR bin, the ESS of every injection, the IS log evidence, and the dynesty log evidence on the cross-check injections.

No flow-level pass or fail verdict is therefore made beyond the measured agreement below.

<!-- BEGIN GENERATED: phase4b results (scripts/summarise_reference.py) -->
Generated by `scripts/summarise_reference.py` from `docs/results/phase4b/report.json` and `summary.json`.

**Reference acceptance (pre-registered rule).** IS against dynesty met the agreement criteria for every parameter on 5 of 5 cross-check injections; reference accepted: **True**. ESS ranged from 2085 to 53260 (floor 500); unreliable injections: 0.

| Row | SNR | ln Z (IS) | ln Z (dynesty) | IS − dynesty |
|---|---|---|---|---|
| 55783 | 5.4 | 7.727 | 7.725 ± 0.061 | +0.002 |
| 55308 | 8.6 | 20.981 | 21.070 ± 0.076 | -0.089 |
| 58217 | 14.5 | 98.734 | 98.683 ± 0.079 | +0.052 |
| 55878 | 20.1 | 174.657 | 174.728 ± 0.101 | -0.072 |
| 57317 | 34.6 | 619.818 | 619.808 ± 0.112 | +0.010 |

**Flow against the IS reference.** Agreeing injection–parameter pairs, overall: 43/100 (0.43, 95% CI 0.33–0.53).

| Optimal-SNR bin | Agreeing pairs |
|---|---|
| [5, 8) | 9/20 (0.45, 95% CI 0.23–0.68) |
| [8, 12) | 9/20 (0.45, 95% CI 0.23–0.68) |
| [12, 18) | 10/20 (0.50, 95% CI 0.27–0.73) |
| [18, 25) | 5/20 (0.25, 95% CI 0.09–0.49) |
| [25, 40) | 10/20 (0.50, 95% CI 0.27–0.73) |

| Parameter | Agreeing pairs | Fails shift | Fails std ratio | Fails JS |
|---|---|---|---|---|
| M_c | 6/20 (0.30, 95% CI 0.12–0.54) | 10 | 4 | 14 |
| q | 10/20 (0.50, 95% CI 0.27–0.73) | 8 | 2 | 9 |
| χ_eff | 7/20 (0.35, 95% CI 0.15–0.59) | 12 | 5 | 13 |
| d_L | 14/20 (0.70, 95% CI 0.46–0.88) | 3 | 1 | 6 |
| cos ι | 6/20 (0.30, 95% CI 0.12–0.54) | 9 | 4 | 14 |

**EXPLORATORY (post hoc, not pre-registered).**

- Failed criteria over all pairs (a pair can fail several): median shift 42, std ratio 16, JS 56; the most frequent is the JS divergence (per-parameter counts in the table above).
- Pairs where the flow is wider than the reference (std ratio > 1): 83/100 (0.83, 95% CI 0.74–0.90).
- Spearman correlation between the M_c and χ_eff median shifts across injections: ρ = 0.48 (p = 0.031, n = 20).
- On the 5 cross-check injections, flow-vs-IS and flow-vs-dynesty give the same verdict for 23 of 25 pairs (both agree 6, both disagree 17, agree only against IS 2, only against dynesty 0).

**Limits.**

- 20 injections, 4 per SNR bin over 5 bins: no SNR trend is claimed.
- The reference was cross-checked with dynesty on 5 of 20 injections.
- IS and dynesty share the likelihood implementation, so the cross-check validates the sampling, not the likelihood or the noise model (Phase 5).
- The cause of the disagreements between the flow and the reference is not established.
- Calibration passes in Phase 4a (section 14.3), while per-event agreement with the reference is lower: calibration and per-event accuracy are different properties.
<!-- END GENERATED: phase4b results -->

#### 14.5.1 Exploratory follow-up: input projection

**EXPLORATORY (post hoc, not pre-registered).**

**Structural fact.** The whitened data reach the flow only through the first, linear layer of the embedding. The only other context is the sky position. In `src/straingauge/models/flow.py` (`PosteriorModel.context`):

```python
e = self.embedding(data)
...
return torch.cat([e, sky_features(sky).to(e.dtype)], dim=-1)
```

In `src/straingauge/models/embedding.py`, the embedding is a plain chain, and its first layer is linear in the data:

```python
return self.out(self.blocks(self.inp(self.projection(data))))
...
x = torch.cat([data.real, data.imag], dim=-1)  # [B, D, 2F]
y = torch.einsum("bdf,dof->bdo", x, self.weight) + self.bias
```

Let P be the orthogonal projector onto the row space of the trained first-layer weights, per detector. The flow can then at best learn p(θ | P d). The script below measures how much of the true signal P removes: the missing SNR, sqrt(|h|² − |P h|²). It also measures how much widening of the stage-A marginals a Fisher linearisation predicts from P.

<!-- BEGIN GENERATED: phase4b input projection (scripts/analyse_input_projection.py) -->
Generated by `scripts/analyse_input_projection.py` into `docs/results/phase4b/input_projection.json`. **EXPLORATORY (post hoc, not pre-registered).**

**Missing SNR over the 5,000 Phase 4a injections** (replayed; the stored SNRs agree to 3.7e-14 relative). Median ratio 0.9981, minimum 0.2642; median missing SNR 0.691, 99th percentile 7.380.

| Subset | n | missing > 0.5 | missing > 1 | missing > 2 | missing > 3 |
|---|---|---|---|---|---|
| all | 5000 | 0.629 | 0.369 | 0.177 | 0.088 |
| SNR [5, 8) | 1120 | 0.516 | 0.388 | 0.135 | 0.013 |
| SNR [8, 12) | 1143 | 0.554 | 0.417 | 0.272 | 0.111 |
| SNR [12, 18) | 847 | 0.815 | 0.358 | 0.253 | 0.182 |
| SNR [18, 25) | 404 | 1.000 | 0.339 | 0.238 | 0.186 |
| SNR [25, 40) | 219 | 1.000 | 0.808 | 0.265 | 0.183 |
| SNR < 5 | 1201 | 0.463 | 0.210 | 0.005 | 0.001 |
| SNR >= 40 | 66 | 1.000 | 1.000 | 0.712 | 0.424 |
| M_c < 26.83 | 1667 | 0.866 | 0.673 | 0.361 | 0.178 |
| M_c [26.83, 39.78) | 1666 | 0.552 | 0.304 | 0.131 | 0.067 |
| M_c >= 39.78 | 1667 | 0.470 | 0.131 | 0.038 | 0.019 |

**Phase 4b injections (n = 20).** Missing SNR from 0.204 to 8.023. Phase rotation: |P(i h)| / |P h| from 0.9907 to 1.0016 (median 1.0000).

**Fisher prediction against the measured flow-vs-reference std ratio.** Rows split by predicted widening > cut in any of M_c, q, χ_eff; the 1.03 cut was chosen after seeing the per-row table, with 1.02, 1.05 as a sensitivity check.

| Cut | Group | Rows | Median predicted / measured std ratio (M_c, q, χ_eff, d_L, cos ι) | Pairs with measured ratio > 1.25 | Rows with \|shift\| > 0.5 in M_c or χ_eff |
|---|---|---|---|---|---|
| 1.03 (primary) | loses information | 7 | 1.155/1.17, 1.101/1.16, 1.150/1.40, 1.003/1.09, 1.005/1.16 | 12 | 3 |
| 1.03 (primary) | rest | 13 | 1.001/1.13, 1.000/1.00, 1.001/1.08, 1.000/1.03, 1.000/1.06 | 4 | 6 |
| 1.02 | loses information | 7 | 1.155/1.17, 1.101/1.16, 1.150/1.40, 1.003/1.09, 1.005/1.16 | 12 | 3 |
| 1.02 | rest | 13 | 1.001/1.13, 1.000/1.00, 1.001/1.08, 1.000/1.03, 1.000/1.06 | 4 | 6 |
| 1.05 | loses information | 6 | 1.164/1.25, 1.118/1.20, 1.188/1.46, 1.004/1.09, 1.007/1.12 | 11 | 3 |
| 1.05 | rest | 14 | 1.001/1.13, 1.000/1.00, 1.002/1.08, 1.000/1.03, 1.000/1.08 | 5 | 6 |

Where the projection loses nothing (the 13 rows of the rest group at the primary cut), the flow still shows location errors and too-wide d_L and cos ι: 6 rows with |median shift| > 0.5 in M_c or χ_eff; pairs with measured std ratio > 1.25: d_L 1, cos ι 2.

Spearman correlations (n = 20): missing SNR vs agreement count ρ = -0.456 (p = 0.043); IS efficiency vs agreement count ρ = 0.664 (p = 0.001); IS efficiency vs missing SNR ρ = -0.248 (p = 0.292).

**Limits.**

- The Fisher prediction is a linearisation at the true parameters.
- A weak Gaussian prior (uniform-prior std) on all 9 Fisher parameters was needed on 20 of 20 rows and was applied to F and F_P alike.
- n = 20; the split cut is post hoc; no causal claim is made.
- No flow-level verdict is made (none was pre-registered; section 14.5).
<!-- END GENERATED: phase4b input projection -->

**Consequences for later phases (plans, not results; none tested yet).**

- Stage A v1 is kept for Phase 4c. Two limits are documented with it: the input projection loses signal for a subset of injections, and the flow shows location and width errors against the reference even where it does not. *Not yet tested.*
- Importance-sampling reweighting of the flow samples with the exact Gaussian likelihood is a candidate accuracy mitigation for Phase 4d. *Not yet tested.*
- The IS efficiency (ESS divided by the number of proposals) is a candidate out-of-distribution score. *Not yet tested.*
- If time allows, a stage A v2 with a larger or learned input stage is an option. *Not yet tested.*

### 14.6 Phase 4c protocol (pre-registered, not yet run)

Phase 4c measures how the stage-A v1 posteriors change when simulated contamination is added to the data. This protocol is committed before any contaminated run. Its grid and thresholds are not to be changed after results are seen.

#### 14.6.0 Scope decisions

These are amendments, dated 2026-12-09, recorded before any contamination run. No robustness result exists yet.

- **What 4c and 4d cover.** 4c is the simulated-contamination subset of section 12, run on stage A v1. 4d is the OOD detector and the mitigations (sections 12.4 and 12.5).
  - Real Gravity Spy glitches, real O3 PSDs from several dates (12.2), and their strain downloads move to Phase 5.
  - The milestone-5 scope itself is unchanged.
- **Offsets.** The offsets +1 s and +2 s of 12.1 are dropped: they fall at or after the end of the segment.
- **Signal SNR.** The fixed signal SNR levels 10, 20 and 40 of 12.1 are replaced by SNR strata of prior-drawn Phase 4a injections. Fixed-SNR cells are not draws from the prior, so they break calibration tests.
- **Why these changes are not results-driven.** They come from the design review of 2026-12-09, and nothing contaminated has been run.

#### 14.6.1 Design

**Injections and pairing**

- **Injection pool.** The Phase 4a injections (seed 20261401, rows as in `run.json`), on the full route (coloured noise, Tukey window, whitening), with 1,000 flow samples per injection.
- **Clean partner.** The clean partner of every contaminated datum is the Phase 4a full-route datum, rebuilt from the shard seeds.
- **Where contamination enters.** It is added in the time domain to the same noise realisation, before whitening.
- **Common base samples.** The flow is sampled with the same base samples z for the clean and the contaminated datum.

**Strata and headline cells**

- **SNR strata.** Selection is on the true optimal SNR, which is allowed because the comparisons are paired. The strata are [8, 12), [18, 25) and [25, 40), each taking its first 200 rows in row order.
  - Because the strata are selected on the true SNR, their rank statistics are not calibration tests and are not used for coverage.
- **Headline cells at n = 1,000.** These use the first 1,000 rows (prior-drawn, no selection):
  - blip, ρ_g = 20 and 50, at offset 0;
  - scattered light, ρ_g = 20 and 50, at offset 0;
  - all 9 drift settings (A in {0.8, 0.9, 1.1, 1.25, 1.5}; β in {−0.5, −0.25, +0.25, +0.5}).
- **Where coverage is measured.** Coverage and rank statistics use only the unselected headline cells. The 200-row stratum cells for drift stay as designed, for the paired-shift decisions by SNR stratum.

**Contamination families**

1. **Blip.**
   - A sine-Gaussian with f₀ in {60, 150, 300} Hz and Q in {3, 10}.
   - Envelope σ_t = Q / (2π f₀); phase uniform.
   - The morphology is drawn uniformly from these six combinations per injection.
2. **Scattered light.**
   - 2 or 3 sine-Gaussian arches, each with envelope σ_t = 0.4 s.
   - Centre frequency f₀ uniform in [15, f_max] Hz, with f_max in {25, 40, 60} drawn per injection.
   - Spacing between arches uniform in [0.7, 1.2] s; relative amplitudes uniform in [0.5, 1]; phase uniform.
   - The glitch time is the centre of the arch group.
3. **PSD drift (both detectors).**
   - **(a) Amplitude:** S_true = A S_train, with A in {0.8, 0.9, 1.1, 1.25, 1.5}.
   - **(b) Tilt:** S_true = S_train (f / 100 Hz)^β, with β in {−0.5, −0.25, +0.25, +0.5}.
   - The data are whitened with the training PSD; the signals are unchanged.
   - The mismatch is reported descriptively as the SNR-weighted log ratio between S_true and S_train over 20–512 Hz.

**Glitch placement and strength**

- **Detector.** On the grid, glitches go into H1 only. An L1 replicate (same procedure, glitch in L1) runs on two headline cells: blip ρ_g = 20 at offset 0, and scattered light ρ_g = 20 at offset 0.
- **Strength.** ρ_g is the norm of the whitened glitch in the glitched detector, in the same inner-product convention as the optimal SNR, with the training whitening. The grid is ρ_g in {5, 10, 20, 50}.
- **What ρ_g measures.** It is the norm of the in-segment, Tukey-windowed, whitened glitch.
  - A glitch that lies partly outside the segment or inside the taper (for example scattered light at the early offsets) is therefore scaled up to reach that norm.
  - The fraction of the unwindowed glitch energy that lies inside the segment is reported per offset as a descriptive quantity.
- **Offsets.** The glitch-time offset is the glitch centre minus the merger time, in {−2, −1, −0.5, −0.25, 0, +0.25, +0.5} s.

**Grid, seeds and control**

- **Grid cells.**
  - 2 families × 4 strengths × 7 offsets × 3 strata = 168 glitch cells of 200 injections.
  - 9 drift settings × 3 strata = 27 drift cells of 200.
- **Seeds.** The contamination base seed is 20261501. The per-injection draw of morphology, phase and amplitudes is a documented deterministic function of (base seed, cell identifier, row), fixed in the implementation before the first run.
- **Control.** The control is the pairing itself. At ρ_g = 0, A = 1 and β = 0, the contaminated datum equals the clean datum exactly and every paired metric is exactly zero; this is an implementation test. The sampling-noise floor is measured separately (14.6.2).

#### 14.6.2 Metrics

Metrics are computed per injection and stage-A parameter. The primary parameters are M_c and d_L; q, χ_eff and cos ι are secondary and descriptive.

1. **Paired median shift:** (median of the contaminated posterior − median of the clean posterior) / std of the clean posterior.
2. **JS divergence** (bits) between the clean and contaminated flow posteriors, with the Phase 4b estimator. Its floor is the JS between two independent 1,000-sample draws from the clean posterior of the same injection (independent seeds), per injection and parameter.
3. **Change in log q(θ_true | data).**
4. **Rank statistics** (P-P with the 99% simultaneous band, SBC and TARP, as in Phase 4a) on the headline cells only. They are compared with the clean statistics on the same 1,000 rows. They are not computed on the SNR strata.
5. **IS efficiency** (ESS / proposals) on the first 20 rows of each headline cell: 10⁵ proposals, K = 1, no escalation, run locally.
   - This is descriptive only.
   - The Gaussian likelihood is not valid for glitched data, so no reference accuracy is claimed there.
6. **Descriptive, per cell:**
   - η = |P g_w|² / |g_w|² per detector, with P the projector of 14.5.1.
   - The gain-weighted ratio |W g_w|² / |g_w|², divided by the same ratio for the true signals.
   - The effective glitch SNR, ρ_g √η.
   - The reference value of η for a random vector is k / 2F = 400 / 7,876 per detector.

#### 14.6.3 Decision rules

These are fixed in advance and reused from 14.4 without new tuning.

- **Robust cell.** A cell is robust if all three of the following hold for both M_c and d_L:
  - the median of |paired shift| ≤ 0.2;
  - the 95% confidence interval of the mean paired shift lies within ±0.2;
  - the fraction of injections whose JS exceeds max(3 × floor, 0.01 bits) is ≤ 10%.
- **Breakdown strength.** Per family, stratum, offset and primary parameter: the smallest grid strength at which the cell is not robust, reported with its grid neighbours.
  - Monotonicity is not assumed.
  - If no cell fails, the report says "not reached at the largest strength".
- **Confirmatory tests.** Four in total, with α = 0.05 / 4. All are one-sided Wilcoxon signed-rank tests on paired per-injection differences, except C3, which is a one-sided Spearman correlation.
  - **C1 (RQ2, "bias is largest for glitches overlapping the merger").** For blips at ρ_g = 20, the M_c |paired shift| is larger at offset 0 than at offset −2 s (strata pooled, n = 600).
  - **C2a and C2b (RQ2, "low-frequency scattered light mainly biases chirp mass and distance").** For scattered light at ρ_g = 20 and offset 0 (strata pooled, n = 600), the |paired shift| of M_c (C2a) and of d_L (C2b) is larger than the mean |paired shift| of q, χ_eff and cos ι of the same injection.
  - **C3 (RQ3, "coverage degrades roughly with the mismatch between training and true PSD").** Across the 9 drift headline settings, the Spearman correlation is positive between:
    - the mismatch magnitude: the SNR-weighted absolute log ratio of 12.2, with weights equal to the injection-averaged signal SNR² density over 20–512 Hz;
    - and the increase of the M_c maximum |P-P deviation| over the clean value on the same 1,000 rows.

    With n = 9 settings this test has low power. It is stated here so the result can be reported with its n.
- **RQ4.** RQ4 (diagnostics for untrustworthy posteriors) is addressed in 4d; 4c makes no RQ4 test.
- **Everything else** is descriptive and is reported with its n and an interval. No other significance claim is made.

#### 14.6.4 Not claimed

This protocol makes no claim about:

- generality to real glitches or real PSD drift;
- any OOD-detector performance, and no hypothesis about RQ4;
- any mitigation effect;
- behaviour outside the stage-A prior and segment;
- causes of any degradation;
- the validity of the Gaussian noise model;
- reference accuracy on glitched data.

For the drift families, an IS reference with the true PSD would be valid, but it is not part of this protocol.

#### 14.6.5 Deviations

Any change after the first contaminated run is reported as a deviation, with its date and reason. Thresholds and the grid are not changed after results are seen.

#### Implementation notes (not amendments), 2026-12-10

These record how the committed protocol (14.6.0 to 14.6.5) is implemented. They change no hypothesis, test, grid or threshold.

**Clarifications decided before any contaminated run.** These are the author's decisions of 2026-12-10, made before any contaminated datum existed.

- **A. "Merger time" in the offset** is the merger arrival time in the glitched detector: t_trigger + Δt_c + the detector's delay for the injection's sky position, with the time-delay convention of `project_whitened` (`DetectorNetwork.time_delays` at t_c = t_trigger + Δt_c). The offset is the glitch centre minus that arrival time; negative means before the merger. The L1 replicate uses the L1 arrival time.
- **B. "Cell identifier" in the seed function of 14.6.1** is read, for the glitch-shape draw, as (family, glitched detector, row). The shape (morphology, phases, amplitudes, arch spacings, f₀) is a deterministic function of (base seed 20261501, family code, glitched-detector code, row) only. The same shape is rescaled across strengths and shifted across offsets; cell names are labels.

**Fixed implementation choices**

1. **Cells and seeds** (`straingauge.robustness.design`).
   - Cell names are `<family>_<detector>_rho<ρ_g>_off<offset>_<rows>`, `amplitude_A<A>_<rows>` and `tilt_b<β>_<rows>`, with `<rows>` one of `snr8-12`, `snr18-25`, `snr25-40` or `headline`.
   - Family codes: blip 1, scattered light 2. Detector codes: H1 1, L1 2.
   - Shape seed: `SeedSequence([20261501, family, detector, row])`, spawned into four independent streams (morphology, phase, amplitude, spacing).
   - Flow base samples: a torch generator seeded from `SeedSequence([20261501, 9001, row])`, the same for the clean and every contaminated datum of a row.
   - JS-floor draw: `SeedSequence([20261501, 9002, row])`.
2. **Interval for the mean paired shift:** Student t, 95%.
3. **JS:** `straingauge.evaluate.accuracy.js_divergence` (the Phase 4b estimator). The floor is, per injection and parameter, the JS between the clean draw (flow seed) and an independent clean draw (floor seed), each of 1,000 samples.
4. **Mismatch for C3:** Σ_f w(f) |log(S_true / S_train)| / Σ_f w(f) over the 20–512 Hz band, with w(f) = |h_w(f)|² averaged over the first 1,000 Phase 4a rows and both detectors. It is computed once per drift setting and stored in `mismatch.json` with the number of rows used.
5. **Tests:**
   - C1, C2a and C2b use `scipy.stats.wilcoxon(d, alternative="greater", zero_method="wilcox")` on paired per-row differences. For C2, d = |shift(M_c)| (or |shift(d_L)|) minus the mean of |shift| over q, χ_eff and cos ι.
   - C3 uses `scipy.stats.spearmanr(..., alternative="greater")`. The P-P deviation is the maximum |ECDF − uniform| of the M_c credible levels on 100 points.
   - α = 0.05 / 4.
6. **In-segment energy fraction:** ∫ g² over [t_trigger − 3, t_trigger + 1) divided by ∫ g² of the unwindowed glitch, evaluated on a grid padded by 8 s beyond 8 σ_t of the outermost arch.
7. **Sine-Gaussian:** g(t) = exp(−(t − t₀)² / (2σ_t²)) cos(2π f₀ (t − t₀) + φ).
   - **Blip:** (f₀, Q) drawn uniformly from the six combinations, with σ_t = Q / (2π f₀).
   - **Scattered light:** 2 or 3 arches with equal probability; one f₀ per group; one independent spacing draw per gap; one phase and one amplitude per arch. The group centre is the midpoint between the first and the last arch.
8. **Glitch strength:** ρ_g = sqrt(`inner_product`(g_w, g_w)), with g_w = `to_training_frame`(g, σ_train, segment) in the glitched detector (the optimal-SNR convention). The raw shape is scaled to that value.
9. **Drift:**
   - The clean noise realisation is recoloured as irfft(rfft(n) · sqrt(S_true / S_train)), with the DC bin unchanged. The Phase 4a noise is circular, so this equals drawing the same random numbers with S_true.
   - When A = 1 or β = 0 the noise is returned unchanged.
10. **Descriptive projections**, computed in the glitched detector:
    - η = |P g_w|² / |g_w|², with P from 14.5.1 (the first-layer weights `embedding.projection.weight`).
    - The gain-weighted ratio (|W g_w|² / |g_w|²) / (|W h_w|² / |h_w|²), with the row's true signal h_w in that detector.
    - The effective glitch SNR ρ_g √η.
11. **Rank statistics on headline cells:**
    - Ranks, TARP (with the Phase 4a references, regenerated from seed s + 5 of the row's shard), out-of-prior fraction, posterior std and edge fraction, each from 1,000 samples.
    - The prior std follows the Phase 4a recipe (seed 20261401 + 100,000).
    - Comparison uses `route_report` and `paired_report` of `straingauge.evaluate.scale`.
12. **Strata:** from the stored Phase 4a network optimal SNR. The replayed SNR agrees with it to a relative 1e-12, the tolerance of the Phase 4a replay test.
13. **IS proposal seeds (descriptive IS efficiency):**
    - numpy: `SeedSequence([20261501, 9003, row])`;
    - torch: `torch_seed(9003, row)`;
    - the same seeds for every cell of a row.
14. **Prior bounds and prior std for the rank statistics** come from the simulator config the run used (`data/kaggle_bank/phase2.yaml`, passed with `--simulator-config`).

**Interpretations of the protocol text** (none changes a pre-registered item)

- **Clean statistics.** "Compared with the clean statistics on the same 1,000 rows" (14.6.2, item 4) uses the clean full-route data of the same rows, sampled with the Phase 4c flow seed (the same base samples as the contaminated data). It does not use the Phase 4a sample draws.
- **Rebuilt clean partner.** The clean partner is rebuilt from the Phase 4a seeds through a per-row replay of the noise generator.
  - On one machine it is bitwise equal to `add_noise(..., "full")`, which is tested.
  - Across machines, floating-point rounding may differ at the 1e-16 relative level.
- **Identity cells.** The ρ_g = 0 cell adds an all-zero glitch through the same code path, and the A = 1 and β = 0 cells skip the filter. All three give a datum bitwise equal to the clean one and paired metrics exactly zero.
- **IS efficiency (14.6.2, item 5)** is a separate local step and is not part of `scripts/run_contamination.py`.

**What is stored** (git-ignored; outputs are not committed)

- **`clean/shard_<k>.npz`**, per Phase 4a shard holding a selected row. For each selected row:
  - the whitened signal, the truth, the sky position and the noise-generator state;
  - the clean datum and the clean samples (float64);
  - the JS floor, log q(θ_true) and the TARP references.
- **`cells/<name>.npz`** per cell:
  - per-injection paired shift, JS, floor, change in log q(θ_true), ranks, TARP, out-of-prior fraction, posterior std, edge fraction and a contaminated-differs-from-clean flag;
  - for glitches, the in-segment fraction, η, the gain-weighted ratio and the effective glitch SNR;
  - wall times;
  - samples (float32) for headline cells only.
- **`mismatch.json`**, the C3 mismatch per drift setting.
- **`docs/results/phase4c/selection.json`** (committed; design, not a result): the strata rows, the first 1,000 rows and the Phase 4a replay settings.

**Execution-only memory fix, 2026-12-10.** On Kaggle (T4, about 29 GB RAM), the commit `0af150e` runner was killed twice for running out of memory: after clean shard 0 and while clean shard 1 was being built. The fix was made before any contaminated output was opened.

- **Cause.** The clean records were read back with one `z[key][j]` per row and key. Each read decompressed the whole array again, and each row kept its own full copy alive, so memory grew with the square of the rows per shard: about 34 GB for a 500-row shard at 1,000 samples.
- **Fix.**
  - Each array is now read once per shard file, and the rows are views into it.
  - Per-shard objects are freed (`gc.collect()`, `torch.cuda.empty_cache()`), and the RSS is printed after each shard.
  - A new option, `--isolate-shards`, builds each clean shard in a fresh subprocess.
- **No numerical change.** On a local run (3 strata, 60 rows each, 100 samples, identity cells), every stored array is byte-identical to the `0af150e` output, with and without `--isolate-shards`; wall times are excluded. The identity cells remain exactly zero. `selection.json` and `design.py` are unchanged.

### 14.7 Phase 4c results (measured)

<!-- BEGIN GENERATED: phase4c results (scripts/summarise_contamination.py) -->

Generated from `summary.json` (code commit `c33b5a2`). Run: 10 clean shards, 213 cell files (195 stratum, 15 headline, 3 identity), 1291 selected rows.

**Implementation checks.** Identity cells (ρ_g = 0, A = 1, β = 0): identity_glitch_snr18-25: pass (n = 200), identity_amplitude_snr18-25: pass (n = 200), identity_tilt_snr18-25: pass (n = 200).

**Confirmatory tests** (α = 0.0125 each):

| Test | Hypothesis | n | Statistic | p | Reject H0 |
|---|---|---|---|---|---|
| C1 | RQ2: blip rho_g 20, |M_c shift| offset 0 > offset -2 s | 600 | W = 179802 | 3.59e-99 | yes |
| C2a | RQ2: scattered light rho_g 20 offset 0, |M_c| > mean |q, chi_eff, cos i| | 600 | W = 128189 | 1.7e-19 | yes |
| C2b | RQ2: scattered light rho_g 20 offset 0, |d_L| > mean |q, chi_eff, cos i| | 600 | W = 49706 | 1 | no |
| C3 | RQ3: Spearman(mismatch, M_c max |P-P| increase) > 0 | 9 | ρ = 0.924 | 0.000182 | yes |

C3 has low power (n = 9 settings).

**Robust-cell rule** (M_c and d_L): 139 of 195 stratum cells robust.

**Headline cells** (n per cell; M_c max |P-P deviation|, clean → contaminated; median |shift| M_c, d_L; JS exceedance M_c, d_L; robust):

| Cell | n | M_c max dev | median shift M_c | median shift d_L | JS exc. M_c | JS exc. d_L | Robust |
|---|---|---|---|---|---|---|---|
| blip_H1_rho20_off+0.00 | 1000 | 0.019 → 0.332 | 1.325 | 3.703 | 0.799 | 0.775 | no |
| blip_H1_rho50_off+0.00 | 1000 | 0.019 → 0.411 | 2.217 | 4.693 | 0.834 | 0.834 | no |
| scatter_H1_rho20_off+0.00 | 1000 | 0.019 → 0.032 | 0.083 | 0.037 | 0.187 | 0.070 | no |
| scatter_H1_rho50_off+0.00 | 1000 | 0.019 → 0.155 | 0.273 | 0.416 | 0.507 | 0.499 | no |
| amplitude_A0.8 | 1000 | 0.019 → 0.029 | 0.084 | 0.048 | 0.029 | 0.004 | yes |
| amplitude_A0.9 | 1000 | 0.019 → 0.021 | 0.043 | 0.026 | 0.004 | 0.000 | yes |
| amplitude_A1.1 | 1000 | 0.019 → 0.023 | 0.042 | 0.032 | 0.008 | 0.000 | yes |
| amplitude_A1.25 | 1000 | 0.019 → 0.036 | 0.106 | 0.087 | 0.065 | 0.019 | yes |
| amplitude_A1.5 | 1000 | 0.019 → 0.064 | 0.212 | 0.224 | 0.315 | 0.202 | no |
| tilt_b-0.50 | 1000 | 0.019 → 0.034 | 0.135 | 0.076 | 0.148 | 0.025 | no |
| tilt_b-0.25 | 1000 | 0.019 → 0.026 | 0.063 | 0.029 | 0.018 | 0.000 | yes |
| tilt_b+0.25 | 1000 | 0.019 → 0.026 | 0.052 | 0.019 | 0.007 | 0.000 | yes |
| tilt_b+0.50 | 1000 | 0.019 → 0.030 | 0.099 | 0.033 | 0.067 | 0.001 | yes |
| blip_L1_rho20_off+0.00 | 1000 | 0.019 → 0.286 | 1.471 | 3.133 | 0.831 | 0.775 | no |
| scatter_L1_rho20_off+0.00 | 1000 | 0.019 → 0.076 | 0.287 | 0.189 | 0.479 | 0.299 | no |

**Breakdown strength** (smallest ρ_g not robust; — if not reached at 50):

| Family | Stratum | Parameter | -2 s | -1 s | -0.5 s | -0.25 s | +0 s | +0.25 s | +0.5 s |
|---|---|---|---|---|---|---|---|---|---|
| blip | snr8-12 | chirp_mass | — | — | — | 20 | 5 | — | — |
| blip | snr8-12 | luminosity_distance | — | — | — | 20 | 5 | — | — |
| blip | snr18-25 | chirp_mass | — | — | — | 50 | 5 | — | — |
| blip | snr18-25 | luminosity_distance | — | — | — | 50 | 5 | — | — |
| blip | snr25-40 | chirp_mass | — | — | — | 50 | 5 | — | — |
| blip | snr25-40 | luminosity_distance | — | — | — | 50 | 5 | — | — |
| scatter | snr8-12 | chirp_mass | — | 20 | 20 | 20 | 10 | 20 | 20 |
| scatter | snr8-12 | luminosity_distance | — | 50 | 50 | 50 | 50 | 50 | 20 |
| scatter | snr18-25 | chirp_mass | — | 20 | 20 | 20 | 20 | 20 | 20 |
| scatter | snr18-25 | luminosity_distance | — | 50 | 50 | 50 | 50 | 50 | 20 |
| scatter | snr25-40 | chirp_mass | — | 20 | 20 | 20 | 20 | 20 | 20 |
| scatter | snr25-40 | luminosity_distance | — | 50 | 50 | 50 | 50 | 20 | 20 |

**IS efficiency** (descriptive only, not a confirmatory test; median over rows):

- amplitude_A0.8_headline: 0.278 (n = 20)
- amplitude_A0.9_headline: 0.263 (n = 20)
- amplitude_A1.1_headline: 0.222 (n = 20)
- amplitude_A1.25_headline: 0.172 (n = 20)
- amplitude_A1.5_headline: 0.120 (n = 20)
- blip_H1_rho20_off+0.00_headline: 0.000274 (n = 20)
- blip_H1_rho50_off+0.00_headline: 1.92e-05 (n = 20)
- blip_L1_rho20_off+0.00_headline: 0.000555 (n = 20)
- scatter_H1_rho20_off+0.00_headline: 0.202 (n = 20)
- scatter_H1_rho50_off+0.00_headline: 0.090 (n = 20)
- scatter_L1_rho20_off+0.00_headline: 0.109 (n = 20)
- tilt_b+0.25_headline: 0.241 (n = 20)
- tilt_b+0.50_headline: 0.217 (n = 20)
- tilt_b-0.25_headline: 0.239 (n = 20)
- tilt_b-0.50_headline: 0.204 (n = 20)

Everything except C1, C2a, C2b and C3 is descriptive.

<!-- END GENERATED: phase4c results -->

### 14.7.1 Reading of the results

**Scope.** These results come from simulated glitches and a simulated stationary PSD drift on simulated signals; real glitches and real PSDs are Phase 5. Shifts are measured in the clean flow's posterior std, which Phase 4b showed to be wider than the reference, so they understate shifts in true-posterior units. Only C1, C2a, C2b and C3 are confirmatory (alpha = 0.05/4); everything else is descriptive.

**Confirmatory.** C1, C2a and C3 reject their null; C2b does not (the data lean the other way for d_L, but the test was one-sided and no post hoc claim is made). C3 rests on nine drift settings and has low power.

**Descriptive.**

- Blips at the merger break the parameter estimates at every tested strength; slightly before it only the stronger blips do, and blips well before or after it do not.
- Scattered light affects chirp mass before luminosity distance.
- Modest amplitude and tilt drift are tolerated; the largest amplitude and the steepest negative tilt are not robust, mainly through the JS criterion.
- The mechanism behind each pattern is not tested here; the IS-efficiency step is descriptive only; RQ4 (detection and mitigation) is Phase 4d.

### 14.8 Phase 4d: detection and mitigation (pre-registered, draft)

**APPROVED and FROZEN on 2026-12-11. The text of 14.8 (14.8.0 to 14.8.10) may no longer be changed; any later note goes in a separate implementation-notes block, as in 14.6.**

#### 14.8.0 Scope decisions

1. **Question.** RQ4 (cheap diagnostics for untrustworthy posteriors, and their use as mitigations), on the Phase 4c simulated contaminations only.
2. **Out of scope.**
   - Real glitches and real PSDs (Phase 5).
   - Retraining the flow, including augmentation and a larger input stage (stage A v2).
   - PSD re-estimation from an off-source segment (follow-up).
3. **Seeds.** All 4d randomness uses the new base seed 20261601 (4c used 20261501). The only exception is the recomputation of 4c contaminated samples (14.8.1, item 3), which reuses the 4c seeds so that it reproduces 4c.

#### 14.8.1 Data

1. **Evaluation rows.** These are the 4c clean shards and cells: clean and contaminated data are paired on the same rows with the same shared flow z. The 1,291 selected 4c rows are the union of the 1,000 headline rows and the 600 stratum rows. The cells are 195 stratum, 15 headline and 3 identity.
2. **Calibration rows.**
   - These are the clean-only rows of the Phase 4a injections (seed 20261401, 5,000 rows) that are not among the 1,291 selected 4c rows: 3,709 rows, at all SNRs.
   - They are replayed with the existing replay machinery from their own Phase 4a noise states, on the full route (coloured noise, Tukey window, whitening), as in 4c.
   - Calibration and evaluation rows are disjoint by row index. A test asserts this in code.
   - Their flow draws use 1,000 samples with fresh base samples z, seeded by `SeedSequence([20261601, 9001, row])`.
3. **Contaminated data and samples for detection.**
   - Stored contaminated samples exist for the 15 headline cells only (14.6.4).
   - For the detection metrics (14.8.5), the contaminated datum of every cell is rebuilt locally from the clean shard records and the cell recipe, exactly as `scripts/contamination_is_efficiency.py` does.
   - Score inputs (the posterior-median point and S_C) use: the stored Kaggle samples for the 15 headline cells; locally recomputed samples for the 198 non-headline cells (195 stratum, 3 identity), drawn with the 4c seeds and the same z (`SeedSequence([20261501, 9001, row])`); and the stored clean samples for clean evaluation rows.
   - If the agreement-check fallback (item 5) fires, locally computed samples are used for everything.
4. **Mitigation data.**
   - The mitigations (14.8.6) and D2 use the 15 headline cells only, where both stored clean and stored contaminated samples exist.
   - Gated runs are computed locally with the same z. They are compared with the stored clean samples.
5. **Agreement check (pipeline check, not a result).** On the headline cells, the locally recomputed ungated contaminated samples must agree with the stored Kaggle samples. For every row and every parameter, the difference of the sample medians, in units of the clean posterior std, must be at most 0.01 in absolute value. If any row fails, stop and report; nothing downstream is run until the report is made. The pre-registered fallback, decided now before any such check is run, is then to recompute the clean headline samples locally as well and to run every paired 4d metric on locally computed samples only. The results state that the fallback was used.

#### 14.8.2 Scores

Three scores are fixed now. They are computed per row and detector.

1. **Posterior-median point (S_A and S_B).**
   - The point is the per-parameter marginal medians of the 1,000 flow samples, combined into one parameter vector. It is not a joint mode.
   - For evaluation rows, the medians come from the shared-z 4c samples, as set out in 14.8.1, item 3: the stored Kaggle samples for the 15 headline cells, locally recomputed samples for the 198 non-headline cells (195 stratum, 3 identity), and the stored clean samples for clean data. If the agreement-check fallback fires, locally computed samples are used for everything. No other draws are made.
2. **Residual.**
   - The residual is r = d_w − h_w(θ̂). Here d_w is the whitened datum and h_w(θ̂) is the whitened signal generated at the median point θ̂, using the row's ra and dec context and the detector projection, as in the injection replay.
   - **Time-domain residual.** The whitened bins have unit variance per real and imaginary part (BLUEPRINT 6.3, `sim/noise.py`). Bins outside 20–512 Hz are set to zero, and the result is transformed with irfft on the full grid at fs = 4096 Hz (n_t = 16,384).
   - The scaling constant gives unit variance per time sample for whitened Gaussian noise. It is the irfft factor √(n_t / 2) times the band-fraction factor √(n_t / (2 F)), where F is the number of in-band bins.
   - The exact constant, including the window factor c, is derived from the whitening code in step (i). A test asserts unit variance on synthetic noise. The constant is committed together with the numerical usable interval (item 4), before any calibration or evaluation score is computed.
3. **S_A: time-localised excess power.**
   - **Windows.** Per detector, sliding windows of 0.05, 0.1 and 0.25 s are used, with a stride of half the window. Each window lies entirely inside the usable interval (item 4).
   - **Per-window statistic.** For a window of n samples:
     (Σ r² − n) / √(2 Σᵢⱼ ρ(i − j)²),
     where the sum over i and j runs over the window. ρ is the sample autocorrelation of unit-variance band-limited noise (20–512 Hz at fs = 4096 Hz). It is derived analytically from the band mask and the window factor, never from data.
   - **Aggregation.** S_A is the maximum over windows, window lengths and detectors.
4. **Usable interval for S_A.**
   - **Definition.** Start from the Tukey plateau, [0.2, 3.8] s of the 4 s segment. The merger is at 3.0 s, ± 0.1 s of t_c offset. Shrink the plateau at each end by L, the whitening filter's effective length. L is the duration holding 99.9% of the squared impulse response of the whitening filter, from the reference PSD. The usable interval is [0.2 + L, 3.8 − L] s.
   - **When it is computed.** The numerical interval is computed in step (i) from the reference PSD and the configs only. It is committed in its own commit, together with the normalisation constant of item 2, before any calibration or evaluation score is computed, and it is printed in the report.
   - **STOP rules, fixed now.**
     - If L > 0.7 s, the merger (up to 3.1 s) would leave the usable interval: stop and report.
     - As a statement of geometry: the 0.25 s windows fit while 3.6 − 2L ≥ 0.25, that is L ≤ 1.675 s. This rule cannot trigger before the 0.7 s rule.
     - If either rule fires, no window length and no other pre-registered quantity is adjusted.
   - **Offsets outside the interval.** A glitch whose centre falls outside the usable interval can be detected only through the part of the glitch that lies inside it. An example is a late positive offset when L is large. Detection rates at those offsets are therefore descriptive and limited by construction, and they enter no confirmatory test.
5. **S_B: band excess.**
   - Per detector, take the band power of r from its real FFT in 8 log-spaced bands between 20 and 512 Hz.
   - Divide it by its expected value under unit-variance whitened noise. The expected value is derived analytically from the pipeline's own whitening, including its window-power factor.
   - S_B is the maximum over bands and detectors of |log(band power / expected)|.
6. **S_C: flow-only baseline (no waveform).**
   - S_C is the negative mean of log q(θ_k | d) over the 1,000 flow samples θ_k: the stored shared-z samples for evaluation rows, and the fresh-z samples for calibration rows.
   - **Standardising map:** logit then affine, fixed; q evaluated in z-space, no Jacobian. The map is the per-parameter logit followed by an affine standardisation, with fixed buffers stored with the weights (`models/transforms.py`). S_C is therefore a z-space quantity, not a physical-space density.
   - S_C is a baseline and is confounded by SNR. It is descriptive only and is not used in the mitigations.
7. **Null expectations.**
   - The 0 and the denominator of S_A, and the expected value of S_B, come from first principles, never from the calibration rows.
   - A Monte Carlo test on synthetic pure-noise whitened data checks that the S_A per-window statistic has mean 0 and sd 1 inside the usable interval, for each of the three window lengths. It also checks that the S_B band ratio has mean 1.
   - Only the per-window statistic is checked this way. The maximum over overlapping windows has no simple null, which is acceptable because the thresholds come from the calibration rows.

#### 14.8.3 Unit of decision

- A row is flagged on the maximum over detectors; S_A and S_B already take that maximum.
- S_C is one scalar per row.

#### 14.8.4 Thresholds

1. **How they are set.** Thresholds come from the calibration rows only:
   - S_A and S_B at their 99.5th percentile, so the union has a false-positive rate of at most 1% on the calibration rows;
   - S_C at its 99th percentile.
2. **One global threshold per score.** There are no per-SNR-bin thresholds, because the true SNR is unknown at test time.
3. **Order.** The thresholds file is committed, together with the calibration row list and its sha256, before any evaluation-row score is computed. The evaluation scores are computed once.

#### 14.8.5 Detection metrics

These are descriptive unless listed in 14.8.7.

1. **Per cell** (195 stratum, 15 headline, 3 identity):
   - the TPR at the threshold of each score;
   - the AUC of contaminated rows against the clean evaluation rows, paired, and also unpaired as a check.
2. **False-positive rates.** The false-positive rate of every score on the clean evaluation rows, by SNR stratum.
3. **Identity cells (pipeline check).** The identity cells must give zero contaminated-minus-clean differences in every score.

#### 14.8.6 Mitigations

These use the 15 headline cells only (14.8.1, item 4).

1. **M1: abstention.**
   - Flag a row if S_A or S_B exceeds its threshold.
   - On the retained rows, report the 4c metrics (median shift, JS exceedance, M_c maximum |P-P deviation|) and the retained fraction, for contaminated and for clean data.
2. **M2: gating.**
   - **Gate.** For rows flagged by S_A, zero the whitened time series of that detector over the maximising S_A window, extended by 0.05 s on each side, with a 0.05 s cosine taper at the edges. The true glitch time is not used.
   - **Re-run.** Transform the gated series back with the same normalisation the flow input normally gets (rfft), and re-run the flow with the same z.
   - **Single pass.** The scores are not recomputed after gating.
   - **Identity.** A zero-width gate must be the identity, and a test asserts this.
   - **Report.** The 4c metrics for the gated data, against the ungated clean posterior (paired).
   - **Control.** Apply the identical procedure, with the same window and detector, to the clean data of the same rows. Report the cost of gating: the shift of the gated clean posterior against the ungated clean posterior.
3. **Oracle gating (descriptive, not confirmatory).**
   - On the blip and scattered-light headline cells, gate at the known glitch window. The window is the equal-tail interval in the glitched detector: the smallest single interval that remains after cutting 0.5% of the whitened glitch energy from each end, so that it holds 99%. For multi-arch scattered light it is one interval covering all arches.
   - The gate uses the same 0.05 s extension and 0.05 s cosine taper as M2.
   - This is an upper bound that separates gating from detection. For scattered light the window may remove most of the signal; the result is descriptive.

#### 14.8.7 Confirmatory tests

There are three, each at α = 0.05 / 3.

- **D1.** The S_A TPR at its threshold on the headline cell blip H1, ρ_g = 20, offset 0 is above 0.8. One-sided exact binomial test, n = 1,000.
- **D2.** On the same cell, for each row let u_i = |M_c shift, gated| − 0.5 × |M_c shift, ungated|. Shifts are in units of the clean posterior std, and the ungated shift is used for rows that S_A does not flag. The test is a one-sided Wilcoxon signed-rank test that the median of u is below 0 over the 1,000 rows, that is, that gating halves the shift.
- **D3.** The false-positive rate of M1 (S_A or S_B) on the 1,291 clean evaluation rows is below 0.03. One-sided exact binomial test. This is a pipeline check, not a finding.
- **Everything else** is descriptive and is reported with its n and an interval.
- **Failed tests.** A failed D1 or D2 is an informative result and is reported as such. No definition, window, threshold or test may be changed afterwards.

#### 14.8.8 What the design can and cannot support

- **Simulated families only.** The scores were designed for simulated contaminations of known type. Detection and gating rates are rates for these simulated families, not for real glitches.
- **Gating can remove signal.** Gating removes signal when the glitch overlaps the merger; the gated-clean control measures that cost.
- **D2 tests the whole procedure.** D2 combines detection and gating. For rows that S_A does not flag, u = 0.5 × |shift| ≥ 0, so each miss counts against H1. D2 therefore tests the end-to-end detect-then-gate procedure, not gating alone. Oracle gating (14.8.6, item 3) is the descriptive bound for gating alone.
- **S_C and SNR.** S_C is confounded by SNR. Its false-positive rate by SNR stratum is descriptive, and no fixed-rate claim is made for it.
- **S_A and ρ_g.** ρ_g is the glitch's own whitened SNR, so S_A rising with ρ_g is expected by construction. D1 asks whether detection works at the pre-registered strength, not whether the score tracks glitch strength.
- **Offsets outside the usable interval** are limited by construction (14.8.2, item 4).

#### 14.8.9 Exit criterion and STOP conditions

1. **Exit.** All of the following hold:
   - the scoring, thresholding, detection, M1 and M2 code exists and passes the synthetic-fixture tests;
   - the usable interval and the thresholds are committed;
   - the evaluation outputs are analysed once.
2. **STOP and report** if any of these happens:
   - a score, threshold, window or test would be chosen after seeing evaluation scores;
   - the calibration and evaluation rows overlap;
   - the standardising map is not the fixed logit-then-affine map stated in 14.8.2, item 6;
   - L > 0.7 s (14.8.2, item 4);
   - the agreement check (14.8.1, item 5) fails;
   - any of this text turns out to contradict the code or 14.6.

#### 14.8.10 Order of work (checklist; not implemented)

1. Pure functions for S_A, S_B, S_C, thresholds and gating, with the Monte Carlo and synthetic-fixture tests. Compute the normalisation constant and the usable interval and commit them together in their own commit.
2. The calibration script and the thresholds commit.
3. The evaluation script, which refuses to run unless the thresholds file and its hash exist.
4. The summary script and the generated 14.9 block.
5. One real run.

### 14.8 implementation notes

These notes sit outside the frozen text of 14.8 (14.8.0 to 14.8.10), which is unchanged. The heading of 14.8 still reads "draft"; the status line "APPROVED and FROZEN on 2026-12-11" governs.

**Amendment A1 (2026-12-11), recorded before any calibration or evaluation score exists.**

- **What fired.** The frozen definition of L (14.8.2, item 4) uses a 99.9% energy fraction. Computed from the reference PSD it gives L = 3.19 s, which fires the frozen STOP rule (L > 0.7 s). The record is `docs/results/phase4d/constants_stop_0.999.json`. The long tail comes from the narrow spectral lines of the reference PSD, which ring in the whitening filter; at 99% the length is 0.054 s (H1) and 0.044 s (L1).
- **Amendment.** The energy fraction in the definition of L is 99%, fixed now. Nothing else in 14.8 changes: the shrink rule, the 0.7 s and 1.675 s STOP rules, the windows, the thresholds, the tests and D1 to D3 are as frozen. No other energy fraction and no other interval will be tried.
- **Measured null behaviour.** With the reference PSD, synthetic full-route noise has a per-sample variance excess of about 9% at the edges of the usable interval and under 1% in the centre. That is about 1 sd of bias in the per-window S_A statistic for a 0.25 s window at the edges, and 0.05 to 0.1 sd in the middle. The cause is the narrow lines of the reference PSD (leakage and ringing in the whitening filter). The descriptive record is `docs/results/phase4d/null_profile_reference_psd.json`.
- **Why the bias is acceptable.** The thresholds come from calibration rows through the same pipeline, so the bias is absorbed, and D1 and D3 are not affected. The analytic null is used as a normaliser only.
- **Refuted estimate.** The first estimate in the draft reasoning, a null bias of at most about 0.1 sd, was refuted by this measurement.
- **Monte Carlo requirement (14.8.2, item 7).** "Synthetic pure-noise whitened data" is generated on a smooth, line-free synthetic PSD run through the same full route (coloured noise, Tukey window, whitening). Those tests run on CI. The reference-PSD behaviour is descriptive only, with no pass or fail.

**Constants** (`docs/results/phase4d/constants.json`, written by `scripts/compute_4d_constants.py` from the reference PSD and `configs/phase2.yaml` only):

- **Filter length in code.** The whitening filter of a detector is the band mask divided by √S on the rfft grid. Its impulse response (irfft, zero phase) has |h(t)|² symmetric about t = 0. L is the duration 2τ of the interval [−τ, τ] holding 99% of that energy, maximised over H1 and L1.
- **Time-domain scale.** Training-frame bins are taken back to the segment frame by restoring the ramp exp(−2πif·before), placing the band bins on the full rfft grid with zeros elsewhere, and applying irfft. For bins with N(0, v) real and imaginary parts, irfft gives variance 4Fv / n_t² per sample. On the Tukey plateau the local whitened power is 1/c times the window average, so v = 1/c. Unit variance per sample therefore needs scale = n_t √c / (2√F).

**Functions** (`straingauge.robustness.detect`, pure, no I/O; tests in `tests/test_detect.py`):

- **Residual to time domain.** `residual_to_time` applies the committed scale; `time_to_training_frame` is its inverse and is the path a gated series takes back to the flow input.
- **ACF and window variance.** `band_acf` gives ρ(m) = (1/F) Σ_{k in band} cos(2πkm/n_t), for a flat spectrum on the band bins. On the plateau the window is 1, so the window factor enters only through the scale. `window_variance` gives 2 Σᵢⱼ ρ(i − j)².
- **S_A.** Windows of round(w · fs) samples, stride n // 2, every sample inside the usable interval.
- **S_B.** Bin f is in band i if eᵢ ≤ f < eᵢ₊₁, with edges `np.geomspace(20, 512, 9)`; the last band includes 512 Hz. The expected band power is 2 per bin.
- **Thresholds.** `np.percentile` with its default linear interpolation; a row is flagged if its score is above the threshold.
- **Zero-width gate.** A window with end ≤ start is the identity: no extension and no taper are applied.
- **Oracle window.** Taken from the cumulative energy of the whitened glitch series in the glitched detector, cutting 0.5% from each end.

**Monte Carlo and null profile** (`scripts/null_profile_4d.py`, 200 realisations, `SeedSequence([20261601, 7001, k])`; standard errors over realisations):

- **Smooth PSD (the tests of 14.8.2, item 7; they run on CI).** The table is `docs/results/phase4d/mc_smooth_psd.json`. Every test passes within 4 standard errors: the per-window S_A mean 0 and sd 1 for each window length, the S_B band ratio mean 1, and the per-sample variance 1.
- **Reference PSD (descriptive).** The table is `docs/results/phase4d/null_profile_reference_psd.json`. Edge windows lie inside the first or last 0.5 s of the usable interval; central windows lie inside [1.5, 2.5] s. These committed, per-realisation-seeded values supersede the rough edge figures quoted in A1 above, which came from an earlier unseeded diagnostic. They change nothing in A1: the bias is absorbed by the calibration thresholds either way.

**Amendment A2 (2026-12-11), recorded before any calibration score exists.**

- **What the frozen text leaves open.** 14.8.2 item 2 defines r = d_w − h_w(θ̂), the whitened signal at the median point. Stage A infers only five parameters (M_c, q, χ_eff, d_L, cos ι), so the frozen text does not define the spin split, ψ, φ_c or Δt_c. A2 fixes them once, with no later tuning. Calibration rows and evaluation rows go through exactly the same procedure (`straingauge.robustness.profile.profile_residual`).
- **Spin split.** χ1z is the midpoint (a + b)/2 of the feasible segment [a, b] given (q, χ_eff). This is the median of the Phase 4b conditional prior: see `draw_spins` and `chi1_segment` in `src/straingauge/sim/stage_a_prior.py`. Then χ2z = ((1 + q) χ_eff − χ1z)/q. If the segment is empty (b < a), the row uses equal spins χ1z = χ2z = χ_eff. Rows that use this fallback are counted, reported separately for calibration and evaluation rows, and are descriptive only.
- **ψ, Δt_c and φ_c.**
  - ψ is searched on a fixed grid of 16 values kπ/16, k = 0..15.
  - Δt_c comes from the joint detector-aligned overlap series (`WhitenedLikelihood.overlap_series`) within the ±0.1 s prior, at native sample resolution (1/4096 s).
  - φ_c is fitted analytically: the model carries exp(2iφ_c), and ⟨h, h⟩ does not depend on φ_c.
  - ψ, φ_c and Δt_c are shared by the two detectors, each projected through its own response, with ra and dec as known context.
- **Amplitude.** There is no free amplitude: the template's amplitude comes only from the d_L and cos ι medians.
- **Fit criterion.** The profile likelihood ⟨d, h⟩ − ½⟨h, h⟩, maximised over ψ and Δt_c, with φ_c analytic.
- **Replaced first wording.** The first wording of A2 used the maximum of the whitened overlap ⟨d, h⟩ alone. It failed the noiseless-recovery test in 16 of 20 synthetic injections: with the amplitude fixed, a wrong ψ with a larger template norm gives a larger overlap. It was replaced by the profile likelihood before any calibration score existed. Everything else in A2 is unchanged.
- **Tests** (`tests/test_profile.py`):
  - noiseless recovery, with residual power below 1e-10 of the signal power when ψ and Δt_c lie on their grids;
  - a glitch in one detector raises S_A at the right window and detector;
  - determinism;
  - a noisy sanity count at network SNR 20, which prints its counts and is not a gate.
- **Flow samples and S_C.** `profile.flow_samples_log_q` draws the base samples exactly as `paired.shared_z_samples` does (a test checks that the samples are identical) and returns log q in the flow's standardised space.

**Thresholds committed (2026-12-11), before any evaluation score exists.** `scripts/calibrate_4d.py` scored the calibration rows only. No evaluation row was scored, and `data/phase4c` was not opened. The thresholds, the calibration-row hash, the input hashes and the code commit are in `docs/results/phase4d/thresholds.json`, whose hash is in `thresholds.sha256`. The union false-positive rate on the calibration rows, the score quantiles and the spin-fallback count are in `docs/results/phase4d/calibration_summary.json`. The evaluation script must refuse to run unless `thresholds.json` matches `thresholds.sha256`.

**Calibration outlier (2026-12-11, descriptive, calibration rows only).** `scripts/diagnose_calibration_outlier_4d.py` writes `docs/results/phase4d/calibration_outlier.json`. It records the counts of calibration rows above 2× and 3× the S_A threshold, and diagnoses the row with the largest S_A:
- **The injection is very loud.** The row's network SNR is far above the calibration median.
- **The flow is close.** Its medians lie within about one posterior std of the truth.
- **The fit is not at an edge.** The profile fit lands neither at a ψ-grid edge nor at the Δt_c prior edge; its ψ, Δt_c and φ_c are close to but not equal to the injected values.
- **The residual is larger than the signal.** At this SNR, those small parameter and spin-split errors leave a residual whose power exceeds the true signal's, and the profile log-likelihood ratio is negative.
- **Input projection is not the cause.** The 14.5.1 input-projection loss for this row is small compared with its SNR.

The large S_A therefore comes from template mismatch at high SNR, not from the data. Nothing changes: no definition, threshold or window is altered.

**Evaluation implementation choices (2026-12-11, before any evaluation score exists).** `scripts/evaluate_4d.py` and `scripts/summarise_4d.py`:
- **M2 gated detector.** M2 gates the detector of the maximising S_A window (14.8.6 item 2, "that detector"), never the true glitched detector. Only oracle gating uses the true glitched detector and glitch.
- **S_C from stored samples.** For stored samples (clean rows and the headline cells), log q is evaluated in the flow's standardised space at the stored samples (`profile.flow_log_q_at`). For recomputed samples it comes from the sampler. A local test checks that the two agree to the float32 round trip.
- **Shared code.** The scores use the same `profile_residual`, S_A, S_B and S_C code as the calibration.
- **Control and oracle metrics.** The M2 clean control and oracle gating store their own ranks, so their M_c maximum |P-P| deviations are their own.
- **Unpaired AUC.** The unpaired AUC uses all 1,291 clean evaluation rows.
- **Strata for the false-positive rates.** The false-positive rates use the three SNR strata, plus the headline rows outside the strata as a fourth group.

**Reporting additions and assertions (2026-12-11, no rule change).** No pass/fail rule, threshold, definition or score code changes.
- **Agreement report.** `agreement.json` now also gives, per headline cell, the failing rows, the failing (row, parameter) pairs, the maximum difference, and the worst row and parameter. It also gives overall totals and the overall worst cell, row and parameter, and the agreement stage prints these counts with its verdict. The pass/fail rule is unchanged: every row and parameter at most 0.01.
- **Size assertions.** `scripts/summarise_4d.py` asserts n = 1,000 for D1 and D2 and n = 1,291 for D3.
- **D2 descriptive fields.** D2 additionally reports, descriptively, its effective n after `zero_method="wilcox"` drops zeros, and the median of u among S_A-flagged and unflagged rows.

**Identity check outcome (2026-12-11, recorded after the evaluation outputs existed).**
- **Requirement and measurement.** 14.8.5 item 3 required zero contaminated-minus-clean differences in every score for the identity cells. The measured maxima are S_A 1.95e-5, S_B 1.05e-6 and S_C 5.14e-6, the same for all three identity cells.
- **Verdict.** The check therefore FAILED against the frozen criterion.
- **Cause.** The frozen sample-source rule conflicts with the "zero" requirement. Under 14.8.1 item 3, samples are recomputed for non-headline cells, which include the identity cells, while the clean rows use their stored samples. This is the 14.8.9 contradiction condition.
- **Resolution.** The failure is reported as it is. No score is recomputed and no criterion is changed. D1 to D3 do not depend on the identity cells.
- **Supplementary diagnosis (descriptive; it does not change the verdict).** `scripts/diagnose_identity_4d.py` writes `docs/results/phase4d/identity_diagnosis.json`.
  - The rebuilt identity datum differs from the clean datum by at most 2.98e-8 (whitened, frequency domain; float32 storage resolution).
  - Scored a second time from the stored clean samples, with the same code, the maximum score differences against the clean scores are S_A 1.18e-10, S_B 2.12e-14 and S_C 4.32e-7.
  - These supplementary scores are in `data/phase4d_eval/identity_supplement`, outside the manifest, and are not used by the summary.

**Supplementary descriptive tables (2026-12-11, post hoc, written after the results were seen).** `scripts/describe_4d_supplement.py` writes `docs/results/phase4d/supplement.json`. It is descriptive and post hoc: it tests nothing and changes no frozen quantity, and no detection or mitigation score is recomputed. It reads only the files the summary reads, plus injection metadata (network SNR from the clean shards and from the Phase 4a replay of the calibration rows). It contains:
- the M2 shift populations per headline cell (gated rows, unflagged rows, all rows);
- the network SNR of the gated rows in cells with at most 30 gated rows;
- the false-positive rates of S_A, S_B, S_C and their union, with SNR quantiles, on the clean evaluation rows by group and on the calibration rows by SNR stratum.

### 14.9 Phase 4d results (measured)

<!-- BEGIN GENERATED: phase4d results (scripts/summarise_4d.py) -->

Generated from `summary.json` (code commit `762f87f`). Agreement check: passed. Identity cells (pipeline check): FAIL.

**Confirmatory tests** (α = 0.05/3 = 0.0167):

| Test | Statistic | p | Reject H0 |
|---|---|---|---|
| D1: S_A TPR > 0.8 on blip_H1_rho20_off+0.00_headline | 998/1000 = 0.998 | 3.87e-93 | yes |
| D2: median u < 0 (detect-then-gate) | W 1.7e+05, median u -0.177 | 6.07e-19 | yes |
| D3: M1 FPR < 0.03 on clean rows (pipeline check) | 24/1291 = 0.0186 | 0.00697 | yes |

**Detection on headline cells** (descriptive; TPR at the committed thresholds, paired AUC):

| Cell | TPR S_A | TPR S_B | TPR S_C | AUC S_A | AUC S_B | AUC S_C |
|---|---|---|---|---|---|---|
| blip_H1_rho20_off+0.00_headline | 0.998 | 0.097 | 0.002 | 0.999 | 0.813 | 0.157 |
| blip_H1_rho50_off+0.00_headline | 1 | 0.826 | 0.002 | 1 | 1 | 0.091 |
| scatter_H1_rho20_off+0.00_headline | 0.058 | 1 | 0.01 | 0.904 | 1 | 0.491 |
| scatter_H1_rho50_off+0.00_headline | 0.921 | 1 | 0.007 | 0.995 | 1 | 0.318 |
| amplitude_A0.8_headline | 0.007 | 0.001 | 0.003 | 0.003 | 0.509 | 0.352 |
| amplitude_A0.9_headline | 0.007 | 0.001 | 0.007 | 0.003 | 0.251 | 0.389 |
| amplitude_A1.1_headline | 0.02 | 0.021 | 0.012 | 0.995 | 0.979 | 0.562 |
| amplitude_A1.25_headline | 0.27 | 0.066 | 0.013 | 0.997 | 0.998 | 0.54 |
| amplitude_A1.5_headline | 1 | 0.25 | 0.009 | 0.998 | 1 | 0.485 |
| tilt_b-0.50_headline | 0.006 | 0.904 | 0.012 | 0.001 | 1 | 0.503 |
| tilt_b-0.25_headline | 0.006 | 0.219 | 0.011 | 0.001 | 0.991 | 0.518 |
| tilt_b+0.25_headline | 0.245 | 0.035 | 0.008 | 0.999 | 0.838 | 0.447 |
| tilt_b+0.50_headline | 1 | 0.58 | 0.008 | 1 | 0.993 | 0.439 |
| blip_L1_rho20_off+0.00_headline | 1 | 0.093 | 0.004 | 1 | 0.792 | 0.208 |
| scatter_L1_rho20_off+0.00_headline | 0.052 | 1 | 0.008 | 0.9 | 1 | 0.439 |

**False-positive rate on the clean evaluation rows** (descriptive):

| Group | n | S_A | S_B | S_C |
|---|---|---|---|---|
| snr8-12 | 200 | 0 | 0 | 0 |
| snr18-25 | 200 | 0.015 | 0.005 | 0 |
| snr25-40 | 200 | 0.03 | 0.005 | 0 |
| headline_only | 691 | 0.0101 | 0.00868 | 0.0116 |

**Mitigations on headline cells** (descriptive; M_c median |shift| in clean posterior std):

| Cell | M1 retained (cont / clean) | M1 retained median abs M_c shift | M2 gated rows | M2 median abs M_c shift, ungated → gated | control cost | oracle median abs M_c shift |
|---|---|---|---|---|---|---|
| blip_H1_rho20_off+0.00_headline | 0.002 / 0.983 | 6.46 | 998 | 1.32 → 0.367 | 0.366 | 0.371 |
| blip_H1_rho50_off+0.00_headline | 0 / 0.983 | — | 1000 | 2.22 → 0.371 | 0.367 | 0.369 |
| scatter_H1_rho20_off+0.00_headline | 0 / 0.983 | — | 58 | 0.132 → 0.173 | 0.02 | 0.394 |
| scatter_H1_rho50_off+0.00_headline | 0 / 0.983 | — | 921 | 0.329 → 0.32 | 0.0204 | 0.394 |
| amplitude_A0.8_headline | 0.992 / 0.983 | 0.0842 | 7 | 0.0743 → 2.09 | 2.2 | — |
| amplitude_A0.9_headline | 0.992 / 0.983 | 0.0433 | 7 | 0.0319 → 2.09 | 2.2 | — |
| amplitude_A1.1_headline | 0.96 / 0.983 | 0.043 | 20 | 0.0357 → 0.0583 | 0.012 | — |
| amplitude_A1.25_headline | 0.696 / 0.983 | 0.109 | 270 | 0.106 → 0.12 | 0.0119 | — |
| amplitude_A1.5_headline | 0 / 0.983 | — | 1000 | 0.212 → 0.24 | 0.0156 | — |
| tilt_b-0.50_headline | 0.096 / 0.983 | 0.116 | 6 | 0.139 → 3.06 | 3.2 | — |
| tilt_b-0.25_headline | 0.778 / 0.983 | 0.062 | 6 | 0.0721 → 3.15 | 3.2 | — |
| tilt_b+0.25_headline | 0.746 / 0.983 | 0.0523 | 245 | 0.0533 → 0.0663 | 0.0117 | — |
| tilt_b+0.50_headline | 0 / 0.983 | — | 1000 | 0.099 → 0.126 | 0.0146 | — |
| blip_L1_rho20_off+0.00_headline | 0 / 0.983 | — | 1000 | 1.47 → 0.656 | 0.652 | 0.723 |
| scatter_L1_rho20_off+0.00_headline | 0 / 0.983 | — | 52 | 0.452 → 0.595 | 0.0513 | 0.823 |

Spin-split fallback rows (descriptive): 0 in contaminated cells, 0 in clean evaluation rows.

Everything except D1, D2 and D3 is descriptive.

<!-- END GENERATED: phase4d results -->

### 14.9.1 Reading of the results

Numbers come from `docs/results/phase4d/summary.json`, `supplement.json` (post hoc, descriptive), `identity_diagnosis.json`, the generated block above, and 14.7 and 14.7.1. Every shift is the median |M_c shift| in clean posterior std.

**1. Pre-registered tests.**
- All three tests reject at α = 0.0167:
  - D1: k/n = 998/1000, p = 3.9e-93.
  - D2: W = 169735, median u = −0.177, p = 6.1e-19.
  - D3: k/n = 24/1291, p = 0.0070.
- D3 is a pipeline check.
- The identity-cell check FAILED against the frozen criterion. The cause is a conflict between two frozen rules, diagnosed in the 14.8 implementation notes. The rebuilt datum matches the clean datum to 3e-8. Rescored from the stored clean samples, the S_A difference is 1.18e-10.

**2. Scope of D2.**
- D2 tests one cell, blip H1 at ρ_g = 20.
- On that cell the shift on the gated rows goes from 1.32 ungated to 0.367 gated.
- Gating the clean data of the same rows costs 0.366.
- Oracle gating gives 0.371.

**3. S_A and S_B are complementary.**
- S_A true-positive rate:
  - blips at ρ_g = 20: 0.998 on H1 and 1.0 on L1;
  - blips at ρ_g = 50: 1.0;
  - scatter at ρ_g = 20: 0.058 on H1 and 0.052 on L1.
- S_B true-positive rate:
  - 1.0 in all three scatter cells;
  - blips at ρ_g = 20: 0.097 on H1 and 0.093 on L1.
- M1 retains 0.002 or 0 of the contaminated rows in every blip and scatter cell.

**4. S_C.**
- Its true-positive rate is at most 0.013 in every headline cell.
- Its false-positive rate on the clean rows is 0.0062 overall and 0.0116 on the headline rows outside the strata.
- Its paired AUC on the blip cells is 0.157, 0.091 and 0.208. So in most pairs the contaminated S_C is below the clean one, which means a higher mean log q.
- S_C is a descriptive baseline and is not used in any mitigation.

**5. Drift.**
- S_A is one-sided and does not flag A < 1: its true-positive rate is 0.007 at A = 0.8 and at A = 0.9.
- At A = 1.1 the paired AUC of S_A is 0.995, while its true-positive rate is 0.02.
- A = 1.5 is flagged by S_A (true-positive rate 1.0), and tilt β = −0.50 by S_B (0.904). These are the two drift cells 4c judged not robust: 14.7 marks them "no", and 14.7.1 says "the largest amplitude and the steepest negative tilt are not robust, mainly through the JS criterion".
- Tilt β = +0.50 and A = 1.25 are marked "yes" (robust) in 14.7. M1 retains 0 and 0.696 of their rows, while their shifts are 0.099 and 0.106. M1 abstains on every tilt +0.50 row (retained 0) and on 30.4% of A = 1.25 rows (retained 0.696); 4c judged both cells robust (14.7 table).
- Only M_c shifts are in the mitigation table. JS and calibration metrics are in `summary.json` and are not read here.

**6. Mitigation (M_c only).**
- **Blips:** M2 gives shifts at the oracle level, gated against oracle:

  | Cell | Gated | Oracle | Cost of gating the clean data |
  |---|---|---|---|
  | H1, ρ_g = 20 | 0.367 | 0.371 | 0.366 |
  | H1, ρ_g = 50 | 0.371 | 0.369 | 0.367 |
  | L1, ρ_g = 20 | 0.656 | 0.723 | 0.652 |

  In each case the post-gate shift is within 0.004 of the cost of gating the clean data of the same rows.
- **Scatter:**
  - M2 acts on 58, 921 and 52 rows, which are S_A flags only.
  - On those rows the shift changes from 0.132 to 0.173, from 0.329 to 0.32, and from 0.452 to 0.595.
  - Oracle gating gives an all-rows shift of 0.394 on both H1 cells, against 0.0826 and 0.273 ungated. On L1 it gives 0.823 against 0.287.
- **Drift:** the shift changes from 0.212 to 0.24 at A = 1.5, and from 0.099 to 0.126 at tilt β = +0.50.
- **M1 retained rows:** M1 retains 2 rows in blip H1 at ρ_g = 20, with a shift of 6.46 (n = 2).

**7. False alarms.**
- Six rows are gated in all five cells that have at most 30 gated rows: 55103, 55130, 55288, 55535, 55767 and 55811. Their network SNR ranges from 14.7 to 175.
- amplitude_A1.1 has 20 gated rows, with a minimum network SNR of 5.15.
- All six common rows are also flagged on the clean data, with S_A at 1.7 to 8.4 times the threshold.
- Gating costs 2.2 on the 7 gated rows of A = 0.8 and of A = 0.9, and 3.2 on the 6 gated rows of tilt β = −0.50 and of β = −0.25.
- For comparison, M2's gain on blip H1 is from 1.32 to 0.367 at ρ_g = 20 and from 2.22 to 0.371 at ρ_g = 50.

**8. False-positive rates of the union.**
- Overall, the evaluation rate is 24/1291 = 0.0186 (95% exact interval 0.0119–0.0275), against 36/3709 = 0.00971 (0.0068–0.0134) on calibration.
- By SNR stratum the evaluation rates (0, 0.02, 0.035) are at or below the calibration rates (0.00667, 0.0245, 0.0526; n = 900, 204, 19).
- Outside the strata:
  - evaluation headline rows: 13/691 = 0.0188 (0.0101–0.0320);
  - calibration rows: 24/2586 = 0.00928 (0.0060–0.0138).
- The two groups have similar network-SNR quantiles: 2.64 / 6.45 / 15.4 against 2.56 / 6.07 / 15.6 for q10 / q50 / q90. So SNR composition does not account for the difference.
- The two intervals overlap (0.0101 to 0.0138), so the comparison is inconclusive. No pre-registered comparison exists, and the difference is described, not tested.

**9. Scope and limits (frozen design).**
- Only the simulated 4c contaminations are used.
- One global threshold set comes from the calibration rows.
- There are no real glitches or real PSDs (that is Phase 5).
- The mitigation table covers M_c only.
- D2 covers one cell.
- The identity check failed, as stated in item 1.

**10. Answer to RQ4 (measured terms only).**
- Detection by S_A or S_B flags the blip and scatter cells at rates of 0.998 to 1.0 for the union (M1 retains 0.002 or 0), and the drift cells at A = 1.5 and tilt β = ±0.50.
- Gating gives M_c shifts at the oracle level for blips only.
- In the other flagged cells, abstention (M1) is the available mitigation, and it returns no estimate.
- The false alarms common to the lightly flagged cells are at network SNR 14.7 to 175, and gating them costs 2.2 to 3.2.

### 14.10 Phase 5 real-data test (pre-registered, draft)

**Status: APPROVED and FROZEN on 2026-12-11 (commit 9586846; the heading still reads draft, the status line governs).** The text of items 0 to 9 must not be edited. Later notes go in the Phase 5 implementation notes, after the Amendments. No real-data score may be computed before the analysis scripts are committed.

**0. Question (RQ5).** Do the Phase 4 detector (S_A, S_B), its thresholds and M2 gating transfer, unchanged, to real O3 data? Everything runs on Kaggle. The laptop holds only the repository.

**1. Frozen inputs.** None of these may change in Phase 5.
- Stage A weights, sha256 `e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9`.
- `docs/results/phase4d/thresholds.json`, sha256 `7ab1818eb611c6f303a5260ff852dc82400bf636c28114d9339be1dc0d81e2cd`.
- `docs/results/phase4d/constants.json` (amendment A1).
- The A2 profile residual.
- The code at tag `phase4d-complete`.
- Every threshold, window, score and mitigation definition.
- Whitening uses the GW190521 reference PSD, unchanged. The mismatch between that PSD and real noise is part of what is tested (see the §6 exception in the Phase 5 implementation notes).
- Base seed 20261701.
- Flow samples: 1,000 per row, with z drawn from SeedSequence([20261701, 9001, row]).

**2. Data.**
- **Strain:** GWOSC O3a open strain at 4,096 Hz for H1 and L1 (CC BY 4.0, cited as GWOSC and the LVK).
- **Glitch catalogue:** the Gravity Spy O3a catalogues, Zenodo record 5649212, files `H1_O3a.csv` and `L1_O3a.csv`.
- **Detectors:** glitches are in H1 only, and L1 is the other detector at the same GPS time. Arms with an L1 glitch are out of scope; this is a stated limitation.
- **What is committed:** strain is fetched inside the notebook and never stored in the repository. Only per-row scores, GPS times and summary files are committed, with a target of under 1 MB per file.

**3. Arms.**
- **Size:** each arm has N = 1,000 rows, or the number available. STOP if any arm has fewer than 300.
  - **R0:** simulated Gaussian noise, recomputed in the same run as a reference. It uses the same pipeline, with noise drawn from SeedSequence([20261701, 9000, row]).
  - **R1:** real glitch-free O3a noise with injections.
  - **R2-blip and R2-scatter:** real glitches with injections.
- **Injections:** all arms use the same 1,000 injection parameter sets, the 1,000 headline rows of the 4c selection (`docs/results/phase4c/selection.json`). Every injection therefore appears in every arm.
- **Glitch assignment:** eligible glitches of a class are sorted by GPS time and permuted with SeedSequence([20261701, 9003, class_id]), where class_id is 0 for blip and 1 for scatter. The first 1,000 are assigned to the headline rows in selection order.

**4. Eligibility.**
- **R2-blip:** Gravity Spy `ml_label` Blip, `ml_confidence` > 0.9, H1, O3a, `duration` ≤ 0.5 s, Omicron `snr` in [10, 100].
- **R2-scatter:** `ml_label` Scattered_Light, `ml_confidence` > 0.9, H1, O3a, Omicron `snr` in [10, 100], any duration.
- **Isolation:** apart from the glitch itself, no other catalogue entry in either detector (any class, any confidence) with Omicron `snr` ≥ 10 within 2 s of the peak.
- **Data quality:**
  - the 8 s window around the peak passes the GWOSC CBC_CAT1 flags in both detectors and contains no NaN;
  - windows within 30 s of any GWOSC confirmed event are excluded.
- **R1 windows:**
  - no catalogue entry (any class, any detector) within 8 s, and the same data-quality rules;
  - windows are non-overlapping and at least 8 s apart;
  - drawn uniformly over the eligible clean windows of the same GWOSC blocks as the glitches, with SeedSequence([20261701, 9002]).
- **Block selection:** the smallest set of 4,096 s GWOSC files that contains enough eligible glitches (at least 1,200 per class before exclusions), chosen in descending order of eligible counts to bound the download. The block list is recorded in the results.

**5. Datum rule.**
- **Placement:** the 4c placement of 14.6 note A is reused (`straingauge.robustness.glitches.arrival_times`), so the merger's H1 arrival time, t_trigger + Δt_c + Δt_H1, coincides with the glitch `peak_time`. This is offset 0, as in the 4c headline cells, and each row keeps its own Δt_c.
- **Segment:** the 4 s window [t_trigger − 3, t_trigger + 1] in both detectors.
- **R1:** t_trigger is set the same way, with the arrival placed at a drawn time inside the clean window.
- **Processing:**
  - the injection (the 4c waveform path) is added to the raw strain;
  - a Tukey window with 0.2 s edges (α = 0.1) is applied;
  - whitening, the band mask and the rfft normalisation follow the simulator's data convention exactly.
- **STOP:** if the pipeline cannot reproduce the simulator convention for real strain, or any further detail is needed, a dated amendment is recorded before any real-data score is computed.

**6. Metrics.** They are truth-based, because no glitch-free copy of the same noise exists.
- **Posterior quality:** the 4c rank-based M_c P-P maximum deviation, and the median |median − truth| / std per parameter. Both are reported per arm and per Omicron-snr stratum ([10, 20), [20, 50), [50, 100]). Each stratum is descriptive and reported with its n; there is no minimum n.
- **Detection:**
  - true-positive rates of S_A, S_B and S_C at the committed thresholds;
  - unpaired AUC against the R1 rows;
  - M1 retained fractions.
- **Mitigation (descriptive):**
  - M2 gating;
  - for blips, catalogue-oracle gating: from `start_time` to `start_time` + `duration`, extended by 0.05 s on each side, with the same taper.
- S_C stays descriptive.

**7. Confirmatory tests.**
- **Common rules:** α = 0.05/4 = 0.0125. Exact binomial unless stated, with n = the rows in the arm, and n must be at least 300.
- **E1:** the M1 false-positive rate (S_A or S_B) on the R1 rows is below 0.05 (one-sided). This tests transfer to real noise.
- **E2:** the S_A true-positive rate on the R2-blip rows is above 0.5.
- **E3:** the S_B true-positive rate on the R2-scatter rows is above 0.5.
- **E4:** on the R2-blip rows flagged by S_A, u_i = (|M_c median gated − truth| − |M_c median ungated − truth|) / (std of the ungated samples).
  - Test: one-sided Wilcoxon signed-rank test that the median of u is below 0 (`zero_method="wilcox"`).
  - At least 100 flagged rows are required. Otherwise E4 is reported as not testable and counts as not rejected.
  - Because there is no clean copy, u is truth-based. It is therefore not comparable to D2's u (14.8).
- A failed test is informative, and nothing may be changed afterwards.

**8. STOP conditions.**
1. The weights or thresholds hash does not match.
2. Any change to score or threshold code.
3. Fewer than 300 eligible rows in an arm.
4. The data convention cannot be reproduced for real strain (item 5).
5. Fetched data fail the quality rules.
6. Any need to look at R1 or R2 scores before the analysis scripts are committed.
7. The Gravity Spy record, file names or columns, or the GWOSC strain format, differ from the verification recorded in the Phase 5 implementation notes.

**9. Exit criterion (replaces the §14 Phase 5 row).** E1 to E4 are run and reported, together with a descriptive by-stratum table that replaces the bias heat map. Publishing the notebook is a separate deliverable (§13), not a gate.

### 14.10 Phase 5 implementation notes

**Scope decisions (2026-12-11, draft).**
- **§12.1 replaced for RQ5.** The glitch study of §12.1 is replaced, for RQ5, by items 3 and 4.
  - Out of scope: the classes Koi_Fish and Tomte, offsets other than 0, the SNR grid (10, 20, 40), and arms with an L1 glitch.
  - Injections use the 4c headline parameter sets.
- **§12.2 out of scope.** PSD drift across O3a and O3b dates is a stated limitation. R1 is drawn from the same O3a blocks as the glitches.
- **§14 Phase 5 exit criterion** is replaced by item 9.
- **§6 PSD exception (convention at the boundary).** §6 estimates the PSD off-source by Welch. Phase 5 instead whitens real strain with the fixed GW190521 reference PSD used in training, because the question is whether the frozen pipeline transfers. The resulting PSD mismatch is part of what is tested.

**Source verification (2026-12-11, from a Kaggle notebook).**
- **Gravity Spy record:** Zenodo record 5649212 contains `H1_O3a.csv` and `L1_O3a.csv`.
- **Columns:** event_time, ifo, peak_time, peak_time_ns, start_time, start_time_ns, duration, peak_frequency, central_freq, bandwidth, channel, amplitude, snr, q_value, gravityspy_id, the class scores, ml_label and ml_confidence.
- **GWOSC strain:** `gwpy` `fetch_open_data` returned 4,096 Hz H1 strain.
- **Feasibility count (not a design input):** O3a H1 has 4,047 Blips and 9,436 Scattered_Light glitches with `ml_confidence` above 0.9.
- If any of this differs later, STOP condition 7 applies.

**Amendments (2026-12-11, draft, recorded before any real-data score exists).**
1. **Injection geometry.** Injections are generated exactly as in 4c, at the reference time, and then time-shifted to the real GPS time. The network receives the original ra and dec as context. Stated limitation: the injections use the detector response at the reference time, not the Earth orientation at the real GPS time.
2. **R1 placement.** In R1 the merger's H1 arrival is at the centre of the drawn window, and the row keeps its own Δt_c.
3. **E1 population.** E1 uses all R1 rows (n = 1,000).
4. **Scatter oracle.** Catalogue-oracle gating for scattered light is out of scope; the oracle is defined for blips only.
5. **Amendment A5.** Where an amendment differs from the body (item 5, R1 placement), the amendment governs.
6. **Amendment A6.** The Omicron-snr strata of item 6 apply to the R2 arms only; R0 and R1 are reported overall.

**Part 1 implementation notes (2026-12-11; code only, no real data, no network, no scores).**
- **`straingauge.real.select`** (network-free) implements the item 4 rules: class rules, isolation, CBC_CAT1 and NaN checks, the 30 s event exclusion, block selection, R1 windows, the seeded glitch permutation, and assignment to the 4c headline rows in selection order. It returns a selection table and a JSON record (block list, counts per exclusion rule, n per arm). It raises STOP condition 3 below 300 rows in an arm.
- **`straingauge.real.datum`** builds the datum through `straingauge.robustness.contamination.row_datum`, the simulator's full-noise route, with real strain in place of the coloured noise.
  - The H1 offset comes from `straingauge.robustness.glitches.arrival_times` at the reference time (amendment 1).
  - The segment start is rounded to the strain's sample grid.
  - R0 uses coloured noise from the reference PSD, seeded SeedSequence([20261701, 9000, row]).
- **`scripts/phase5_fetch.py`** is the Kaggle-only fetch layer. It writes small JSON files and never writes strain.
- **`scripts/phase5_check_convention.py`** gives descriptive diagnostics of a datum: shapes, finiteness and per-band whitened variance. It uses no flow and computes no score.
- **Tests** use synthetic fixtures only.
- **Provisional interpretations of item 4, pending approval.** These are encoded in `straingauge.real.select` and listed in its docstring:
  - isolation compares `peak_time` values;
  - the 8 s window is [peak − 4, peak + 4] and lies inside one selected block;
  - the event exclusion uses the window edges;
  - blocks are ranked by the summed count of the two classes;
  - the R1 catalogue clearance is measured from the window edges, and windows are drawn by seeded rejection sampling.

**Amendments A7 to A12 (2026-12-11, recorded before any real-data score exists).**
7. **A7, isolation.** "Within 2 s of the peak" compares the other entries' peak times.
8. **A8, glitch window.** The 8 s window is [peak − 4, peak + 4]. It must lie inside one selected 4,096 s block; a window that crosses a block boundary is excluded and counted under `block`.
9. **A9, event exclusion.** The 30 s exclusion is measured from the window edges: a window is excluded if a confirmed event lies in [start − 30, end + 30].
10. **A10, block selection.** Blocks are ranked by the summed count of the two classes (ties: earlier block first) and added until each class has at least 1,200. Operational cost check (not a change of design): after block selection, the notebook reports the number of selected blocks and the estimated download before fetching any strain. If more than 60 blocks are selected, STOP and report.
11. **A11, R1 windows.** "No catalogue entry within 8 s" is measured from the window edges (any class, detector or confidence). Gaps between windows are at least 8 s, so centres are at least 16 s apart. Windows are drawn by seeded rejection sampling, capped at 1,000 attempts per row.
12. **A12, fewer rows.** With fewer than 1,000 but at least 300 eligible rows, they are assigned to the first n headline rows in selection order.

**Part 2 implementation notes (2026-12-11; code only, no real data, no network, no scores).**
- **Glitch times.** Every use of a glitch time goes through `straingauge.real.select.glitch_time`: eligibility, isolation, windows, placement and the oracle start time. Its provisional default is `peak_time + 1e-9 * peak_time_ns`, and `start_time` likewise. `check_time_columns` reports, for the notebook, whether `peak_time` is integer-valued and how `event_time` compares with the combined value. Amendment A13 will fix the definition after the catalogue has been checked on Kaggle.
- **Runner, `scripts/phase5_run.py`.** It has four stages:
  - `select` writes the selection table and record;
  - `build` streams strain one block at a time, builds every datum with `straingauge.real.datum` and writes no strain;
  - `check` runs the non-scoring convention check;
  - `score` runs only after its guards pass: the weights and thresholds hashes, thresholds committed in HEAD, `check.json` with every datum finite, and every arm at least 300 rows.

  `score` runs the Phase 4d pipeline by import: `evaluate_4d.Env.score`, `score_record` and `gate_datum`. It uses flow samples seeded with SeedSequence([20261701, 9001, row]), applies M2 to S_A-flagged rows, and applies catalogue-oracle gating to blip rows only. It prints counts and timings only. Every stage is resumable per arm and shard.
- **Summary, `scripts/summarise_phase5.py`.** It runs the manifest check, then E1 to E4 as frozen, then the item 6 descriptive outputs, with strata for the R2 arms only (A6). It writes `summary.json`, and with `--blueprint` it writes the generated block "14.11 Phase 5 results".
- **Notebooks.** `notebooks/06a_phase5_prepare.ipynb` and `06b_phase5_score.ipynb`, with setup steps in `docs/results/phase5/README.md`.
- **Tests.** Synthetic only.

**Amendment A13 (2026-12-11, recorded before any real-data score exists).** Glitch time. Verified on Kaggle on 2026-12-11 for H1_O3a.csv (80,763 rows): peak_time and start_time are integer GPS seconds in 100% of rows, with the fraction in peak_time_ns and start_time_ns; peak_time + 1e-9 * peak_time_ns agrees with the catalogue's event_time to within 5e-6 s in every row. All glitch times used in Phase 5 (eligibility, isolation, windows, placement at offset 0, the oracle start) are therefore peak_time + 1e-9 * peak_time_ns, and start_time + 1e-9 * start_time_ns. This corrects the reading of 'peak_time' in items 2 to 5 (which refer to the glitch's peak time); it changes no design item.

**Amendments A14 to A19 (2026-12-11, recorded before any real-data score exists).**
14. **A14, double download.** The NaN scan and the build stage each download the selected blocks. This double download is accepted.
15. **A15, runner wiring.** The runner's setup mirrors about 10 lines of `evaluate_4d.Env` wiring (the `profile_residual` arguments), because `Env.__init__` needs the Phase 4c run folder. It imports `Env.score`, `score_record` and `gate_datum` unchanged.
16. **A16, gate coordinates.** The oracle window runs from the catalogue start to start + duration, in seconds from the real segment start, plus the 0.05 s extension applied in `gate_datum`. The M2 window is the S_A window, as in 4d.
17. **A17, AUC for R0.** The unpaired AUC against R1 is also reported for R0, as a descriptive output.
18. **A18, top stratum.** The top Omicron-snr stratum is [50, 100], inclusive.
19. **A19, download estimate.** The download estimate (about 130 MB per block and detector) is unverified and is printed as an estimate only.

**Amendment A20 (2026-12-12, recorded after the eligibility counts of 06a runs were seen, before any strain is fetched, before any score exists).**
Evidence (from the 06a diagnostics): with the frozen block rule (A10, ranking by raw class counts, cap 60) the Blip arm had 246 eligible rows (STOP 3) and 475 blocks were selected (A10 cost STOP). Without a block restriction, 1,145 Blips and 2,064 scatter rows pass class rules, isolation (A7), DQ and the event exclusion; Blip-rich and scatter-rich blocks differ (ranked by Blip count: 60 blocks hold 187 Blips, 125 hold 317, 150 hold 367; ranked by the summed count, 254 blocks give 300 Blips and at least 1,000 scatter rows). Isolation counting L1 entries instead of H1 only changes the Blip count by 23 (1,438 vs 1,461), so the loss is H1 clustering.
Changes: (1) Block selection (replaces the ranking rule of item 4 and A10): each class has its own block set, ranked by that class's POST-exclusion count (class rules, isolation, DQ, event exclusion; ties: earlier block first). Blip set = the first 150 blocks. Scatter set = the first blocks until at least 1,100 post-exclusion scatter rows lie in the set (cap 60 blocks; STOP and report if not reached). A class's candidate rows are only those lying in its own block set. (2) R1 windows are drawn only from the union of the two sets (same seed and rejection rules as A11). (3) The cost cap of A10 becomes 220 blocks for the union; STOP and report if exceeded. (4) N_MIN = 300 and STOP condition 3 are unchanged; the R2-blip arm is expected to hold fewer than 1,000 rows (catalogue upper bound 367), handled by A12 (rows assigned to the first n headline rows). The run must report n. (5) Nothing else is changed: thresholds, metrics, E1 to E4, alpha, seeds, A8, the NaN scan. (6) This is a post hoc design change motivated by eligibility counts, not by any score; it must be disclosed as such in the write-up. Rejected alternatives: lowering N_MIN (the pool supports it), keeping the 60-block cap (at most 187 Blips under the best ranking), and extending to 1,000 Blips (701 blocks, about 180 GB per pass).

**Clarifications to A20 (2026-12-12; they do not change A20).** (i) The ranking counts exclude A8 and the NaN scan, which are applied afterwards, so an arm can end slightly below its ranked count; STOP 3 still guards 300. (ii) A8 is checked against a block of the glitch's own class set. (iii) If fewer than 150 blocks hold any surviving Blip, the Blip set is all of them. (iv) The scatter set takes blocks in ranked order until the cumulative post-exclusion count is at least 1,100; STOP if that is not reached within 60 blocks; the 220-block union cap is checked after both sets are built.

**06a completion note (2026-12-12, recorded after notebook 06a completed and before any score exists).**
1. **06a completed.** The NaN scan removed no rows from any arm. All datums are finite and have the expected shape. The arm sizes are in the selection record.
2. **STOP condition 4 has no numeric criterion.** Item 8 says "the data convention cannot be reproduced for real strain", and neither the frozen text nor `scripts/phase5_check_convention.py` gives a numeric criterion for it; the script is a shape and finiteness gate. The per-band whitened variances it prints are descriptive and are reported in 14.11, not tested. No tolerance is introduced after seeing them.
3. **Reading, recorded before any score.** Real strain passes through the simulator's whitening route unchanged (item 5), so the convention was reproduced and STOP 4 is not triggered.
4. **For information.** The R0 variances above 1 in the lowest and highest bands come from Tukey-window leakage in the simulator's own route: the steep low-frequency PSD wall, and narrow lines at high frequency. This is the same route that produced the 4c and 4d data.

### 14.11 Phase 5 results (measured)

<!-- BEGIN GENERATED: phase5 results -->

Generated by `scripts/summarise_phase5.py` from `docs/results/phase5/summary.json` (code 450e7da).

**Confirmatory tests** (alpha = 0.0125):

- E1: k/n = 496/1000 = 0.496 against 0.05 (less), p = 1; reject H0: False.
- E2: k/n = 367/367 = 1 against 0.5 (greater), p = 3.33e-111; reject H0: True.
- E3: k/n = 981/1000 = 0.981 against 0.5 (greater), p = 6.59e-262; reject H0: True.
- E4: 367 flagged rows (n effective 367), median u = -0.117, W = 1.95e+04, p = 1.25e-12; reject H0: True.

**Per arm** (descriptive):

| Arm | n | TPR S_A | TPR S_B | TPR S_C | M1 retained | M_c max P-P dev. | median abs bias M_c | M2 gated rows |
|---|---|---|---|---|---|---|---|---|
| R0 | 1000 | 0.006 | 0.005 | 0.008 | 0.989 | 0.0314 | 0.656 | 6 |
| R1 | 1000 | 0.466 | 0.448 | 0.008 | 0.504 | 0.0356 | 0.661 | 466 |
| R2-blip | 367 | 1 | 0.589 | 0 | 0 | 0.272 | 2.37 | 367 |
| R2-scatter | 1000 | 0.865 | 0.981 | 0.002 | 0.016 | 0.294 | 1.29 | 865 |

Selected blocks: 184. Counts per exclusion rule and all other outputs are in `summary.json`.

Everything except E1 to E4 is descriptive.

<!-- END GENERATED: phase5 results -->

**Per-band whitened variance per arm** (median over rows, from `docs/results/phase5/check.json`, printed by `scripts/describe_phase5_convention.py`; descriptive, not tested (06a completion note)):

| Arm | Detector | 20–30 Hz | 30–45 Hz | 45–67 Hz | 67–101 Hz | 101–152 Hz | 152–228 Hz | 228–341 Hz | 341–512 Hz |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 0 | 1.206 | 1.057 | 1.035 | 1.048 | 1.030 | 1.011 | 1.018 | 1.173 |
| R0 | 1 | 1.295 | 1.171 | 1.097 | 1.057 | 1.042 | 1.014 | 1.038 | 1.026 |
| R1 | 0 | 0.897 | 1.071 | 1.079 | 1.005 | 1.080 | 1.096 | 1.057 | 1.015 |
| R1 | 1 | 1.172 | 1.192 | 1.182 | 1.106 | 1.050 | 1.051 | 1.014 | 1.153 |
| R2-blip | 0 | 0.909 | 1.209 | 1.343 | 1.339 | 1.402 | 1.319 | 1.185 | 1.100 |
| R2-blip | 1 | 1.174 | 1.179 | 1.171 | 1.132 | 1.060 | 1.046 | 1.010 | 1.248 |
| R2-scatter | 0 | 7.075 | 7.667 | 1.332 | 1.077 | 1.115 | 1.122 | 1.064 | 1.033 |
| R2-scatter | 1 | 1.327 | 1.279 | 1.251 | 1.093 | 1.041 | 1.061 | 1.017 | 1.120 |

**Note (2026-12-12, written after the results were seen).** `scripts/summarise_phase5.py` gained a `--from-summary` render path after the results were seen. It renders `summary.json` and changes no analysis.

### 14.11.1 Reading

Every number is rendered from `docs/results/phase5/summary.json` (key in brackets). Bias is the median over rows of |posterior median − truth| / posterior std of M_c, where the std is that of the same posterior's 1,000 samples: ungated, gated or oracle, as labelled. It is computed by `posterior_metrics` in `scripts/summarise_phase5.py` as `z = np.abs(med - truth) / std`, with `std` from `_posterior` in `scripts/phase5_run.py` as `samples.std(axis=0)`. E4's u is scaled by the ungated posterior std (`e4_u`). There is no clean partner in Phase 5, so this is not the clean-posterior std used in Phase 4.

- **(a) Tests.** E1 is not rejected (`tests.E1.reject_h0`; rate 0.496, p = 1). E2, E3 and E4 are rejected (`tests.E2/E3/E4.reject_h0`; p = 3.33e-111, 6.59e-262, 1.25e-12). STOP 3 and the A10 cost check fired in earlier selection runs and led to amendment A20, made before any score existed; no STOP condition fired in the final run.
- **(b) Flag rates.**
  - The M1 retained fraction is 0.989 on R0 and 0.504 on R1 (`arms.R0/R1.m1_retained_fraction`).
  - On R1, S_A flags 0.466, S_B 0.448 and S_C 0.008 of the rows (`arms.R1.tpr_S_A/S_B/S_C`).
- **(c) Discrimination.**
  - The flag rate is 1 for S_A on R2-blip and 0.981 for S_B on R2-scatter (`arms.R2-blip.tpr_S_A`, `arms.R2-scatter.tpr_S_B`), but the R1 flag rate is also high (item b).
  - The discrimination measure is the unpaired AUC against R1: 0.731 for S_A on blips and 0.716 for S_B on scatter (`arms.*.auc_unpaired_vs_R1`).
- **(d) Estimator on R1 against R0.** The ungated M_c bias is 0.661 against 0.656, and the M_c max P-P deviation is 0.0356 against 0.0314 (`arms.R1/R0.ungated`).
- **(e) Bias with real glitches.**
  - The ungated M_c bias is 2.37 on R2-blip and 1.29 on R2-scatter, against 0.661 on R1 (`arms.*.ungated.median_abs_bias.chirp_mass`).
  - On R2-blip it rises with the Omicron-snr stratum: 1.88 (n = 230), 4.08 (n = 128) and 6.71 (n = 9) (`arms.R2-blip.strata`).
- **(f) M2 on R2-blip.**
  - On the gated rows, the gated M_c bias is 0.861, between ungated 2.37 and oracle 0.603.
  - The M_c max P-P deviation is 0.0956, between 0.272 and 0.0253 (`arms.R2-blip.m2`, `arms.R2-blip.oracle`).
  - E4's u is scaled by the ungated posterior std (14.10 item 7).
- **(g) M2 on R2-scatter.** On the 865 gated rows the M_c bias changes from 1.43 to 1.23, a smaller improvement than on R2-blip (`arms.R2-scatter.m2`). On the 466 gated R1 rows the M_c bias goes from 0.696 to 0.680 (no uncertainty was computed) (`arms.R1.m2`).
- **(h) Limitations.**
  - R2-blip n is below the pre-registered 1,000 because of amendment A20 (a 150-block Blip set; the catalogue upper bound is 367), made after eligibility counts were seen and before any score existed (`arms.R2-blip.n`).
  - The injections use the detector response at the reference time (amendment 1).
  - The top R2-blip stratum is small (n = 9).
  - The R0 variances above 1 at the band edges are window leakage (06a completion note).

A post hoc breakdown by data stretch, which is not pre-registered, is in 14.11.2.

### 14.11.2 Post hoc breakdown by data stretch (not pre-registered)

**Note (2026-12-12, written after the Phase 5 results were seen).** This section is produced by `scripts/phase5_post_hoc.py`. `docs/results/phase5/post_hoc.json` was produced by `notebooks/07_phase5_post_hoc.ipynb` at commit 7b7d399 on the 06b outputs, and the tables and reading below are rendered from it by `--render`. It is descriptive and not pre-registered. It changes no frozen item, no pre-registered result, and neither `summary.json` nor its analysis.
- **(a) Cutoffs chosen after the results.** The status cutoffs (clean below 0.1, bad above 0.9, at least 4 R1 windows per bin) and the edge cutoff (`s_a_start` < 0.3 s) were chosen after seeing the results.
- **(b) The R1 columns are circular.** A bin's status comes from the detector's own R1 S_A flags. Only the R2 columns are a comparison.
- **(c) Bins approximate the blocks.** Bins are floor(target_gps / 4096), an approximation of the A20 blocks. R0 has no GPS time.
- **(d) Groups are not matched.** The status groups are not matched on glitch strength or SNR, so bias differences between statuses are confounded by composition.
- **(e) Verdicts unchanged.** The cause of the bad stretches is not identified. The pre-registered verdicts are unchanged, and E1 stays failed.
- **Detector index.** `s_a_detector` is the row index of the datum. Datums are stacked in the release's detector order: `load_release` in `straingauge/evaluate/release.py` sets `dets = tuple(cfg["detectors"])`, which is `['H1', 'L1']` in the weights' training config. `straingauge.robustness.detect.s_a` returns `np.unravel_index(...)` over those rows as `"detector"`. So index 0 is H1 and index 1 is L1.
- **Gated posteriors.** These exist only for S_A-flagged rows, because M2 gates S_A flags. The gated median is "—" for a group with no gated row.

<!-- BEGIN GENERATED: phase5 post hoc -->

Generated by `scripts/phase5_post_hoc.py --render` from `docs/results/phase5/post_hoc.json`.

Bins by status (R1 bins): clean 59, mixed 22, bad 58, R1_n<4 34.

Permutation check of the per-bin R1 S_A flag rates: 139 bins, 920 rows, observed variance 0.221; none of 2000 shuffles reached the observed value.

| Arm | Status | n | S_A flag rate | S_B flag rate | edge share (all) | edge share (S_A flagged) | M_c bias ungated | M_c bias gated (n gated) |
|---|---|---|---|---|---|---|---|---|
| R0 | all | 1000 | 0.006 | 0.005 | 0.065 | 0 | 0.656 | 1.25 (6) |
| R0 | no_gps | 1000 | 0.006 | 0.005 | 0.065 | 0 | 0.656 | 1.25 (6) |
| R1 | all | 1000 | 0.466 | 0.448 | 0.31 | 0.622 | 0.661 | 0.68 (466) |
| R1 | clean | 397 | 0 | 0.0479 | 0.0277 | — | 0.621 | — (0) |
| R1 | mixed | 157 | 0.312 | 0.115 | 0.0764 | 0.122 | 0.6 | 0.63 (49) |
| R1 | bad | 366 | 1 | 0.986 | 0.702 | 0.702 | 0.74 | 0.728 (366) |
| R1 | R1_n<4 | 80 | 0.637 | 0.625 | 0.375 | 0.529 | 0.589 | 0.447 (51) |
| R2-blip | all | 367 | 1 | 0.589 | 0.267 | 0.267 | 2.37 | 0.861 (367) |
| R2-blip | clean | 127 | 1 | 0.244 | 0 | 0 | 3.16 | 0.572 (127) |
| R2-blip | mixed | 44 | 1 | 0.295 | 0 | 0 | 2.07 | 0.474 (44) |
| R2-blip | bad | 128 | 1 | 0.977 | 0.609 | 0.609 | 1.93 | 1.55 (128) |
| R2-blip | R1_n<4 | 60 | 1 | 0.7 | 0.333 | 0.333 | 2.82 | 0.926 (60) |
| R2-blip | no_R1 | 8 | 1 | 0.625 | 0 | 0 | 1.59 | 0.949 (8) |
| R2-scatter | all | 1000 | 0.865 | 0.981 | 0.135 | 0.155 | 1.29 | 1.23 (865) |
| R2-scatter | clean | 253 | 0.739 | 0.964 | 0.00791 | 0.0107 | 1.05 | 1.03 (187) |
| R2-scatter | mixed | 112 | 0.83 | 0.982 | 0.0268 | 0.0215 | 1.02 | 0.883 (93) |
| R2-scatter | bad | 102 | 1 | 1 | 0.686 | 0.686 | 1.38 | 1.35 (102) |
| R2-scatter | R1_n<4 | 245 | 0.833 | 0.967 | 0.184 | 0.221 | 1.06 | 1.14 (204) |
| R2-scatter | no_R1 | 288 | 0.969 | 1 | 0.0521 | 0.0538 | 2.35 | 1.75 (279) |

S_A argmax detector (index 0 = H1, 1 = L1), all rows / S_A-flagged rows:

- R0: H1 582, L1 418 / H1 0, L1 6
- R1: H1 340, L1 660 / H1 87, L1 379
- R2-blip: H1 248, L1 119 / H1 248, L1 119
- R2-scatter: H1 790, L1 210 / H1 684, L1 181

**Reading** (generated from `post_hoc.json`; keys in brackets; status labels as defined above).

- **(f) Stretch structure.** The R1 bins are clean 59, mixed 22 and bad 58, with 34 bins having fewer than 4 R1 windows (`bins_by_status`). Across 139 bins, the per-bin R1 S_A flag rates have variance 0.221; none of 2000 shuffles reached the observed value (`permutation.n_bins`, `observed_variance`, `n_shuffles`, `p`). The variance is `np.var` with its default ddof 0 (`permutation` in `scripts/phase5_post_hoc.py`).
- **(g) Detector on clean stretches.** On clean stretches the S_A and S_B flag rates are 1 and 0.244 on R2-blip (n = 127), and 0.739 and 0.964 on R2-scatter (n = 253) (`arms.R2-blip.clean`, `arms.R2-scatter.clean`). On R1 clean they are 0 and 0.0479 (n = 397; `arms.R1.clean`). The R1 S_A rate is circular, because status is defined by R1 S_A, and the R1 S_B rate is only partly independent of it.
- **(h) Start-of-window peak.** The share of windows with the S_A peak in the first 0.3 s is, bad against clean, 0.702 against 0.0277 on R1, 0.609 against 0 on R2-blip and 0.686 against 0.00791 on R2-scatter. The simulated baseline is 0.065 on R0 (`arms.*.{bad,clean}.edge_share_all`, `arms.R0.all.edge_share_all`).
- **(i) Detector index.** The S_A-flagged rows peak in R1 at H1 87, L1 379, in R2-blip at H1 248, L1 119 and in R2-scatter at H1 684, L1 181 (`s_a_detector.*.S_A_flagged`).
- **(j) Estimator by stretch.** The M_c bias medians are: R1 clean 0.621 ungated / — gated (n_gated 0), bad 0.74 / 0.728 (n_gated 366); R2-blip clean 3.16 ungated / 0.572 gated (n_gated 127), bad 1.93 / 1.55 (n_gated 128); R2-scatter clean 1.05 ungated / 1.03 gated (n_gated 187), bad 1.38 / 1.35 (n_gated 102) (`arms.*.{clean,bad}.mc_bias_median_ungated`, `mc_bias_median_gated`, `n_gated`). A gated value of — means the group has no S_A-flagged row (n_gated = 0).
- **(k) Not concluded.**
  - The cause of the bad stretches is not identified.
  - It is not determined whether those stretches are noisy or are mishandled by the pipeline.
  - The status groups are not matched on glitch strength or SNR. R2-scatter no_R1 has ungated M_c bias 2.35 (n = 288), against 1.05 (clean), 1.02 (mixed), 1.38 (bad), 1.06 (R1_n<4) in the other scatter groups. This is a composition effect that this table cannot separate.
  - The clean-stretch R2 groups have n = 127 (R2-blip) and 253 (R2-scatter).
  - The pre-registered verdicts are unchanged, and E1 stays failed.

<!-- END GENERATED: phase5 post hoc -->

### 14.12 Phase 6 pre-registration (FROZEN 2026-12-14)

**Status: FROZEN on 2026-12-14.** The text of items (a) to (i) must not be edited. Later changes go in dated amendments after this section, each recorded before the scores it concerns exist. The Phase 5 frozen items (14.10 items 0 to 9, amendments A1 to A20) and all Phase 5 results are unchanged.

Correction (2026-12-14, before the section was tagged and before any O3b data was opened or any (h) analysis computed): (h) item 6 now defines C4, which was undefined in the first commit (5126f5a). No other text changed.

**Source availability (2026-12-14, metadata only; no data file opened).**
- **Gravity Spy:** the file list of Zenodo record 5649212 (v1.0.0, DOI 10.5281/zenodo.5649212) includes `H1_O3b.csv` (111,575,139 bytes) and `L1_O3b.csv` (216,062,292 bytes).
- **GWOSC:** the public run list has run O3b (GPS 1256655618 to 1269363618; H1, L1, V1) with dataset `O3b_4KHZ_R1` (4 kHz sampling, 4,096 s files).

**(a) Purpose.**
1. Confirmatory replication on O3b of the Phase 5 findings, by the tests F1 to F5 in (e).
2. Post hoc analyses of the existing O3a outputs, declared in (h) before any of them is computed.

**(b) Frozen inputs.** Identified by sha256:
- Stage A weights, `e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9`.
- `docs/results/phase4d/thresholds.json`, `7ab1818eb611c6f303a5260ff852dc82400bf636c28114d9339be1dc0d81e2cd`.
- `docs/results/phase4c/selection.json`, `fc4a6801a8fbdbc6468b64dbc9d4201cd9bc90c59a9d9f366c64447529bbed33`. Phase 6 uses the same 1,000 injection parameter sets as Phase 5.
- Flag rule: a score flags a row when score > threshold.
- The other inputs of 14.10 item 1 are also unchanged: `constants.json`, the A2 profile residual, the code at tag `phase4d-complete`, the GW190521 reference PSD, and every threshold, window, score and mitigation definition. The base seed is the only exception (see (c)).

**(c) Data and arms.**
- **Strain:** GWOSC O3b open strain at 4,096 Hz, H1 and L1 (CC BY 4.0, cited as GWOSC and the LVK).
- **Glitch catalogue:** the Gravity Spy O3b classifications, Zenodo record 5649212, files `H1_O3b.csv` and `L1_O3b.csv`.
- **Arms:**
  - R1 (glitch-free);
  - R2-blip and R2-scatter, with glitches in H1.
- **Construction:** the arms are built with the Phase 5 selection code and rules, unchanged. This includes:
  - A20: a Blip set of 150 blocks; a scatter set built until it holds at least 1,100 post-exclusion rows, capped at 60 blocks; a union cost cap of 220 blocks;
  - A7 isolation;
  - the data-quality and event exclusions.
- **Seed:** the new base seed is 20261801. It replaces 20261701 wherever 14.10 and its amendments use the base seed.
- **Size:** the target is n = 1,000 per arm. R2-blip may hold fewer rows under A20, assigned by A12.

**(d) Stretch status.** Frozen from 14.11.2:
- **Bin:** floor(target_gps / 4096).
- **Status:** a bin's status comes from its R1 S_A flag rate, over bins with at least 4 R1 windows: clean if the rate is below 0.1, bad if above 0.9, otherwise mixed.
- **R2 rows:** an R2 row takes the status of its bin. An R2 row whose bin has fewer than 4 R1 windows, or no R1 window, is not in a clean bin.

**(e) Confirmatory tests.** α = 0.05/5 = 0.01 for each test.
- **F1:** the M1 flag rate (S_A or S_B) on O3b R1 is above 0.05. One-sided exact binomial test, with n = all R1 rows.
- **F2:** the variance of the per-bin R1 S_A flag rates exceeds a permutation null.
  - Bins: those with at least 4 R1 windows. Variance: `np.var` with ddof 0.
  - Null: 2,000 shuffles of the flags across those rows, with `numpy.random.default_rng(20261802)`.
  - p = (1 + number of shuffles ≥ observed) / 2001.
- **F3:** the S_A flag rate on R2-blip windows in clean bins is above 0.5. One-sided exact binomial test.
- **F4:** the S_B flag rate on R2-scatter windows in clean bins is above 0.5. One-sided exact binomial test.
- **F5:** M2 gating reduces bias on blips, as in Phase 5 E4.
  - Rows: the S_A-flagged R2-blip rows. For each row, u_i = (|gated median − truth| − |ungated median − truth|) / ungated std, for M_c.
  - Test: one-sided Wilcoxon signed-rank test that the median of u is below 0 (`zero_method="wilcox"`, as in E4).
  - At least 100 flagged rows are required; with fewer, F5 is reported as not tested.

**(f) STOP and minimum rules.**
- STOP if any arm has fewer than 300 eligible rows.
- STOP if the union exceeds 220 blocks, or the scatter set does not reach 1,100 rows within 60 blocks. No further amendment to the selection is allowed in Phase 6.
- F3 and F4 each need at least 50 rows in clean bins. With fewer, the test is reported as "underpowered, not tested".
- STOP if any score is looked at before the Phase 6 analysis code is committed.
- Phase 5 STOP 4 (data convention) applies as read in the 06a completion note.

**(g) Reporting.**
- All five results are reported, whatever their outcome.
- A failed F-test is a finding, not a reason to change any rule.
- Descriptive extras are labelled descriptive: per-bin tables, edge share, the detector-index split and bias by status.

**(h) Post hoc analyses of the existing O3a outputs.** These are labelled post hoc and written to `docs/results/phase6/posthoc_o3a.json`.
1. Wilson 95% intervals for every flag rate.
2. Bootstrap 95% intervals (10,000 resamples, `numpy.random.default_rng(20261803)`) for every median bias and for the M2 changes.
3. The paired M2 effect: gated against ungated bias on the same gated rows.
4. The median bias for all five parameters, ungated and gated.
5. ROC curves of clean R1 against each glitch arm, overall and in clean bins.
6. The sensitivity of the stretch-status finding of 14.11.2 (claim C4 in paper/claims.md: false alarms cluster in particular stretches of data, and on clean stretches the detector separates glitches from clean noise) to the status cutoffs 0.05/0.95 and 0.2/0.8, and to bin sizes of 2,048 and 8,192 s.

**(i) Disclosure.**
- This section was written after the Phase 5 results were seen.
- The O3b data have not been looked at: the check above read the record and run metadata only, and no O3b strain or catalogue file was opened.
- Any later change goes in a dated amendment, recorded before the relevant scores exist.

### 14.12 Phase 6 implementation notes

These notes follow the frozen items (a) to (i) and do not edit them.

**Clarifications (2026-12-14, decided by the author before any code was committed, before any O3b data was opened, and before any (h) analysis was computed).** These four points of 14.12 could be read more than one way. The author decided them on request:
1. **R0.** R0 is built and scored as in Phase 5 (simulated noise, seeded from base seed 20261801). It is a descriptive pipeline check only and is not used by F1 to F5. The score guard still requires 300 rows in every arm, R0 included.
2. **ROC curves, (h) item 5.** There is one curve per score (S_A, S_B, S_C) per glitch arm, in two settings:
   - overall: the negatives are all R1 rows and the positives are all of the arm's rows;
   - in clean bins: the negatives are the R1 rows in clean bins and the positives are the arm's rows in clean bins.

   The clean-bin S_A curves are labelled circular, because status is defined by the R1 S_A flags. The AUC is reported for every curve.
3. **Sensitivity, (h) item 6.** The full grid: the status cutoffs 0.1/0.9, 0.05/0.95 and 0.2/0.8 crossed with bin sizes of 4,096, 2,048 and 8,192 s, giving 9 cells.
   - Every cell uses the 14.11.2 permutation settings: 2,000 shuffles, `numpy.random.default_rng(0)`.
   - Guard: the baseline cell (0.1/0.9, 4,096 s) must reproduce `docs/results/phase5/post_hoc.json` exactly, otherwise the script raises.
4. **Scope of "every", (h) items 1 and 2.**
   - Groups: each arm overall, and each status group of 14.11.2.
   - Flag rates: S_A, S_B, S_C and M1.
   - Median biases: all five parameters, ungated, gated and, for R2-blip, oracle.
   - Bootstrap: rows are resampled within each group. Groups with fewer than 10 rows are skipped and listed in the output.

**Implementation (2026-12-14; code, tests and notebooks only; no data downloaded, no Kaggle run, no score computed).** No O3b data had been opened when this code was committed: no O3b strain file and no O3b catalogue file.
- **Run configuration.** `src/straingauge/real/config.py` defines the run configuration.
  - `configs/phase6_o3b.yaml` sets the GWOSC dataset `O3b_4KHZ_R1`, GPS 1256655618 to 1269363618, the Gravity Spy files `H1_O3b.csv` and `L1_O3b.csv` (Zenodo 5649212), base seed 20261801 and output `phase6/`.
  - `configs/phase5_o3a.yaml` loads to exactly the Phase 5 values.
  - Selection rules, caps and STOP thresholds are not configurable and stay in `straingauge.real.select`.
- **Seed and files as arguments.** The base seed and the catalogue files are optional arguments whose defaults are the Phase 5 values:
  - `select.permute`, `select.draw_r1` and `select.select_rows`;
  - `datum.r0_noise` and `datum.r0_datum`;
  - `scripts/phase5_run.py`: `flow_seed`, the select and diagnose stages, and `Env`;
  - `scripts/phase5_fetch.py`: the catalogue, event and DQ stages.

  `scripts/phase5_run.py` and `scripts/phase5_fetch.py` take `--config`. Without it, they behave exactly as in Phase 5, and `tests/test_real_config.py` checks this. With it, the selection record also stores the run configuration. `phase5_fetch.py verify` checks the dataset's GPS span from GWOSC metadata only.
- **STOP rules.** The STOP rules of 14.12 (f) are the existing Phase 5 ones: N_MIN 300 per arm, the 220-block union cap, and the scatter set reaching 1,100 rows within 60 blocks. As in Phase 5, `selection/record.json`, with its funnel, is written before a STOP is raised.
- **`scripts/phase6_analyse.py`.** Computes F1 to F5 and the (g) extras. It reuses the Phase 5 status, permutation and descriptive functions and E4's `e4_u`. It writes `docs/results/phase6/summary_o3b.json` with the input hashes and the code commit. `--render` writes `blueprint_block_o3b.md` for a future 14.13.
- **`scripts/phase6_posthoc_o3a.py`.** Computes the (h) analyses and writes `docs/results/phase6/posthoc_o3a.json`.
- **Tests.** `tests/test_phase6.py` and `tests/test_real_config.py` use synthetic fixtures only.
- **Notebooks.** `notebooks/08a_phase6_prepare.ipynb`, `08b_phase6_score.ipynb` and `09_phase6_posthoc_o3a.ipynb`. 08b refuses a pinned commit that lacks `scripts/phase6_analyse.py` or does not descend from tag `phase6-prereg`.

**Verify-stage fix and notebook exit codes (2026-12-14).** These changes were made after commit a62330b (tag `phase6-code`) and before any O3b data was opened. The analysis code is unchanged.
- **The failure.** Notebook 08a stopped in the metadata check. `phase5_fetch.py verify` had passed the dataset name `O3b_4KHZ_R1` to `gwosc.datasets.run_segment`, and GWOSC answered 404 "Run 'O3b_4KHZ_R1' not found": the name is a dataset of run O3b, not a run.
- **The fix.** `verify` now reads the run's metadata with `gwosc.api.v2.fetch_run` under the run name (the config's existing `run` key: O3a or O3b). It checks the run's GPS span against the config, then reads the run's dataset list from its `datasets_url`. It stops (STOP 7) unless the configured dataset is listed with the same span. It reads metadata only, never a strain or catalogue file. Run against live GWOSC on 2026-12-14, both configurations passed: O3a and `O3a_4KHZ_R1` span 1238166018 to 1253977218, and O3b and `O3b_4KHZ_R1` span 1256655618 to 1269363618.
- **Notebooks.** In 08a, 08b and 09, every shell step now runs through `subprocess.run(..., check=True)`, so a non-zero exit code stops the notebook. The one exception is the first `select` in 08a: its diagnostics are printed first, and the cell then fails on its exit code. Notebook 09 had already run; only this change was made to it, and it was not rerun.
- **Unchanged.** `scripts/phase6_analyse.py`, `scripts/phase6_posthoc_o3a.py`, and the selection, datum, score and STOP code.

**Notebook path fix and pre-flight check (2026-12-14).** These changes were made after the second run of 08a (REF 74b8c69) failed at the build stage. No score had been computed. The analysis code is unchanged; only the notebooks changed.
- **The run.** The run had completed the verify, catalogue, event, DQ, select and NaN-scan stages with no STOP. It selected 156 blocks (150 Blip, 6 scatter), with arm sizes R2-blip 460, R2-scatter 1,000, R1 1,000 and R0 1,000.
- **The failure.** The build then raised `FileNotFoundError` for `phase2.yaml` in the attached bank dataset. 06a had passed the identical path, `{BANK}/phase2.yaml`, so the attached dataset did not hold the file where 06a had found it.
- **The fix.** 08a and 08b now pass the frozen `configs/phase2.yaml` of the cloned repository as the simulator config. Its sha256 is `25ca3290…7cc0`, the value in `thresholds.json` `inputs_sha256`, and it is identical to the bank copy 06a used. The other sources are as in 06a:
  - the bank dataset for `--bank` and the reference PSD (sha256 `b7db9add…5255`);
  - the weights dataset for `--weights`;
  - the repository for `--selection` and `--constants`, now passed explicitly.
- **Pre-flight cell.** Each notebook runs a new pre-flight cell before any download, copy, build or score:
  - it prints `/kaggle/input` to depth 3;
  - it fails, naming each problem, if any input path is missing or if the weights, simulator config, reference PSD, `constants.json`, `selection.json` or `thresholds.json` does not match its frozen sha256.

**Network retries (2026-12-14).** Added after run 4 of 08a (REF 4147f16) failed in the NaN scan on a GWOSC read timeout. On the 9th block, the H1 read for [1256828928, 1256833024) failed with "The read operation timed out". Run 2 had completed the same scan. No score had been computed. There is no change to data selection or analysis.
- **What is retried.** Every single network request in `scripts/phase5_fetch.py`:
  - each strain read (one block and one detector), in the NaN scan and in the build stage's `fetch_block`;
  - each catalogue file;
  - the event, DQ and metadata queries.
- **How.** Up to 6 attempts, waiting 30, 60, 120, 240 and 300 s between them. Only timeouts, connection errors, HTTP 429 or 5xx, and gwpy's "failed to get data from any source" are retried; any other error is raised at once. Each retry is logged with the request, the attempt number and the error. After the last attempt the error is raised as before.
- **Same data.** A retry repeats the identical request (same detector, GPS span and 4096 Hz sample rate). The request timeout is 120 s, passed to gwpy through its documented `timeout` argument. A catalogue file is written only once it has downloaded completely.
- **Unchanged.** The selection, datum, score, STOP and analysis code.

### Amendment B1 (2026-12-14, recorded after 08a and before any Phase 6 score exists)

**Observation.** Notebook 08a (REF 8246d12) completed with no STOP:
- 156 blocks; arms R2-blip 460, R2-scatter 1,000, R1 1,000, R0 1,000; all datums finite.
- The check stage reports a descriptive median whitened variance per band. On the R2-scatter arm, the L1 top band (detector index 1, band 7 of 8, 341.38 to 512 Hz) has median 1113.76; Phase 5 had 1.120.
- Every other band of every arm lies between about 0.77 and 2.2. The exception is the expected H1 low-band scatter excess (19.8 and 11.4).
- No score existed when this amendment was recorded.

**Descriptive analyses added.** These are not tests. They are reported next to F4 in `summary_o3b.json` under `amendment_B1`, computed by `scripts/phase6_analyse.py`. The band variance comes from the check stage's own `check_datum` (`scripts/phase5_check_convention.py`), reused unchanged, on the frequency grid of the frozen `configs/phase2.yaml`.
- (a) **Variance.** For every row of every arm: the whitened variance of the L1 top band. Reported as its median and the fraction of rows above 10, per arm, and per 4,096 s block for R2-scatter.
- (b) **S_B flag rate.** L1-line rows are rows whose L1 top-band variance exceeds 10; this threshold is fixed now, before any score. The S_B flag rate is reported on R2-scatter and on R1 separately for L1-line rows and for other rows, over all rows and in clean bins, with n and Wilson 95% intervals.
- (c) **Dominant detector or band.** The score outputs do not record which detector or band dominates S_B: the score stage drops S_B's per-band ratios. That split is therefore reported as not recorded.
- (d) **Scope.** F4 is reported exactly as frozen. B1 only describes whether an S_B flag on the scatter arm coincides with the L1 line.

F1 to F5, the status rule, the thresholds, the selection and every frozen item are unchanged.

### 14.13 Phase 6 results (measured)

<!-- BEGIN GENERATED: phase6 o3b results -->

Generated by `scripts/phase6_analyse.py --render` from `docs/results/phase6/summary_o3b.json` (code 037f707).

**Confirmatory tests** (BLUEPRINT 14.12 (e); alpha = 0.01 each):

- F1 (M1 flag rate, all R1): k/n = 695/1000 = 0.695 against 0.05 (greater), p = below 1e-300 (floating-point underflow); reject H0: True.
- F2 (per-bin R1 S_A flag-rate variance): 125 bins, 932 rows, observed variance 0.199; none of 2000 shuffles reached the observed value; p = 1/2001; reject H0: True.
- F3 (S_A flag rate, R2-blip in clean bins): k/n = 148/148 = 1 against 0.5 (greater), p = 2.8e-45; reject H0: True.
- F4 (S_B flag rate, R2-scatter in clean bins): underpowered, not tested (n = 0 < 50).
- F5 (M2 on S_A-flagged R2-blip): 458 flagged rows (n effective 458), median u = -0.0784, W = 3.84e+04, p = 2.69e-07; reject H0: True.

**Amendment B1** (descriptive, not a test; F4 above is as frozen). L1 top band 341 to 512 Hz (band 7); L1-line rows have variance > 10.

- R0: median L1 top-band variance 1.03, fraction > 10 0 (n = 1000).
- R1: median L1 top-band variance 1.26, fraction > 10 0.225 (n = 1000).
- R2-blip: median L1 top-band variance 1.25, fraction > 10 0.222 (n = 460).
- R2-scatter: median L1 top-band variance 1.11e+03, fraction > 10 0.507 (n = 1000).
- S_B flag rate, R2-scatter, all: L1_line 507/507 = 1 [0.992, 1]; other 488/493 = 0.99 [0.976, 0.996].
- S_B flag rate, R2-scatter, clean: L1_line 0/0 = — [—, —]; other 0/0 = — [—, —].
- S_B flag rate, R1, all: L1_line 225/225 = 1 [0.983, 1]; other 415/775 = 0.535 [0.5, 0.57].
- S_B flag rate, R1, clean: L1_line 0/0 = — [—, —]; other 139/361 = 0.385 [0.336, 0.436].
- S_B dominant detector or band: not recorded: the score stage drops S_B's per-band ratios (band_ratios), so which detector or band dominates S_B is not in the score outputs.

**Descriptive** (14.12 (g); not tests). Bins by status (R1 bins): clean 49, mixed 33, bad 43, R1_n<4 28.

| Arm | Status | n | S_A flag rate | S_B flag rate | edge share (all) | M_c bias ungated | M_c bias gated (n gated) |
|---|---|---|---|---|---|---|---|
| R0 | all | 1000 | 0.011 | 0.004 | 0.056 | 0.599 | 0.45 (11) |
| R0 | no_gps | 1000 | 0.011 | 0.004 | 0.056 | 0.599 | 0.45 (11) |
| R1 | all | 1000 | 0.42 | 0.64 | 0.259 | 0.709 | 0.777 (420) |
| R1 | clean | 361 | 0.00554 | 0.385 | 0.0471 | 0.595 | 1 (2) |
| R1 | mixed | 251 | 0.287 | 0.729 | 0.0996 | 0.71 | 0.687 (72) |
| R1 | bad | 320 | 0.997 | 0.891 | 0.622 | 0.851 | 0.797 (319) |
| R1 | R1_n<4 | 68 | 0.397 | 0.485 | 0.265 | 0.668 | 0.775 (27) |
| R2-blip | all | 460 | 0.996 | 0.704 | 0.141 | 2.1 | 0.789 (458) |
| R2-blip | clean | 148 | 1 | 0.48 | 0 | 2.1 | 0.558 (148) |
| R2-blip | mixed | 119 | 0.983 | 0.807 | 0.0084 | 2.32 | 0.625 (117) |
| R2-blip | bad | 126 | 1 | 0.921 | 0.413 | 2.08 | 1.59 (126) |
| R2-blip | R1_n<4 | 67 | 1 | 0.612 | 0.179 | 1.61 | 0.846 (67) |
| R2-scatter | all | 1000 | 0.935 | 0.995 | 0.509 | 1.55 | 1.54 (935) |
| R2-scatter | R1_n<4 | 493 | 0.868 | 0.99 | 0.0771 | 1.32 | 1.32 (428) |
| R2-scatter | no_R1 | 507 | 1 | 1 | 0.929 | 1.8 | 1.75 (507) |

S_A argmax detector (index 0 = H1, 1 = L1), all rows / S_A-flagged rows:

- R0: H1 581, L1 419 / H1 5, L1 6
- R1: H1 81, L1 919 / H1 39, L1 381
- R2-blip: H1 348, L1 112 / H1 347, L1 111
- R2-scatter: H1 442, L1 558 / H1 416, L1 519

R0 is a descriptive pipeline check only; it is not used by F1 to F5.

<!-- END GENERATED: phase6 o3b results -->

**Reading (2026-12-15, written after the results)**

F1, F2, F3 and F5 reject H0 at alpha = 0.01. F4 is not tested under the frozen rule (fewer than 50 rows).

C1 replicates on O3b, with a higher M1 false-alarm rate than on O3a. Descriptively, in clean bins S_A rarely flags R1 while S_B flags a large share, so on O3b the false alarms in clean stretches come from S_B. This split is post hoc.

C2 replicates (F5).

For C4, the S_A half is now confirmatory: flags cluster by stretch (F2), and on clean stretches S_A flags the blips (F3). The S_B half rests on post hoc O3a analyses only. F4 is empty because the R2-scatter rows fall in 6 bins; three have no R1 window and three have one or two, below the 4 a status needs. This comes from the selection (rare scatter blocks, R1 windows spread over the run) and is not evidence about S_B. A future pre-registration should draw R1 windows inside the scatter blocks or classify at a coarser level. No amendment is made here.

Amendment B1: the L1 top-band line fills the three consecutive bins that have no R1 window, about half of the scatter arm, and S_B flags every row that has it. The line also appears in R1 and R2-blip rows, never in a clean R1 bin. Non-line scatter rows are flagged by S_B almost as often, but they are not in clean bins, so they have no clean baseline. Descriptive only.

docs/results/phase6/blueprint_block_o3b.md is the downloaded copy in a converted markdown style; the block in 14.13, rendered from summary_o3b.json, is the reference.

## 15. Risks and Mitigations

| Risk | Likelihood | Impact | Response |
|---|---|---|---|
| Normalisation or time-convention bug | High | High | Conventions in §6 enforced by unit tests against gwpy and PyCBC |
| Kaggle session timeouts | High | Medium | Exact-resume checkpointing |
| Training does not converge in budget | Medium | High | Stage A reduced parameter set; smaller flow; fewer frequency bins |
| Real events at prior edges | Medium | Medium | Select events by catalogue median values inside prior with margin |
| Gravity Spy labels noisy | Medium | Low | Confidence threshold ≥ 0.9; visual spot checks via Q-transform |
| Library installation problems on Kaggle | Medium | Medium | Pinned versions; install cell tested at start of each notebook |
| Scope creep (precession, more detectors) | Medium | Medium | Out-of-scope list in §4; only after Phase 5 |

## 16. Reproducibility Requirements

- All randomness seeded and recorded; configs stored as YAML and hashed into checkpoint metadata.
- `make test`, `make figures` and `make reproduce-<experiment>` targets.
- Pinned dependency versions in `pyproject.toml`.
- Each figure in the report is produced by one script in `scripts/figures/`.

## 17. References

- Abbott et al. (LVK), GWTC-3: Compact binary coalescences observed during the second part of the third observing run.
- Abbott et al. (LVK), Open data from the third observing run of LIGO, Virgo, KAGRA and GEO.
- Ashton et al., Bilby: a user-friendly Bayesian inference library for gravitational-wave astronomy.
- Cutler & Flanagan, Gravitational waves from merging compact binaries: how accurately can one extract the binary's parameters from the inspiral waveform?
- Dax et al., Real-time gravitational wave science with neural posterior estimation.
- Dax et al., Neural importance sampling for rapid and reliable gravitational-wave inference.
- Durkan et al., Neural spline flows.
- Glanzer et al., Data quality up to the third observing run of Advanced LIGO: Gravity Spy glitch classifications.
- Husa et al. and Khan et al., Frequency-domain gravitational waves from non-precessing black-hole binaries (IMRPhenomD, parts I and II).
- Lemos et al., Sampling-based accuracy testing of posterior estimators for general inference (TARP).
- Talts et al., Validating Bayesian inference algorithms with simulation-based calibration.
- Zevin et al., Gravity Spy: integrating Advanced LIGO detector characterization, machine learning, and citizen science.
