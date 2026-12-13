# Verification of Unconfirmed Related-Work Entries for the TMLR Study

**Study context:** Pre-registered test of an amortized neural posterior estimator (normalizing flow) for binary black hole gravitational-wave inference. A glitch/drift detector with thresholds calibrated on simulations is frozen and then tested on real LIGO O3a noise and Gravity Spy-labelled glitches (blips and scattered light). Main result: the detector does not transfer as a calibrated alarm to real noise.

**Scope:** Every row whose status is "ID MATCH, NEEDS CONFIRMATION" or "TITLE MATCH, NEEDS CONFIRMATION", excluding arXiv 2612.16172, 2606.27227 and 2408.06491 (already checked).

**Method:** Primary abstract page only (https://arxiv.org/abs/<id> or https://doi.org/<doi>). Abstract (and introduction when full text open). No secondary summaries. Decisions: confirm (yes/no/blank), review sentence accuracy (accurate/overstated/wrong), one-sentence description from abstract, closer than described (yes/no).

---

## Primary-Page Verification Table

| arXiv ID or DOI | record title (from the file) | confirm (yes/no/blank) | review sentence (accurate/overstated/wrong) | what it does (one sentence) | closer than described (yes/no) | URL opened |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| arXiv:2505.08089 | Assessment of normalizing flows for parameter estimation on time-frequency representations of gravitational-wave data | yes | accurate | Presents GP15, a residual-network + normalizing-flow model that maps BBH spectrograms to RGB images and estimates binary black hole parameters, tested on GWTC events. | no | https://arxiv.org/abs/2505.08089 |
| arXiv:2611.11922 | Deep-Learning-Assisted Bayesian Inference for Extreme-Mass-Ratio Inspirals | yes | accurate | Develops a neural-network-guided localization + PSO + MCMC pipeline for Bayesian inference of EMRI signals on simulated data. | no | https://arxiv.org/abs/2611.11922 |
| arXiv:2310.19645 | A gating-and-inpainting perspective on GW150914 ringdown overtone: understanding the data analysis systematics | yes | accurate | Revisits GW150914 ringdown overtone evidence via gating/inpainting and examines systematics (sampling rate, timestamps, PSD resolution) that affect Bayes factors. | no | https://arxiv.org/abs/2310.19645 |
| arXiv:2505.00657 | Joint inference for gravitational wave signals and glitches using a data-informed glitch model | yes | accurate | Trains a normalizing flow on Gravity Spy glitches to form an informative prior, then jointly infers signal + glitch parameters in Bilby to reduce bias. | yes — uses a flow trained on real glitches and jointly models signals/glitches on real data. | https://arxiv.org/abs/2505.00657 |
| arXiv:2501.18423 | DeepExtractor: Time-domain reconstruction of signals and glitches in gravitational wave data with deep learning | yes | accurate | Introduces a deep-learning framework that models Gaussian/stationary noise to reconstruct and subtract signals or glitches (validated on simulated glitches, BayesWave comparison, Gravity Spy data, and real GW events). | yes — reconstructs/subtracts glitches from real LIGO data after modeling detector noise. | https://arxiv.org/abs/2501.18423 |
| arXiv:2202.00344 | Impact of noise transients on low latency gravitational-wave event localisation | yes | accurate | Quantifies how blip, thunderstorm, and fast-scattering glitches bias low-latency sky localization of BBH/BNS/NSBH signals via injections into real glitch data. | no | https://arxiv.org/abs/2202.00344 |
| arXiv:2208.12338 | Identifying glitches near gravitational-wave signals from compact binary coalescences using the Q-transform | yes | accurate | Uses the Q-transform to flag excess power (glitches) near CBC signals against a Gaussian-noise null and validates on real O3 events that required mitigation. | no | https://arxiv.org/abs/2208.12338 |
| arXiv:2110.11731 | Does non-stationary noise in LIGO and Virgo affect the estimation of \(H_0\)? | yes | accurate | Injects BNS signals into non-stationary noise and measures bias (up to ~2.4 %) on luminosity distance / \(H_0\), concluding it is sub-dominant for current detectors. | no | https://arxiv.org/abs/2110.11731 |
| arXiv:2405.02197 | Possible Causes of False General Relativity Violations in Gravitational Wave Observations | yes | accurate | Compiles detector noise, calibration, model misspecification, overlaps, and population effects that can produce spurious GR-violation claims and estimates when each becomes important. | no | https://arxiv.org/abs/2405.02197 |
| arXiv:1906.02994 | Detecting Out-of-Distribution Inputs to Deep Generative Models Using Typicality | yes | accurate | Attributes higher OOD likelihoods to a typical-set / high-density mismatch and proposes an empirical-likelihood hypothesis test that detects OOD sets on several hard benchmarks. | yes — calibrates OOD rejection thresholds via validation-set bootstrap resampling for normalizing flows. | https://arxiv.org/abs/1906.02994 |
| arXiv:2402.10477 | Understanding Likelihood of Normalizing Flow and Image Complexity through the Lens of Out-of-Distribution Detection | yes | accurate | Hypothesizes that less-complex images concentrate in high-density latent regions (producing high NF likelihoods) and shows that treating complexity as a covariate mitigates the problem. | no | https://arxiv.org/abs/2402.10477 |
| arXiv:2106.12894 | InFlow: Robust outlier detection utilizing Normalizing Flows | yes | accurate | Extends normalizing flows with an attention mechanism so that they reliably detect OOD inputs and adversarial attacks without requiring outlier data at training time. | no | https://arxiv.org/abs/2106.12894 |
| arXiv:2107.06908 | Understanding Failures in Out-of-Distribution Detection with Deep Generative Models | yes | accurate | Argues that OOD detection failures of DGMs are primarily due to model misestimation rather than typical-set mismatch, and proves no method can guarantee better-than-chance performance without assumptions on the out-distribution. | no | https://arxiv.org/abs/2107.06908 |
| arXiv:2611.00234 | Localized anomaly detection with a calorimeter normalizing flow | yes | accurate | Shows that a regional (voxel-local) anomaly score derived from a calorimeter normalizing flow recovers >95 % of a localized signal at \(10^{-3}\) background efficiency where the global likelihood fails. | yes — uses a flow likelihood / latent coordinates as a calibrated anomaly score with thresholds set on background only. | https://arxiv.org/abs/2611.00234 |
| arXiv:2401.15237 | Glitch veto based on unphysical gravitational wave binary inspiral templates | yes | accurate | Explores unphysical (including negative) chirp-time sectors with particle-swarm optimization to veto glitches while retaining high-SNR, moderate-mass signals. | no | https://arxiv.org/abs/2401.15237 |
| arXiv:2508.17399 | GW-YOLO: Multi-transient segmentation in LIGO using computer vision | yes | accurate | Applies a YOLO-based detector to produce pixel-level segmentation masks that identify whether a transient is noise, an astrophysical signal, or both, and quantifies detection efficiency for signals overlapping realistic glitches. | no | https://arxiv.org/abs/2508.17399 |
| doi:10.31222/osf.io/fhdbs | Preregistration in practice: A comparison of preregistered and non-preregistered studies in psychology | yes | accurate | Compares 193 preregistered psychology studies with matched non-preregistered studies and finds benefits for power analyses and sample size but no robust reduction in positive results, effect sizes, or statistical errors. | no | https://osf.io/preprints/metaarxiv/fhdbs_v1 (published: Behavior Research Methods 2024) |
| doi:10.1093/gigascience/giaf036 (preprint 10.1101/2023.12.01.569626) | External validation of machine learning models - registered models and adaptive sample splitting | yes | overstated | Evaluates an adaptive sample-splitting rule (“AdaptiveSplit”) inside a registered-models workflow (depositing weights/code before external validation) on >3 000 participants from four data sets. | no | https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giaf036/8131472 |

---

## Rows Marked Closer Than Described or Wrong

- **arXiv:2505.00657** (Joint inference for gravitational wave signals and glitches using a data-informed glitch model) — **closer than described: yes**. Uses a normalizing flow trained on real Gravity Spy glitches and performs joint signal+glitch inference on real data.

- **arXiv:2501.18423** (DeepExtractor) — **closer than described: yes**. Reconstructs and subtracts glitches from real LIGO strain after modeling detector noise; validated on Gravity Spy and real GW events.

- **arXiv:1906.02994** (Detecting Out-of-Distribution Inputs to Deep Generative Models Using Typicality) — **closer than described: yes**. Calibrates OOD rejection thresholds via validation-set bootstrap resampling and applies the procedure to normalizing flows.

- **arXiv:2611.00234** (Localized anomaly detection with a calorimeter normalizing flow) — **closer than described: yes**. Uses regional flow likelihood / latent coordinates as a calibrated anomaly score with thresholds set on background only.

No opened record was marked **wrong**.

**Note on Gallitto / GigaScience (doi:10.1093/gigascience/giaf036):** Marked overstated. Core contribution is the AdaptiveSplit stopping rule inside a registered-models design (depositing fitted weights and code before external validation). Venue was previously blank; year 2023 reflects the bioRxiv preprint rather than the 2025 *GigaScience* publication.

---

*Generated from primary abstract pages only. All previously unavailable arXiv entries were successfully retrieved and verified.*
