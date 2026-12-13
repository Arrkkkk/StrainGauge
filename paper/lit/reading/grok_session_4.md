KEY: dax2021realtime

ARXIV: 2106.12594

ACCESS: full text

ANSWER: DINGO is Deep INference for Gravitational-wave Observations, a neural posterior estimation method using normalizing flows trained on simulated data (conditioned on detector noise PSDs) to approximate Bayesian posteriors for binary black hole parameters. It was validated by analyzing eight GWTC-1 events with component masses >10 M⊙, showing close quantitative agreement with standard inference codes (LALInference/Bilby) while reducing inference times from O(day) to ~20 seconds per event.

NOTE: Does: amortized neural posterior estimation with normalizing flows for real-time GW PE. Data: simulated / real events. Differs from us: focuses on accurate fast PE under stationary-Gaussian noise assumption rather than detecting untrustworthy inputs or gating glitches. Cite in: Related work / Setup.

CLAIM 1: Analyzed eight GWTC-1 events with close agreement to standard codes. | LOCATION: Abstract | QUOTE: "analyze eight gravitational-wave events from the first LIGO-Virgo"

CLAIM 2: Inference times reduced from O(day) to 20 seconds per event. | LOCATION: Abstract | QUOTE: "inference times reduced from O(day) to 20 seconds per event"

PDF CHECK: pendingKEY: dax2023neural

ARXIV: 2210.05686

ACCESS: full text

ANSWER: Importance sampling (Dingo-IS) takes rapid proposal samples from the trained normalizing-flow posterior q(θ|d), then attaches importance weights w_i = p(d|θ_i)p(θ_i)/q(θ_i|d) based on the true likelihood and prior. This corrects the flow's posterior to the exact target, provides a sample-efficiency diagnostic for failures, and yields an unbiased evidence estimate; it was applied to 42 real BBH events.

NOTE: Does: neural importance sampling to verify/correct amortized flow posteriors. Data: real events. Differs from us: corrects flow inaccuracies via likelihood reweighting rather than input detection or gating. Cite in: Related work / Discussion.

CLAIM 1: Median sample efficiency ≈10% (two orders better than standard samplers). | LOCATION: Abstract | QUOTE: "median sample efficiency of ≈10% (two orders-of-magnitude better"

CLAIM 2: Ten-fold reduction in statistical uncertainty in the log evidence. | LOCATION: Abstract | QUOTE: "ten-fold reduction in the statistical uncertainty in the log evidence"

PDF CHECK: pendingKEY: kofler2026flexible

ARXIV: 2512.02968

ACCESS: full text

ANSWER: The transformer encoder (Dingo-T1) processes variable-length sequences of frequency/detector tokens and is trained with random token dropping, enabling a single model to adapt at inference to different detector combinations, frequency ranges, or cuts without retraining. On real O3 events it improves median sample efficiency from 1.4% to 4.2% and supports studies of configuration impact and IMR consistency tests; the paper does not report detailed quantitative assessments of real-data misspecification beyond these efficiency gains and successful analyses under varied settings.

NOTE: Does: flexible transformer-based NPE for variable detector/frequency settings. Data: simulated / real events. Differs from us: focuses on architectural flexibility to missing data rather than explicit untrustworthy-input detectors or gating. Cite in: Related work.

CLAIM 1: Improves median sample efficiency on real events from 1.4% to 4.2%. | LOCATION: Abstract | QUOTE: "improves median sample efficiency on real events from a baseline of 1.4% to 4.2%"

CLAIM 2: Analyzes 48 O3 BBHs under a wide range of analysis configurations. | LOCATION: Abstract | QUOTE: "analyze 48 gravitational-wave events from the third LIGO-Virgo-KAGRA"

PDF CHECK: pendingKEY: zevin2017gravity

ARXIV: 1611.04596

ACCESS: full text

ANSWER: Gravity Spy is a project that combines citizen science (via Zooniverse) with machine learning to morphologically classify LIGO glitches. Volunteers categorize time-frequency images of glitches into pre-identified classes (and discover new ones); ML algorithms are then trained on the human-labeled examples to classify the full dataset, with a combined human-ML pipeline improving efficiency and accuracy.

NOTE: Does: citizen-science + ML morphological classification of LIGO glitches. Data: real glitches. Differs from us: produces morphological labels rather than quantitative excess-power or likelihood-based detectors for PE inputs. Cite in: Setup / Related work.

CLAIM 1: Volunteers categorize images into pre-identified morphological classes and discover new classes. | LOCATION: Abstract | QUOTE: "categorize images of glitches into pre-identified morphological classes"

CLAIM 2: Machine learning algorithms are trained on human-classified examples. | LOCATION: Abstract | QUOTE: "machine learning algorithms are used to categorize images after being trained"

PDF CHECK: pendingKEY: edy2021issues

ARXIV: 2101.07743

ACCESS: full text

ANSWER: Assuming stationarity when the noise is non-stationary (e.g., short Gaussian bursts or persistent oscillatory modulation) leaves the posterior unbiased but causes the reported uncertainties to be under- or overestimated relative to the true posterior; the effect is mild for short BBH-like signals but errors become several times larger for signals lasting tens of seconds or more.

NOTE: Does: quantifies effect of non-stationary noise mismodelling on PE uncertainties. Data: simulated. Differs from us: analytic/simulation study of noise non-stationarity rather than empirical detectors on real noise/glitches. Cite in: Discussion / Related work.

CLAIM 1: Posterior remains unbiased but errors are under- or overestimated. | LOCATION: Abstract | QUOTE: "while the posterior is unbiased, the errors will be under- or overestimated"

CLAIM 2: Errors several times worse for signals lasting tens of seconds or longer. | LOCATION: Abstract | QUOTE: "errors from non-stationary data containing signals lasting tens of seconds or longer will be several times worse"

PDF CHECK: pendingKEY: payne2022curious

ARXIV: 2206.11932

ACCESS: full text

ANSWER: A glitch overlapping the signal in LIGO Livingston (subtracted via auxiliary-channel methods) produced residual data-quality issues in the 20–50 Hz band that lowered the apparent signal amplitude relative to a non-precessing model; this drove the apparent evidence for spin-precession, which disappeared when that band was excluded or when glitch modeling uncertainty was taken into account, rendering the spin-precession inference contingent on the glitch subtraction.

NOTE: Does: shows data-quality (glitch) issues can mimic spin-precession evidence. Data: real events / real glitches. Differs from us: case study of one event’s glitch mitigation rather than a calibrated detector tested on many glitches. Cite in: Discussion / Related work.

CLAIM 1: Evidence for spin-precession localizes to LIGO Livingston 20–50 Hz data. | LOCATION: Abstract | QUOTE: "localize its origin to data in LIGO Livingston in the 20–50 Hz"

CLAIM 2: Support for spin-precession depends sensitively on the glitch modeling. | LOCATION: Abstract | QUOTE: "the support for spin-precession depends sensitively on the glitch modeling"

PDF CHECK: pendingKEY: kapoor2022leakage

ARXIV: 2207.07048

ACCESS: full text

ANSWER: Leakage is the use of information from the test set (or otherwise unavailable at prediction time) during model training or evaluation, leading to over-optimistic performance; the authors present a taxonomy of eight types and recommend model info sheets that force researchers to justify the absence of each type of leakage before publication.

NOTE: Does: surveys and taxonomizes data leakage in ML-based science; proposes model info sheets. Data: not addressed (literature survey). Differs from us: general ML methodology paper rather than GW-specific detectors. Cite in: Discussion / Related work.

CLAIM 1: Survey finds 17 fields with leakage errors affecting 329 papers. | LOCATION: Abstract | QUOTE: "find 17 fields where errors have been found, collectively affecting 329 papers"

CLAIM 2: Propose model info sheets that address all types of leakage identified. | LOCATION: Abstract | QUOTE: "propose model info sheets for reporting scientific claims based on ML models"

PDF CHECK: pending