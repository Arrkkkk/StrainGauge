KEY: nalisnick2018do

ARXIV: 1810.09136

ACCESS: full text

ANSWER: Likelihoods of deep generative models (including flows) fail as OOD detectors because models trained on one dataset (e.g. CIFAR-10) can assign higher likelihood to a semantically dissimilar OOD dataset (e.g. SVHN). For constant-volume flows the gap is explained by the location and variances of the data together with model curvature.

NOTE: Does: shows density estimates from flows/VAEs/PixelCNNs cannot reliably flag OOD images. Data: simulated (image datasets). Differs from us: purely vision benchmarks with no real detector noise or glitches; focuses on global likelihood failure. Cite in: Related work / Discussion.

CLAIM 1: flow-based models assign higher likelihood to SVHN than CIFAR-10 training data | LOCATION: Abstract | QUOTE: "assigning a higher likelihood to the latter when the model is trained on the former"

CLAIM 2: difference in likelihoods explained by location and variances of data and model curvature | LOCATION: Abstract | QUOTE: "explained by the location and variances of the data and the model curvature"

PDF CHECK: pending
KEY: kirichenko2020why

ARXIV: 2006.08545

ACCESS: full text

ANSWER: Flows fail at OOD detection because their inductive biases lead them to learn local pixel correlations and generic image-to-latent transformations that are not specific to the target dataset’s semantic content; the maximum-likelihood objective has limited influence relative to these architectural biases.

NOTE: Does: diagnoses why normalizing flows assign high likelihood to OOD images and proposes architectural changes that improve detection. Data: simulated (image datasets). Differs from us: vision-domain inductive-bias analysis; no real noise, glitches or calibrated detectors. Cite in: Related work / Discussion.

CLAIM 1: flows learn latent representations based on local pixel correlations rather than semantic content | LOCATION: Introduction | QUOTE: "flows learn latent representations for images largely based on local pixel correlations"

CLAIM 2: properties enabling high-fidelity generation can detrimentally affect OOD detection | LOCATION: Abstract | QUOTE: "properties that enable flows to generate high-fidelity images can have a detrimental effect on OOD detection"

PDF CHECK: pending
KEY: nalisnick2019detecting

ARXIV: 1906.02994

ACCESS: full text

ANSWER: Rejection thresholds are obtained from a bootstrap procedure applied to the empirical distribution of model likelihoods on in-distribution data; the resulting test checks whether a batch of inputs lies inside the model’s typical set rather than merely in a high-density region.

NOTE: Does: replaces raw likelihood thresholding with a typicality test calibrated by bootstrap on in-distribution likelihoods. Data: simulated (image datasets). Differs from us: batch-wise typicality test on vision data; no real LIGO noise or glitch labels. Cite in: Related work / Setup.

CLAIM 1: thresholds set via bootstrap on empirical distribution of model likelihoods | LOCATION: Abstract | QUOTE: "test using the empirical distribution of model likelihoods"

CLAIM 2: in-distribution inputs should reside in the typical set but not necessarily high-density regions | LOCATION: Abstract | QUOTE: "In-distribution inputs should reside in the former but not necessarily in the latter"

PDF CHECK: pending
KEY: mendiratta2026localized

ARXIV: 2611.00234

ACCESS: full text

ANSWER: A localized (regional) anomaly score works because the global flow likelihood sums over all voxels and therefore dilutes a signal confined to a few voxels; the regional score instead sums squared latent coordinates inside small detector regions around the impact point, with the threshold set on background showers alone via conformal calibration.

NOTE: Does: shows a regional latent-coordinate score recovers signal that the global CaloFlow likelihood misses. Data: simulated (calorimeter showers). Differs from us: particle-physics calorimeter rather than GW time-series; thresholds calibrated only on background simulations. Cite in: Related work / Discussion.

CLAIM 1: global likelihood selects less than 5% of the 5 GeV front-face signal at 10^{-3} background efficiency | LOCATION: Abstract | QUOTE: "selects less than 5% of the signal at a background efficiency of 10^{-3}"

CLAIM 2: regional score selects more than 95% of the same signal at identical background efficiency | LOCATION: Abstract | QUOTE: "this regional anomaly score selects more than 95% of the signal"

PDF CHECK: pending