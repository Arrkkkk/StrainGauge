KEY: malz2025joint

ARXIV: 2505.00657

ACCESS: full text

ANSWER: Joint signal-and-glitch modelling trains a normalising flow on Gravity Spy Blip glitches (via SVD bases) to form an informative prior, then includes the glitch waveform parameters inside Bilby so that signal and glitch parameters are sampled simultaneously; the glitch is subtracted inside the likelihood. The computational cost rises (median wall times ~0.5 h signal-only, ~6 h glitch-only, ~30 h joint on 4 CPUs). The analysis does not require a priori knowledge that a glitch is present: Bayesian model selection between noise, glitch-only, signal-only and joint models decides.

NOTE: Does: joint Bayesian inference of signal + data-informed glitch model inside Bilby. Data: real Gravity Spy glitches + real O1/O3 noise + injected signals. Differs from us: models and subtracts the glitch jointly rather than detecting then abstaining/gating. Cite in: Related work / Discussion.

CLAIM 1: median sampling wall times 6, 0.5 and 30 hours for glitch-only, signal-only and joint | LOCATION: Discussion and Conclusions | QUOTE: "median sampling wall times ... of 6, 0.5, and 30 hours respectively"

CLAIM 2: joint model preferred for majority of test cases with both signal and glitch | LOCATION: Discussion and Conclusions | QUOTE: "joint signal+glitch model was favoured for the majority of our test glitches"

PDF CHECK: pendingKEY: dooney2025deepextractor

ARXIV: 2501.18423

ACCESS: full text

ANSWER: DeepExtractor trains a U-Net on magnitude+phase STFT spectrograms to predict the Gaussian stationary noise component; the reconstructed glitch (or signal) is obtained by subtracting that prediction from the input strain. It is model-agnostic and faster than BayesWave (~0.1 s vs ~1 h per glitch) with lower mismatch (median 0.3 % vs 1.9 % on the controlled set). The paper does not compare against gating; it currently handles only pure-signal or pure-glitch cases and notes that overlapping signal+glitch remains future work.

NOTE: Does: deep-learning noise prediction then subtraction for glitch (or signal) reconstruction. Data: simulated glitches + real Gravity Spy glitches + real O3 events. Differs from us: subtracts rather than gates or abstains. Cite in: Related work / Discussion.

CLAIM 1: median mismatch 0.3 % for DeepExtractor versus 1.9 % for BayesWave | LOCATION: Section IV.2 | QUOTE: "DeepExtractor achieves a median mismatch of 0.3 ... over BayesWave, which has a median mismatch of 1.9"

CLAIM 2: reconstructs one glitch sample in approximately 0.1 seconds on a CPU | LOCATION: Abstract | QUOTE: "reconstructing one glitch sample in approximately 0.1 seconds on a CPU"

PDF CHECK: pendingKEY: sun2024efficient

ARXIV: 2312.08122

ACCESS: full text

ANSWER: The paper trains a temporal + time-spectral fusion normalising flow (TTSF-NF) on data that already contain high-SNR Blip or scattered-light glitches injected near merger; the network therefore learns to map glitch-contaminated strain directly to the source-parameter posterior. Accuracy remains comparable to glitch-free Bilby posteriors and inference is millisecond-scale. No separate glitch detector is used or claimed to be necessary once the flow has been trained on glitch-contaminated examples.

NOTE: Does: trains the flow itself on glitch-contaminated data so that the posterior is robust without a detector. Data: real Gravity Spy glitches injected into simulated noise + signals. Differs from us: absorbs glitches into training rather than detecting them. Cite in: Related work / Discussion.

CLAIM 1: TTSF-NF accuracy comparable to traditional non-glitch sampling | LOCATION: Abstract | QUOTE: "accuracy of this inference method is comparable to traditional non-glitch sampling techniques"

CLAIM 2: processing times on the order of milliseconds | LOCATION: Abstract | QUOTE: "boasting processing times on the order of milliseconds"

PDF CHECK: pendingKEY: ward2022robust

ARXIV: 2210.06564

ACCESS: full text

ANSWER: Robust NPE (RNPE) explicitly models the discrepancy between simulator output x and observed data y via a spike-and-slab error model, “denoises” the observation by sampling from p(x|y), then averages the ordinary NPE posterior over the denoised samples. The same latent indicators yield interpretable posterior misspecification probabilities for each summary statistic, enabling model criticism. Under artificial misspecification the resulting posteriors place more mass on the true parameters and exhibit better coverage than naïve NPE.

NOTE: Does: adds an explicit error model and denoising step to make NPE robust to simulator–reality mismatch. Data: simulated tasks with artificial misspecification. Differs from us: addresses general simulation-to-reality gap rather than GW-specific glitches. Cite in: Related work / Discussion.

CLAIM 1: naïve NPE leads to unreliable inference under misspecification | LOCATION: Abstract | QUOTE: "presence of misspecification ... leads to unreliable inference when NPE is used naively"

CLAIM 2: RNPE simultaneously achieves model criticism and robust inference | LOCATION: Abstract | QUOTE: "extension of NPE to simultaneously achieve both these aims"

PDF CHECK: pending