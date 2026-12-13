KEY: malz2025joint
ARXIV: 2505.00657
ACCESS: full text
ANSWER: The paper trains a normalizing flow on Gravity Spy glitches and uses it as an informative prior for a parameterized glitch model jointly inferred with the gravitational-wave signal in Bilby. It does not require knowing beforehand whether a glitch is present, because Bayesian model selection compares signal-only, glitch-only, and signal-plus-glitch models. Joint inference is substantially more computationally expensive than signal-only inference.
NOTE: Does: Jointly models signal and glitch parameters and uses Bayesian model selection to identify the preferred model. Data: simulated signal-plus-glitch injections and real glitches. Differs from us: It uses joint glitch modelling rather than a frozen simulation-calibrated alarm followed by abstention or gating. Cite in: Related work.
CLAIM 1: Median sampling wall time was 30 hours for the joint signal-plus-glitch model versus 0.5 hours for the signal-only model over 25 test cases. | LOCATION: Section IV.E | QUOTE: "median sampling wall times (over our 25 test cases) of 6, 0.5, and 30 hours respectively."
CLAIM 2: A positive log Bayes factor indicates that the glitch model is preferred. | LOCATION: Section IV.A.1 | QUOTE: "A log Bayes factor greater than 0 implies that the glitch model is favoured."
PDF CHECK: pending
KEY: dooney2025deepextractor
ARXIV: 2501.18423
ACCESS: full text
ANSWER: DeepExtractor predicts the stationary noise component in the data and subtracts it to reconstruct the clean signal or glitch. A direct comparison showing when DeepExtractor is better or worse than gating is not addressed. The paper states that overlapping signals and glitches can be reconstructed, but they cannot yet be separated.
NOTE: Does: Reconstructs and subtracts predicted detector noise rather than gating a detected time window. Data: simulated glitches in simulated noise, real glitches, and real events. Differs from us: It does not directly evaluate abstention or gating as competing mitigations. Cite in: Related work.
CLAIM 1: DeepExtractor subtracts its predicted noise output from the input strain to obtain the reconstructed component. | LOCATION: Section III.A.2 | QUOTE: "subtract the model output \hat{n}(t) from h(t)"
CLAIM 2: The paper identifies gated-signal reconstruction as the role of the cited NNETFIX method, not as a direct DeepExtractor comparison. | LOCATION: Section II.B | QUOTE: "NNETFIX addresses signal reconstruction when portions are gated due to glitches."
PDF CHECK: pending
KEY: sun2024efficient
ARXIV: 2312.08122
ACCESS: full text
ANSWER: Training the normalizing flow with glitches does not establish that a glitch detector is unnecessary. The method requires separate training for each glitch type, and the paper states that calibration, strain-data distribution, and signal identification add further practical requirements. Thus, it demonstrates glitch-aware inference for specified simulated glitch types rather than detector-free robustness to unknown glitches.
NOTE: Does: Uses a temporal and time-spectral fusion normalizing flow trained separately for glitch types. Data: simulated. Differs from us: It does not freeze a simulation-calibrated detector and test its alarm calibration on real O3a noise and glitches. Cite in: Setup.
CLAIM 1: The authors train separate models for different glitch types. | LOCATION: Section II.A | QUOTE: "we conducted separate training for each glitch type."
CLAIM 2: Practical deployment still requires calibration, strain-data distribution, and signal identification. | LOCATION: Section III.B | QUOTE: "additional time for calibration, strain data distribution, and signal identification must be considered."
PDF CHECK: pending
KEY: ward2022robust
ARXIV: 2210.06564
ACCESS: full text
ANSWER: RNPE handles simulator–data mismatch by explicitly modelling an error process between simulated and observed data. It probabilistically inverts that error model to denoise the observation before posterior inference, while also using the denoising process for model criticism. The paper evaluates artificially misspecified simulated examples and does not address transfer to real gravitational-wave noise or glitches.
NOTE: Does: Adds an explicit discrepancy model and denoising step to make neural posterior estimation robust to simulator misspecification. Data: simulated. Differs from us: It studies artificial misspecification with summary statistics rather than real LIGO O3a noise and Gravity Spy glitches. Cite in: Discussion.
CLAIM 1: RNPE explicitly models discrepancies between observed data and simulations. | LOCATION: Section 2.1 | QUOTE: "we can explicitly model discrepancies between the observed data and simulations"
CLAIM 2: RNPE has greater computational cost than NPE because it requires an additional MCMC step. | LOCATION: Section 6 | QUOTE: "RNPE is more computationally costly than NPE, requiring an additional MCMC step"
PDF CHECK: pending