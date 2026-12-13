KEY: dax2021realtime
ARXIV: 2106.12594
ACCESS: full text
ANSWER: DINGO is a normalizing-flow neural posterior estimator for amortized binary-black-hole parameter inference, conditioned on detector strain and the noise power spectral density. It was validated on eight real GWTC-1 binary-black-hole events, showing close agreement with LALInference; the mean Jensen–Shannon divergence was 0.0009 nat (Results, p. 3).
NOTE: Does: Introduces amortized neural posterior estimation and validates it against standard inference on real events. Data: simulated training data, empirical real-noise PSDs, and real events. Differs from us: It does not test frozen simulation-calibrated alarms, abstention, or gating on real O3a noise and glitches. Cite in: Related work.
CLAIM 1: DINGO provides completely amortized binary-black-hole inference | LOCATION: Introduction, p. 1 | QUOTE: "We now present for the first time completely amortized inference for BBHs using DINGO."
CLAIM 2: The mean Jensen–Shannon divergence across events and parameters was 0.0009 nat | LOCATION: Results, p. 3 | QUOTE: "We find a mean JSD across all events and parameters of 0.0009 nat"
PDF CHECK: pending
KEY: dax2023neural
ARXIV: 2210.05686
ACCESS: full text
ANSWER: DINGO-IS draws samples from the flow proposal (q(\theta\mid d)), assigns importance weights using the likelihood and prior, and reweights those samples to correct the posterior. Sample efficiency diagnoses inadequate proposal coverage or out-of-distribution inputs, while importance-weight normalization estimates the Bayesian evidence; the method was checked against standard inference on two real events (Abstract).
NOTE: Does: Combines amortized posterior estimation with importance sampling to provide correction, diagnostics, and evidence estimation. Data: simulated training data, real noise, real glitches, and real events. Differs from us: It uses continuous sample-efficiency diagnostics and posterior correction rather than a frozen binary alarm followed by abstention or gating. Cite in: Related work.
CLAIM 1: Importance sampling provides a corrected posterior free from neural-network inaccuracies | LOCATION: Abstract | QUOTE: "This provides (1) a corrected posterior free from network inaccuracies"
CLAIM 2: DINGO-IS produced results consistent with standard inference codes on two real events | LOCATION: Abstract | QUOTE: "we verify on two real events that DINGO-IS produces results consistent with standard inference codes"
PDF CHECK: pending
KEY: kofler2026flexible
ARXIV: 2512.02968
ACCESS: full text
ANSWER: DINGO-T1 replaces the traditional embedding network with a transformer encoder whose self-attention captures dependencies across strain segments, detectors, and frequencies while allowing missing data to be marginalized. For real data, the paper reports that misspecification of the signal and noise model can reduce sample efficiency; excluding glitch-affected events increased the median efficiency from 4.2% to 5.2% (real-data analysis, p. 3).
NOTE: Does: Adds a transformer-based architecture and examines its flexibility and efficiency on simulated injections and real events. Data: simulated training data, real noise, real glitches, and real events. Differs from us: It studies architectural flexibility and real-data misspecification rather than transfer calibration of frozen excess-power and flow-likelihood alarms. Cite in: Related work.
CLAIM 1: The core architectural change is replacing the traditional embedding network with a transformer encoder | LOCATION: Introduction, p. 1 | QUOTE: "Our core architectural change is to replace the traditional embedding network with a transformer encoder"
CLAIM 2: Excluding glitch-affected events increased median sample efficiency from 4.2% to 5.2% | LOCATION: Real-data analysis, p. 3 | QUOTE: "Excluding such events increases the median sample efficiency from 4.2% to 5.2% for all events"
PDF CHECK: pending
KEY: zevin2017gravity
ARXIV: 1611.04596
ACCESS: full text
ANSWER: Gravity Spy combines machine learning with citizen science to classify transient, non-Gaussian LIGO glitches. A machine-learning classifier initially routes glitch images to beginning, intermediate, or advanced volunteer workflows; volunteer classifications are combined with machine-learning predictions into class posterior probabilities, with unresolved cases escalated to detector-characterization experts.
NOTE: Does: Describes a human–machine workflow for producing and improving labels for LIGO glitches. Data: real glitches and real detector noise from LIGO O1. Differs from us: It produces glitch labels through iterative classifier–volunteer consensus rather than using simulation-calibrated alarms to abstain or gate inference. Cite in: Related work.
CLAIM 1: Gravity Spy replaces machine-learning priors with posteriors incorporating both machine-learning and volunteer information | LOCATION: Section 3.3, p. 18 | QUOTE: "initial priors provided by machine learning are replaced by the posterior probability of each class"
CLAIM 2: The classification accuracy on testing data was 97.1% | LOCATION: Section 4.1, p. 20 | QUOTE: "The classification of testing data achieved an average accuracy of 97.1%."
PDF CHECK: pending
KEY: edy2021issues
ARXIV: 2101.07743
ACCESS: full text
ANSWER: The paper finds that assuming stationarity for non-stationary noise does not systematically bias parameter estimates, but it changes the posterior width and therefore the reported uncertainty. For signals lasting tens of seconds or longer, non-stationary noise can make errors several times worse than under stationary noise; the paper also warns that incorporating PSD-measurement uncertainty could compromise the (H_0) measurement (Section V, p. 12).
NOTE: Does: Derives and simulates how non-stationary Gaussian noise and PSD assumptions alter gravitational-wave parameter-estimation uncertainties. Data: simulated Gaussian stationary and non-stationary noise. Differs from us: It analyzes noise-model misspecification theoretically and in simulations without real glitches, frozen alarm thresholds, abstention, or gating. Cite in: Discussion.
CLAIM 1: Noise mismodelling does not bias the parameters but affects posterior width | LOCATION: Section V, p. 12 | QUOTE: "mismodelling the data in this way will not bias the parameters"
CLAIM 2: Incorporating PSD-measurement uncertainty could compromise the (H_0) measurement | LOCATION: Section V, p. 12 | QUOTE: "only serve to compromise the H0 measurement."
PDF CHECK: pending
KEY: payne2022curious
ARXIV: 2206.11932
ACCESS: full text
ANSWER: The evidence for spin precession in GW200129 came exclusively from LIGO Livingston data in the 20–50 Hz band, where the signal overlapped a known glitch. The corresponding absence of precession evidence in Hanford produced detector inconsistency, while the difference between precessing and non-precessing reconstructions was smaller than the statistical uncertainty in glitch inference and therefore could not be reliably resolved.
NOTE: Does: Reassesses GW200129’s spin-precession evidence under alternative glitch-subtraction models and uncertainties. Data: real events, real glitches and noise, and simulated signals injected into noise. Differs from us: It studies Bayesian parameter inference under one event’s glitch-subtraction uncertainty rather than a general frozen detector with abstention or gating. Cite in: Discussion.
CLAIM 1: The GW200129 signal temporally overlapped a glitch in LIGO Livingston | LOCATION: Section I, p. 1 | QUOTE: "The signal temporally overlapped with a glitch in the LIGO Livingston detector"
CLAIM 2: The spin-precession evidence originated exclusively from LIGO Livingston data | LOCATION: Section II, p. 2 | QUOTE: "the evidence for spin-precession originates exclusively from the LIGO Livingston data"
PDF CHECK: pending
KEY: kapoor2022leakage
ARXIV: 2207.07048
ACCESS: full text
ANSWER: The paper defines leakage as a spurious relationship between independent variables and the target introduced by data collection, sampling, or preprocessing, leading to overoptimistic and non-reproducible scientific conclusions. It recommends model info sheets for reporting ML-based scientific claims so that leakage and related reproducibility problems can be detected before publication (Abstract).
NOTE: Does: Surveys leakage across ML-based science and proposes reporting practices intended to expose methodological failures. Data: literature surveys and a civil-war-prediction reproducibility study, not gravitational-wave data. Differs from us: It provides a general methodological framework for detecting spurious ML relationships rather than evaluating a gravitational-wave alarm or gating intervention. Cite in: Discussion.
CLAIM 1: Data leakage is a spurious relationship between independent variables and the target variable | LOCATION: Section 2, p. 3 | QUOTE: "Data leakage is a spurious relationship between the independent variables and the target variable"
CLAIM 2: The authors propose model info sheets for scientific claims based on ML models | LOCATION: Abstract | QUOTE: "We propose model info sheets for reporting scientific claims based on ML models"
PDF CHECK: pending