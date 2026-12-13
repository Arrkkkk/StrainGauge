I am writing a paper for Transactions on Machine Learning Research. The study: a pre-registered test of an amortized neural posterior estimator (a normalizing flow) for binary black hole gravitational-wave parameter inference. A detector of untrustworthy inputs (time-localised excess power S_A, band excess S_B, and a flow-likelihood baseline S_C) has thresholds calibrated on simulations, frozen, and then tested on real LIGO O3a noise and Gravity Spy-labelled glitches (blips, scattered light). Mitigations: abstain on flagged inputs, or zero (gate) the flagged time window and re-run the flow. Main results: the simulation-calibrated detector does not transfer as a calibrated alarm to real noise (it flags about half of glitch-free real windows); gating recovers much of the blip damage; the false alarms cluster in particular stretches of data (post hoc).

For each paper listed below:Open https://arxiv.org/abs/<id>, then the full text at https://arxiv.org/html/<id> (or the PDF if no HTML). Use only the paper itself. Do not use other websites, summaries or your memory of the paper.If you could not open the full text, say "ABSTRACT ONLY" and base everything on the abstract.Answer the paper's question given below.Give exactly two checkable claims. Each is one fact from the paper with its location (section number, figure or table number) and a short quote of at most 15 words from that location. Prefer a key result or a key limitation.Report numbers only if they appear in the paper, and always with their location. Never estimate or round in a way that changes meaning.If the paper does not address something, write "not addressed". Do not guess.Output, for each paper, exactly this block and nothing else:

KEY: <key>
ARXIV: <id>
ACCESS: full text | ABSTRACT ONLY
ANSWER: <2-3 sentences answering the paper's question>
NOTE: Does: <one sentence>. Data: <simulated / real noise / real glitches / real events>. Differs from us: <one sentence>. Cite in: <Intro / Related work / Setup / Discussion>.
CLAIM 1: <fact> | LOCATION: <section/figure/table> | QUOTE: "<at most 15 words>"
CLAIM 2: <fact> | LOCATION: <section/figure/table> | QUOTE: "<at most 15 words>"
PDF CHECK: pending

Papers:
xiong2025robust | 2405.09475 | Question: when a flow trained on Gaussian noise meets glitches, how much does it degrade, and do the authors detect the glitches or only measure the damage?
wildberger2023adapting | 2211.08801 | Question: how do they handle noise distribution shift (adapting the model, or detecting the shift), and do they test on real detector noise?
cirfeta2026stresstesting | 2608.15166 | Question: what failed under real detector domain shift, and how was the failure found?KEY: xiong2025robust

ARXIV: 2405.09475

ACCESS: full text

ANSWER: When a normalizing flow trained only on Gaussian noise is applied to data with simulated sine-Gaussian glitches, the posterior degrades (means and widths shift with rising glitch SNR) but remains closer to the injected values than classical bilby dynesty sampling; the authors quantify the damage with KS tests and JSD on 200 events and do not attempt to detect or flag the glitches themselves.

NOTE: Does: measures robustness of a Gaussian-trained flow to simulated glitches without detection or mitigation. Data: simulated. Differs from us: no real noise or real glitches and no calibrated detector of untrustworthy inputs. Cite in: Related work.

CLAIM 1: Normalizing flow yields posteriors closer to injection than bilby when glitches are present. | LOCATION: Section III, Figure 3 | QUOTE: "the parameter posterior distribution obtained by the normalizing flow is closer to the injection values"

CLAIM 2: Only the nature of the glitch itself affects the rationality of the inferred results. | LOCATION: Abstract | QUOTE: "the nature of the glitch itself is the only factor that can affect the rationality"

PDF CHECK: pendingKEY: wildberger2023adapting

ARXIV: 2211.08801

ACCESS: full text

ANSWER: They handle noise-distribution shift by adapting the model: a latent-variable generative model is fitted to O2 PSDs, shifted and broadened with a single early-O3 PSD, and used to train a DINGO flow that remains accurate throughout O3; they do not detect the shift. The method is tested on both simulated data and 37 real O3 events.

NOTE: Does: adapts the training PSD distribution so the flow remains calibrated under slow noise non-stationarity. Data: real events (and simulated). Differs from us: addresses smooth PSD drift rather than transient glitches and does not flag untrustworthy inputs. Cite in: Related work / Setup.

CLAIM 1: Synthetic-PSD DINGO matches Oracle performance on all 37 real O3 events. | LOCATION: Section III.2 | QUOTE: "accuracy is maintained throughout the entire observing run, and on par with the Oracle"

CLAIM 2: A single early-O3 PSD plus O2 data suffices to forecast the full-run PSD distribution. | LOCATION: Abstract | QUOTE: "plus just a single PSD from the beginning of the third (O3)"

PDF CHECK: pendingKEY: cirfeta2026stresstesting

ARXIV: 2608.15166

ACCESS: full text

ANSWER: Under real O4a detector domain shift the unsupervised DANTE pipeline’s statistical dispositions (Robust/Ambiguous/Background) failed to transfer physical meaning: representation mismatch altered thousands of labels, native adaptation absorbed known morphologies for one detector, and physical/catalogue nulls showed no enrichment; the failures were found by representation-coherent reanalysis, replicated sensitivity controls, and explicit null tests that forced withdrawal of earlier discovery claims.

NOTE: Does: stress-tests an unsupervised novelty detector under observing-run domain shift and documents its failure modes. Data: real noise / real glitches. Differs from us: targets unsupervised glitch characterization rather than amortized posterior estimation and does not evaluate flow likelihood or gating. Cite in: Discussion.

CLAIM 1: Representation-coherent rescoring changes 4,676 of 10,372 paired dispositions. | LOCATION: Section III.2 | QUOTE: "the representation change alters 4,676 dispositions"

CLAIM 2: Two-null PEM endpoint shows no Robust–Background enrichment (p=1.000). | LOCATION: Abstract | QUOTE: "no resolved ROBUST-BACKGROUND enrichment (p=1.000)"

PDF CHECK: pending