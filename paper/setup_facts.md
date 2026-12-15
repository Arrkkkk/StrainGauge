# Setup fact sheet

Facts for the Setup section. Sources are given as file:line. `B` = `docs/BLUEPRINT.md`.
Result numbers are given as macros from `paper/numbers.tex`.

## 1. Estimator

### Architecture
- Embedding: per-detector linear projection initialised with an SVD basis (trainable), then a residual MLP with layer norm and GELU, output context c ∈ R^128. B:164
- Embedding sizes used: SVD rank 200 per detector, width 512, 6 blocks, 128 outputs. configs/phase3_kaggle.yaml:22
- SVD init basis: fitted per detector on noise-free, whitened, unit-norm projected signals; separate from the bank's compression basis. B:165
- Flow: conditional neural spline flow, `zuko.flows.NSF`. B:168
- Flow sizes used: 12 transforms, 8 spline bins, hidden layers [512, 512]. configs/phase3_kaggle.yaml:23
- Spline bound 5.0. configs/phase3_kaggle.yaml:28
- Parameter standardisation: per-parameter logit, then affine; fixed buffers stored with the weights. B:1015
- Standardisation statistics from 200,000 draws. configs/phase3_kaggle.yaml:27

### Inputs
- Detectors: H1 and L1. configs/phase3_kaggle.yaml:13
- Input: whitened strain, real and imaginary parts, 20–512 Hz → 2 × 2 × 1,969 values. B:163
- Sampling rate 4096 Hz. configs/phase2.yaml:14
- Segment: 4.0 s, 3.0 s before t_trigger, i.e. [t_trigger − 3, t_trigger + 1]. configs/phase2.yaml:15-16; B:69
- Window: Tukey α = 0.1. configs/phase2.yaml:17
- Band: 20–512 Hz, 1,969 bins per detector at Δf = 0.25 Hz. configs/phase2.yaml:18-19; B:70
- FFT convention: d̃(f) = Δt · FFT(d). B:62
- Whitening: d_w = d̃ / sqrt(c · S_n / (4Δf)), c = mean(w²) = 0.9375. B:64
- Window factor c in code: 0.93744. docs/results/phase4d/constants.json:10

### Outputs
- Five parameters: M_c, q, χ_eff, d_L, ι (stage A). B:170
- Inferred as cos ι, not ι. B:167
- Units: detector-frame solar masses, Mpc, radians; q and χ_eff dimensionless. B:71

### Context variables
- Sky position as known context: (cos ra, sin ra, sin dec). B:167
- Spin difference, ψ, φ_c, Δt_c marginalised implicitly. B:167

### Priors
- M_c: uniform, 15–60 M☉. B:132; configs/phase2.yaml:4
- q = m₂/m₁: uniform, 0.125–1. B:133; configs/phase2.yaml:5
- m₁, m₂: rejection to 10–80 M☉ each. B:134; configs/phase2.yaml:6
- χ₁z, χ₂z: uniform, −0.9 to 0.9. B:135; configs/phase2.yaml:7
- χ_eff: induced by the χ₁z, χ₂z prior (trapezoid given q). src/straingauge/sim/stage_a_prior.py:3-19
- d_L: ∝ d_L², 100–2,000 Mpc. B:136; configs/phase2.yaml:8
- ι: uniform in cos ι, [0, π]. B:137
- ra: uniform, [0, 2π). B:138
- dec: uniform in sin(dec), [−π/2, π/2]. B:139
- ψ: uniform, [0, π). B:140
- φ_c: uniform, [0, 2π). B:141
- Δt_c: uniform, ±0.1 s. B:142; configs/phase2.yaml:9

### Training set
- Bank: 500,000 intrinsic samples. B:145; configs/phase2.yaml:29
- Training rows: [0, 55,000) ∪ [65,000, 480,000) = 470,000 rows. B:180; configs/phase3_kaggle.yaml:17
- Validation rows: [480,000, 500,000); fixed set of 20,000 examples, fixed seed. B:180, B:182; configs/phase3_kaggle.yaml:18,38
- Fresh noise and fresh extrinsic parameters every step; intrinsics drawn from the bank. B:181

### Noise model and reference PSD
- Stationary coloured Gaussian noise from one fixed O3a reference PSD per detector. B:158
- Drawn directly in the whitened domain: real and imaginary parts i.i.d. N(0, 1). B:158
- Reference PSD event: GW190521_074359, H1 and L1. configs/phase2.yaml:51-52
- Reference PSD: 256 s off-source, 2 s gap. configs/phase2.yaml:53-54
- PSD estimator: one-sided Welch, median average, 4 s segments, 50% overlap, Tukey(0.1). B:63
- Reference PSD sha256 `b7db9add…5255`. docs/results/phase4d/thresholds.json:22

### Waveform bank
- Approximant IMRPhenomD, PyCBC `get_fd_waveform`, f_lower 20 Hz, Δf 0.25 Hz, d_L = 1 Mpc, ι = 0, φ_c = 0. B:145; configs/phase2.yaml:22-25
- Max waveform duration 2.7 s. configs/phase2.yaml:26
- SVD compression: fitted on 50,000 waveforms; 100 coefficients stored. configs/phase2.yaml:38,44
- Mismatch targets: median < 1e-4, p99 < 1e-3. B:147
- Mode content: (2,2) mode inclination factors. B:151

### Training schedule and stopping rule
- Loss: −log q(θ | d), batch mean. B:176
- Optimiser: AdamW, lr 5e-4, weight decay 1e-4, grad clip 1.0. configs/phase3_kaggle.yaml:41-42,45
- Schedule: cosine with warm-up, warm-up fraction 0.02, min lr fraction 0. B:177; configs/phase3_kaggle.yaml:43-44
- Batch size 4,096; float32, no amp. configs/phase3_kaggle.yaml:34,46
- Steps: 200,000 fixed (2,000 steps per epoch); validation every 2,000 steps. configs/phase3_kaggle.yaml:35-37
- Stopping rule: fixed step count; `best.pt` (lowest validation NLL) is step 198,000. B:299
- Hardware: one Tesla T4, two Kaggle sessions. B:296, B:298
- Early-stopping criterion beyond the fixed step count: NOT FOUND

### Frozen weights
- Stage A weights sha256 `e002802c0417605a73df081ad2ccc4f42b6f5d03ce06d24cef76c8cbfee0b7d9`. B:1360; docs/results/phase4d/thresholds.json:18
- Training code commit `c2bb114504cb46cb691de45029976bf83f0eb1a3`. B:295

## 2. Data

### GWOSC datasets
- O3a: `O3a_4KHZ_R1`, GPS [1238166018, 1253977218]. configs/phase5_o3a.yaml:7-8
- O3b: `O3b_4KHZ_R1`, GPS [1256655618, 1269363618]. configs/phase6_o3b.yaml:7-8
- Strain: 4,096 Hz, H1 and L1, 4,096 s files. B:1371, B:1667
- GPS list of selected blocks: not in repo text; "recorded in the results" (`summary.json`). B:1546. Exact block GPS list in this sheet: NOT FOUND

### Gravity Spy
- Zenodo record 5649212. configs/phase5_o3a.yaml:10
- O3a files: `H1_O3a.csv`, `L1_O3a.csv`. configs/phase5_o3a.yaml:11
- O3b files: `H1_O3b.csv`, `L1_O3b.csv`. configs/phase6_o3b.yaml:11
- Classes used: Blip and Scattered_Light (`ml_label`). B:1385-1386
- Out of scope: Koi_Fish, Tomte. B:1444
- Glitch time: peak_time + 1e-9 · peak_time_ns (A13). B:1502

### Arms
- R0: simulated Gaussian noise from the reference PSD, same pipeline, seeded SeedSequence([base, 9000, row]). B:1378, B:1470
- R1: real glitch-free noise with injections. B:1379
- R2-blip: real H1 Blip, `ml_confidence` > 0.9, `duration` ≤ 0.5 s, Omicron snr in [10, 100], with injections. B:1385
- R2-scatter: real H1 Scattered_Light, `ml_confidence` > 0.9, Omicron snr in [10, 100], any duration, with injections. B:1386
- Glitches in H1 only; L1 is the other detector at the same GPS time. B:1373
- Isolation: no other catalogue entry with Omicron snr ≥ 10 within 2 s of the peak, either detector. B:1387
- Data quality: 8 s window passes CBC_CAT1 in both detectors, no NaN; excluded within 30 s of a confirmed event. B:1388-1390
- R1 windows: no catalogue entry within 8 s, non-overlapping, ≥ 8 s apart, drawn from the same blocks. B:1391-1394
- Glitch assignment: sorted by GPS, permuted with SeedSequence([base, 9003, class_id]). B:1382
- Base seed: O3a 20261701, O3b 20261801. configs/phase5_o3a.yaml:12; configs/phase6_o3b.yaml:12

### Injection into real noise
- Same 1,000 injection parameter sets in every arm (4c headline rows). B:1381
- Placement: H1 arrival t_trigger + Δt_c + Δt_H1 at the glitch peak (offset 0). B:1398
- R1: H1 arrival at the centre of the drawn window. B:1459
- Injection generated at the reference time, then time-shifted to the real GPS time; original ra, dec as context. B:1458
- Injection added to raw strain, then Tukey(0.1), whitening, band mask, rfft as in the simulator. B:1401-1404
- Whitening uses the fixed GW190521 reference PSD, not an on-source PSD. B:1366, B:1448

### Selection rules
- A7: isolation compares other entries' peak times. B:1482
- A8: glitch window [peak − 4, peak + 4] s inside one selected 4,096 s block. B:1483
- A12: with 300–999 eligible rows, assign to the first n headline rows in order. B:1487
- A20: per-class block sets by post-exclusion count; Blip = first 150 blocks; scatter until ≥ 1,100 rows (cap 60); R1 from the union; union cap 220. B:1514

### Caps
- Arm target N = 1,000; STOP below 300. B:1377
- R1 rejection sampling: ≤ 1,000 attempts per row. B:1486
- Blocks: Blip 150, scatter ≤ 60, union ≤ 220. B:1514

### Arm sizes
- O3a: R0 1000, R1 1000, R2-blip \EtwoN, R2-scatter \EthreeN; 184 blocks. B:1541-1546
- O3b: R0 1000, R1 \OthreeFoneN, R2-blip 460, R2-scatter 1000; 156 blocks. B:1781, B:1803

### Bin length
- Bin = floor(target_gps / 4096), i.e. 4,096 s. B:1694
- Status: by R1 S_A flag rate over bins with ≥ 4 R1 windows; clean < 0.1, bad > 0.9, else mixed. B:1695

## 3. Scores

- Residual: r = d_w − h_w(θ̂), θ̂ = per-parameter marginal medians of 1,000 flow samples. B:988, B:991
- θ̂ unfilled params (A2): χ1z at segment midpoint; ψ on 16-point grid; Δt_c from overlap series; φ_c analytic; profile likelihood. B:1141-1148
- Time-domain residual: band-limited irfft at 4096 Hz, n_t = 16,384, scaled to unit variance. B:992-993
- Scale = n_t √c / (2√F) = 178.747. B:1121; docs/results/phase4d/constants.json:11
- S_A: max over windows (0.05, 0.1, 0.25 s, stride half window) and detectors of (Σ r² − n) / √(2 Σᵢⱼ ρ(i − j)²). B:996-1000
- S_A usable interval [0.254, 3.746] s (L = 0.0542 s at 99% energy, A1). docs/results/phase4d/constants.json:19,24; B:1112
- S_B: max over 8 bands and detectors of |log(band power / expected)|. B:1012
- Eight bands: edges `np.geomspace(20, 512, 9)`; last band includes 512 Hz; expected power 2 per bin. B:1128
- Band edges (Hz): 20–30, 30–45, 45–67, 67–101, 101–152, 152–228, 228–341, 341–512. B:1554
- S_C: −mean log q(θ_k | d) over 1,000 samples, in standardised space, no Jacobian; descriptive only. B:1014-1016
- Calibration set: 3,709 clean Phase 4a simulated rows, disjoint from evaluation rows. B:969; docs/results/phase4d/thresholds.json:14
- Target: S_A and S_B at 99.5th percentile (union FPR ≤ 1%); S_C at 99th. B:1030-1031
- Percentile method: `numpy.percentile`, linear. docs/results/phase4d/thresholds.json:12
- Threshold S_A = 6.6228. docs/results/phase4d/thresholds.json:3
- Threshold S_B = 0.87878. docs/results/phase4d/thresholds.json:4
- Threshold S_C = 6.5433. docs/results/phase4d/thresholds.json:5
- Thresholds sha256 `7ab1818e…e2cd`. B:1361
- Flag rule: score > threshold. docs/results/phase4d/thresholds.json:13
- One global threshold per score; no per-SNR thresholds. B:1032
- Thresholds unchanged for real data. B:1365

## 4. Mitigations

- M1 (abstention): flag a row if S_A or S_B exceeds its threshold; report retained rows. B:1050-1051
- M2 (gating): on S_A-flagged rows, zero the whitened time series of the detector of the maximising S_A window. B:1053, B:1169
- Gate window: maximising S_A window extended by 0.05 s each side. B:1053; src/straingauge/robustness/detect.py:25
- Taper: 0.05 s cosine ramp at each edge. B:1053; src/straingauge/robustness/detect.py:26,174-178
- True glitch time not used. B:1053
- Re-run: rfft back with the flow-input normalisation; re-run the flow with the same base samples z. B:1054; scripts/evaluate_4d.py:414-422
- Scores not recomputed after gating (single pass). B:1055
- Zero-width gate is the identity. B:1056
- Blip oracle (descriptive): catalogue start_time to start_time + duration, +0.05 s each side, same taper. B:1415, B:1507
- Scatter oracle: out of scope. B:1461

## 5. Metrics

- M_c bias: |posterior median − truth| / posterior std of the same posterior's 1,000 samples; reported as median over rows. B:1569; scripts/summarise_phase5.py:129-135
- u (E4/F5): (|gated M_c median − truth| − |ungated M_c median − truth|) / ungated std, on S_A-flagged R2-blip rows. B:1423; scripts/summarise_phase5.py:83-87
- u test: one-sided Wilcoxon signed-rank, median < 0, `zero_method="wilcox"`; ≥ 100 rows. B:1424-1425
- Flag rate: fraction of rows with score > threshold (TPR on R2, FPR on R1). B:1410; docs/results/phase4d/thresholds.json:13
- M1 flag rate: fraction with S_A or S_B flagged. B:1420; scripts/summarise_phase5.py:119-120
- Flag-rate interval: Wilson 95% score interval. B:1724; scripts/phase6_posthoc_o3a.py:85-100
- Median-bias interval: bootstrap 95% percentile, 10,000 resamples within group, `default_rng(20261803)`; groups < 10 rows skipped. B:1725, B:1754; scripts/phase6_posthoc_o3a.py:59
- Binomial tests: one-sided exact binomial. B:1419
- α: O3a 0.05/4; O3b 0.05/5. B:1419, B:1698
- F2 permutation p: (1 + #shuffles ≥ observed) / 2001, 2,000 shuffles, `default_rng(20261802)`. B:1700-1703
- AUC: unpaired, against R1 rows. B:1411
- Omicron-snr strata (R2 only): [10, 20), [20, 50), [50, 100]. B:1408, B:1463, B:1509
