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
