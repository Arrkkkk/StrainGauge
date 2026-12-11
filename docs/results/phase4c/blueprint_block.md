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
