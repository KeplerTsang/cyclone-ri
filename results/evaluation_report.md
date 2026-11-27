# Tropical Cyclone Rapid Intensification (WP) — Benchmark Evaluation Report

## Dataset Split & Climatology
- **Train (`SEASON < 2020`):** 32,612 rows (1221 storms, RI rate = 6.43%)
- **Held-out Test (`SEASON >= 2020`):** 4,266 rows (196 storms, RI rate = 7.22%)
- **Climatology Brier Score (`BS_clim` using train base rate):** 0.067049
- **Calibration & Thresholding:** 5-fold `GroupKFold(SEASON)` OOF `IsotonicRegression` + F1-optimal threshold on calibrated OOF (`BM1=0.2041` [OOF F1=0.4215], `BM2=0.2500` [OOF F1=0.4770])

## Held-Out Test Comparison (`SEASON >= 2020`)

| Metric | Benchmark #1 (Track/Motion, 11 feats) | Benchmark #2 (Track + ERA5, 15 feats) | Delta (BM2 - BM1) |
|---|---:|---:|---:|
| PR-AUC (calibrated) | 0.3926 | 0.4531 | +0.0605 |
| PR-AUC (raw booster) | 0.4010 | 0.4629 | +0.0620 |
| ROC-AUC (calibrated) | 0.8547 | 0.8902 | +0.0355 |
| ROC-AUC (raw booster) | 0.8553 | 0.8903 | +0.0351 |
| Brier Score | 0.05393 | 0.04990 | -0.00403 |
| Brier Skill Score (BSS) | 0.1957 | 0.2558 | +0.0601 |
| Operating Threshold | 0.2041 | 0.2500 | +0.0459 |
| POD (Recall) | 0.5097 | 0.5390 | +0.0292 |
| FAR (1 - Precision) | 0.6542 | 0.5538 | -0.1004 |
| CSI | 0.2595 | 0.3230 | +0.0635 |
| F1 Score | 0.4121 | 0.4882 | +0.0762 |

## Paired Bootstrap 95% CI on ΔPR-AUC (1000 iterations)
- **Calibrated ΔPR-AUC:** `+0.0605` (95% CI: `[+0.0219, +0.0993]`, one-sided p=0.0010)
- **Raw Booster ΔPR-AUC:** `+0.0620` (95% CI: `[+0.0226, +0.1006]`, one-sided p=0.0010)

## Benchmark #2 SHAP Feature Attribution (`SEASON >= 2020`)

| Rank | Feature | Category | Mean \|SHAP\| | Share (%) |
|---:|---|---|---:|---:|
| 1 | `USA_WIND` | Track/Motion | 0.79504 | 16.79% |
| 2 | `era5_sst_c` | ERA5 | 0.66464 | 14.04% |
| 3 | `era5_shear_850_200` | ERA5 | 0.58679 | 12.40% |
| 4 | `LAT` | Track/Motion | 0.41704 | 8.81% |
| 5 | `dv_past_12h` | Track/Motion | 0.40755 | 8.61% |
| 6 | `DIST2LAND` | Track/Motion | 0.31764 | 6.71% |
| 7 | `USA_PRES` | Track/Motion | 0.27388 | 5.79% |
| 8 | `LON` | Track/Motion | 0.26873 | 5.68% |
| 9 | `dv_past_6h` | Track/Motion | 0.25214 | 5.33% |
| 10 | `era5_rh_700` | ERA5 | 0.21695 | 4.58% |
| 11 | `month` | Track/Motion | 0.15423 | 3.26% |
| 12 | `STORM_DIR` | Track/Motion | 0.14024 | 2.96% |
| 13 | `era5_sst_anom` | ERA5 | 0.11346 | 2.40% |
| 14 | `STORM_SPEED` | Track/Motion | 0.07663 | 1.62% |
| 15 | `abs_lat` | Track/Motion | 0.04895 | 1.03% |

---

## Benchmark #3 (`BM3: Track + ERA5 + Satellite`) & 3-Way Comparison (`SEASON >= 2020`)
- **Refit Iteration Policy:** Median CV early-stopped `best_iteration_` (`BM1=62`, `BM2=153`, `BM3=482`)
- **Calibration Selection (OOF Brier):** `BM1=platt` (Iso=0.04740 vs Platt=0.04719), `BM2=platt` (Iso=0.04504 vs Platt=0.04479), `BM3=platt` (Iso=0.04462 vs Platt=0.04451)

| Metric | BM1 (Track, 11) | BM2 (Track+ERA5, 15) | BM3 (Track+ERA5+Sat, 24) | Δ (BM3 − BM2) | Δ (BM3 − BM1) |
|---|---:|---:|---:|---:|---:|
| PR-AUC (raw booster) | 0.4156 | 0.4675 | 0.4814 | +0.0139 | +0.0658 |
| PR-AUC (best calibrated) | 0.4156 | 0.4675 | 0.4814 | +0.0139 | +0.0658 |
| ROC-AUC (calibrated) | 0.8651 | 0.8903 | 0.9007 | +0.0103 | +0.0356 |
| Brier Score (best cal) | 0.05276 | 0.04994 | 0.04871 | -0.00123 | -0.00405 |
| Brier Skill Score (BSS) | 0.2132 | 0.2552 | 0.2735 | +0.0183 | +0.0603 |
| Operating Threshold | 0.2462 | 0.2578 | 0.2620 | +0.0041 | +0.0158 |
| POD (Recall) | 0.4870 | 0.5195 | 0.4968 | -0.0227 | +0.0097 |
| FAR (1 − Precision) | 0.5726 | 0.5568 | 0.5204 | -0.0364 | -0.0523 |
| CSI | 0.2947 | 0.3143 | 0.3228 | +0.0084 | +0.0281 |
| F1 Score | 0.4552 | 0.4783 | 0.4880 | +0.0097 | +0.0328 |

### Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC (10,000 iterations, 196 storms)
- **BM3 vs. BM2 (raw):** `+0.0139` (95% CI: `[-0.0129, +0.0434]`, 1-sided p=0.1487, 2-sided p=0.2974)
- **BM3 vs. BM2 (calibrated):** `+0.0139` (95% CI: `[-0.0129, +0.0434]`, 1-sided p=0.1487, 2-sided p=0.2974)
- **BM3 vs. BM1 (raw):** `+0.0658` (95% CI: `[+0.0199, +0.1112]`, 1-sided p=0.0014, 2-sided p=0.0028)
- **BM3 vs. BM1 (calibrated):** `+0.0658` (95% CI: `[+0.0199, +0.1112]`, 1-sided p=0.0014, 2-sided p=0.0028)

### Benchmark #3 SHAP Feature Attribution (`SEASON >= 2020`, 24 features)

| Rank | Feature | Category | Mean \|SHAP\| | Share (%) |
|---:|---|---|---:|---:|
| 1 | `dv_past_12h` | Track/Motion | 0.38710 | 11.99% |
| 2 | `USA_WIND` | Track/Motion | 0.37528 | 11.62% |
| 3 | `era5_shear_850_200` | ERA5 | 0.35680 | 11.05% |
| 4 | `irwin_mean_100km` | Satellite IR (Physical) | 0.35202 | 10.90% |
| 5 | `era5_sst_c` | ERA5 | 0.30304 | 9.38% |
| 6 | `sat_emb_pc1` | Satellite CNN (OOF) | 0.25328 | 7.84% |
| 7 | `dv_past_6h` | Track/Motion | 0.18760 | 5.81% |
| 8 | `DIST2LAND` | Track/Motion | 0.15337 | 4.75% |
| 9 | `LAT` | Track/Motion | 0.13264 | 4.11% |
| 10 | `USA_PRES` | Track/Motion | 0.12954 | 4.01% |
| 11 | `LON` | Track/Motion | 0.11096 | 3.44% |
| 12 | `sat_cnn_logit` | Satellite CNN (OOF) | 0.10634 | 3.29% |
| 13 | `irwin_min_100km` | Satellite IR (Physical) | 0.09697 | 3.00% |
| 14 | `irwin_azimuthal_sym_200km` | Satellite IR (Physical) | 0.05752 | 1.78% |
| 15 | `era5_rh_700` | ERA5 | 0.05127 | 1.59% |
| 16 | `STORM_DIR` | Track/Motion | 0.04681 | 1.45% |
| 17 | `month` | Track/Motion | 0.02088 | 0.65% |
| 18 | `era5_sst_anom` | ERA5 | 0.02074 | 0.64% |
| 19 | `sat_emb_pc4` | Satellite CNN (OOF) | 0.01850 | 0.57% |
| 20 | `irwin_pct_cold_210K_200km` | Satellite IR (Physical) | 0.01832 | 0.57% |
| 21 | `abs_lat` | Track/Motion | 0.01734 | 0.54% |
| 22 | `sat_emb_pc2` | Satellite CNN (OOF) | 0.01292 | 0.40% |
| 23 | `STORM_SPEED` | Track/Motion | 0.01078 | 0.33% |
| 24 | `sat_emb_pc3` | Satellite CNN (OOF) | 0.00920 | 0.28% |
