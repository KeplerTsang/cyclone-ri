# Tropical Cyclone Rapid Intensification (WP) — Stage 7 Upgraded Benchmark (`BM4`)

## 1. Track Audit & Upgraded Feature Set (`46` features)
- **All Held-Out (`SEASON >= 2020`):** `4,266` rows (`196` storms, RI rate = `7.22%`)
- **Finalized Best Track (`TRACK_TYPE == main`, 2020–2024):** `3,036` rows (`131` storms, RI rate = `7.41%`)
- **Provisional Near-Real-Time (`2025–2026`):** `1,230` rows (`65` storms, RI rate = `6.75%`)
- **New Predictors Added over `BM3` (`24 -> 46`):** Causal prior-month NOAA GODAS subsurface ocean (`TCHP`, `Z26`, `T100`, `SST-T100`), causal `-6h/-12h/-24h` atmospheric/satellite tendencies (`10` feats), and causal `<=12h` NOAA TC-PRIMED conical passive microwave (`89 GHz PCT` & `37 GHz`, `8` feats).

## 2. Four-Way Benchmark Comparison — All `SEASON >= 2020` (`n = 4,266`, 196 storms)

| Metric | BM1 (Track, 11) | BM2 (+ERA5, 15) | BM3 (+GridSat, 24) | BM4 (+OHC+Tend+PMW, 46) | Δ (BM4 − BM3) | Δ (BM4 − BM2) |
|---|---:|---:|---:|---:|---:|---:|
| PR-AUC (calibrated) | 0.4156 | 0.4675 | 0.4814 | 0.5015 | +0.0201 | +0.0340 |
| ROC-AUC (calibrated) | 0.8651 | 0.8903 | 0.9007 | 0.9071 | +0.0064 | +0.0168 |
| Brier Score | 0.05276 | 0.04994 | 0.04871 | 0.04763 | -0.00108 | -0.00231 |
| Brier Skill Score (BSS) | 0.2132 | 0.2552 | 0.2735 | 0.2896 | +0.0161 | +0.0344 |
| POD (Recall) | 0.4870 | 0.5195 | 0.4968 | 0.4805 | -0.0162 | -0.0390 |
| FAR (1 − Precision) | 0.5726 | 0.5568 | 0.5204 | 0.4498 | -0.0706 | -0.1070 |
| CSI | 0.2947 | 0.3143 | 0.3228 | 0.3450 | +0.0222 | +0.0306 |
| F1 Score | 0.4552 | 0.4783 | 0.4880 | 0.5130 | +0.0250 | +0.0347 |

## 3. Stratified Validation: Finalized Best Track (`2020–2024`, 130 storms) vs. Provisional (`2025–2026`)

| Subset | Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Finalized (`2020–2024`) | BM1 | 0.4228 | 0.8554 | 0.2115 | 0.4800 | 0.5404 | 0.3068 | 0.4696 |
| Finalized (`2020–2024`) | BM2 | 0.4774 | 0.8853 | 0.2553 | 0.4756 | 0.5447 | 0.3031 | 0.4652 |
| Finalized (`2020–2024`) | BM3 | 0.4870 | 0.8993 | 0.2688 | 0.4711 | 0.5115 | 0.3155 | 0.4796 |
| Finalized (`2020–2024`) | BM4 | 0.4922 | 0.9042 | 0.2771 | 0.4444 | 0.4444 | 0.3279 | 0.4938 |
| Provisional (`2025–2026`) | BM1 | 0.4179 | 0.8955 | 0.2177 | 0.5060 | 0.6379 | 0.2675 | 0.4221 |
| Provisional (`2025–2026`) | BM2 | 0.4601 | 0.9063 | 0.2548 | 0.6386 | 0.5794 | 0.3397 | 0.5072 |
| Provisional (`2025–2026`) | BM3 | 0.4794 | 0.9064 | 0.2862 | 0.5663 | 0.5392 | 0.3406 | 0.5081 |
| Provisional (`2025–2026`) | BM4 | 0.5418 | 0.9152 | 0.3232 | 0.5783 | 0.4607 | 0.3871 | 0.5581 |

## 4. Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC (10,000 iterations)
- **All `>=2020` (`BM4 − BM3`):** `+0.0201` (95% CI: `[-0.0036, +0.0421]`, 1-sided p=0.0499, 2-sided p=0.0998)
- **All `>=2020` (`BM4 − BM2`):** `+0.0340` (95% CI: `[-0.0023, +0.0718]`, 1-sided p=0.0340, 2-sided p=0.0680)
- **All `>=2020` (`BM4 − BM1`):** `+0.0860` (95% CI: `[+0.0334, +0.1368]`, 1-sided p=0.0007, 2-sided p=0.0014)
- **Finalized `2020–2024` (`BM4 − BM2`):** `+0.0148` (95% CI: `[-0.0256, +0.0575]`, 1-sided p=0.2324, 2-sided p=0.4648)
- **Finalized `2020–2024` (`BM4 − BM3`):** `+0.0052` (95% CI: `[-0.0232, +0.0297]`, 1-sided p=0.3765, 2-sided p=0.7530)

## 5. CIRA SHIPS Predictor Baseline Comparison (`2020–2021`, n = 921 matched fixes, 51 storms)
| Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHIPS-Predictors LightGBM (20 feats) | 0.4726 | 0.8689 | 0.2420 | 0.5119 | 0.5275 | 0.3258 | 0.4914 |
| BM4 Multimodal (46 feats) | 0.5873 | 0.8991 | 0.3409 | 0.5595 | 0.3816 | 0.4159 | 0.5875 |
- **ΔPR-AUC (`BM4 − SHIPS-LGBM`):** `+0.1148` (95% CI: `[+0.0341, +0.2025]`, 1-sided p=0.0022)

## 6. Benchmark #4 SHAP Attribution (Top 25 of 46 features & Modality Totals)

| Category | Total Share (%) |
|---|---:|
| Track/Motion | 41.21% |
| ERA5 | 18.29% |
| GridSat IR (Physical) | 11.52% |
| Causal Tendencies | 10.42% |
| GridSat CNN (OOF) | 7.83% |
| GODAS Ocean (OHC/Z26) | 5.53% |
| TC-PRIMED PMW (89/37 GHz) | 5.20% |

| Rank | Feature | Category | Mean \|SHAP\| | Share (%) |
|---:|---|---|---:|---:|
| 1 | `USA_WIND` | Track/Motion | 0.37396 | 11.03% |
| 2 | `dv_past_12h` | Track/Motion | 0.35166 | 10.37% |
| 3 | `era5_shear_850_200` | ERA5 | 0.33399 | 9.85% |
| 4 | `irwin_mean_100km` | GridSat IR (Physical) | 0.27237 | 8.03% |
| 5 | `era5_sst_c` | ERA5 | 0.22018 | 6.50% |
| 6 | `dv_past_6h` | Track/Motion | 0.21588 | 6.37% |
| 7 | `sat_cnn_logit_mean_12h` | Causal Tendencies | 0.16008 | 4.72% |
| 8 | `DIST2LAND` | Track/Motion | 0.15992 | 4.72% |
| 9 | `sat_emb_pc1` | GridSat CNN (OOF) | 0.12317 | 3.63% |
| 10 | `sat_cnn_logit` | GridSat CNN (OOF) | 0.10655 | 3.14% |
| 11 | `USA_PRES` | Track/Motion | 0.10018 | 2.96% |
| 12 | `pmw_tb37v_mean_100km` | TC-PRIMED PMW (89/37 GHz) | 0.07837 | 2.31% |
| 13 | `godas_t100_c` | GODAS Ocean (OHC/Z26) | 0.07833 | 2.31% |
| 14 | `LON` | Track/Motion | 0.06998 | 2.06% |
| 15 | `irwin_min_100km` | GridSat IR (Physical) | 0.06959 | 2.05% |
| 16 | `godas_tchp_kj` | GODAS Ocean (OHC/Z26) | 0.05768 | 1.70% |
| 17 | `LAT` | Track/Motion | 0.05434 | 1.60% |
| 18 | `era5_rh_700` | ERA5 | 0.05246 | 1.55% |
| 19 | `irwin_mean_tend_6h` | Causal Tendencies | 0.04243 | 1.25% |
| 20 | `sst_tend_12h` | Causal Tendencies | 0.03722 | 1.10% |
| 21 | `irwin_azimuthal_sym_200km` | GridSat IR (Physical) | 0.03684 | 1.09% |
| 22 | `godas_z26_m` | GODAS Ocean (OHC/Z26) | 0.03621 | 1.07% |
| 23 | `shear_tend_24h` | Causal Tendencies | 0.03108 | 0.92% |
| 24 | `abs_lat` | Track/Motion | 0.02747 | 0.81% |
| 25 | `irwin_mean_tend_12h` | Causal Tendencies | 0.02672 | 0.79% |
