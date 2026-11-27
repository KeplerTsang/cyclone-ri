# Tropical Cyclone Rapid Intensification (WP) — Full-Physics + TemporalResNet18 Benchmark (`BM5`)

## 1. Track Audit & Full-Physics Upgrade (`75` features)
- **All Held-Out (`SEASON >= 2020`):** `4,266` rows (`196` storms, RI rate = `7.22%`)
- **Finalized Best Track (`TRACK_TYPE == main`, 2020–2024):** `3,036` rows (`131` storms, RI rate = `7.41%`)
- **Provisional Near-Real-Time (`2025–2026`):** `1,230` rows (`65` storms, RI rate = `6.75%`)
- **Upgrades in `BM5` over `BM4` (`46 -> 75`):** Full-physics ERA5 (Emanuel `V_MPI`, `V_MPI - Vmax`, Tang–Emanuel `chi_m` & `Ventilation Index`, `T_outflow`, `200 hPa Divergence`, `850 hPa Vorticity`, vector shear angle), Shear-Relative GridSat 11 µm IR quadrants (`DL/UL/UR/DR`, Upshear−Downshear), GODAS ocean–translation coupling, and Colab GPU 8-channel `TemporalResNet18` (`sat_v2_cnn_logit`, `PC1..16`, `-6h/-12h` logit lags).

## 2. Five-Way Benchmark Comparison — All `SEASON >= 2020`

| Metric | BM1 (11) | BM2 (15) | BM3 (24) | BM4 (46) | **BM5 (75)** | Δ (BM5 − BM4) | Δ (BM5 − BM2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PR-AUC (calibrated) | 0.4156 | 0.4675 | 0.4814 | 0.5015 | **0.5106** | +0.0091 | +0.0431 |
| ROC-AUC (calibrated) | 0.8651 | 0.8903 | 0.9007 | 0.9071 | **0.9100** | +0.0029 | +0.0196 |
| Brier Score | 0.05276 | 0.04994 | 0.04871 | 0.04763 | **0.04708** | -0.00055 | -0.00286 |
| Brier Skill Score (BSS) | 0.2132 | 0.2552 | 0.2735 | 0.2896 | **0.2978** | +0.0082 | +0.0426 |
| POD (Recall) | 0.4870 | 0.5195 | 0.4968 | 0.4805 | **0.5130** | +0.0325 | -0.0065 |
| FAR (1 − Precision) | 0.5726 | 0.5568 | 0.5204 | 0.4498 | **0.4680** | +0.0182 | -0.0888 |
| CSI | 0.2947 | 0.3143 | 0.3228 | 0.3450 | **0.3535** | +0.0085 | +0.0391 |
| F1 Score | 0.4552 | 0.4783 | 0.4880 | 0.5130 | **0.5223** | +0.0093 | +0.0440 |

## 3. Stratified Validation: Finalized (`2020–2024`) vs. Provisional (`2025–2026`)

| Subset | Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Finalized (`2020–2024`) | BM1 | 0.4228 | 0.8554 | 0.2115 | 0.4800 | 0.5404 | 0.3068 | 0.4696 |
| Finalized (`2020–2024`) | BM2 | 0.4774 | 0.8853 | 0.2553 | 0.4756 | 0.5447 | 0.3031 | 0.4652 |
| Finalized (`2020–2024`) | BM3 | 0.4870 | 0.8993 | 0.2688 | 0.4711 | 0.5115 | 0.3155 | 0.4796 |
| Finalized (`2020–2024`) | BM4 | 0.4922 | 0.9042 | 0.2771 | 0.4444 | 0.4444 | 0.3279 | 0.4938 |
| Finalized (`2020–2024`) | **BM5** | 0.4990 | 0.9094 | 0.2886 | 0.4756 | 0.4456 | 0.3441 | 0.5120 |
| Provisional (`2025–2026`) | BM1 | 0.4179 | 0.8955 | 0.2177 | 0.5060 | 0.6379 | 0.2675 | 0.4221 |
| Provisional (`2025–2026`) | BM2 | 0.4601 | 0.9063 | 0.2548 | 0.6386 | 0.5794 | 0.3397 | 0.5072 |
| Provisional (`2025–2026`) | BM3 | 0.4794 | 0.9064 | 0.2862 | 0.5663 | 0.5392 | 0.3406 | 0.5081 |
| Provisional (`2025–2026`) | BM4 | 0.5418 | 0.9152 | 0.3232 | 0.5783 | 0.4607 | 0.3871 | 0.5581 |
| Provisional (`2025–2026`) | **BM5** | 0.5755 | 0.9141 | 0.3227 | 0.6145 | 0.5096 | 0.3750 | 0.5455 |

## 4. Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC (10,000 iterations)
- **All `>=2020` (`BM5 − BM4`):** `+0.0091` (95% CI: `[-0.0189, +0.0396]`, 1-sided p=0.2521, 2-sided p=0.5042)
- **All `>=2020` (`BM5 − BM3`):** `+0.0292` (95% CI: `[-0.0074, +0.0671]`, 1-sided p=0.0582, 2-sided p=0.1164)
- **All `>=2020` (`BM5 − BM2`):** `+0.0431` (95% CI: `[+0.0010, +0.0889]`, 1-sided p=0.0234, 2-sided p=0.0468)
- **All `>=2020` (`BM5 − BM1`):** `+0.0951` (95% CI: `[+0.0372, +0.1562]`, 1-sided p=0.0003, 2-sided p=0.0006)
- **Finalized `2020–2024` (`BM5 − BM4`):** `+0.0068` (95% CI: `[-0.0233, +0.0425]`, 1-sided p=0.3096)
- **Finalized `2020–2024` (`BM5 − BM3`):** `+0.0120` (95% CI: `[-0.0262, +0.0522]`, 1-sided p=0.2633)
- **Finalized `2020–2024` (`BM5 − BM2`):** `+0.0217` (95% CI: `[-0.0257, +0.0767]`, 1-sided p=0.1754)

## 5. CIRA SHIPS Predictor Baseline Comparison (`2020–2021`, n = 921 matched fixes, 51 storms)
| Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHIPS-Predictors LightGBM (20 feats) | 0.4726 | 0.8689 | 0.2420 | 0.5119 | 0.5275 | 0.3258 | 0.4914 |
| **BM5 Full-Physics Multimodal (75 feats)** | **0.5895** | **0.9011** | **0.3403** | **0.5476** | **0.4250** | **0.3898** | **0.5610** |
- **ΔPR-AUC (`BM5 − SHIPS-LGBM`):** `+0.1169` (95% CI: `[+0.0153, +0.2230]`, 1-sided p=0.0114)

## 6. Benchmark #5 SHAP Attribution (Top 25 of 75 features & Modality Totals)

| Category | Total Share (%) |
|---|---:|
| ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 34.10% |
| Track/Motion | 27.96% |
| TemporalResNet18 (GPU 8-ch OOF) | 20.43% |
| GridSat IR & Shear-Rel Quadrants | 6.92% |
| GODAS Ocean & Speed Coupling | 3.91% |
| Causal Tendencies | 3.87% |
| TC-PRIMED PMW (89/37 GHz) | 2.80% |

| Rank | Feature | Category | Mean \|SHAP\| | Share (%) |
|---:|---|---|---:|---:|
| 1 | `era5_pot_gap_kt` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.43832 | 12.17% |
| 2 | `sat_v2_cnn_logit_mean_12h` | TemporalResNet18 (GPU 8-ch OOF) | 0.26630 | 7.39% |
| 3 | `sat_v2_cnn_logit` | TemporalResNet18 (GPU 8-ch OOF) | 0.23632 | 6.56% |
| 4 | `era5_shear_850_200` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.23437 | 6.51% |
| 5 | `dv_past_12h` | Track/Motion | 0.21006 | 5.83% |
| 6 | `dv_past_6h` | Track/Motion | 0.19965 | 5.54% |
| 7 | `era5_vent_index` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.19223 | 5.34% |
| 8 | `DIST2LAND` | Track/Motion | 0.18135 | 5.03% |
| 9 | `USA_WIND` | Track/Motion | 0.16449 | 4.57% |
| 10 | `sat_v2_pc1` | TemporalResNet18 (GPU 8-ch OOF) | 0.14880 | 4.13% |
| 11 | `era5_vmpi_kt` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.10592 | 2.94% |
| 12 | `irwin_mean_100km` | GridSat IR & Shear-Rel Quadrants | 0.10255 | 2.85% |
| 13 | `LON` | Track/Motion | 0.08399 | 2.33% |
| 14 | `era5_vor_850` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.06450 | 1.79% |
| 15 | `USA_PRES` | Track/Motion | 0.06424 | 1.78% |
| 16 | `LAT` | Track/Motion | 0.05843 | 1.62% |
| 17 | `pmw_tb37v_mean_100km` | TC-PRIMED PMW (89/37 GHz) | 0.05166 | 1.43% |
| 18 | `era5_sst_c` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.05112 | 1.42% |
| 19 | `irwin_ul_200km` | GridSat IR & Shear-Rel Quadrants | 0.04914 | 1.36% |
| 20 | `era5_rh_700` | ERA5 Physics (MPI/Vent/Shear/Div/Vor) | 0.04387 | 1.22% |
| 21 | `godas_tchp_kj` | GODAS Ocean & Speed Coupling | 0.03838 | 1.07% |
| 22 | `godas_t100_c` | GODAS Ocean & Speed Coupling | 0.03499 | 0.97% |
| 23 | `irwin_mean_tend_6h` | Causal Tendencies | 0.03264 | 0.91% |
| 24 | `sst_tend_12h` | Causal Tendencies | 0.02955 | 0.82% |
| 25 | `irwin_up_minus_down_200km` | GridSat IR & Shear-Rel Quadrants | 0.02785 | 0.77% |
