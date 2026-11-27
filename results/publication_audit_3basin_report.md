# Three-Basin Publication-Hardening Audit (`WP × NA × EP`, `1980–2026`)

## 1. Strict Dataset & Verification Split Audit
- **Primary Evaluation Split:** **Finalized Best Track (`2020–2024`) & Strictly Over-Water across `[t, t+24h]`** (`DIST2LAND > 0` and `LANDFALL > 0` throughout the 24h window). Eliminates both provisional tracks and landfall-deceleration AUC inflation.
- **Prospective Stress Test:** `2025–2026` near-real-time / provisional tracks audited separately.
- **Architecture:** Identical OOF-stacked `LightGBM + XGBoost + CatBoost` ensemble (`GroupKFold(SEASON)` `<2020`, Platt-calibrated, OOF-selected F1 threshold).

| Basin | Total (`1980–2026`) | Train (`<2020`) | Finalized `2020–2024` All | **Finalized Over-Water (`2020–2024`)** | OW Storms | OW RI Rate | Provisional `2025–2026` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WP` | 36,878 | 32,612 | 3,036 | **2,581** | 131 | 8.14% | 1,230 |
| `NA` | 17,983 | 14,825 | 2,647 | **2,175** | 108 | 4.64% | 511 |
| `EP` | 21,746 | 18,381 | 2,007 | **1,969** | 93 | 6.30% | 1,358 |

## 2. Symmetric Modality Ablation Ladder — Primary Benchmark (`Finalized Over-Water 2020–2024`)

| Basin | Model Step | Feats | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WP` | `M1_Track` | 11 | 0.4545 | 0.8543 | 0.2277 | 0.0156 | 0.5524 | 0.5704 | 0.3187 | 0.4833 |
| `WP` | `M2_Track_ERA5` | 15 | 0.4966 | 0.8894 | 0.2679 | 0.0105 | 0.5048 | 0.5602 | 0.3072 | 0.4701 |
| `WP` | `M3_FullPhysics_Ocean` | 31 | 0.5074 | 0.8983 | 0.2790 | 0.0096 | 0.5048 | 0.5160 | 0.3282 | 0.4942 |
| `WP` | `M4_Phys_PMW_IR` | 56 | 0.5297 | 0.9132 | 0.3026 | 0.0189 | 0.5095 | 0.4216 | 0.3715 | 0.5418 |
| `WP` | `M5_Plus_ResNet34_v3` | 61 | 0.5420 | 0.9121 | 0.2985 | 0.0175 | 0.5000 | 0.4415 | 0.3584 | 0.5276 |
| `WP` | *Bootstrap ΔPR-AUC (`M4 − M2`)* | — | `+0.0330` | 95% CI `[-0.0086, +0.0787]` | `p=0.0606` | | | | | |
| `WP` | *Bootstrap ΔPR-AUC (`M5 − M2`)* | — | `+0.0453` | 95% CI `[+0.0049, +0.0879]` | `p=0.0160` | | | | | |
| `NA` | `M1_Track` | 11 | 0.3114 | 0.8597 | 0.1275 | 0.0080 | 0.4950 | 0.7788 | 0.1805 | 0.3058 |
| `NA` | `M2_Track_ERA5` | 15 | 0.3964 | 0.8838 | 0.1774 | 0.0151 | 0.5248 | 0.7546 | 0.2008 | 0.3344 |
| `NA` | `M3_FullPhysics_Ocean` | 31 | 0.4255 | 0.8979 | 0.2020 | 0.0176 | 0.5743 | 0.7056 | 0.2417 | 0.3893 |
| `NA` | `M4_Phys_PMW_IR` | 56 | 0.4492 | 0.9054 | 0.2275 | 0.0161 | 0.5941 | 0.7087 | 0.2429 | 0.3909 |
| `NA` | `M5_Plus_ResNet34_v3` | 61 | 0.4554 | 0.9031 | 0.2303 | 0.0173 | 0.6238 | 0.7353 | 0.2283 | 0.3717 |
| `NA` | *Bootstrap ΔPR-AUC (`M4 − M2`)* | — | `+0.0527` | 95% CI `[+0.0082, +0.1043]` | `p=0.0093` | | | | | |
| `NA` | *Bootstrap ΔPR-AUC (`M5 − M2`)* | — | `+0.0589` | 95% CI `[+0.0050, +0.1225]` | `p=0.0165` | | | | | |
| `EP` | `M1_Track` | 11 | 0.4583 | 0.9144 | 0.2521 | 0.0097 | 0.6290 | 0.6502 | 0.2900 | 0.4496 |
| `EP` | `M2_Track_ERA5` | 15 | 0.5369 | 0.9287 | 0.3147 | 0.0158 | 0.6774 | 0.6019 | 0.3347 | 0.5015 |
| `EP` | `M3_FullPhysics_Ocean` | 31 | 0.5346 | 0.9344 | 0.3140 | 0.0106 | 0.6210 | 0.6111 | 0.3143 | 0.4783 |
| `EP` | `M4_Phys_PMW_IR` | 56 | 0.5390 | 0.9377 | 0.3114 | 0.0141 | 0.5323 | 0.5875 | 0.3028 | 0.4648 |
| `EP` | `M5_Plus_ResNet34_v3` | 61 | 0.5293 | 0.9386 | 0.3095 | 0.0122 | 0.5000 | 0.5753 | 0.2981 | 0.4593 |
| `EP` | *Bootstrap ΔPR-AUC (`M4 − M2`)* | — | `+0.0021` | 95% CI `[-0.0616, +0.0626]` | `p=0.4785` | | | | | |
| `EP` | *Bootstrap ΔPR-AUC (`M5 − M2`)* | — | `-0.0076` | 95% CI `[-0.0682, +0.0550]` | `p=0.5953` | | | | | |

## 3. Cross-Basin Leave-One-Basin-Out (LOBO) Zero-Shot Transfer & Pan-Basin Pooling (`Finalized Over-Water 2020–2024`)

| Experiment | Feats | PR-AUC | ROC-AUC | BSS | ECE | CSI | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LOBO `WP+NA->EP_M4` | 56 | 0.4864 | 0.9351 | 0.2381 | 0.0215 | 0.2848 | 0.4433 |
| LOBO `WP+EP->NA_M4` | 56 | 0.4120 | 0.9040 | 0.2174 | 0.0111 | 0.2642 | 0.4179 |
| LOBO `NA+EP->WP_M4` | 56 | 0.4371 | 0.8971 | 0.2509 | 0.0205 | 0.3000 | 0.4615 |
| LOBO `WP+NA->EP_M5_ZeroShotCNN` | 61 | 0.4736 | 0.9312 | 0.2373 | 0.0199 | 0.3025 | 0.4645 |
| Pan-3 `WP+NA+EP -> WP` (`M4`) | 56 | 0.5286 | 0.9160 | 0.3090 | 0.0116 | 0.3668 | 0.5367 |
| **Pan-3 `WP+NA+EP -> WP` (`M5 + ResNet34_v3`)** | **61** | **0.5422** | **0.9161** | **0.3122** | **0.0146** | **0.3623** | **0.5319** |
| Pan-3 `WP+NA+EP -> NA` (`M4`) | 56 | 0.4562 | 0.9172 | 0.2454 | 0.0126 | 0.2764 | 0.4331 |
| **Pan-3 `WP+NA+EP -> NA` (`M5 + ResNet34_v3`)** | **61** | **0.4696** | **0.9171** | **0.2558** | **0.0113** | **0.2857** | **0.4444** |
| Pan-3 `WP+NA+EP -> EP` (`M4`) | 56 | 0.5411 | 0.9425 | 0.3172 | 0.0127 | 0.3515 | 0.5201 |
| **Pan-3 `WP+NA+EP -> EP` (`M5 + ResNet34_v3`)** | **61** | **0.5252** | **0.9402** | **0.3108** | **0.0067** | **0.3505** | **0.5190** |
| **ALL 3 BASINS POOLED (`M2` Single)** | 15 | 0.4781 | 0.9007 | 0.2615 | 0.0098 | 0.3054 | 0.4679 |
| **ALL 3 BASINS POOLED (`Pan-3 M4`)** | 56 | **0.5121** | **0.9257** | **0.2978** | **0.0063** | **0.3387** | **0.5060** |
| **ALL 3 BASINS POOLED (`Pan-3 M5`)** | 61 | **0.5181** | **0.9250** | **0.3000** | **0.0070** | **0.3391** | **0.5064** |

- **All-3-Basins Bootstrap `Pan-3 M4 − Single M2`:** `+0.0341` (95% CI: `[-0.0021, +0.0726]`, 1-sided `p=0.0323`)
- **All-3-Basins Bootstrap `Pan-3 M5 − Single M2`:** `+0.0400` (95% CI: `[+0.0027, +0.0783]`, 1-sided `p=0.0176`)

## 4. Official CIRA SHIPS Benchmark Comparison (`Finalized Over-Water`, Matched Fixes, Same Ensemble Family)

| Basin (Years) | Matched Fixes (Storms) | SHIPS-Ens PR-AUC | **Pan-3 M4 PR-AUC** | **Pan-3 M5 PR-AUC** | Δ(Pan-3 M5 − SHIPS) | 95% CI | 1-sided p |
|---|---:|---:|---:|---:|---:|---|---:|
| `WP` (2020–2021) | 755 (49) | 0.5864 | **0.6100** | **0.6134** | `+0.0270` | `[-0.0522, +0.0892]` | `0.2414` |
| `NA` (2020–2024) | 1,579 (104) | 0.4091 | **0.4711** | **0.4851** | `+0.0760` | `[+0.0085, +0.1390]` | `0.0119` |
| `EP` (2020–2024) | 1,388 (90) | 0.4552 | **0.5603** | **0.5429** | `+0.0876` | `[+0.0185, +0.1621]` | `0.0062` |

## 5. Multi-Threshold RI Verification (`25 / 30 / 35 / 40 kt` in 24h, `Finalized Over-Water 2020–2024`, Pan-3 `M4`)

| Threshold | Basin | RI Rate | PR-AUC | ROC-AUC | BSS | CSI | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `>= 25 kt` | `WP` | 12.32% | 0.5780 | 0.8962 | 0.3161 | 0.3586 | 0.5279 |
| `>= 25 kt` | `NA` | 7.59% | 0.4535 | 0.8937 | 0.2302 | 0.2678 | 0.4225 |
| `>= 25 kt` | `EP` | 8.99% | 0.5850 | 0.9301 | 0.3457 | 0.3851 | 0.5561 |
| `>= 30 kt` | `WP` | 8.14% | 0.5286 | 0.9160 | 0.3090 | 0.3668 | 0.5367 |
| `>= 30 kt` | `NA` | 4.64% | 0.4562 | 0.9172 | 0.2454 | 0.2764 | 0.4331 |
| `>= 30 kt` | `EP` | 6.30% | 0.5411 | 0.9425 | 0.3172 | 0.3515 | 0.5201 |
| `>= 35 kt` | `WP` | 5.97% | 0.5020 | 0.9316 | 0.2956 | 0.3728 | 0.5431 |
| `>= 35 kt` | `NA` | 2.99% | 0.5163 | 0.9505 | 0.2967 | 0.2991 | 0.4604 |
| `>= 35 kt` | `EP` | 4.67% | 0.5708 | 0.9529 | 0.3247 | 0.3543 | 0.5233 |
| `>= 40 kt` | `WP` | 4.15% | 0.5137 | 0.9531 | 0.2885 | 0.3636 | 0.5333 |
| `>= 40 kt` | `NA` | 2.02% | 0.4220 | 0.9581 | 0.2482 | 0.2973 | 0.4583 |
| `>= 40 kt` | `EP` | 3.15% | 0.4594 | 0.9586 | 0.2621 | 0.3158 | 0.4800 |

## 6. Continuous 24h Intensity Change (`ΔV_24h`) Regression (`Finalized Over-Water 2020–2024`, Pan-3 `M4`)

| Basin | N (OW) | MAE (kt) | RMSE (kt) | $R^2$ | Pearson $r$ |
|---|---:|---:|---:|---:|---:|
| `WP` | 2,581 | 8.98 | 12.43 | 0.598 | 0.774 |
| `NA` | 2,175 | 7.05 | 10.00 | 0.505 | 0.712 |
| `EP` | 1,969 | 6.89 | 10.38 | 0.626 | 0.792 |

## 7. Prospective Stress Test: Finalized (`2020–2024`) vs. Provisional (`2025–2026`, Pan-3 `M4`)

| Basin | Finalized All (`2020–2024`) PR-AUC | Finalized OW (`2020–2024`) PR-AUC | Provisional (`2025–2026`) PR-AUC | Provisional ROC-AUC |
|---|---:|---:|---:|---:|
| `WP` | 0.5124 | 0.5286 | 0.5050 | 0.9146 |
| `NA` | 0.4365 | 0.4562 | 0.7267 | 0.9686 |
| `EP` | 0.5317 | 0.5411 | 0.4441 | 0.8892 |

## 8. Pan-Basin SHAP Modality Shares (`Finalized Over-Water 2020–2024`, `M5` 61 Feats)

| Modality | Total SHAP Share (%) |
|---|---:|
| ERA5 Physics (MPI/Vent/Shear) | 32.51% |
| Track / Motion | 27.64% |
| ResNet34_v3 (11-ch Dual-Head) | 10.72% |
| GridSat IR & Shear-Rel | 8.67% |
| TC-PRIMED PMW (89/37 GHz) | 8.31% |
| Causal Tendencies | 7.61% |
| GODAS Ocean & Speed | 4.54% |
