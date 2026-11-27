# Pan-Basin (`WP × NA`) + 11-Channel Shear-Coordinate Dual-Head `ResNet34` Evaluation (`v6`)

- **CNN OOF (`06c` Pan-Basin `WP+NA`):** 5-fold GroupKFold (`<2020`), `47,437` train / `7,424` held-out test (`WP+NA`).

| Experiment | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NA -> NA` Physics Only (56) | 0.4507 | 0.9120 | 0.2343 | 0.0174 | 0.6383 | 0.6864 | 0.2663 | 0.4206 |
| `NA -> NA` Physics + 11-ch ResNet34 v3 (77) | 0.4607 | 0.9111 | 0.2407 | 0.0168 | 0.6596 | 0.7103 | 0.2520 | 0.4026 |
| **`WP+NA -> NA` Pan-Basin + 11-ch ResNet34 v3 (77)** | 0.4430 | 0.9201 | 0.2527 | 0.0106 | 0.3759 | 0.5000 | 0.2732 | 0.4291 |
| `WP+NA -> WP` Pan-Basin + 11-ch ResNet34 v3 (77) | 0.5164 | 0.9131 | 0.2990 | 0.0080 | 0.5000 | 0.4400 | 0.3590 | 0.5283 |
| **`WP -> WP` BM5 + SatV3 Compact Dual-Head (80)** | 0.5260 | 0.9123 | 0.3043 | 0.0129 | 0.5617 | 0.4942 | 0.3627 | 0.5323 |

## Storm-Block Bootstrap (`10,000` iterations on Held-Out `NA >= 2020`)
- **`(WP+NA->NA ResNet34_v3 77) − (NA->NA Physics 56)`:** `-0.0077` (95% CI: `[-0.0469, +0.0309]`, 1-sided p=0.6756)
- **`(NA->NA ResNet34_v3 77) − (NA->NA Physics 56)`:** `+0.0099` (95% CI: `[-0.0147, +0.0314]`, 1-sided p=0.2535)
