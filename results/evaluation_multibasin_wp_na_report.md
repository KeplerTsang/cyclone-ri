# Pan-Basin Generalization Benchmark: Western North Pacific (`WP`) × North Atlantic (`NA`)

- **Universal Physical + Satellite Feature Set (`56` features):** Track (`11`) + ERA5 Physics (`14`) + GODAS Ocean & Speed Coupling (`6`) + Causal Tendencies (`8`) + TC-PRIMED PMW (`8`) + GridSat Physical & Shear-Relative IR (`9`).
- **`NA` Dataset (`1980–2026`):** `17,983` fixes (`14,825` train `<2020`, `3,158` held-out `>=2020`, RI rate = `4.46%`).
- **`WP` Dataset (`1980–2026`):** `36,878` fixes (`32,612` train `<2020`, `4,266` held-out `>=2020`, RI rate = `7.22%`).

| Experiment | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NA -> NA` (`BM2` Track+ERA5, 15) | 0.3840 | 0.8954 | 0.1838 | 0.0149 | 0.5532 | 0.7292 | 0.2222 | 0.3636 |
| `WP -> NA` Zero-Shot Transfer (56) | 0.4284 | 0.9128 | 0.1751 | 0.0211 | 0.1348 | 0.2963 | 0.1275 | 0.2262 |
| `NA -> NA` Full-Physics (56) | 0.4507 | 0.9120 | 0.2343 | 0.0174 | 0.6383 | 0.6864 | 0.2663 | 0.4206 |
| **`WP+NA -> NA` Pan-Basin (56)** | **0.4502** | **0.9191** | **0.2561** | **0.0125** | **0.5035** | **0.5644** | **0.3047** | **0.4671** |
| `WP -> WP` Full-Physics (56) | 0.5059 | 0.9111 | 0.2955 | 0.0139 | 0.5097 | 0.4530 | 0.3584 | 0.5277 |
| `WP+NA -> WP` Pan-Basin (56) | 0.5051 | 0.9153 | 0.2957 | 0.0097 | 0.5909 | 0.5260 | 0.3569 | 0.5260 |

## Storm-Block Bootstrap (`10,000` iterations on Held-Out `NA >= 2020`)
- **`(WP+NA->NA Pan-Basin) − (NA->NA BM2)`:** `+0.0662` (95% CI: `[+0.0102, +0.1211]`, 1-sided p=0.0111)
- **`(WP+NA->NA) − (NA->NA Single)`:** `-0.0005` (95% CI: `[-0.0295, +0.0259]`, 1-sided p=0.5714)
