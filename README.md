[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.24617716-blue)](https://doi.org/10.5281/zenodo.24617716)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24617244.svg)](https://doi.org/10.5281/zenodo.24617244)

# Physics-Informed Multimodal Machine Learning for Tropical Cyclone Rapid Intensification (1980–2026)

A strictly leakage-free, 47-year (`1980–2026`) **three-basin** (`WP × NA × EP`, `76,607` synoptic fixes) predictability benchmark for tropical cyclone **Rapid Intensification (RI; $\Delta V_{24} \ge 30\text{ kt}$)** fusing:

1. **ERA5 Atmospheric Physics** — Emanuel Maximum Potential Intensity ($V_{\text{MPI}}$), potential intensity disequilibrium ($V_{\text{MPI}} - V_{\max}$), mid-tropospheric entropy deficit ($\chi_m$), Tang–Emanuel ventilation index ($\Lambda$), 850–200 hPa shear vector, 200 hPa divergence, and 850 hPa vorticity.
2. **GODAS Subsurface Ocean Heat** — 1-month lagged TCHP, $26^\circ\text{C}$ isotherm depth ($Z_{26}$), upper-100 m temperature stratification, and translation-speed upwelling resistance ratios.
3. **TC PRIMED Passive Microwave (PMW)** — Causal $[t - 12\text{ h}, t]$ 89 GHz & 37 GHz PCT inner-core ice-scattering minima, means, percentiles, and azimuthal symmetry.
4. **GridSat-B1 Geostationary Infrared** — Inner-core 11 µm IR / 6.7 µm WV summaries, cold-cloud fraction, causal 6–12 h tendencies, and 4 shear-relative quadrant diagnostics (DL, UL, UR, DR).
5. **11-Channel Shear-Coordinate Dual-Head `ResNet34`** — Multi-timestep ($t$ and $t - 6\text{ h}$) IR/WV patches paired with dynamic storm-centered shear-coordinate grids ($s_\parallel, s_\perp, r$), jointly predicting RI occurrence and continuous $\Delta V_{24}$.

> **Scientific Framing:** Because atmospheric diagnostics come from ERA5 reanalysis and labels come from finalized IBTrACS best tracks, this repository establishes a **reanalysis/best-track predictability benchmark** (paired fairly against historical CIRA SHIPS predictors on identical targets) rather than a live operational warning system.

---

## Key Verified Results (`Finalized Over-Water 2020–2024`, $n = 6{,}725$, 332 Storms)

All training, 5-fold `GroupKFold(SEASON)` out-of-fold (OOF) stacking (`LightGBM + XGBoost + CatBoost`), Platt calibration, and threshold selection use strictly **`1980–2019`** data. Primary verification uses strictly **Finalized Best Track (`2020–2024`) & Over-Water across $[t, t+24\text{ h}]$** (`DIST2LAND > 0`, `LANDFALL > 0`), with `2025–2026` provisional tracks audited separately.

### 1. Unified Three-Basin (`Pan-3`) & Symmetric Modality Ablation

| Scope / Basin | Single `M2` (Track+ERA5, 15f) PR-AUC | `Pan-3 M4` (Phys+PMW+IR, 56f) PR-AUC | **`Pan-3 M5` (+`ResNet34_v3`, 61f) PR-AUC** | ROC-AUC (`M5`) | BSS (`M5`) | ECE (`M5`) | Bootstrap $p$ (`Pan-3 M5` vs `M2`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All 3 Basins Pooled** (`n=6,725`) | 0.4781 | 0.5121 | **0.5181** | **0.9250** | **0.3000** | **0.0070** | **`0.0176`** (`+0.0400`) |
| **WP** (`n=2,581`, 8.14% RI) | 0.4966 | 0.5286 | **0.5422** | 0.9161 | 0.3122 | 0.0146 | **`0.0305`** (`+0.0456`) |
| **NA** (`n=2,175`, 4.64% RI) | 0.3964 | 0.4562 | **0.4696** | 0.9171 | 0.2558 | 0.0113 | **`0.0052`** (`+0.0732`) |
| **EP** (`n=1,969`, 6.30% RI) | 0.5369 | **0.5411** | 0.5252 | 0.9402 | 0.3108 | **0.0067** | `0.6554` (`M4` `+0.0042`, `p=0.4445`) |

### 2. Matched Official CIRA SHIPS Benchmark (`Finalized Over-Water`, Identical `LGB+XGB+CB` Ensemble)

| Basin (Matched Years) | Matched OW Fixes (Storms) | `SHIPS-Ens` PR-AUC | `Pan-3 M4` PR-AUC | **`Pan-3 M5` PR-AUC** | $\Delta(\text{M5} - \text{SHIPS})$ | 95% Storm-Block CI | 1-sided $p$ |
|---|---:|---:|---:|---:|---:|---|---:|
| **WP** (`2020–2021`) | 755 (49) | 0.5864 | 0.6100 | **0.6134** | `+0.0270` | `[-0.0522, +0.0892]` | `0.2414` |
| **NA** (`2020–2024`) | 1,579 (104) | 0.4091 | 0.4711 | **0.4851** | **`+0.0760`** | `[+0.0085, +0.1390]` | **`0.0119`** |
| **EP** (`2020–2024`) | 1,388 (90) | 0.4552 | **0.5603** | 0.5429 | **`+0.0876`** | `[+0.0185, +0.1621]` | **`0.0062`** |

### 3. Cross-Basin Zero-Shot Vision Transfer & Regimes
- **Zero-Shot Vision Transfer (`WP+NA -> EP`):** The solo 11-channel `ResNet34_v3` trained strictly on `WP+NA` (`47,437` fixes) achieves **higher** unseen `EP >= 2020` skill (`ROC-AUC = 0.8495`, `PR-AUC = 0.2787`, `MAE = 11.24 kt`) than an in-basin `EP`-only `ResNet34_v3` (`18,381` fixes; `ROC-AUC = 0.8255`, `PR-AUC = 0.2549`, `MAE = 11.32 kt`).
- **Moderate-Shear Breakthrough (`7.5–12.5 m/s`, `n=2,012`, 69 RI):** Pooled PR-AUC jumps from `0.2538` (`Single M2`) to **`0.4205`** (`Pan-3 M4`) / **`0.3948`** (`Pan-3 M5`).
- **Multi-Threshold RI & Continuous $\Delta V_{24}$:** Extreme RI ($\ge 40\text{ kt}$) reaches `ROC-AUC = 0.953–0.959` across all 3 oceans; continuous 24 h intensity-change MAE is `8.98 kt` (WP), `7.05 kt` (NA), and `6.89 kt` (EP).

---

## Publication Figures

<p align="center">
  <img src="results/figures_paper/fig1_paper_ablation_and_pr_roc.png" width="96%" alt="Figure 1: Symmetric 3-Basin Ablation, PR Curve, and Calibration"><br>
  <em>Figure 1: Symmetric 5-step modality ablation across WP, NA, and EP, pooled PR curves, and calibration reliability.</em>
</p>

<p align="center">
  <img src="results/figures_paper/fig2_paper_cross_basin_transfer.png" width="96%" alt="Figure 2: Cross-Basin Zero-Shot Transfer and CIRA SHIPS Benchmark"><br>
  <em>Figure 2: 3×3 zero-shot cross-basin transfer matrix, LOBO vs. Pan-3 pooling, and matched CIRA SHIPS comparison.</em>
</p>

<p align="center">
  <img src="results/figures_paper/fig3_paper_shap_and_physics.png" width="96%" alt="Figure 3: Pan-Basin TreeSHAP Feature Attribution and Physics Interaction"><br>
  <em>Figure 3: Pan-basin TreeSHAP predictor/modality shares and nonlinear MPI-disequilibrium × ventilation coupling.</em>
</p>

<p align="center">
  <img src="results/figures_paper/fig4_paper_thresholds_and_regimes.png" width="96%" alt="Figure 4: Multi-Threshold RI, Shear Regimes, and Continuous dV24"><br>
  <em>Figure 4: Multi-threshold RI verification (25–40 kt), shear/intensity regime stratification, and continuous ΔV₂₄ regression.</em>
</p>

---

## Repository Structure

```text
cyclone-ri/
├── paper/
│   ├── main.tex                         # Overleaf / arXiv / AMS AIES manuscript
│   ├── references.bib                   # 21 verified BibTeX references with DOIs
│   └── figures/                         # 300-DPI paper figures (Fig. 1–4)
├── results/
│   ├── publication_audit_3basin_report.md
│   ├── publication_audit_3basin_metrics.json
│   └── figures_paper/                   # Publication figures generated by script 21
├── scripts/
│   ├── 01_label_ibtracs.py              # IBTrACS v04r01 6-hourly synoptic labeling
│   ├── 02_fetch_era5.py                 # ARCO-ERA5 baseline environmental extraction
│   ├── 05_fetch_gridsat.py              # GridSat-B1 128×128 IR/WV patch extraction (--basin WP|NA|EP)
│   ├── 06c_train_sat_cnn_v3_gpu.py      # 11-ch shear-coordinate dual-head ResNet34 (Colab/GPU)
│   ├── 09_fetch_ocean_and_tendencies.py # 1-month lagged GODAS ocean heat + causal tendencies
│   ├── 10_fetch_tcprimed_pmw.py         # TC PRIMED 89/37 GHz causal PMW extraction (--basin WP|NA|EP)
│   ├── 12_fetch_era5_physics_and_shear_rel.py # Emanuel MPI, ventilation, divergence, shear-rel IR
│   ├── 17_fetch_era5_godas_basin.py     # Unified multi-basin ARCO-ERA5 + GODAS extractor (NA/EP)
│   ├── 20a_parse_ships_all_basins.py    # Uniform fixed-width CIRA SHIPS parser (WP/NA/EP)
│   ├── 20b_infer_sat_v3_zeroshot_ep.py  # Strictly zero-shot WP+NA ResNet34 -> EP inference
│   ├── 20_publication_hardening_audit.py# Complete 3-basin finalized OW audit + bootstrap + SHAP
│   └── 21_generate_publication_figures.py # Generates 300-DPI Figs. 1–4 from verified audit JSON
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. End-to-End Data & Modeling Pipeline
All raw data sources are public (NOAA IBTrACS v04r01, Google Cloud ARCO-ERA5, NOAA PSL NCEP GODAS, AWS Open Data GridSat-B1 & TC PRIMED v01r01, CIRA RAMMB SHIPS).

```bash
# 1. Extract basin synoptic fixes, ERA5 physics, and lagged GODAS ocean heat
python3 scripts/01_label_ibtracs.py
python3 scripts/17_fetch_era5_godas_basin.py --basin NA
python3 scripts/17_fetch_era5_godas_basin.py --basin EP

# 2. Extract GridSat-B1 128x128 IR/WV patches and TC PRIMED 89/37 GHz PMW features
python3 scripts/05_fetch_gridsat.py --basin WP   # repeat for NA, EP
python3 scripts/10_fetch_tcprimed_pmw.py --basin WP  # repeat for NA, EP
python3 scripts/12_fetch_era5_physics_and_shear_rel.py

# 3. Train 5-fold 11-channel shear-coordinate dual-head ResNet34 on GPU (e.g., Colab T4/L4)
python3 scripts/06c_train_sat_cnn_v3_gpu.py --basins WP,NA --epochs 14 --batch-size 64 --amp
python3 scripts/06c_train_sat_cnn_v3_gpu.py --basins EP    --epochs 14 --batch-size 64 --amp

# 4. Parse official CIRA SHIPS archives & run zero-shot WP+NA -> EP vision transfer
python3 scripts/20a_parse_ships_all_basins.py
python3 scripts/20b_infer_sat_v3_zeroshot_ep.py

# 5. Run full 3-basin publication audit (Finalized OW 2020–2024) & regenerate Figures 1–4
python3 scripts/20_publication_hardening_audit.py
python3 scripts/21_generate_publication_figures.py
```

---

## Manuscript & Compilation

The complete LaTeX source lives in [`paper/main.tex`](paper/main.tex) with verified BibTeX references in [`paper/references.bib`](paper/references.bib) and 300-DPI figures in [`paper/figures/`](paper/figures/). Upload `paper/` (or the packaged `cyclone_ri_paper_overleaf.zip`) directly to Overleaf or compile locally with `pdflatex` + `bibtex`.

## Citation

If you use this benchmark or codebase, please cite [`CITATION.cff`](CITATION.cff) or:

```bibtex
@misc{cyclone_ri_2026,
  title  = {Physics-Informed Multimodal Machine Learning and Cross-Basin Generalization for Tropical Cyclone Rapid Intensification (1980--2026)},
  year   = {2026},
  note   = {Three-basin (WP, NA, EP) reanalysis and satellite RI predictability benchmark}
}
```
