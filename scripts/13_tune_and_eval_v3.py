import argparse
import importlib.util
import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

PHYS_ERA5_FEATURES = [
    "era5_vmpi_kt",
    "era5_pot_gap_kt",
    "era5_chi_m",
    "era5_vent_index",
    "era5_t_outflow_c",
    "era5_div_200",
    "era5_vor_850",
    "era5_shear_u",
    "era5_shear_v",
    "era5_shear_dir_deg",
]
SHEAR_REL_IR_FEATURES = [
    "irwin_dl_200km",
    "irwin_ul_200km",
    "irwin_ur_200km",
    "irwin_dr_200km",
    "irwin_up_minus_down_200km",
]
OCEAN_COUPLING_FEATURES = [
    "godas_tchp_speed_ratio",
    "godas_z26_speed_prod",
]
SAT_V2_FEATURES = (
    ["sat_v2_cnn_logit"]
    + [f"sat_v2_pc{k}" for k in range(1, 17)]
    + ["sat_v2_cnn_logit_tend_6h", "sat_v2_cnn_logit_mean_12h"]
)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tune_bm5(
    train_df: pd.DataFrame,
    bm5_features: list[str],
    basin: str,
    target_trials: int,
    batch_trials: int,
) -> tuple[dict, int]:
    X_train = train_df[bm5_features]
    y_train = train_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    db_path = f"{BASE}/checkpoints/optuna_{basin}_v3.db"
    study = optuna.create_study(
        study_name=f"ri_lgbm_{basin}_v3",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    from sklearn.metrics import average_precision_score

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": 42,
            "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 220),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 30.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 5.5),
        }
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_train), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups):
            dtr = lgb.Dataset(X_train.iloc[tr_idx], label=y_train[tr_idx])
            dva = lgb.Dataset(X_train.iloc[va_idx], label=y_train[va_idx], reference=dtr)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=1600,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof[va_idx] = bst.predict(X_train.iloc[va_idx], num_iteration=bst.best_iteration)
        return float(average_precision_score(y_train, oof))

    done = len(study.trials)
    remaining = max(0, target_trials - done)
    to_run = min(remaining, batch_trials) if batch_trials > 0 else remaining
    if to_run > 0:
        print(f"Tuning BM5 ({len(bm5_features)} feats): running {to_run} trials (completed={done}/{target_trials})...", flush=True)
        study.optimize(objective, n_trials=to_run, show_progress_bar=False)
    done_now = len(study.trials)
    print(f"BM5 Optuna status: {done_now}/{target_trials} trials, best OOF PR-AUC={study.best_value:.4f}", flush=True)
    return study.best_params, done_now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--batch-trials", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")

    bm4_features = s7.BM3_FEATURES + s11.OCEAN_FEATURES + s11.TENDENCY_FEATURES + s11.PMW_FEATURES
    old_cnn = set(s7.SAT_CNN_FEATURES) | {"sat_cnn_logit_tend_6h", "sat_cnn_logit_mean_12h"}
    bm4_phys_base = [f for f in bm4_features if f not in old_cnn]
    bm5_features = bm4_phys_base + PHYS_ERA5_FEATURES + SHEAR_REL_IR_FEATURES + OCEAN_COUPLING_FEATURES + SAT_V2_FEATURES

    v3_pq = f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet"
    df = pd.read_parquet(v3_pq)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    clean = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].reset_index(drop=True)
    test_df = clean[clean["SEASON"] >= 2020].reset_index(drop=True)

    if not args.eval_only:
        params5, completed = tune_bm5(train_df, bm5_features, args.basin, args.trials, args.batch_trials)
        if completed < args.trials:
            print(f"Tuning checkpoint saved ({completed}/{args.trials} trials). Re-run to continue.", flush=True)
            return
    else:
        _, params5 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v3.db")

    _, params1 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}.db")
    _, params2 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_enriched.db")
    _, params3 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_multimodal.db")
    _, params4 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v2.db")

    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values
    bs_clim = float(np.mean((y_test - float(y_train.mean())) ** 2))

    res1 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM1_FEATURES], y_train, groups, test_df[s7.BM1_FEATURES], y_test, params1, bs_clim
    )
    res2 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM2_FEATURES], y_train, groups, test_df[s7.BM2_FEATURES], y_test, params2, bs_clim
    )
    res3 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM3_FEATURES], y_train, groups, test_df[s7.BM3_FEATURES], y_test, params3, bs_clim
    )
    res4 = s7.evaluate_model_with_early_stop(
        train_df[bm4_features], y_train, groups, test_df[bm4_features], y_test, params4, bs_clim
    )
    res5 = s7.evaluate_model_with_early_stop(
        train_df[bm5_features],
        y_train,
        groups,
        test_df[bm5_features],
        y_test,
        params5,
        bs_clim,
        save_model_path=f"{BASE}/checkpoints/best_lgbm_{args.basin}_v3.txt",
    )

    m1, m2, m3, m4, m5 = res1["metrics"], res2["metrics"], res3["metrics"], res4["metrics"], res5["metrics"]

    fin_mask = test_df["is_finalized_track"].values.astype(bool)
    prov_mask = ~fin_mask
    bs_clim_fin = float(np.mean((y_test[fin_mask] - float(y_train.mean())) ** 2))
    bs_clim_prov = float(np.mean((y_test[prov_mask] - float(y_train.mean())) ** 2))

    stratified = {}
    for label, mask, bsc in [("finalized_main_2020_2024", fin_mask, bs_clim_fin), ("provisional_2025_2026", prov_mask, bs_clim_prov)]:
        stratified[label] = {
            "n_storms": int(test_df.loc[mask, "SID"].nunique()),
            "bm1": s11.compute_subset_metrics(y_test[mask], res1["cal_test"][mask], m1["threshold"], bsc),
            "bm2": s11.compute_subset_metrics(y_test[mask], res2["cal_test"][mask], m2["threshold"], bsc),
            "bm3": s11.compute_subset_metrics(y_test[mask], res3["cal_test"][mask], m3["threshold"], bsc),
            "bm4": s11.compute_subset_metrics(y_test[mask], res4["cal_test"][mask], m4["threshold"], bsc),
            "bm5": s11.compute_subset_metrics(y_test[mask], res5["cal_test"][mask], m5["threshold"], bsc),
        }

    sids_test = test_df["SID"].values
    boot_5v4 = s7.storm_block_bootstrap(y_test, sids_test, res4["cal_test"], res5["cal_test"], n_boot=args.n_boot)
    boot_5v3 = s7.storm_block_bootstrap(y_test, sids_test, res3["cal_test"], res5["cal_test"], n_boot=args.n_boot)
    boot_5v2 = s7.storm_block_bootstrap(y_test, sids_test, res2["cal_test"], res5["cal_test"], n_boot=args.n_boot)
    boot_5v1 = s7.storm_block_bootstrap(y_test, sids_test, res1["cal_test"], res5["cal_test"], n_boot=args.n_boot)
    boot_5v4_fin = s7.storm_block_bootstrap(
        y_test[fin_mask], sids_test[fin_mask], res4["cal_test"][fin_mask], res5["cal_test"][fin_mask], n_boot=args.n_boot
    )
    boot_5v3_fin = s7.storm_block_bootstrap(
        y_test[fin_mask], sids_test[fin_mask], res3["cal_test"][fin_mask], res5["cal_test"][fin_mask], n_boot=args.n_boot
    )
    boot_5v2_fin = s7.storm_block_bootstrap(
        y_test[fin_mask], sids_test[fin_mask], res2["cal_test"][fin_mask], res5["cal_test"][fin_mask], n_boot=args.n_boot
    )

    explainer = shap.TreeExplainer(res5["booster"])
    sv = explainer.shap_values(test_df[bm5_features])
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(sv), axis=0)
    tot_shap = float(np.sum(mean_abs))

    def feat_cat(f: str) -> str:
        if f in s7.TRACK_FEATURES:
            return "Track/Motion"
        if f in s7.ERA5_FEATURES or f in PHYS_ERA5_FEATURES:
            return "ERA5 Physics (MPI/Vent/Shear/Div/Vor)"
        if f in s11.OCEAN_FEATURES or f in OCEAN_COUPLING_FEATURES:
            return "GODAS Ocean & Speed Coupling"
        if f in s11.TENDENCY_FEATURES:
            return "Causal Tendencies"
        if f in s11.PMW_FEATURES:
            return "TC-PRIMED PMW (89/37 GHz)"
        if f in s7.SAT_SUMMARY_FEATURES or f in SHEAR_REL_IR_FEATURES:
            return "GridSat IR & Shear-Rel Quadrants"
        return "TemporalResNet18 (GPU 8-ch OOF)"

    shap_df = pd.DataFrame({
        "feature": bm5_features,
        "category": [feat_cat(f) for f in bm5_features],
        "mean_abs_shap": mean_abs,
        "pct_contribution": 100.0 * mean_abs / tot_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.insert(0, "rank", np.arange(1, len(shap_df) + 1))

    # SHIPS matched 2020-2021 comparison (reuses s11 logic cleanly)
    ships_cmp = s11.evaluate_ships_comparison(s7, clean, res5["cal_test"], test_df, m5["threshold"])

    # Save held-out test probabilities for downstream plotting/audits
    preds_df = test_df[["SID", "SEASON", "ISO_TIME", "NAME", "TRACK_TYPE", "LAT", "LON", "USA_WIND", "ri_24h"]].copy()
    preds_df["p_bm1"] = res1["cal_test"]
    preds_df["p_bm2"] = res2["cal_test"]
    preds_df["p_bm3"] = res3["cal_test"]
    preds_df["p_bm4"] = res4["cal_test"]
    preds_df["p_bm5"] = res5["cal_test"]
    preds_df.to_parquet(f"{BASE}/checkpoints/test_preds_v3_{args.basin}.parquet", index=False)

    lines = [
        "# Tropical Cyclone Rapid Intensification (WP) — Full-Physics + TemporalResNet18 Benchmark (`BM5`)",
        "",
        f"## 1. Track Audit & Full-Physics Upgrade (`{len(bm5_features)}` features)",
        f"- **All Held-Out (`SEASON >= 2020`):** `{len(y_test):,}` rows (`{test_df['SID'].nunique()}` storms, RI rate = `{y_test.mean()*100:.2f}%`)",
        f"- **Finalized Best Track (`TRACK_TYPE == main`, 2020–2024):** `{int(fin_mask.sum()):,}` rows (`{stratified['finalized_main_2020_2024']['n_storms']}` storms, RI rate = `{y_test[fin_mask].mean()*100:.2f}%`)",
        f"- **Provisional Near-Real-Time (`2025–2026`):** `{int(prov_mask.sum()):,}` rows (`{stratified['provisional_2025_2026']['n_storms']}` storms, RI rate = `{y_test[prov_mask].mean()*100:.2f}%`)",
        f"- **Upgrades in `BM5` over `BM4` (`46 -> {len(bm5_features)}`):** Full-physics ERA5 (Emanuel `V_MPI`, `V_MPI - Vmax`, Tang–Emanuel `chi_m` & `Ventilation Index`, `T_outflow`, `200 hPa Divergence`, `850 hPa Vorticity`, vector shear angle), Shear-Relative GridSat 11 µm IR quadrants (`DL/UL/UR/DR`, Upshear−Downshear), GODAS ocean–translation coupling, and Colab GPU 8-channel `TemporalResNet18` (`sat_v2_cnn_logit`, `PC1..16`, `-6h/-12h` logit lags).",
        "",
        "## 2. Five-Way Benchmark Comparison — All `SEASON >= 2020`",
        "",
        "| Metric | BM1 (11) | BM2 (15) | BM3 (24) | BM4 (46) | **BM5 (75)** | Δ (BM5 − BM4) | Δ (BM5 − BM2) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| PR-AUC (calibrated) | {m1['pr_auc_cal']:.4f} | {m2['pr_auc_cal']:.4f} | {m3['pr_auc_cal']:.4f} | {m4['pr_auc_cal']:.4f} | **{m5['pr_auc_cal']:.4f}** | {m5['pr_auc_cal']-m4['pr_auc_cal']:+.4f} | {m5['pr_auc_cal']-m2['pr_auc_cal']:+.4f} |",
        f"| ROC-AUC (calibrated) | {m1['roc_auc_cal']:.4f} | {m2['roc_auc_cal']:.4f} | {m3['roc_auc_cal']:.4f} | {m4['roc_auc_cal']:.4f} | **{m5['roc_auc_cal']:.4f}** | {m5['roc_auc_cal']-m4['roc_auc_cal']:+.4f} | {m5['roc_auc_cal']-m2['roc_auc_cal']:+.4f} |",
        f"| Brier Score | {m1['brier_score']:.5f} | {m2['brier_score']:.5f} | {m3['brier_score']:.5f} | {m4['brier_score']:.5f} | **{m5['brier_score']:.5f}** | {m5['brier_score']-m4['brier_score']:+.5f} | {m5['brier_score']-m2['brier_score']:+.5f} |",
        f"| Brier Skill Score (BSS) | {m1['bss']:.4f} | {m2['bss']:.4f} | {m3['bss']:.4f} | {m4['bss']:.4f} | **{m5['bss']:.4f}** | {m5['bss']-m4['bss']:+.4f} | {m5['bss']-m2['bss']:+.4f} |",
        f"| POD (Recall) | {m1['pod']:.4f} | {m2['pod']:.4f} | {m3['pod']:.4f} | {m4['pod']:.4f} | **{m5['pod']:.4f}** | {m5['pod']-m4['pod']:+.4f} | {m5['pod']-m2['pod']:+.4f} |",
        f"| FAR (1 − Precision) | {m1['far']:.4f} | {m2['far']:.4f} | {m3['far']:.4f} | {m4['far']:.4f} | **{m5['far']:.4f}** | {m5['far']-m4['far']:+.4f} | {m5['far']-m2['far']:+.4f} |",
        f"| CSI | {m1['csi']:.4f} | {m2['csi']:.4f} | {m3['csi']:.4f} | {m4['csi']:.4f} | **{m5['csi']:.4f}** | {m5['csi']-m4['csi']:+.4f} | {m5['csi']-m2['csi']:+.4f} |",
        f"| F1 Score | {m1['f1']:.4f} | {m2['f1']:.4f} | {m3['f1']:.4f} | {m4['f1']:.4f} | **{m5['f1']:.4f}** | {m5['f1']-m4['f1']:+.4f} | {m5['f1']-m2['f1']:+.4f} |",
        "",
        "## 3. Stratified Validation: Finalized (`2020–2024`) vs. Provisional (`2025–2026`)",
        "",
        "| Subset | Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skey, slabel in [("finalized_main_2020_2024", "Finalized (`2020–2024`)"), ("provisional_2025_2026", "Provisional (`2025–2026`)")]:
        for bkey, blab in [("bm1", "BM1"), ("bm2", "BM2"), ("bm3", "BM3"), ("bm4", "BM4"), ("bm5", "**BM5**")]:
            sm = stratified[skey][bkey]
            lines.append(
                f"| {slabel} | {blab} | {sm['pr_auc']:.4f} | {sm['roc_auc']:.4f} | {sm['bss']:.4f} | {sm['pod']:.4f} | {sm['far']:.4f} | {sm['csi']:.4f} | {sm['f1']:.4f} |"
            )

    lines += [
        "",
        f"## 4. Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC ({args.n_boot:,} iterations)",
        f"- **All `>=2020` (`BM5 − BM4`):** `{boot_5v4['point_delta']:+.4f}` (95% CI: `[{boot_5v4['ci_low']:+.4f}, {boot_5v4['ci_high']:+.4f}]`, 1-sided p={boot_5v4['p_value_one_sided']:.4f}, 2-sided p={boot_5v4['p_value_two_sided']:.4f})",
        f"- **All `>=2020` (`BM5 − BM3`):** `{boot_5v3['point_delta']:+.4f}` (95% CI: `[{boot_5v3['ci_low']:+.4f}, {boot_5v3['ci_high']:+.4f}]`, 1-sided p={boot_5v3['p_value_one_sided']:.4f}, 2-sided p={boot_5v3['p_value_two_sided']:.4f})",
        f"- **All `>=2020` (`BM5 − BM2`):** `{boot_5v2['point_delta']:+.4f}` (95% CI: `[{boot_5v2['ci_low']:+.4f}, {boot_5v2['ci_high']:+.4f}]`, 1-sided p={boot_5v2['p_value_one_sided']:.4f}, 2-sided p={boot_5v2['p_value_two_sided']:.4f})",
        f"- **All `>=2020` (`BM5 − BM1`):** `{boot_5v1['point_delta']:+.4f}` (95% CI: `[{boot_5v1['ci_low']:+.4f}, {boot_5v1['ci_high']:+.4f}]`, 1-sided p={boot_5v1['p_value_one_sided']:.4f}, 2-sided p={boot_5v1['p_value_two_sided']:.4f})",
        f"- **Finalized `2020–2024` (`BM5 − BM4`):** `{boot_5v4_fin['point_delta']:+.4f}` (95% CI: `[{boot_5v4_fin['ci_low']:+.4f}, {boot_5v4_fin['ci_high']:+.4f}]`, 1-sided p={boot_5v4_fin['p_value_one_sided']:.4f})",
        f"- **Finalized `2020–2024` (`BM5 − BM3`):** `{boot_5v3_fin['point_delta']:+.4f}` (95% CI: `[{boot_5v3_fin['ci_low']:+.4f}, {boot_5v3_fin['ci_high']:+.4f}]`, 1-sided p={boot_5v3_fin['p_value_one_sided']:.4f})",
        f"- **Finalized `2020–2024` (`BM5 − BM2`):** `{boot_5v2_fin['point_delta']:+.4f}` (95% CI: `[{boot_5v2_fin['ci_low']:+.4f}, {boot_5v2_fin['ci_high']:+.4f}]`, 1-sided p={boot_5v2_fin['p_value_one_sided']:.4f})",
    ]

    if ships_cmp:
        ms = ships_cmp["ships_lgbm"]
        mb = ships_cmp["bm4_on_same_rows"]
        bs = ships_cmp["bootstrap_bm4_vs_ships"]
        lines += [
            "",
            f"## 5. CIRA SHIPS Predictor Baseline Comparison (`2020–2021`, n = {ships_cmp['n_test_2020_2021']} matched fixes, {ships_cmp['n_storms_test']} storms)",
            "| Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| SHIPS-Predictors LightGBM (20 feats) | {ms['pr_auc']:.4f} | {ms['roc_auc']:.4f} | {ms['bss']:.4f} | {ms['pod']:.4f} | {ms['far']:.4f} | {ms['csi']:.4f} | {ms['f1']:.4f} |",
            f"| **BM5 Full-Physics Multimodal ({len(bm5_features)} feats)** | **{mb['pr_auc']:.4f}** | **{mb['roc_auc']:.4f}** | **{mb['bss']:.4f}** | **{mb['pod']:.4f}** | **{mb['far']:.4f}** | **{mb['csi']:.4f}** | **{mb['f1']:.4f}** |",
            f"- **ΔPR-AUC (`BM5 − SHIPS-LGBM`):** `{bs['point_delta']:+.4f}` (95% CI: `[{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]`, 1-sided p={bs['p_value_one_sided']:.4f})",
        ]

    lines += [
        "",
        f"## 6. Benchmark #5 SHAP Attribution (Top 25 of {len(bm5_features)} features & Modality Totals)",
        "",
        "| Category | Total Share (%) |",
        "|---|---:|",
    ]
    cat_shares = shap_df.groupby("category")["pct_contribution"].sum().sort_values(ascending=False)
    for cat, val in cat_shares.items():
        lines.append(f"| {cat} | {val:.2f}% |")

    lines += ["", "| Rank | Feature | Category | Mean \\|SHAP\\| | Share (%) |", "|---:|---|---|---:|---:|"]
    for _, r in shap_df.head(25).iterrows():
        lines.append(f"| {int(r['rank'])} | `{r['feature']}` | {r['category']} | {r['mean_abs_shap']:.5f} | {r['pct_contribution']:.2f}% |")

    md_text = "\n".join(lines) + "\n"
    rep_path = f"{BASE}/results/evaluation_v3_report.md"
    with open(rep_path, "w") as f:
        f.write(md_text)

    json_path = f"{BASE}/results/evaluation_v3_metrics.json"
    with open(json_path, "w") as f:
        json.dump({
            "bm5_features": bm5_features,
            "bm1": m1,
            "bm2": m2,
            "bm3": m3,
            "bm4": m4,
            "bm5": {"best_params": params5, **m5},
            "stratified": stratified,
            "storm_block_bootstrap": {
                "bm5_vs_bm4_all": boot_5v4,
                "bm5_vs_bm3_all": boot_5v3,
                "bm5_vs_bm2_all": boot_5v2,
                "bm5_vs_bm1_all": boot_5v1,
                "bm5_vs_bm4_finalized": boot_5v4_fin,
                "bm5_vs_bm3_finalized": boot_5v3_fin,
                "bm5_vs_bm2_finalized": boot_5v2_fin,
            },
            "ships_comparison": ships_cmp,
            "bm5_shap_category_shares": cat_shares.to_dict(),
            "bm5_shap_attribution": shap_df.to_dict(orient="records"),
        }, f, indent=2)

    print(md_text, flush=True)
    print(f"Saved -> {rep_path}", flush=True)
    print(f"Saved -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
