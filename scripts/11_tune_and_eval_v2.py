import argparse
import importlib.util
import json
import os
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

OCEAN_FEATURES = [
    "godas_tchp_kj",
    "godas_z26_m",
    "godas_t100_c",
    "godas_sst_diff_c",
]
TENDENCY_FEATURES = [
    "dv_accel_6h",
    "shear_tend_12h",
    "shear_tend_24h",
    "rh_tend_12h",
    "sst_tend_12h",
    "irwin_mean_tend_6h",
    "irwin_mean_tend_12h",
    "irwin_sym_tend_6h",
    "sat_cnn_logit_tend_6h",
    "sat_cnn_logit_mean_12h",
]
PMW_FEATURES = [
    "pmw_pct89_min_100km",
    "pmw_pct89_mean_100km",
    "pmw_pct89_p10_150km",
    "pmw_pct89_sym_150km",
    "pmw_pct37_min_100km",
    "pmw_tb37v_mean_100km",
    "pmw_hours_since_overpass",
    "pmw_valid_12h",
]

SHIPS_BENCH_FEATURES = [
    "ships_VMAX",
    "ships_DELV",
    "ships_INCV",
    "ships_CSST",
    "ships_RSST",
    "ships_CD20",
    "ships_CD26",
    "ships_COHC",
    "ships_PHCN",
    "ships_DTL",
    "ships_SHRD",
    "ships_SHDC",
    "ships_RHLO",
    "ships_RHMD",
    "ships_RHHI",
    "ships_VMPI",
    "ships_D200",
    "ships_EPOS",
    "ships_Z850",
    "ships_IR00",
]


def _load_s7():
    spec = importlib.util.spec_from_file_location("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tune_bm4(
    train_df: pd.DataFrame,
    bm4_features: list[str],
    basin: str,
    target_trials: int,
    batch_trials: int,
) -> tuple[dict, int]:
    X_train = train_df[bm4_features]
    y_train = train_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    db_path = f"{BASE}/checkpoints/optuna_{basin}_v2.db"
    study = optuna.create_study(
        study_name=f"ri_lgbm_{basin}_v2",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="maximize",
    )

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    to_run = max(0, target_trials - completed)
    if batch_trials > 0:
        to_run = min(to_run, batch_trials)

    if to_run > 0:
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(X_train, y_train, groups=groups))

        def objective(trial):
            params = {
                "objective": "binary",
                "metric": "average_precision",
                "boosting_type": "gbdt",
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.08, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 95),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 12.0),
                "n_estimators": 1500,
                "n_jobs": -1,
                "verbosity": -1,
                "random_state": 42,
            }
            oof_preds = np.zeros(len(X_train), dtype=np.float64)
            for tr_idx, va_idx in splits:
                m = lgb.LGBMClassifier(**params)
                m.fit(
                    X_train.iloc[tr_idx],
                    y_train[tr_idx],
                    eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                oof_preds[va_idx] = m.predict_proba(X_train.iloc[va_idx])[:, 1]
            return float(average_precision_score(y_train, oof_preds))

        print(f"Running {to_run} Optuna trials for BM4 (already completed={completed}/{target_trials})...", flush=True)
        study.optimize(objective, n_trials=to_run)

    print(f"BM4 Best CV PR-AUC: {study.best_value:.4f}", flush=True)
    return study.best_params, len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])


def compute_subset_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float, bs_clim_ref: float) -> dict:
    y_pred = (probs >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    brier = float(brier_score_loss(y_true, probs))
    return {
        "n_rows": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "ri_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier": brier,
        "bss": float(1.0 - brier / bs_clim_ref),
        "pod": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "far": float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "csi": float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0,
        "f1": float((2.0 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0,
    }


def evaluate_ships_comparison(s7, df_clean: pd.DataFrame, bm4_probs_test: np.ndarray, test_df: pd.DataFrame, thr_bm4: float) -> dict:
    ships_path = f"{BASE}/checkpoints/ships_wp_1990_2021.parquet"
    if not os.path.exists(ships_path):
        return {}
    sdf = pd.read_parquet(ships_path)
    sdf["ISO_TIME"] = pd.to_datetime(sdf["ISO_TIME"])

    # Match finalized 1990–2021 rows
    merged = df_clean[["SID", "SEASON", "USA_ATCF_ID", "ISO_TIME", "ri_24h"]].merge(
        sdf, on=["USA_ATCF_ID", "ISO_TIME"], how="inner"
    )
    tr = merged[(merged["SEASON"] >= 1990) & (merged["SEASON"] < 2020)].reset_index(drop=True)
    te = merged[(merged["SEASON"] >= 2020) & (merged["SEASON"] <= 2021)].reset_index(drop=True)
    if len(te) == 0:
        return {}

    avail_ships = [c for c in SHIPS_BENCH_FEATURES if c in tr.columns]
    ships_params = {
        "learning_rate": 0.02,
        "num_leaves": 31,
        "max_depth": 5,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": 3.0,
    }
    bs_clim_2021 = float(np.mean((te["ri_24h"].astype(int).values - float(tr["ri_24h"].mean())) ** 2))
    res_ships = s7.evaluate_model_with_early_stop(
        tr[avail_ships],
        tr["ri_24h"].astype(int).values,
        tr["SEASON"].astype(int).values,
        te[avail_ships],
        te["ri_24h"].astype(int).values,
        ships_params,
        bs_clim_2021,
    )

    # Align BM4 predictions onto the exact same 921 matched 2020–2021 rows
    te_keys = te[["SID", "ISO_TIME"]].copy()
    bm4_sub = test_df[["SID", "ISO_TIME", "ri_24h"]].copy()
    bm4_sub["bm4_prob"] = bm4_probs_test
    matched_bm4 = te_keys.merge(bm4_sub, on=["SID", "ISO_TIME"], how="inner")
    m_ships = compute_subset_metrics(
        te["ri_24h"].astype(int).values, res_ships["cal_test"], res_ships["metrics"]["threshold"], bs_clim_2021
    )
    m_bm4 = compute_subset_metrics(
        matched_bm4["ri_24h"].astype(int).values, matched_bm4["bm4_prob"].values, thr_bm4, bs_clim_2021
    )
    boot = s7.storm_block_bootstrap(
        matched_bm4["ri_24h"].astype(int).values,
        matched_bm4["SID"].values,
        res_ships["cal_test"],
        matched_bm4["bm4_prob"].values,
        n_boot=10000,
    )
    return {
        "n_train_1990_2019": int(len(tr)),
        "n_test_2020_2021": int(len(te)),
        "n_storms_test": int(te["SID"].nunique()),
        "ships_lgbm": m_ships,
        "bm4_on_same_rows": m_bm4,
        "bootstrap_bm4_vs_ships": boot,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--batch-trials", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    s7 = _load_s7()
    bm4_features = s7.BM3_FEATURES + OCEAN_FEATURES + TENDENCY_FEATURES + PMW_FEATURES

    df = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v2_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    clean = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].reset_index(drop=True)
    test_df = clean[clean["SEASON"] >= 2020].reset_index(drop=True)

    if not args.eval_only:
        params4, completed = tune_bm4(train_df, bm4_features, args.basin, args.trials, args.batch_trials)
        if completed < args.trials:
            print(f"Tuning checkpoint saved ({completed}/{args.trials} trials). Re-run to continue.", flush=True)
            return
    else:
        _, params4 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v2.db")

    _, params1 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}.db")
    _, params2 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_enriched.db")
    _, params3 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_multimodal.db")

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
        train_df[bm4_features],
        y_train,
        groups,
        test_df[bm4_features],
        y_test,
        params4,
        bs_clim,
        save_model_path=f"{BASE}/checkpoints/best_lgbm_{args.basin}_v2.txt",
    )

    m1, m2, m3, m4 = res1["metrics"], res2["metrics"], res3["metrics"], res4["metrics"]

    # Stratify held-out test into Finalized Best Track (main, 2020-2024) vs Provisional (2025-2026)
    fin_mask = test_df["is_finalized_track"].values.astype(bool)
    prov_mask = ~fin_mask
    bs_clim_fin = float(np.mean((y_test[fin_mask] - float(y_train.mean())) ** 2))
    bs_clim_prov = float(np.mean((y_test[prov_mask] - float(y_train.mean())) ** 2))

    stratified = {}
    for label, mask, bsc in [("finalized_main_2020_2024", fin_mask, bs_clim_fin), ("provisional_2025_2026", prov_mask, bs_clim_prov)]:
        stratified[label] = {
            "n_storms": int(test_df.loc[mask, "SID"].nunique()),
            "bm1": compute_subset_metrics(y_test[mask], res1["cal_test"][mask], m1["threshold"], bsc),
            "bm2": compute_subset_metrics(y_test[mask], res2["cal_test"][mask], m2["threshold"], bsc),
            "bm3": compute_subset_metrics(y_test[mask], res3["cal_test"][mask], m3["threshold"], bsc),
            "bm4": compute_subset_metrics(y_test[mask], res4["cal_test"][mask], m4["threshold"], bsc),
        }

    sids_test = test_df["SID"].values
    boot_4v3 = s7.storm_block_bootstrap(y_test, sids_test, res3["cal_test"], res4["cal_test"], n_boot=args.n_boot)
    boot_4v2 = s7.storm_block_bootstrap(y_test, sids_test, res2["cal_test"], res4["cal_test"], n_boot=args.n_boot)
    boot_4v1 = s7.storm_block_bootstrap(y_test, sids_test, res1["cal_test"], res4["cal_test"], n_boot=args.n_boot)
    boot_4v2_fin = s7.storm_block_bootstrap(
        y_test[fin_mask], sids_test[fin_mask], res2["cal_test"][fin_mask], res4["cal_test"][fin_mask], n_boot=args.n_boot
    )
    boot_4v3_fin = s7.storm_block_bootstrap(
        y_test[fin_mask], sids_test[fin_mask], res3["cal_test"][fin_mask], res4["cal_test"][fin_mask], n_boot=args.n_boot
    )

    explainer = shap.TreeExplainer(res4["booster"])
    sv = explainer.shap_values(test_df[bm4_features])
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(sv), axis=0)
    tot_shap = float(np.sum(mean_abs))

    def feat_cat(f: str) -> str:
        if f in s7.TRACK_FEATURES:
            return "Track/Motion"
        if f in s7.ERA5_FEATURES:
            return "ERA5"
        if f in OCEAN_FEATURES:
            return "GODAS Ocean (OHC/Z26)"
        if f in TENDENCY_FEATURES:
            return "Causal Tendencies"
        if f in PMW_FEATURES:
            return "TC-PRIMED PMW (89/37 GHz)"
        if f in s7.SAT_SUMMARY_FEATURES:
            return "GridSat IR (Physical)"
        return "GridSat CNN (OOF)"

    shap_df = pd.DataFrame({
        "feature": bm4_features,
        "category": [feat_cat(f) for f in bm4_features],
        "mean_abs_shap": mean_abs,
        "pct_contribution": 100.0 * mean_abs / tot_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.insert(0, "rank", np.arange(1, len(shap_df) + 1))

    ships_cmp = evaluate_ships_comparison(s7, clean, res4["cal_test"], test_df, m4["threshold"])

    # Write markdown report
    lines = [
        "# Tropical Cyclone Rapid Intensification (WP) — Stage 7 Upgraded Benchmark (`BM4`)",
        "",
        "## 1. Track Audit & Upgraded Feature Set (`46` features)",
        f"- **All Held-Out (`SEASON >= 2020`):** `{len(y_test):,}` rows (`{test_df['SID'].nunique()}` storms, RI rate = `{y_test.mean()*100:.2f}%`)",
        f"- **Finalized Best Track (`TRACK_TYPE == main`, 2020–2024):** `{int(fin_mask.sum()):,}` rows (`{stratified['finalized_main_2020_2024']['n_storms']}` storms, RI rate = `{y_test[fin_mask].mean()*100:.2f}%`)",
        f"- **Provisional Near-Real-Time (`2025–2026`):** `{int(prov_mask.sum()):,}` rows (`{stratified['provisional_2025_2026']['n_storms']}` storms, RI rate = `{y_test[prov_mask].mean()*100:.2f}%`)",
        f"- **New Predictors Added over `BM3` (`24 -> 46`):** Causal prior-month NOAA GODAS subsurface ocean (`TCHP`, `Z26`, `T100`, `SST-T100`), causal `-6h/-12h/-24h` atmospheric/satellite tendencies (`10` feats), and causal `<=12h` NOAA TC-PRIMED conical passive microwave (`89 GHz PCT` & `37 GHz`, `8` feats).",
        "",
        "## 2. Four-Way Benchmark Comparison — All `SEASON >= 2020` (`n = 4,266`, 196 storms)",
        "",
        "| Metric | BM1 (Track, 11) | BM2 (+ERA5, 15) | BM3 (+GridSat, 24) | BM4 (+OHC+Tend+PMW, 46) | Δ (BM4 − BM3) | Δ (BM4 − BM2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| PR-AUC (calibrated) | {m1['pr_auc_cal']:.4f} | {m2['pr_auc_cal']:.4f} | {m3['pr_auc_cal']:.4f} | {m4['pr_auc_cal']:.4f} | {m4['pr_auc_cal']-m3['pr_auc_cal']:+.4f} | {m4['pr_auc_cal']-m2['pr_auc_cal']:+.4f} |",
        f"| ROC-AUC (calibrated) | {m1['roc_auc_cal']:.4f} | {m2['roc_auc_cal']:.4f} | {m3['roc_auc_cal']:.4f} | {m4['roc_auc_cal']:.4f} | {m4['roc_auc_cal']-m3['roc_auc_cal']:+.4f} | {m4['roc_auc_cal']-m2['roc_auc_cal']:+.4f} |",
        f"| Brier Score | {m1['brier_score']:.5f} | {m2['brier_score']:.5f} | {m3['brier_score']:.5f} | {m4['brier_score']:.5f} | {m4['brier_score']-m3['brier_score']:+.5f} | {m4['brier_score']-m2['brier_score']:+.5f} |",
        f"| Brier Skill Score (BSS) | {m1['bss']:.4f} | {m2['bss']:.4f} | {m3['bss']:.4f} | {m4['bss']:.4f} | {m4['bss']-m3['bss']:+.4f} | {m4['bss']-m2['bss']:+.4f} |",
        f"| POD (Recall) | {m1['pod']:.4f} | {m2['pod']:.4f} | {m3['pod']:.4f} | {m4['pod']:.4f} | {m4['pod']-m3['pod']:+.4f} | {m4['pod']-m2['pod']:+.4f} |",
        f"| FAR (1 − Precision) | {m1['far']:.4f} | {m2['far']:.4f} | {m3['far']:.4f} | {m4['far']:.4f} | {m4['far']-m3['far']:+.4f} | {m4['far']-m2['far']:+.4f} |",
        f"| CSI | {m1['csi']:.4f} | {m2['csi']:.4f} | {m3['csi']:.4f} | {m4['csi']:.4f} | {m4['csi']-m3['csi']:+.4f} | {m4['csi']-m2['csi']:+.4f} |",
        f"| F1 Score | {m1['f1']:.4f} | {m2['f1']:.4f} | {m3['f1']:.4f} | {m4['f1']:.4f} | {m4['f1']-m3['f1']:+.4f} | {m4['f1']-m2['f1']:+.4f} |",
        "",
        "## 3. Stratified Validation: Finalized Best Track (`2020–2024`, 130 storms) vs. Provisional (`2025–2026`)",
        "",
        "| Subset | Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skey, slabel in [("finalized_main_2020_2024", "Finalized (`2020–2024`)"), ("provisional_2025_2026", "Provisional (`2025–2026`)")]:
        for bkey, blab in [("bm1", "BM1"), ("bm2", "BM2"), ("bm3", "BM3"), ("bm4", "BM4")]:
            sm = stratified[skey][bkey]
            lines.append(
                f"| {slabel} | {blab} | {sm['pr_auc']:.4f} | {sm['roc_auc']:.4f} | {sm['bss']:.4f} | {sm['pod']:.4f} | {sm['far']:.4f} | {sm['csi']:.4f} | {sm['f1']:.4f} |"
            )

    lines += [
        "",
        f"## 4. Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC ({args.n_boot:,} iterations)",
        f"- **All `>=2020` (`BM4 − BM3`):** `{boot_4v3['point_delta']:+.4f}` (95% CI: `[{boot_4v3['ci_low']:+.4f}, {boot_4v3['ci_high']:+.4f}]`, 1-sided p={boot_4v3['p_value_one_sided']:.4f}, 2-sided p={boot_4v3['p_value_two_sided']:.4f})",
        f"- **All `>=2020` (`BM4 − BM2`):** `{boot_4v2['point_delta']:+.4f}` (95% CI: `[{boot_4v2['ci_low']:+.4f}, {boot_4v2['ci_high']:+.4f}]`, 1-sided p={boot_4v2['p_value_one_sided']:.4f}, 2-sided p={boot_4v2['p_value_two_sided']:.4f})",
        f"- **All `>=2020` (`BM4 − BM1`):** `{boot_4v1['point_delta']:+.4f}` (95% CI: `[{boot_4v1['ci_low']:+.4f}, {boot_4v1['ci_high']:+.4f}]`, 1-sided p={boot_4v1['p_value_one_sided']:.4f}, 2-sided p={boot_4v1['p_value_two_sided']:.4f})",
        f"- **Finalized `2020–2024` (`BM4 − BM2`):** `{boot_4v2_fin['point_delta']:+.4f}` (95% CI: `[{boot_4v2_fin['ci_low']:+.4f}, {boot_4v2_fin['ci_high']:+.4f}]`, 1-sided p={boot_4v2_fin['p_value_one_sided']:.4f}, 2-sided p={boot_4v2_fin['p_value_two_sided']:.4f})",
        f"- **Finalized `2020–2024` (`BM4 − BM3`):** `{boot_4v3_fin['point_delta']:+.4f}` (95% CI: `[{boot_4v3_fin['ci_low']:+.4f}, {boot_4v3_fin['ci_high']:+.4f}]`, 1-sided p={boot_4v3_fin['p_value_one_sided']:.4f}, 2-sided p={boot_4v3_fin['p_value_two_sided']:.4f})",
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
            f"| BM4 Multimodal (46 feats) | {mb['pr_auc']:.4f} | {mb['roc_auc']:.4f} | {mb['bss']:.4f} | {mb['pod']:.4f} | {mb['far']:.4f} | {mb['csi']:.4f} | {mb['f1']:.4f} |",
            f"- **ΔPR-AUC (`BM4 − SHIPS-LGBM`):** `{bs['point_delta']:+.4f}` (95% CI: `[{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]`, 1-sided p={bs['p_value_one_sided']:.4f})",
        ]

    lines += [
        "",
        "## 6. Benchmark #4 SHAP Attribution (Top 25 of 46 features & Modality Totals)",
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
    rep_path = f"{BASE}/results/evaluation_v2_report.md"
    with open(rep_path, "w") as f:
        f.write(md_text)

    json_path = f"{BASE}/results/evaluation_v2_metrics.json"
    with open(json_path, "w") as f:
        json.dump({
            "bm4_features": bm4_features,
            "bm1": m1,
            "bm2": m2,
            "bm3": m3,
            "bm4": {"best_params": params4, **m4},
            "stratified": stratified,
            "storm_block_bootstrap": {
                "bm4_vs_bm3_all": boot_4v3,
                "bm4_vs_bm2_all": boot_4v2,
                "bm4_vs_bm1_all": boot_4v1,
                "bm4_vs_bm2_finalized": boot_4v2_fin,
                "bm4_vs_bm3_finalized": boot_4v3_fin,
            },
            "ships_comparison": ships_cmp,
            "bm4_shap_category_shares": cat_shares.to_dict(),
            "bm4_shap_attribution": shap_df.to_dict(orient="records"),
        }, f, indent=2)

    print(md_text, flush=True)
    print(f"Saved -> {rep_path}", flush=True)
    print(f"Saved -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
