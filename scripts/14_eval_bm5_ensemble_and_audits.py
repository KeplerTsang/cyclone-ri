import argparse
import importlib.util
import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(probs[m])))
    return float(ece)


def fit_platt_and_threshold(oof_raw: np.ndarray, y_train: np.ndarray, groups: np.ndarray, te_raw_folds: np.ndarray):
    eps = 1e-6
    oof_p = np.clip(oof_raw, eps, 1.0 - eps)
    te_folds_p = np.clip(te_raw_folds, eps, 1.0 - eps)

    # Strictly OOF Platt scaling
    gkf = GroupKFold(n_splits=5)
    cal_oof = np.zeros(len(y_train), dtype=np.float64)
    cal_te_folds = np.zeros_like(te_folds_p)
    for f, (tr_idx, va_idx) in enumerate(gkf.split(oof_p[:, None], y_train, groups=groups)):
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logit(oof_p[tr_idx]).reshape(-1, 1), y_train[tr_idx])
        cal_oof[va_idx] = lr.predict_proba(logit(oof_p[va_idx]).reshape(-1, 1))[:, 1]
        cal_te_folds[f] = lr.predict_proba(logit(te_folds_p[f]).reshape(-1, 1))[:, 1]

    cal_te = np.mean(cal_te_folds, axis=0)

    # Best OOF F1 threshold
    best_thr, best_f1 = 0.25, -1.0
    for thr in np.linspace(0.05, 0.70, 131):
        pred = (cal_oof >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_train == 1)))
        fp = int(np.sum((pred == 1) & (y_train == 0)))
        fn = int(np.sum((pred == 0) & (y_train == 1)))
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return cal_oof, cal_te, best_thr


def fit_lgbm_5fold(X_tr: pd.DataFrame, y_tr: np.ndarray, groups: np.ndarray, X_te: pd.DataFrame, best_params: dict):
    params = {"objective": "binary", "metric": "average_precision", "verbosity": -1, "n_jobs": -1, "random_state": 42, **best_params}
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    te_folds = np.zeros((5, len(X_te)), dtype=np.float64)
    for f, (tr_idx, va_idx) in enumerate(gkf.split(X_tr, y_tr, groups=groups)):
        dtr = lgb.Dataset(X_tr.iloc[tr_idx], label=y_tr[tr_idx])
        dva = lgb.Dataset(X_tr.iloc[va_idx], label=y_tr[va_idx], reference=dtr)
        bst = lgb.train(
            params, dtr, num_boost_round=1600, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        oof[va_idx] = bst.predict(X_tr.iloc[va_idx], num_iteration=bst.best_iteration)
        te_folds[f] = bst.predict(X_te, num_iteration=bst.best_iteration)
    return oof, te_folds


def fit_xgb_5fold(X_tr: pd.DataFrame, y_tr: np.ndarray, groups: np.ndarray, X_te: pd.DataFrame):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    te_folds = np.zeros((5, len(X_te)), dtype=np.float64)
    for f, (tr_idx, va_idx) in enumerate(gkf.split(X_tr, y_tr, groups=groups)):
        clf = xgb.XGBClassifier(
            n_estimators=1600,
            learning_rate=0.025,
            max_depth=5,
            min_child_weight=50,
            subsample=0.80,
            colsample_bytree=0.55,
            reg_alpha=1.5,
            reg_lambda=8.0,
            scale_pos_weight=2.8,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=60,
            n_jobs=-1,
            random_state=42 + f,
        )
        clf.fit(
            X_tr.iloc[tr_idx],
            y_tr[tr_idx],
            eval_set=[(X_tr.iloc[va_idx], y_tr[va_idx])],
            verbose=False,
        )
        oof[va_idx] = clf.predict_proba(X_tr.iloc[va_idx])[:, 1]
        te_folds[f] = clf.predict_proba(X_te)[:, 1]
    return oof, te_folds


def fit_catboost_5fold(X_tr: pd.DataFrame, y_tr: np.ndarray, groups: np.ndarray, X_te: pd.DataFrame):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    te_folds = np.zeros((5, len(X_te)), dtype=np.float64)
    for f, (tr_idx, va_idx) in enumerate(gkf.split(X_tr, y_tr, groups=groups)):
        clf = CatBoostClassifier(
            iterations=1800,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=8.0,
            scale_pos_weight=2.8,
            eval_metric="PRAUC",
            random_seed=42 + f,
            thread_count=-1,
            verbose=False,
        )
        clf.fit(
            X_tr.iloc[tr_idx],
            y_tr[tr_idx],
            eval_set=(X_tr.iloc[va_idx], y_tr[va_idx]),
            early_stopping_rounds=60,
            verbose=False,
        )
        oof[va_idx] = clf.predict_proba(X_tr.iloc[va_idx])[:, 1]
        te_folds[f] = clf.predict_proba(X_te)[:, 1]
    return oof, te_folds


def fit_dv24h_regressor(X_tr: pd.DataFrame, dv_tr: np.ndarray, groups: np.ndarray, X_te: pd.DataFrame, dv_te: np.ndarray):
    gkf = GroupKFold(n_splits=5)
    oof_dv = np.zeros(len(dv_tr), dtype=np.float64)
    te_folds = np.zeros((5, len(X_te)), dtype=np.float64)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": 42,
        "learning_rate": 0.025,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }
    for f, (tr_idx, va_idx) in enumerate(gkf.split(X_tr, dv_tr, groups=groups)):
        dtr = lgb.Dataset(X_tr.iloc[tr_idx], label=dv_tr[tr_idx])
        dva = lgb.Dataset(X_tr.iloc[va_idx], label=dv_tr[va_idx], reference=dtr)
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=1600,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_dv[va_idx] = bst.predict(X_tr.iloc[va_idx], num_iteration=bst.best_iteration)
        te_folds[f] = bst.predict(X_te, num_iteration=bst.best_iteration)

    te_dv = np.mean(te_folds, axis=0)
    return {
        "oof_mae_kt": float(mean_absolute_error(dv_tr, oof_dv)),
        "oof_rmse_kt": float(np.sqrt(mean_squared_error(dv_tr, oof_dv))),
        "oof_r2": float(r2_score(dv_tr, oof_dv)),
        "test_mae_kt": float(mean_absolute_error(dv_te, te_dv)),
        "test_rmse_kt": float(np.sqrt(mean_squared_error(dv_te, te_dv))),
        "test_r2": float(r2_score(dv_te, te_dv)),
        "test_corr": float(np.corrcoef(dv_te, te_dv)[0, 1]),
    }, te_dv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.time()
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")

    bm4_features = s7.BM3_FEATURES + s11.OCEAN_FEATURES + s11.TENDENCY_FEATURES + s11.PMW_FEATURES
    old_cnn = set(s7.SAT_CNN_FEATURES) | {"sat_cnn_logit_tend_6h", "sat_cnn_logit_mean_12h"}
    bm5_features = [f for f in bm4_features if f not in old_cnn] + s13.PHYS_ERA5_FEATURES + s13.SHEAR_REL_IR_FEATURES + s13.OCEAN_COUPLING_FEATURES + s13.SAT_V2_FEATURES

    df = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    clean = df.dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].reset_index(drop=True)
    test_df = clean[clean["SEASON"] >= 2020].reset_index(drop=True)

    X_tr, X_te = train_df[bm5_features], test_df[bm5_features]
    y_tr = train_df["ri_24h"].astype(int).values
    y_te = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values
    bs_clim = float(np.mean((y_te - float(y_tr.mean())) ** 2))

    # Load baseline BM2, BM4, BM5-LGBM
    _, p2 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_enriched.db")
    _, p4 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v2.db")
    _, p5 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v3.db")

    print("1/4 Evaluating BM2, BM4, BM5-LGBM...", flush=True)
    res2 = s7.evaluate_model_with_early_stop(train_df[s7.BM2_FEATURES], y_tr, groups, test_df[s7.BM2_FEATURES], y_te, p2, bs_clim)
    res4 = s7.evaluate_model_with_early_stop(train_df[bm4_features], y_tr, groups, test_df[bm4_features], y_te, p4, bs_clim)
    res5_lgb = s7.evaluate_model_with_early_stop(X_tr, y_tr, groups, X_te, y_te, p5, bs_clim)
    oof_lgb_raw, te_lgb_folds = fit_lgbm_5fold(X_tr, y_tr, groups, X_te, p5)
    cal_oof_lgb, cal_te_lgb, _ = fit_platt_and_threshold(oof_lgb_raw, y_tr, groups, te_lgb_folds)

    print("2/4 Fitting 5-fold BM5-XGBoost...", flush=True)
    oof_xgb_raw, te_xgb_folds = fit_xgb_5fold(X_tr, y_tr, groups, X_te)
    cal_oof_xgb, cal_te_xgb, thr_xgb = fit_platt_and_threshold(oof_xgb_raw, y_tr, groups, te_xgb_folds)

    print("3/4 Fitting 5-fold BM5-CatBoost...", flush=True)
    oof_cat_raw, te_cat_folds = fit_catboost_5fold(X_tr, y_tr, groups, X_te)
    cal_oof_cat, cal_te_cat, thr_cat = fit_platt_and_threshold(oof_cat_raw, y_tr, groups, te_cat_folds)

    print("4/4 Fitting leak-free 5-fold Calibrated Meta-Ensemble (BM5-Ens: LGBM + XGB + CatBoost)...", flush=True)
    eps = 1e-6
    Z_oof = np.column_stack([
        logit(np.clip(cal_oof_lgb, eps, 1 - eps)),
        logit(np.clip(cal_oof_xgb, eps, 1 - eps)),
        logit(np.clip(cal_oof_cat, eps, 1 - eps)),
    ])
    Z_te = np.column_stack([
        logit(np.clip(cal_te_lgb, eps, 1 - eps)),
        logit(np.clip(cal_te_xgb, eps, 1 - eps)),
        logit(np.clip(cal_te_cat, eps, 1 - eps)),
    ])
    gkf = GroupKFold(n_splits=5)
    cal_oof_ens = np.zeros(len(y_tr), dtype=np.float64)
    cal_te_ens_folds = np.zeros((5, len(y_te)), dtype=np.float64)
    meta_coefs = []
    for f, (tr_idx, va_idx) in enumerate(gkf.split(Z_oof, y_tr, groups=groups)):
        meta = LogisticRegression(C=0.5, solver="lbfgs")
        meta.fit(Z_oof[tr_idx], y_tr[tr_idx])
        cal_oof_ens[va_idx] = meta.predict_proba(Z_oof[va_idx])[:, 1]
        cal_te_ens_folds[f] = meta.predict_proba(Z_te)[:, 1]
        meta_coefs.append(meta.coef_[0])

    cal_te_ens = np.mean(cal_te_ens_folds, axis=0)
    mean_coef = np.mean(meta_coefs, axis=0)

    # Best OOF F1 threshold for BM5-Ens
    thr_ens, best_f1 = 0.25, -1.0
    for thr in np.linspace(0.05, 0.70, 131):
        pred = (cal_oof_ens >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_tr == 1)))
        fp = int(np.sum((pred == 1) & (y_tr == 0)))
        fn = int(np.sum((pred == 0) & (y_tr == 1)))
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            thr_ens = float(thr)

    # Isotonic sensitivity check on BM5-Ens (pure OOF-fit per fold)
    iso_te_folds = np.zeros((5, len(y_te)), dtype=np.float64)
    raw_ens_oof = expit(np.mean(Z_oof, axis=1))
    raw_ens_te = expit(np.mean(Z_te, axis=1))
    for f, (tr_idx, _) in enumerate(gkf.split(raw_ens_oof[:, None], y_tr, groups=groups)):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_ens_oof[tr_idx], y_tr[tr_idx])
        iso_te_folds[f] = iso.predict(raw_ens_te)
    iso_te_ens = np.mean(iso_te_folds, axis=0)

    # 24h intensity-change regression head
    print("Evaluating 24h intensity-change regression (dv_24h)...", flush=True)
    dv_metrics, dv_pred_te = fit_dv24h_regressor(
        X_tr, train_df["dv_24h"].to_numpy(dtype=np.float64), groups, X_te, test_df["dv_24h"].to_numpy(dtype=np.float64)
    )

    m_lgb = s11.compute_subset_metrics(y_te, res5_lgb["cal_test"], res5_lgb["metrics"]["threshold"], bs_clim)
    m_xgb = s11.compute_subset_metrics(y_te, cal_te_xgb, thr_xgb, bs_clim)
    m_cat = s11.compute_subset_metrics(y_te, cal_te_cat, thr_cat, bs_clim)
    m_ens = s11.compute_subset_metrics(y_te, cal_te_ens, thr_ens, bs_clim)
    m_lgb["ece"] = expected_calibration_error(y_te, res5_lgb["cal_test"])
    m_xgb["ece"] = expected_calibration_error(y_te, cal_te_xgb)
    m_cat["ece"] = expected_calibration_error(y_te, cal_te_cat)
    m_ens["ece"] = expected_calibration_error(y_te, cal_te_ens)
    m_ens["iso_brier"] = float(brier_score_loss(y_te, iso_te_ens))
    m_ens["iso_bss"] = float(1.0 - m_ens["iso_brier"] / bs_clim)
    m_ens["iso_ece"] = expected_calibration_error(y_te, iso_te_ens)

    # Storm-block bootstrap comparisons
    sids_te = test_df["SID"].values
    boot_ens_v_lgb = s7.storm_block_bootstrap(y_te, sids_te, res5_lgb["cal_test"], cal_te_ens, n_boot=args.n_boot)
    boot_ens_v_bm4 = s7.storm_block_bootstrap(y_te, sids_te, res4["cal_test"], cal_te_ens, n_boot=args.n_boot)
    boot_ens_v_bm2 = s7.storm_block_bootstrap(y_te, sids_te, res2["cal_test"], cal_te_ens, n_boot=args.n_boot)

    # SHIPS matched 2020-2021 comparison for BM5-Ens
    ships_cmp_ens = s11.evaluate_ships_comparison(s7, clean, cal_te_ens, test_df, thr_ens)

    # Save full test predictions v4
    out_preds = test_df[[
        "SID", "SEASON", "ISO_TIME", "NAME", "TRACK_TYPE", "LAT", "LON", "USA_WIND", "dv_24h", "ri_24h",
        "is_finalized_track", "era5_shear_850_200", "era5_pot_gap_kt", "era5_vent_index", "godas_tchp_kj", "irwin_ul_200km",
    ]].copy()
    out_preds["p_bm2"] = res2["cal_test"]
    out_preds["p_bm4"] = res4["cal_test"]
    out_preds["p_bm5_lgb"] = res5_lgb["cal_test"]
    out_preds["p_bm5_xgb"] = cal_te_xgb
    out_preds["p_bm5_cat"] = cal_te_cat
    out_preds["p_bm5_ens"] = cal_te_ens
    out_preds["dv24h_pred_lgb"] = dv_pred_te
    out_preds.to_parquet(f"{BASE}/checkpoints/test_preds_v4_{args.basin}.parquet", index=False)

    # Stratified breakdowns (Year-by-Year, Initial Intensity, Wind Shear, Track Finalization)
    def eval_regimes(mask_dict):
        rows = []
        for rname, msk in mask_dict.items():
            if int(np.sum(msk)) < 20 or int(np.sum(y_te[msk])) < 3:
                continue
            bsc = float(np.mean((y_te[msk] - float(y_tr.mean())) ** 2))
            r_bm2 = s11.compute_subset_metrics(y_te[msk], res2["cal_test"][msk], res2["metrics"]["threshold"], bsc)
            r_lgb = s11.compute_subset_metrics(y_te[msk], res5_lgb["cal_test"][msk], res5_lgb["metrics"]["threshold"], bsc)
            r_ens = s11.compute_subset_metrics(y_te[msk], cal_te_ens[msk], thr_ens, bsc)
            rows.append({"regime": rname, "n": int(np.sum(msk)), "ri_n": int(np.sum(y_te[msk])), "bm2": r_bm2, "bm5_lgb": r_lgb, "bm5_ens": r_ens})
        return rows

    yr_masks = {f"Year {yr}": (test_df["SEASON"].values == yr) for yr in sorted(test_df["SEASON"].unique())}
    v0 = test_df["USA_WIND"].values
    int_masks = {
        "TD (<=33 kt)": v0 <= 33,
        "TS (34-63 kt)": (v0 >= 34) & (v0 <= 63),
        "TY Cat 1-2 (64-95 kt)": (v0 >= 64) & (v0 <= 95),
        "Major TY (>=96 kt)": v0 >= 96,
    }
    sh0 = test_df["era5_shear_850_200"].values
    sh_masks = {
        "Low Shear (<=7.5 m/s)": sh0 <= 7.5,
        "Mod Shear (7.5-12.5 m/s)": (sh0 > 7.5) & (sh0 <= 12.5),
        "High Shear (>12.5 m/s)": sh0 > 12.5,
    }
    fin_m = test_df["is_finalized_track"].values.astype(bool)
    track_masks = {"Finalized (2020-2024)": fin_m, "Provisional (2025-2026)": ~fin_m}

    yr_rows = eval_regimes(yr_masks)
    int_rows = eval_regimes(int_masks)
    sh_rows = eval_regimes(sh_masks)
    tr_rows = eval_regimes(track_masks)

    lines = [
        "# Tropical Cyclone Rapid Intensification (WP) — Multi-Model Ensemble & Operational Regime Audit (`BM5-Ens`)",
        "",
        "## 1. Multi-Architecture Comparison (`SEASON >= 2020`, `75` Features, `n = 4,266`)",
        f"- **Meta-Stacker Weights (LGBM / XGB / CatBoost):** `[{mean_coef[0]:.3f}, {mean_coef[1]:.3f}, {mean_coef[2]:.3f}]` (strictly OOF logistic fusion)",
        f"- **Calibration Comparison (`BM5-Ens`):** Platt Brier=`{m_ens['brier']:.5f}` (ECE=`{m_ens['ece']:.4f}`) vs Isotonic Brier=`{m_ens['iso_brier']:.5f}` (ECE=`{m_ens['iso_ece']:.4f}`)",
        "",
        "| Model Family | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| BM5-LightGBM (Optuna 150) | {m_lgb['pr_auc']:.4f} | {m_lgb['roc_auc']:.4f} | {m_lgb['bss']:.4f} | {m_lgb['ece']:.4f} | {m_lgb['pod']:.4f} | {m_lgb['far']:.4f} | {m_lgb['csi']:.4f} | {m_lgb['f1']:.4f} |",
        f"| BM5-XGBoost (Hist) | {m_xgb['pr_auc']:.4f} | {m_xgb['roc_auc']:.4f} | {m_xgb['bss']:.4f} | {m_xgb['ece']:.4f} | {m_xgb['pod']:.4f} | {m_xgb['far']:.4f} | {m_xgb['csi']:.4f} | {m_xgb['f1']:.4f} |",
        f"| BM5-CatBoost | {m_cat['pr_auc']:.4f} | {m_cat['roc_auc']:.4f} | {m_cat['bss']:.4f} | {m_cat['ece']:.4f} | {m_cat['pod']:.4f} | {m_cat['far']:.4f} | {m_cat['csi']:.4f} | {m_cat['f1']:.4f} |",
        f"| **BM5-Ensemble (LGB+XGB+CB)** | **{m_ens['pr_auc']:.4f}** | **{m_ens['roc_auc']:.4f}** | **{m_ens['bss']:.4f}** | **{m_ens['ece']:.4f}** | **{m_ens['pod']:.4f}** | **{m_ens['far']:.4f}** | **{m_ens['csi']:.4f}** | **{m_ens['f1']:.4f}** |",
        "",
        "## 2. Paired Storm-Block Bootstrap (`10,000` iterations)",
        f"- **`BM5-Ens − BM5-LGBM`:** `{boot_ens_v_lgb['point_delta']:+.4f}` (95% CI: `[{boot_ens_v_lgb['ci_low']:+.4f}, {boot_ens_v_lgb['ci_high']:+.4f}]`, 1-sided p={boot_ens_v_lgb['p_value_one_sided']:.4f})",
        f"- **`BM5-Ens − BM4`:** `{boot_ens_v_bm4['point_delta']:+.4f}` (95% CI: `[{boot_ens_v_bm4['ci_low']:+.4f}, {boot_ens_v_bm4['ci_high']:+.4f}]`, 1-sided p={boot_ens_v_bm4['p_value_one_sided']:.4f})",
        f"- **`BM5-Ens − BM2`:** `{boot_ens_v_bm2['point_delta']:+.4f}` (95% CI: `[{boot_ens_v_bm2['ci_low']:+.4f}, {boot_ens_v_bm2['ci_high']:+.4f}]`, 1-sided p={boot_ens_v_bm2['p_value_one_sided']:.4f})",
    ]
    if ships_cmp_ens:
        bs = ships_cmp_ens["bootstrap_bm4_vs_ships"]
        ms = ships_cmp_ens["ships_lgbm"]
        me = ships_cmp_ens["bm4_on_same_rows"]
        lines += [
            f"- **`BM5-Ens − SHIPS-LGBM (2020–2021, n={ships_cmp_ens['n_test_2020_2021']})`:** `{me['pr_auc']:.4f}` vs `{ms['pr_auc']:.4f}` (`Δ = {bs['point_delta']:+.4f}`, 95% CI `[{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]`, p={bs['p_value_one_sided']:.4f})",
        ]

    lines += [
        "",
        "## 3. Continuous 24h Intensity Change (`ΔV_24h`) Regression Head",
        f"- **Held-Out (`SEASON >= 2020`) MAE:** `{dv_metrics['test_mae_kt']:.2f} kt`, **RMSE:** `{dv_metrics['test_rmse_kt']:.2f} kt`, **$R^2$:** `{dv_metrics['test_r2']:.3f}`, **Pearson $r$:** `{dv_metrics['test_corr']:.3f}`",
        "",
        "## 4. Operational Regime Stratification (`BM2` vs `BM5-LGBM` vs `BM5-Ens`)",
        "",
        "| Regime | N (RI events) | BM2 PR-AUC | BM5-LGB PR-AUC | **BM5-Ens PR-AUC** | BM2 CSI | **BM5-Ens CSI** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tr_rows + int_rows + sh_rows + yr_rows:
        lines.append(
            f"| {r['regime']} | {r['n']} ({r['ri_n']}) | {r['bm2']['pr_auc']:.4f} | {r['bm5_lgb']['pr_auc']:.4f} | **{r['bm5_ens']['pr_auc']:.4f}** | {r['bm2']['csi']:.4f} | **{r['bm5_ens']['csi']:.4f}** |"
        )

    rep_text = "\n".join(lines) + "\n"
    rep_path = f"{BASE}/results/evaluation_v4_ensemble_report.md"
    with open(rep_path, "w") as f:
        f.write(rep_text)

    json_path = f"{BASE}/results/evaluation_v4_ensemble_metrics.json"
    with open(json_path, "w") as f:
        json.dump({
            "thresholds": {"bm5_lgb": res5_lgb["metrics"]["threshold"], "bm5_xgb": thr_xgb, "bm5_cat": thr_cat, "bm5_ens": thr_ens},
            "meta_coefs": mean_coef.tolist(),
            "bm5_lgb": m_lgb,
            "bm5_xgb": m_xgb,
            "bm5_cat": m_cat,
            "bm5_ens": m_ens,
            "bootstraps": {"ens_vs_lgb": boot_ens_v_lgb, "ens_vs_bm4": boot_ens_v_bm4, "ens_vs_bm2": boot_ens_v_bm2},
            "ships_comparison_ens": ships_cmp_ens,
            "dv24h_regression": dv_metrics,
            "regimes": {"track": tr_rows, "intensity": int_rows, "shear": sh_rows, "yearly": yr_rows},
        }, f, indent=2)

    print(rep_text, flush=True)
    print(f"Done in {time.time() - t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
