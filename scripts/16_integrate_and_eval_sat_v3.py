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
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

SAT_V3_FEATURES = (
    ["sat_v3_vis_logit", "sat_v3_dv24_pred"]
    + [f"sat_v3_pc{k}" for k in range(1, 17)]
    + ["sat_v3_vis_logit_tend_6h", "sat_v3_vis_logit_mean_12h", "sat_v3_dv24_tend_6h"]
)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_sat_v3_features(df: pd.DataFrame, basin: str) -> pd.DataFrame:
    v3_sat = pd.read_parquet(f"{BASE}/checkpoints/sat_oof_v3_{basin}.parquet")
    v3_sat["ISO_TIME"] = pd.to_datetime(v3_sat["ISO_TIME"]).astype("datetime64[ns]")
    keep_cols = ["SID", "ISO_TIME", "sat_v3_vis_logit", "sat_v3_vis_prob", "sat_v3_dv24_pred"] + [f"sat_v3_pc{k}" for k in range(1, 17)]
    df = df.merge(v3_sat[keep_cols].drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")

    df = df.copy()
    df["_orig_idx"] = np.arange(len(df))
    base = df[["SID", "ISO_TIME", "sat_v3_vis_logit", "sat_v3_dv24_pred"]].copy()

    def _lag(hours: int):
        sh = base.copy()
        sh["ISO_TIME"] = sh["ISO_TIME"] + pd.Timedelta(hours=hours)
        return sh.rename(columns={"sat_v3_vis_logit": f"v3_lg_{hours}", "sat_v3_dv24_pred": f"v3_dv_{hours}"})

    dfs = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    l6 = dfs[["SID", "ISO_TIME"]].merge(_lag(6), on=["SID", "ISO_TIME"], how="left")
    l12 = dfs[["SID", "ISO_TIME"]].merge(_lag(12), on=["SID", "ISO_TIME"], how="left")

    cur_l = dfs["sat_v3_vis_logit"].to_numpy(dtype=np.float64)
    l6_l = l6["v3_lg_6"].to_numpy(dtype=np.float64)
    l12_l = l12["v3_lg_12"].to_numpy(dtype=np.float64)
    dfs["sat_v3_vis_logit_tend_6h"] = (cur_l - l6_l).astype(np.float32)
    dfs["sat_v3_vis_logit_mean_12h"] = np.nanmean(np.vstack([cur_l, l6_l, l12_l]), axis=0).astype(np.float32)
    dfs["sat_v3_dv24_tend_6h"] = (dfs["sat_v3_dv24_pred"].to_numpy(dtype=np.float64) - l6["v3_dv_6"].to_numpy(dtype=np.float64)).astype(np.float32)

    return dfs.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.time()
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")
    s14 = _load_mod("s14", f"{BASE}/scripts/14_eval_bm5_ensemble_and_audits.py")

    df = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"]).astype("datetime64[ns]")
    df = add_sat_v3_features(df, args.basin)
    v4_pq = f"{BASE}/checkpoints/multimodal_v4_{args.basin}.parquet"
    df.to_parquet(v4_pq, index=False)
    print(f"Saved {df.shape} -> {v4_pq}", flush=True)

    bm4_features = s7.BM3_FEATURES + s11.OCEAN_FEATURES + s11.TENDENCY_FEATURES + s11.PMW_FEATURES
    old_cnn = set(s7.SAT_CNN_FEATURES) | {"sat_cnn_logit_tend_6h", "sat_cnn_logit_mean_12h"}
    bm5_features = [f for f in bm4_features if f not in old_cnn] + s13.PHYS_ERA5_FEATURES + s13.SHEAR_REL_IR_FEATURES + s13.OCEAN_COUPLING_FEATURES + s13.SAT_V2_FEATURES
    bm6_features = bm5_features + SAT_V3_FEATURES

    clean = df.dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].reset_index(drop=True)
    test_df = clean[clean["SEASON"] >= 2020].reset_index(drop=True)
    X_tr, X_te = train_df[bm6_features], test_df[bm6_features]
    y_tr = train_df["ri_24h"].astype(int).values
    y_te = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values
    bs_clim = float(np.mean((y_te - float(y_tr.mean())) ** 2))

    _, p5 = s7.load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_v3.db")
    res5_lgb = s7.evaluate_model_with_early_stop(train_df[bm5_features], y_tr, groups, test_df[bm5_features], y_te, p5, bs_clim)
    res6_lgb = s7.evaluate_model_with_early_stop(
        X_tr, y_tr, groups, X_te, y_te, p5, bs_clim, save_model_path=f"{BASE}/checkpoints/best_lgbm_{args.basin}_v4_bm6.txt"
    )
    oof_lgb6, te_lgb6_folds = s14.fit_lgbm_5fold(X_tr, y_tr, groups, X_te, p5)
    cal_oof_lgb6, cal_te_lgb6, _ = s14.fit_platt_and_threshold(oof_lgb6, y_tr, groups, te_lgb6_folds)
    oof_xgb, te_xgb_folds = s14.fit_xgb_5fold(X_tr, y_tr, groups, X_te)
    cal_oof_xgb, cal_te_xgb, thr_xgb = s14.fit_platt_and_threshold(oof_xgb, y_tr, groups, te_xgb_folds)
    oof_cat, te_cat_folds = s14.fit_catboost_5fold(X_tr, y_tr, groups, X_te)
    cal_oof_cat, cal_te_cat, thr_cat = s14.fit_platt_and_threshold(oof_cat, y_tr, groups, te_cat_folds)

    eps = 1e-6
    Z_oof = np.column_stack([
        logit(np.clip(cal_oof_lgb6, eps, 1 - eps)),
        logit(np.clip(cal_oof_xgb, eps, 1 - eps)),
        logit(np.clip(cal_oof_cat, eps, 1 - eps)),
    ])
    Z_te = np.column_stack([
        logit(np.clip(cal_te_lgb6, eps, 1 - eps)),
        logit(np.clip(cal_te_xgb, eps, 1 - eps)),
        logit(np.clip(cal_te_cat, eps, 1 - eps)),
    ])
    gkf = GroupKFold(n_splits=5)
    cal_oof_ens = np.zeros(len(y_tr), dtype=np.float64)
    cal_te_ens_folds = np.zeros((5, len(y_te)), dtype=np.float64)
    for f, (tr_idx, va_idx) in enumerate(gkf.split(Z_oof, y_tr, groups=groups)):
        meta = LogisticRegression(C=0.5, solver="lbfgs")
        meta.fit(Z_oof[tr_idx], y_tr[tr_idx])
        cal_oof_ens[va_idx] = meta.predict_proba(Z_oof[va_idx])[:, 1]
        cal_te_ens_folds[f] = meta.predict_proba(Z_te)[:, 1]
    cal_te_ens = np.mean(cal_te_ens_folds, axis=0)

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

    m5 = s11.compute_subset_metrics(y_te, res5_lgb["cal_test"], res5_lgb["metrics"]["threshold"], bs_clim)
    m6_lgb = s11.compute_subset_metrics(y_te, res6_lgb["cal_test"], res6_lgb["metrics"]["threshold"], bs_clim)
    m6_ens = s11.compute_subset_metrics(y_te, cal_te_ens, thr_ens, bs_clim)
    boot = s7.storm_block_bootstrap(y_te, test_df["SID"].values, res5_lgb["cal_test"], cal_te_ens, n_boot=args.n_boot)

    rep = [
        f"# Benchmark #6 Evaluation (`BM6-Ens`, {len(bm6_features)} features)",
        "",
        "| Model | PR-AUC | ROC-AUC | BSS | POD | FAR | CSI | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| BM5-LGBM (75 feats) | {m5['pr_auc']:.4f} | {m5['roc_auc']:.4f} | {m5['bss']:.4f} | {m5['pod']:.4f} | {m5['far']:.4f} | {m5['csi']:.4f} | {m5['f1']:.4f} |",
        f"| BM6-LGBM (+11-ch Dual-Head CNN, {len(bm6_features)}) | {m6_lgb['pr_auc']:.4f} | {m6_lgb['roc_auc']:.4f} | {m6_lgb['bss']:.4f} | {m6_lgb['pod']:.4f} | {m6_lgb['far']:.4f} | {m6_lgb['csi']:.4f} | {m6_lgb['f1']:.4f} |",
        f"| **BM6-Ensemble (LGB+XGB+CB)** | **{m6_ens['pr_auc']:.4f}** | **{m6_ens['roc_auc']:.4f}** | **{m6_ens['bss']:.4f}** | **{m6_ens['pod']:.4f}** | **{m6_ens['far']:.4f}** | **{m6_ens['csi']:.4f}** | **{m6_ens['f1']:.4f}** |",
        f"- **ΔPR-AUC (`BM6-Ens − BM5-LGBM`):** `{boot['point_delta']:+.4f}` (95% CI: `[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]`, 1-sided p={boot['p_value_one_sided']:.4f})",
    ]
    out_md = f"{BASE}/results/evaluation_v5_bm6_report.md"
    with open(out_md, "w") as f:
        f.write("\n".join(rep) + "\n")
    with open(f"{BASE}/results/evaluation_v5_bm6_metrics.json", "w") as f:
        json.dump({"bm5_lgb": m5, "bm6_lgb": m6_lgb, "bm6_ens": m6_ens, "bootstrap_vs_bm5": boot}, f, indent=2)
    print("\n".join(rep), flush=True)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
