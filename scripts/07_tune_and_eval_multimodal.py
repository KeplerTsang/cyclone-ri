import argparse
import json
import os
import warnings
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

TRACK_FEATURES = [
    "LAT", "abs_lat", "LON", "USA_WIND", "USA_PRES",
    "STORM_SPEED", "STORM_DIR", "DIST2LAND",
    "dv_past_6h", "dv_past_12h", "month",
]
ERA5_FEATURES = [
    "era5_sst_c", "era5_sst_anom", "era5_shear_850_200", "era5_rh_700",
]
SAT_SUMMARY_FEATURES = [
    "irwin_min_100km", "irwin_mean_100km",
    "irwin_pct_cold_210K_200km", "irwin_azimuthal_sym_200km",
]
SAT_CNN_FEATURES = [
    "sat_cnn_logit", "sat_emb_pc1", "sat_emb_pc2", "sat_emb_pc3", "sat_emb_pc4",
]
BM1_FEATURES = TRACK_FEATURES
BM2_FEATURES = TRACK_FEATURES + ERA5_FEATURES
BM3_FEATURES = BM2_FEATURES + SAT_SUMMARY_FEATURES + SAT_CNN_FEATURES


def load_best_params(db_path: str) -> tuple[str, dict]:
    storage = f"sqlite:///{db_path}"
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        raise RuntimeError(f"No Optuna studies found in {db_path}")
    study_name = summaries[0].study_name
    study = optuna.load_study(study_name=study_name, storage=storage)
    return study_name, study.best_params


def build_multimodal_dataset(basin: str) -> pd.DataFrame:
    enriched = pd.read_parquet(f"{BASE}/checkpoints/enriched_{basin}.parquet")
    enriched["ISO_TIME"] = pd.to_datetime(enriched["ISO_TIME"])

    sat_sum = pd.read_parquet(f"{BASE}/checkpoints/sat_summary_{basin}.parquet")
    sat_sum["ISO_TIME"] = pd.to_datetime(sat_sum["ISO_TIME"])
    sat_sum = sat_sum[["SID", "ISO_TIME", "sat_valid_mask"] + SAT_SUMMARY_FEATURES]

    sat_oof = pd.read_parquet(f"{BASE}/checkpoints/sat_oof_{basin}.parquet")
    sat_oof["ISO_TIME"] = pd.to_datetime(sat_oof["ISO_TIME"])
    sat_oof = sat_oof[["SID", "ISO_TIME"] + SAT_CNN_FEATURES]

    merged = enriched.merge(sat_sum, on=["SID", "ISO_TIME"], how="left")
    merged = merged.merge(sat_oof, on=["SID", "ISO_TIME"], how="left")

    out_path = f"{BASE}/checkpoints/multimodal_{basin}.parquet"
    tmp_path = f"{out_path}.tmp"
    merged.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    print(f"Saved multimodal dataset {merged.shape} -> {out_path}", flush=True)
    return merged


def tune_bm3(df: pd.DataFrame, basin: str, target_trials: int, batch_trials: int) -> tuple[dict, int]:
    clean = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].copy()
    X_train = train_df[BM3_FEATURES]
    y_train = train_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    db_path = f"{BASE}/checkpoints/optuna_{basin}_multimodal.db"
    study = optuna.create_study(
        study_name=f"ri_lgbm_{basin}_multimodal",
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
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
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
                model = lgb.LGBMClassifier(**params)
                model.fit(
                    X_train.iloc[tr_idx],
                    y_train[tr_idx],
                    eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                oof_preds[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            return float(average_precision_score(y_train, oof_preds))

        print(f"Running {to_run} Optuna trials (already completed={completed}/{target_trials})...", flush=True)
        study.optimize(objective, n_trials=to_run)

    print(f"BM3 Best CV PR-AUC: {study.best_value:.4f}", flush=True)
    return study.best_params, len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])


def evaluate_model_with_early_stop(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    best_params: dict,
    bs_clim: float,
    save_model_path: str | None = None,
) -> dict:
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_train, y_train, groups=groups))

    cv_params = {
        **best_params,
        "objective": "binary",
        "metric": "average_precision",
        "n_estimators": 1500,
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }

    raw_oof = np.zeros(len(X_train), dtype=np.float64)
    best_iters = []
    for tr_idx, va_idx in splits:
        m = lgb.LGBMClassifier(**cv_params)
        m.fit(
            X_train.iloc[tr_idx],
            y_train[tr_idx],
            eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_iters.append(int(m.best_iteration_ or cv_params["n_estimators"]))
        raw_oof[va_idx] = m.predict_proba(X_train.iloc[va_idx])[:, 1]

    med_iter = max(50, int(np.median(best_iters)))
    mean_iter = float(np.mean(best_iters))

    # Refit final booster with median CV early-stopped iteration count
    refit_params = {
        **best_params,
        "objective": "binary",
        "n_estimators": med_iter,
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }
    final_model = lgb.LGBMClassifier(**refit_params)
    final_model.fit(X_train, y_train)
    if save_model_path:
        final_model.booster_.save_model(save_model_path)

    raw_test = final_model.predict_proba(X_test)[:, 1]

    # Compare Isotonic Regression vs. Platt/Sigmoid Calibration (OOF cross-fitted)
    def safe_logit(p):
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    iso_oof = np.zeros(len(X_train), dtype=np.float64)
    platt_oof = np.zeros(len(X_train), dtype=np.float64)
    iso_models, platt_models = [], []

    for tr_idx, va_idx in splits:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_oof[tr_idx], y_train[tr_idx])
        iso_oof[va_idx] = iso.predict(raw_oof[va_idx])
        iso_models.append(iso)

        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(safe_logit(raw_oof[tr_idx]), y_train[tr_idx])
        platt_oof[va_idx] = lr.predict_proba(safe_logit(raw_oof[va_idx]))[:, 1]
        platt_models.append(lr)

    iso_test = np.mean([m.predict(raw_test) for m in iso_models], axis=0)
    platt_test = np.mean([m.predict_proba(safe_logit(raw_test))[:, 1] for m in platt_models], axis=0)

    oof_brier_iso = float(brier_score_loss(y_train, iso_oof))
    oof_brier_platt = float(brier_score_loss(y_train, platt_oof))

    # Select best calibrator by OOF Brier Score (typically Isotonic or Platt)
    best_cal_name = "isotonic" if oof_brier_iso <= oof_brier_platt else "platt"
    cal_oof = iso_oof if best_cal_name == "isotonic" else platt_oof
    cal_test = iso_test if best_cal_name == "isotonic" else platt_test

    prec, rec, thresholds = precision_recall_curve(y_train, cal_oof)
    f1_scores = (2.0 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    opt_thresh = float(thresholds[best_idx])
    oof_f1 = float(f1_scores[best_idx])

    y_pred = (cal_test >= opt_thresh).astype(int)
    tp = int(((y_pred == 1) & (y_test == 1)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    fn = int(((y_pred == 0) & (y_test == 1)).sum())

    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    brier_iso = float(brier_score_loss(y_test, iso_test))
    brier_platt = float(brier_score_loss(y_test, platt_test))
    brier_best = float(brier_score_loss(y_test, cal_test))
    bss = 1.0 - (brier_best / bs_clim)

    return {
        "metrics": {
            "median_best_iteration": med_iter,
            "mean_best_iteration": round(mean_iter, 1),
            "fold_best_iterations": best_iters,
            "best_calibrator": best_cal_name,
            "oof_brier_isotonic": oof_brier_iso,
            "oof_brier_platt": oof_brier_platt,
            "oof_f1": oof_f1,
            "pr_auc_raw": float(average_precision_score(y_test, raw_test)),
            "pr_auc_cal": float(average_precision_score(y_test, cal_test)),
            "pr_auc_iso": float(average_precision_score(y_test, iso_test)),
            "pr_auc_platt": float(average_precision_score(y_test, platt_test)),
            "roc_auc_raw": float(roc_auc_score(y_test, raw_test)),
            "roc_auc_cal": float(roc_auc_score(y_test, cal_test)),
            "brier_score": brier_best,
            "brier_iso": brier_iso,
            "brier_platt": brier_platt,
            "bss": float(bss),
            "bss_iso": float(1.0 - brier_iso / bs_clim),
            "bss_platt": float(1.0 - brier_platt / bs_clim),
            "threshold": opt_thresh,
            "pod": float(pod),
            "far": float(far),
            "csi": float(csi),
            "f1": float(f1),
        },
        "raw_test": raw_test,
        "cal_test": cal_test,
        "booster": final_model.booster_,
    }


def storm_block_bootstrap(
    y_true: np.ndarray,
    sids: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Paired storm-block bootstrap (resampling unique SIDs with replacement)."""
    rng = np.random.default_rng(seed)
    uniq_sids = np.unique(sids)
    sid_to_idx = [np.where(sids == s)[0] for s in uniq_sids]
    n_storms = len(uniq_sids)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_storms, size=n_storms)
        idx = np.concatenate([sid_to_idx[c] for c in chosen])
        while y_true[idx].sum() == 0:
            chosen = rng.integers(0, n_storms, size=n_storms)
            idx = np.concatenate([sid_to_idx[c] for c in chosen])
        ap_a = average_precision_score(y_true[idx], probs_a[idx])
        ap_b = average_precision_score(y_true[idx], probs_b[idx])
        deltas[b] = ap_b - ap_a

    point = float(average_precision_score(y_true, probs_b) - average_precision_score(y_true, probs_a))
    p_one = float(np.mean(deltas <= 0.0))
    p_two = float(min(1.0, 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    return {
        "n_storms": int(n_storms),
        "n_boot": int(n_boot),
        "point_delta": point,
        "boot_mean_delta": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value_one_sided": p_one,
        "p_value_two_sided": p_two,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--batch-trials", type=int, default=0, help="Run at most N trials in this invocation (0=run to --trials)")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(f"{BASE}/results", exist_ok=True)
    multimodal_path = f"{BASE}/checkpoints/multimodal_{args.basin}.parquet"
    if not os.path.exists(multimodal_path) or not args.eval_only:
        df = build_multimodal_dataset(args.basin)
    else:
        df = pd.read_parquet(multimodal_path)

    if not args.eval_only:
        params3, completed = tune_bm3(df, args.basin, args.trials, args.batch_trials)
        if completed < args.trials:
            print(f"Tuning checkpoint saved ({completed}/{args.trials} trials). Re-run to continue.", flush=True)
            return
    else:
        _, params3 = load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_multimodal.db")

    _, params1 = load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}.db")
    _, params2 = load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_enriched.db")

    clean = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
    train_df = clean[clean["SEASON"] < 2020].copy()
    test_df = clean[clean["SEASON"] >= 2020].copy()
    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values
    test_sids = test_df["SID"].values

    p_clim_train = float(y_train.mean())
    bs_clim = float(np.mean((y_test - p_clim_train) ** 2))

    res1 = evaluate_model_with_early_stop(
        train_df[BM1_FEATURES], y_train, groups, test_df[BM1_FEATURES], y_test, params1, bs_clim
    )
    res2 = evaluate_model_with_early_stop(
        train_df[BM2_FEATURES], y_train, groups, test_df[BM2_FEATURES], y_test, params2, bs_clim
    )
    res3 = evaluate_model_with_early_stop(
        train_df[BM3_FEATURES], y_train, groups, test_df[BM3_FEATURES], y_test, params3, bs_clim,
        save_model_path=f"{BASE}/checkpoints/best_lgbm_{args.basin}_multimodal.txt",
    )

    # 10,000-iteration paired storm-block bootstrap
    boot_3v2_raw = storm_block_bootstrap(y_test, test_sids, res2["raw_test"], res3["raw_test"], n_boot=args.n_boot)
    boot_3v2_cal = storm_block_bootstrap(y_test, test_sids, res2["cal_test"], res3["cal_test"], n_boot=args.n_boot)
    boot_3v1_raw = storm_block_bootstrap(y_test, test_sids, res1["raw_test"], res3["raw_test"], n_boot=args.n_boot)
    boot_3v1_cal = storm_block_bootstrap(y_test, test_sids, res1["cal_test"], res3["cal_test"], n_boot=args.n_boot)
    boot_2v1_raw = storm_block_bootstrap(y_test, test_sids, res1["raw_test"], res2["raw_test"], n_boot=args.n_boot)

    # SHAP feature attributions for BM3 on held-out SEASON >= 2020
    explainer = shap.TreeExplainer(res3["booster"])
    shap_values = explainer.shap_values(test_df[BM3_FEATURES])
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    total_shap = float(mean_abs_shap.sum())

    def cat_of(f):
        if f in ERA5_FEATURES:
            return "ERA5"
        if f in SAT_SUMMARY_FEATURES:
            return "Satellite IR (Physical)"
        if f in SAT_CNN_FEATURES:
            return "Satellite CNN (OOF)"
        return "Track/Motion"

    shap_df = (
        pd.DataFrame({
            "feature": BM3_FEATURES,
            "category": [cat_of(f) for f in BM3_FEATURES],
            "mean_abs_shap": mean_abs_shap,
            "pct_contribution": 100.0 * mean_abs_shap / (total_shap + 1e-12),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)
    shap_df = shap_df[["rank", "feature", "category", "mean_abs_shap", "pct_contribution"]]

    m1, m2, m3 = res1["metrics"], res2["metrics"], res3["metrics"]

    bm3_lines = [
        "",
        "---",
        "",
        "## Benchmark #3 (`BM3: Track + ERA5 + Satellite`) & 3-Way Comparison (`SEASON >= 2020`)",
        f"- **Refit Iteration Policy:** Median CV early-stopped `best_iteration_` (`BM1={m1['median_best_iteration']}`, `BM2={m2['median_best_iteration']}`, `BM3={m3['median_best_iteration']}`)",
        f"- **Calibration Selection (OOF Brier):** `BM1={m1['best_calibrator']}` (Iso={m1['oof_brier_isotonic']:.5f} vs Platt={m1['oof_brier_platt']:.5f}), `BM2={m2['best_calibrator']}` (Iso={m2['oof_brier_isotonic']:.5f} vs Platt={m2['oof_brier_platt']:.5f}), `BM3={m3['best_calibrator']}` (Iso={m3['oof_brier_isotonic']:.5f} vs Platt={m3['oof_brier_platt']:.5f})",
        "",
        "| Metric | BM1 (Track, 11) | BM2 (Track+ERA5, 15) | BM3 (Track+ERA5+Sat, 24) | Δ (BM3 − BM2) | Δ (BM3 − BM1) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| PR-AUC (raw booster) | {m1['pr_auc_raw']:.4f} | {m2['pr_auc_raw']:.4f} | {m3['pr_auc_raw']:.4f} | {m3['pr_auc_raw']-m2['pr_auc_raw']:+.4f} | {m3['pr_auc_raw']-m1['pr_auc_raw']:+.4f} |",
        f"| PR-AUC (best calibrated) | {m1['pr_auc_cal']:.4f} | {m2['pr_auc_cal']:.4f} | {m3['pr_auc_cal']:.4f} | {m3['pr_auc_cal']-m2['pr_auc_cal']:+.4f} | {m3['pr_auc_cal']-m1['pr_auc_cal']:+.4f} |",
        f"| ROC-AUC (calibrated) | {m1['roc_auc_cal']:.4f} | {m2['roc_auc_cal']:.4f} | {m3['roc_auc_cal']:.4f} | {m3['roc_auc_cal']-m2['roc_auc_cal']:+.4f} | {m3['roc_auc_cal']-m1['roc_auc_cal']:+.4f} |",
        f"| Brier Score (best cal) | {m1['brier_score']:.5f} | {m2['brier_score']:.5f} | {m3['brier_score']:.5f} | {m3['brier_score']-m2['brier_score']:+.5f} | {m3['brier_score']-m1['brier_score']:+.5f} |",
        f"| Brier Skill Score (BSS) | {m1['bss']:.4f} | {m2['bss']:.4f} | {m3['bss']:.4f} | {m3['bss']-m2['bss']:+.4f} | {m3['bss']-m1['bss']:+.4f} |",
        f"| Operating Threshold | {m1['threshold']:.4f} | {m2['threshold']:.4f} | {m3['threshold']:.4f} | {m3['threshold']-m2['threshold']:+.4f} | {m3['threshold']-m1['threshold']:+.4f} |",
        f"| POD (Recall) | {m1['pod']:.4f} | {m2['pod']:.4f} | {m3['pod']:.4f} | {m3['pod']-m2['pod']:+.4f} | {m3['pod']-m1['pod']:+.4f} |",
        f"| FAR (1 − Precision) | {m1['far']:.4f} | {m2['far']:.4f} | {m3['far']:.4f} | {m3['far']-m2['far']:+.4f} | {m3['far']-m1['far']:+.4f} |",
        f"| CSI | {m1['csi']:.4f} | {m2['csi']:.4f} | {m3['csi']:.4f} | {m3['csi']-m2['csi']:+.4f} | {m3['csi']-m1['csi']:+.4f} |",
        f"| F1 Score | {m1['f1']:.4f} | {m2['f1']:.4f} | {m3['f1']:.4f} | {m3['f1']-m2['f1']:+.4f} | {m3['f1']-m1['f1']:+.4f} |",
        "",
        f"### Paired Storm-Block Bootstrap 95% CI on ΔPR-AUC ({args.n_boot:,} iterations, {boot_3v2_raw['n_storms']} storms)",
        f"- **BM3 vs. BM2 (raw):** `{boot_3v2_raw['point_delta']:+.4f}` (95% CI: `[{boot_3v2_raw['ci_low']:+.4f}, {boot_3v2_raw['ci_high']:+.4f}]`, 1-sided p={boot_3v2_raw['p_value_one_sided']:.4f}, 2-sided p={boot_3v2_raw['p_value_two_sided']:.4f})",
        f"- **BM3 vs. BM2 (calibrated):** `{boot_3v2_cal['point_delta']:+.4f}` (95% CI: `[{boot_3v2_cal['ci_low']:+.4f}, {boot_3v2_cal['ci_high']:+.4f}]`, 1-sided p={boot_3v2_cal['p_value_one_sided']:.4f}, 2-sided p={boot_3v2_cal['p_value_two_sided']:.4f})",
        f"- **BM3 vs. BM1 (raw):** `{boot_3v1_raw['point_delta']:+.4f}` (95% CI: `[{boot_3v1_raw['ci_low']:+.4f}, {boot_3v1_raw['ci_high']:+.4f}]`, 1-sided p={boot_3v1_raw['p_value_one_sided']:.4f}, 2-sided p={boot_3v1_raw['p_value_two_sided']:.4f})",
        f"- **BM3 vs. BM1 (calibrated):** `{boot_3v1_cal['point_delta']:+.4f}` (95% CI: `[{boot_3v1_cal['ci_low']:+.4f}, {boot_3v1_cal['ci_high']:+.4f}]`, 1-sided p={boot_3v1_cal['p_value_one_sided']:.4f}, 2-sided p={boot_3v1_cal['p_value_two_sided']:.4f})",
        "",
        "### Benchmark #3 SHAP Feature Attribution (`SEASON >= 2020`, 24 features)",
        "",
        "| Rank | Feature | Category | Mean \\|SHAP\\| | Share (%) |",
        "|---:|---|---|---:|---:|",
    ]
    for _, r in shap_df.iterrows():
        bm3_lines.append(
            f"| {int(r['rank'])} | `{r['feature']}` | {r['category']} | {r['mean_abs_shap']:.5f} | {r['pct_contribution']:.2f}% |"
        )

    bm3_md = "\n".join(bm3_lines) + "\n"
    report_path = f"{BASE}/results/evaluation_report.md"
    existing_md = ""
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            existing_md = f.read()
        marker = "\n---\n\n## Benchmark #3"
        if marker in existing_md:
            existing_md = existing_md.split(marker)[0].rstrip() + "\n"
    with open(report_path, "w") as f:
        f.write(existing_md + bm3_md)

    json_path = f"{BASE}/results/evaluation_metrics.json"
    payload = {}
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            payload = json.load(f)
    payload["three_way_comparison"] = {
        "benchmark_1_early_stopped": m1,
        "benchmark_2_early_stopped": m2,
        "benchmark_3": {"best_params": params3, **m3},
        "storm_block_bootstrap": {
            "bm3_vs_bm2_raw": boot_3v2_raw,
            "bm3_vs_bm2_cal": boot_3v2_cal,
            "bm3_vs_bm1_raw": boot_3v1_raw,
            "bm3_vs_bm1_cal": boot_3v1_cal,
            "bm2_vs_bm1_raw": boot_2v1_raw,
        },
        "bm3_shap_attribution": shap_df.to_dict(orient="records"),
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(bm3_md, flush=True)
    print(f"Updated report -> {report_path}", flush=True)
    print(f"Updated JSON   -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
