import argparse
import json
import os
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

TRACK_FEATURES = [
    "LAT",
    "abs_lat",
    "LON",
    "USA_WIND",
    "USA_PRES",
    "STORM_SPEED",
    "STORM_DIR",
    "DIST2LAND",
    "dv_past_6h",
    "dv_past_12h",
    "month",
]
ERA5_FEATURES = [
    "era5_sst_c",
    "era5_sst_anom",
    "era5_shear_850_200",
    "era5_rh_700",
]
ENRICHED_FEATURES = TRACK_FEATURES + ERA5_FEATURES


def load_best_params(db_path: str) -> tuple[str, dict]:
    storage = f"sqlite:///{db_path}"
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        raise RuntimeError(f"No Optuna studies found in {db_path}")
    study_name = summaries[0].study_name
    study = optuna.load_study(study_name=study_name, storage=storage)
    return study_name, study.best_params


def fit_oof_and_calibrator(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    best_params: dict,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[IsotonicRegression], float, float]:
    gkf = GroupKFold(n_splits=n_splits)
    raw_oof = np.zeros(len(X_train), dtype=np.float64)

    clf_params = {
        **best_params,
        "objective": "binary",
        "n_estimators": 800,
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }

    splits = list(gkf.split(X_train, y_train, groups=groups))
    for tr_idx, va_idx in splits:
        model = lgb.LGBMClassifier(**clf_params)
        model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        raw_oof[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]

    cal_oof = np.zeros(len(X_train), dtype=np.float64)
    calibrators: list[IsotonicRegression] = []
    for tr_idx, va_idx in splits:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_oof[tr_idx], y_train[tr_idx])
        cal_oof[va_idx] = iso.predict(raw_oof[va_idx])
        calibrators.append(iso)

    prec, rec, thresholds = precision_recall_curve(y_train, cal_oof)
    f1_scores = (2.0 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    opt_thresh = float(thresholds[best_idx])
    oof_f1 = float(f1_scores[best_idx])
    return raw_oof, cal_oof, calibrators, opt_thresh, oof_f1


def compute_metrics(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    thresh: float,
    bs_clim: float,
) -> dict:
    y_pred = (cal_probs >= thresh).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    brier = float(brier_score_loss(y_true, cal_probs))
    bss = 1.0 - (brier / bs_clim) if bs_clim > 0 else 0.0

    return {
        "pr_auc_raw": float(average_precision_score(y_true, raw_probs)),
        "pr_auc_cal": float(average_precision_score(y_true, cal_probs)),
        "roc_auc_raw": float(roc_auc_score(y_true, raw_probs)),
        "roc_auc_cal": float(roc_auc_score(y_true, cal_probs)),
        "brier_score": brier,
        "bss": float(bss),
        "threshold": float(thresh),
        "pod": float(pod),
        "far": float(far),
        "csi": float(csi),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def paired_bootstrap_delta_prauc(
    y_true: np.ndarray,
    probs_1: np.ndarray,
    probs_2: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_boot, dtype=np.float64)
    ap1_arr = np.empty(n_boot, dtype=np.float64)
    ap2_arr = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        while y_true[idx].sum() == 0:
            idx = rng.integers(0, n, size=n)
        ap1 = average_precision_score(y_true[idx], probs_1[idx])
        ap2 = average_precision_score(y_true[idx], probs_2[idx])
        ap1_arr[b] = ap1
        ap2_arr[b] = ap2
        deltas[b] = ap2 - ap1

    return {
        "point_delta": float(average_precision_score(y_true, probs_2) - average_precision_score(y_true, probs_1)),
        "boot_mean_delta": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value_one_sided": float(np.mean(deltas <= 0.0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    os.makedirs(f"{BASE}/results", exist_ok=True)
    df = pd.read_parquet(f"{BASE}/checkpoints/enriched_{args.basin}.parquet")
    df = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)

    train_df = df[df["SEASON"] < 2020].copy()
    test_df = df[df["SEASON"] >= 2020].copy()
    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    p_clim_train = float(y_train.mean())
    p_clim_test = float(y_test.mean())
    bs_clim = float(np.mean((y_test - p_clim_train) ** 2))

    # Benchmark #1 (11 track/motion features)
    study1, params1 = load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}.db")
    booster1 = lgb.Booster(model_file=f"{BASE}/checkpoints/best_lgbm_{args.basin}.txt")
    X_train_1, X_test_1 = train_df[TRACK_FEATURES], test_df[TRACK_FEATURES]

    raw_oof_1, cal_oof_1, cal1_list, thresh1, oof_f1_1 = fit_oof_and_calibrator(
        X_train_1, y_train, groups, params1
    )
    raw_test_1 = booster1.predict(X_test_1)
    cal_test_1 = np.mean([iso.predict(raw_test_1) for iso in cal1_list], axis=0)
    m1 = compute_metrics(y_test, raw_test_1, cal_test_1, thresh1, bs_clim)

    # Benchmark #2 (11 track + 4 ERA5 features)
    study2, params2 = load_best_params(f"{BASE}/checkpoints/optuna_{args.basin}_enriched.db")
    booster2 = lgb.Booster(model_file=f"{BASE}/checkpoints/best_lgbm_{args.basin}_enriched.txt")
    X_train_2, X_test_2 = train_df[ENRICHED_FEATURES], test_df[ENRICHED_FEATURES]

    raw_oof_2, cal_oof_2, cal2_list, thresh2, oof_f1_2 = fit_oof_and_calibrator(
        X_train_2, y_train, groups, params2
    )
    raw_test_2 = booster2.predict(X_test_2)
    cal_test_2 = np.mean([iso.predict(raw_test_2) for iso in cal2_list], axis=0)
    m2 = compute_metrics(y_test, raw_test_2, cal_test_2, thresh2, bs_clim)

    # 1,000-iteration paired bootstrap on delta PR-AUC
    boot_cal = paired_bootstrap_delta_prauc(y_test, cal_test_1, cal_test_2, n_boot=args.n_boot, seed=42)
    boot_raw = paired_bootstrap_delta_prauc(y_test, raw_test_1, raw_test_2, n_boot=args.n_boot, seed=42)

    # SHAP TreeExplainer for Benchmark #2 on held-out SEASON >= 2020
    explainer = shap.TreeExplainer(booster2)
    shap_values = explainer.shap_values(X_test_2)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    total_shap = float(mean_abs_shap.sum())
    shap_df = (
        pd.DataFrame({
            "feature": ENRICHED_FEATURES,
            "category": ["ERA5" if f in ERA5_FEATURES else "Track/Motion" for f in ENRICHED_FEATURES],
            "mean_abs_shap": mean_abs_shap,
            "pct_contribution": 100.0 * mean_abs_shap / (total_shap + 1e-12),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)
    shap_df = shap_df[["rank", "feature", "category", "mean_abs_shap", "pct_contribution"]]

    # Build Markdown report
    lines = [
        f"# Tropical Cyclone Rapid Intensification ({args.basin}) — Benchmark Evaluation Report",
        "",
        "## Dataset Split & Climatology",
        f"- **Train (`SEASON < 2020`):** {len(train_df):,} rows ({train_df['SID'].nunique()} storms, RI rate = {p_clim_train*100:.2f}%)",
        f"- **Held-out Test (`SEASON >= 2020`):** {len(test_df):,} rows ({test_df['SID'].nunique()} storms, RI rate = {p_clim_test*100:.2f}%)",
        f"- **Climatology Brier Score (`BS_clim` using train base rate):** {bs_clim:.6f}",
        f"- **Calibration & Thresholding:** 5-fold `GroupKFold(SEASON)` OOF `IsotonicRegression` + F1-optimal threshold on calibrated OOF (`BM1={thresh1:.4f}` [OOF F1={oof_f1_1:.4f}], `BM2={thresh2:.4f}` [OOF F1={oof_f1_2:.4f}])",
        "",
        "## Held-Out Test Comparison (`SEASON >= 2020`)",
        "",
        "| Metric | Benchmark #1 (Track/Motion, 11 feats) | Benchmark #2 (Track + ERA5, 15 feats) | Delta (BM2 - BM1) |",
        "|---|---:|---:|---:|",
        f"| PR-AUC (calibrated) | {m1['pr_auc_cal']:.4f} | {m2['pr_auc_cal']:.4f} | {m2['pr_auc_cal'] - m1['pr_auc_cal']:+.4f} |",
        f"| PR-AUC (raw booster) | {m1['pr_auc_raw']:.4f} | {m2['pr_auc_raw']:.4f} | {m2['pr_auc_raw'] - m1['pr_auc_raw']:+.4f} |",
        f"| ROC-AUC (calibrated) | {m1['roc_auc_cal']:.4f} | {m2['roc_auc_cal']:.4f} | {m2['roc_auc_cal'] - m1['roc_auc_cal']:+.4f} |",
        f"| ROC-AUC (raw booster) | {m1['roc_auc_raw']:.4f} | {m2['roc_auc_raw']:.4f} | {m2['roc_auc_raw'] - m1['roc_auc_raw']:+.4f} |",
        f"| Brier Score | {m1['brier_score']:.5f} | {m2['brier_score']:.5f} | {m2['brier_score'] - m1['brier_score']:+.5f} |",
        f"| Brier Skill Score (BSS) | {m1['bss']:.4f} | {m2['bss']:.4f} | {m2['bss'] - m1['bss']:+.4f} |",
        f"| Operating Threshold | {m1['threshold']:.4f} | {m2['threshold']:.4f} | {m2['threshold'] - m1['threshold']:+.4f} |",
        f"| POD (Recall) | {m1['pod']:.4f} | {m2['pod']:.4f} | {m2['pod'] - m1['pod']:+.4f} |",
        f"| FAR (1 - Precision) | {m1['far']:.4f} | {m2['far']:.4f} | {m2['far'] - m1['far']:+.4f} |",
        f"| CSI | {m1['csi']:.4f} | {m2['csi']:.4f} | {m2['csi'] - m1['csi']:+.4f} |",
        f"| F1 Score | {m1['f1']:.4f} | {m2['f1']:.4f} | {m2['f1'] - m1['f1']:+.4f} |",
        "",
        f"## Paired Bootstrap 95% CI on ΔPR-AUC ({args.n_boot} iterations)",
        f"- **Calibrated ΔPR-AUC:** `{boot_cal['point_delta']:+.4f}` (95% CI: `[{boot_cal['ci_low']:+.4f}, {boot_cal['ci_high']:+.4f}]`, one-sided p={boot_cal['p_value_one_sided']:.4f})",
        f"- **Raw Booster ΔPR-AUC:** `{boot_raw['point_delta']:+.4f}` (95% CI: `[{boot_raw['ci_low']:+.4f}, {boot_raw['ci_high']:+.4f}]`, one-sided p={boot_raw['p_value_one_sided']:.4f})",
        "",
        "## Benchmark #2 SHAP Feature Attribution (`SEASON >= 2020`)",
        "",
        "| Rank | Feature | Category | Mean \\|SHAP\\| | Share (%) |",
        "|---:|---|---|---:|---:|",
    ]
    for _, r in shap_df.iterrows():
        lines.append(
            f"| {int(r['rank'])} | `{r['feature']}` | {r['category']} | {r['mean_abs_shap']:.5f} | {r['pct_contribution']:.2f}% |"
        )

    report_md = "\n".join(lines) + "\n"
    report_path = f"{BASE}/results/evaluation_report.md"
    with open(report_path, "w") as f:
        f.write(report_md)

    metrics_payload = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_ri_rate": p_clim_train,
        "test_ri_rate": p_clim_test,
        "bs_clim": bs_clim,
        "benchmark_1": {"study": study1, "best_params": params1, "oof_f1": oof_f1_1, **m1},
        "benchmark_2": {"study": study2, "best_params": params2, "oof_f1": oof_f1_2, **m2},
        "bootstrap_delta_prauc_calibrated": boot_cal,
        "bootstrap_delta_prauc_raw": boot_raw,
        "shap_attribution": shap_df.to_dict(orient="records"),
    }
    json_path = f"{BASE}/results/evaluation_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print(report_md, flush=True)
    print(f"Saved report -> {report_path}", flush=True)
    print(f"Saved JSON   -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
