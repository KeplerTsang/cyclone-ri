import argparse
import warnings
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

import os

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)
FEATURES = [
    "LAT", "abs_lat", "LON", "USA_WIND", "USA_PRES",
    "STORM_SPEED", "STORM_DIR", "DIST2LAND",
    "dv_past_6h", "dv_past_12h", "month",
    "era5_sst_c", "era5_sst_anom", "era5_shear_850_200", "era5_rh_700",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--dataset", default="enriched", choices=["labeled", "enriched"])
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    suffix = "_smoke" if args.smoke_test else ""
    df = pd.read_parquet(f"{BASE}/checkpoints/{args.dataset}_{args.basin}{suffix}.parquet")
    feat_cols = [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)

    if args.smoke_test:
        cut = max(1, int(len(df) * 0.8))
        train_df, test_df = df.iloc[:cut].copy(), df.iloc[cut:].copy()
        n_splits, n_trials = 2, 2
    else:
        train_df = df[df["SEASON"] < 2020].copy()
        test_df = df[df["SEASON"] >= 2020].copy()
        n_splits, n_trials = 5, args.trials

    X_train, y_train = train_df[feat_cols], train_df["ri_24h"].values
    groups = train_df["SEASON"].values
    X_test, y_test = test_df[feat_cols], test_df["ri_24h"].values
    use_group_kfold = len(np.unique(groups)) >= n_splits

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
        splitter = GroupKFold(n_splits=n_splits) if use_group_kfold else KFold(n_splits=min(n_splits, len(X_train)), shuffle=False)
        split_iter = splitter.split(X_train, y_train, groups=groups) if use_group_kfold else splitter.split(X_train, y_train)

        oof_preds = np.zeros(len(X_train))
        for tr_idx, va_idx in split_iter:
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train.iloc[tr_idx], y_train[tr_idx],
                eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_preds[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
        if y_train.sum() == 0:
            return 0.0
        return float(average_precision_score(y_train, oof_preds))

    tag = f"{args.basin}_{args.dataset}"
    db_name = f"optuna_{tag}{suffix}.db"
    study = optuna.create_study(
        study_name=f"ri_lgbm_{tag}",
        storage=f"sqlite:///{BASE}/checkpoints/{db_name}",
        load_if_exists=True,
        direction="maximize",
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "objective": "binary",
        "n_estimators": 800,
        "n_jobs": -1,
        "verbosity": -1,
        "random_state": 42,
    }
    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(X_train, y_train)
    final_model.booster_.save_model(f"{BASE}/checkpoints/best_lgbm_{tag}{suffix}.txt")

    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_prauc = 0.0 if y_test.sum() == 0 else float(average_precision_score(y_test, test_probs))
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    best_idx = np.argmax(2 * prec * rec / (prec + rec + 1e-9))

    print(f"Features used ({len(feat_cols)}): {feat_cols}", flush=True)
    print(f"Best CV PR-AUC: {study.best_value:.4f}", flush=True)
    print(f"Held-out Test PR-AUC: {test_prauc:.4f} | POD: {rec[best_idx]:.3f} | FAR: {1.0 - prec[best_idx]:.3f}", flush=True)


if __name__ == "__main__":
    main()
