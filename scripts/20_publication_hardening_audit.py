import argparse
import importlib.util
import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

SAT_V3_COMPACT = [
    "sat_v3_vis_logit",
    "sat_v3_dv24_pred",
    "sat_v3_vis_logit_tend_6h",
    "sat_v3_vis_logit_mean_12h",
    "sat_v3_dv24_tend_6h",
]

SHIPS_CLEAN_FEATURES = [
    "ships_VMAX", "ships_DELV_m12", "ships_DELV_m6", "ships_MSLP",
    "ships_LAT", "ships_LON", "ships_CSST", "ships_RSST",
    "ships_CD20", "ships_CD26", "ships_COHC", "ships_PHCN",
    "ships_RD26", "ships_RHCN", "ships_DTL", "ships_VMPI", "ships_POT_GAP",
    "ships_SHRD", "ships_SHDC", "ships_RHLO", "ships_RHMD", "ships_RHHI",
    "ships_D200", "ships_Z850", "ships_EPOS",
    "ships_IR00_tb_mean", "ships_IR00_tb_std", "ships_IR00_tb_mean_outer",
    "ships_IR00_pct_m20", "ships_IR00_pct_m30", "ships_IR00_pct_m40",
    "ships_IR00_pct_m50", "ships_IR00_pct_m60", "ships_IR00_tb_min",
]


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_over_water_24h_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly over-water across the entire [t, t+24h] forecast window (DIST2LAND>0 & LANDFALL>0)."""
    df = df.copy()
    df["_orig"] = np.arange(len(df))
    dfs = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    ow = np.ones(len(dfs), dtype=bool)
    for h in (0, 6, 12, 18, 24):
        sh = dfs[["SID", "ISO_TIME", "DIST2LAND", "LANDFALL"]].copy()
        sh["ISO_TIME"] = sh["ISO_TIME"] - pd.Timedelta(hours=h)
        m = dfs[["SID", "ISO_TIME"]].merge(sh.drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")
        ow &= (m["DIST2LAND"].fillna(999.0).values > 0) & (m["LANDFALL"].fillna(999.0).values > 0)
    dfs["over_water_24h"] = ow
    dfs["is_finalized_2020_2024"] = (
        (dfs["SEASON"].astype(int) >= 2020)
        & (dfs["SEASON"].astype(int) <= 2024)
        & (~dfs["TRACK_TYPE"].astype(str).str.contains("PROVISIONAL", na=False))
    )
    dfs["is_provisional_2025_2026"] = dfs["SEASON"].astype(int) >= 2025
    return dfs.sort_values("_orig").drop(columns=["_orig"]).reset_index(drop=True)


def load_basin_df(basin: str) -> pd.DataFrame:
    v4_pq = f"{BASE}/checkpoints/multimodal_v4_{basin}.parquet"
    v3_pq = f"{BASE}/checkpoints/multimodal_v3_{basin}.parquet"
    path = v4_pq if os.path.exists(v4_pq) else v3_pq
    df = pd.read_parquet(path)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"]).astype("datetime64[ns]")
    zs_pq = f"{BASE}/checkpoints/sat_oof_v3_zeroshot_{basin}.parquet"
    if "sat_v3_vis_logit" not in df.columns and os.path.exists(zs_pq):
        zs = pd.read_parquet(zs_pq)
        zs["ISO_TIME"] = pd.to_datetime(zs["ISO_TIME"]).astype("datetime64[ns]")
        cols = ["SID", "ISO_TIME"] + [c for c in zs.columns if c not in df.columns]
        df = df.merge(zs[cols].drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")
    df["_basin"] = basin
    df = add_over_water_24h_flag(df)
    df = df.dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)
    return df


def eval_probs(y_true: np.ndarray, probs: np.ndarray, thr: float, s11, s14, clim_rate: float) -> dict:
    bs_clim = float(np.mean((y_true - clim_rate) ** 2))
    m = s11.compute_subset_metrics(y_true, probs, thr, bs_clim)
    m["ece"] = s14.expected_calibration_error(y_true, probs)
    m["threshold"] = float(thr)
    return m


class BudgetReached(Exception):
    pass


_DEADLINE = 0.0


def fit_or_load_ensemble(
    cache_path: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te_dict: dict[str, pd.DataFrame],
    lgb_params: dict,
    s14,
    label: str,
) -> tuple[float, dict[str, np.ndarray]]:
    if os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as d:
            thr = float(d["thr"])
            preds = {k: d[f"p_{k}"] for k in X_te_dict.keys()}
            return thr, preds
    if _DEADLINE > 0.0 and time.time() >= _DEADLINE:
        raise BudgetReached(f"[TIME BUDGET] Stopping cleanly before fitting {label}; re-run to continue.")

    t0 = time.time()
    te_keys = list(X_te_dict.keys())
    X_te_cat = pd.concat([X_te_dict[k] for k in te_keys], ignore_index=True)

    oof_l, te_l_f = s14.fit_lgbm_5fold(X_tr, y_tr, g_tr, X_te_cat, lgb_params)
    cal_oof_l, cal_te_l, _ = s14.fit_platt_and_threshold(oof_l, y_tr, g_tr, te_l_f)

    oof_x, te_x_f = s14.fit_xgb_5fold(X_tr, y_tr, g_tr, X_te_cat)
    cal_oof_x, cal_te_x, _ = s14.fit_platt_and_threshold(oof_x, y_tr, g_tr, te_x_f)

    oof_c, te_c_f = s14.fit_catboost_5fold(X_tr, y_tr, g_tr, X_te_cat)
    cal_oof_c, cal_te_c, _ = s14.fit_platt_and_threshold(oof_c, y_tr, g_tr, te_c_f)

    eps = 1e-6
    Z_oof = np.column_stack([
        logit(np.clip(cal_oof_l, eps, 1 - eps)),
        logit(np.clip(cal_oof_x, eps, 1 - eps)),
        logit(np.clip(cal_oof_c, eps, 1 - eps)),
    ])
    Z_te = np.column_stack([
        logit(np.clip(cal_te_l, eps, 1 - eps)),
        logit(np.clip(cal_te_x, eps, 1 - eps)),
        logit(np.clip(cal_te_c, eps, 1 - eps)),
    ])
    gkf = GroupKFold(n_splits=5)
    cal_oof_e = np.zeros(len(y_tr), dtype=np.float64)
    cal_te_e_f = np.zeros((5, len(X_te_cat)), dtype=np.float64)
    for f, (ti, vi) in enumerate(gkf.split(Z_oof, y_tr, groups=g_tr)):
        meta = LogisticRegression(C=0.5, solver="lbfgs")
        meta.fit(Z_oof[ti], y_tr[ti])
        cal_oof_e[vi] = meta.predict_proba(Z_oof[vi])[:, 1]
        cal_te_e_f[f] = meta.predict_proba(Z_te)[:, 1]
    cal_te_e = np.mean(cal_te_e_f, axis=0)

    thr_e, best_f1 = 0.25, -1.0
    for thr in np.linspace(0.05, 0.70, 131):
        pred = (cal_oof_e >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_tr == 1)))
        fp = int(np.sum((pred == 1) & (y_tr == 0)))
        fn = int(np.sum((pred == 0) & (y_tr == 1)))
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            thr_e = float(thr)

    preds = {}
    pos = 0
    for k in te_keys:
        n_k = len(X_te_dict[k])
        preds[k] = cal_te_e[pos:pos + n_k].astype(np.float64)
        pos += n_k

    save_dict = {"thr": np.array(thr_e, dtype=np.float64)}
    for k, arr in preds.items():
        save_dict[f"p_{k}"] = arr
    np.savez_compressed(cache_path, **save_dict)
    print(f"  [FIT] {label} ({X_tr.shape[1]} feats, n_tr={len(X_tr):,}) in {time.time()-t0:.1f}s (thr={thr_e:.3f})", flush=True)
    return thr_e, preds


def cached_boot(cache_path: str, s7, y, sids, p_base, p_new, n_boot: int) -> dict:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    if _DEADLINE > 0.0 and time.time() >= _DEADLINE:
        raise BudgetReached(f"[TIME BUDGET] Stopping cleanly before bootstrap {os.path.basename(cache_path)}; re-run to continue.")
    res = s7.storm_block_bootstrap(y, sids, p_base, p_new, n_boot=n_boot)
    with open(cache_path, "w") as f:
        json.dump(res, f)
    return res


def fit_or_load_dv24_ensemble(
    cache_path: str,
    X_tr: pd.DataFrame,
    y_dv_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te_dict: dict[str, pd.DataFrame],
) -> dict[str, np.ndarray]:
    if os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as d:
            return {k: d[f"dv_{k}"] for k in X_te_dict.keys()}
    if _DEADLINE > 0.0 and time.time() >= _DEADLINE:
        raise BudgetReached("[TIME BUDGET] Stopping cleanly before dV24h regression; re-run to continue.")

    t0 = time.time()
    te_keys = list(X_te_dict.keys())
    X_te_cat = pd.concat([X_te_dict[k] for k in te_keys], ignore_index=True)
    gkf = GroupKFold(n_splits=5)
    p_lgb = np.zeros(len(X_te_cat), dtype=np.float64)
    p_xgb = np.zeros(len(X_te_cat), dtype=np.float64)
    p_cat = np.zeros(len(X_te_cat), dtype=np.float64)

    for tr_idx, va_idx in gkf.split(X_tr, y_dv_tr, groups=g_tr):
        ml = lgb.LGBMRegressor(
            learning_rate=0.03, num_leaves=45, max_depth=7, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=2.0, n_estimators=2000, n_jobs=-1, verbosity=-1, random_state=42,
        )
        ml.fit(X_tr.iloc[tr_idx], y_dv_tr[tr_idx], eval_set=[(X_tr.iloc[va_idx], y_dv_tr[va_idx])],
               callbacks=[lgb.early_stopping(60, verbose=False)])
        p_lgb += ml.predict(X_te_cat) / 5.0

        mx = xgb.XGBRegressor(
            learning_rate=0.03, max_depth=6, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=3.0,
            n_estimators=2000, tree_method="hist", n_jobs=-1, random_state=42, early_stopping_rounds=60,
        )
        mx.fit(X_tr.iloc[tr_idx], y_dv_tr[tr_idx], eval_set=[(X_tr.iloc[va_idx], y_dv_tr[va_idx])], verbose=False)
        p_xgb += mx.predict(X_te_cat) / 5.0

        mc = CatBoostRegressor(
            iterations=2000, learning_rate=0.035, depth=6, l2_leaf_reg=5.0,
            loss_function="RMSE", random_seed=42, verbose=False, thread_count=-1,
        )
        mc.fit(X_tr.iloc[tr_idx], y_dv_tr[tr_idx], eval_set=(X_tr.iloc[va_idx], y_dv_tr[va_idx]), early_stopping_rounds=60, verbose=False)
        p_cat += mc.predict(X_te_cat) / 5.0

    p_ens = (p_lgb + p_xgb + p_cat) / 3.0
    preds = {}
    pos = 0
    for k in te_keys:
        n_k = len(X_te_dict[k])
        preds[k] = p_ens[pos:pos + n_k]
        pos += n_k
    np.savez_compressed(cache_path, **{f"dv_{k}": v for k, v in preds.items()})
    print(f"  [FIT] Pan-Basin dV24h Regression Ensemble in {time.time()-t0:.1f}s", flush=True)
    return preds


def main():
    global _DEADLINE
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--max-minutes", type=float, default=6.8)
    args = parser.parse_args()

    t_all = time.time()
    _DEADLINE = (t_all + args.max_minutes * 60.0) if args.max_minutes > 0 else 0.0
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")
    s14 = _load_mod("s14", f"{BASE}/scripts/14_eval_bm5_ensemble_and_audits.py")

    cache_dir = f"{BASE}/checkpoints/pub_audit_cache"
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(f"{BASE}/results", exist_ok=True)

    # Symmetric 5-step modality feature ladder
    M1_FEATS = list(s7.TRACK_FEATURES)  # 11
    M2_FEATS = M1_FEATS + list(s7.ERA5_FEATURES)  # 15
    M3_FEATS = M2_FEATS + list(s13.PHYS_ERA5_FEATURES) + list(s11.OCEAN_FEATURES) + list(s13.OCEAN_COUPLING_FEATURES)  # 31
    M4_FEATS = (
        M3_FEATS
        + [f for f in s11.TENDENCY_FEATURES if "cnn" not in f]
        + list(s11.PMW_FEATURES)
        + list(s7.SAT_SUMMARY_FEATURES)
        + list(s13.SHEAR_REL_IR_FEATURES)
    )  # 56
    M5_FEATS = M4_FEATS + SAT_V3_COMPACT  # 61 (universal dual-head ResNet34_v3 compact)
    LADDER = [("M1_Track", M1_FEATS), ("M2_Track_ERA5", M2_FEATS), ("M3_FullPhysics_Ocean", M3_FEATS), ("M4_Phys_PMW_IR", M4_FEATS)]

    basins = ["WP", "NA", "EP"]
    dfs = {b: load_basin_df(b) for b in basins}
    tr = {b: dfs[b][dfs[b]["SEASON"] < 2020].reset_index(drop=True) for b in basins}
    te = {b: dfs[b][dfs[b]["SEASON"] >= 2020].reset_index(drop=True) for b in basins}
    pan_tr = pd.concat([tr[b] for b in basins], ignore_index=True)
    wpna_tr = pd.concat([tr["WP"], tr["NA"]], ignore_index=True)
    wpep_tr = pd.concat([tr["WP"], tr["EP"]], ignore_index=True)
    naep_tr = pd.concat([tr["NA"], tr["EP"]], ignore_index=True)

    _, lgb_params = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP_v3.db")

    summary = {"dataset_counts": {}, "ablation": {}, "cross_basin": {}, "pan_basin": {}, "ships": {}, "multi_threshold": {}, "dv24_regression": {}, "regimes": {}, "shap_top20": []}

    for b in basins:
        tb = te[b]
        f_all = tb["is_finalized_2020_2024"].values
        f_ow = f_all & tb["over_water_24h"].values
        prov = tb["is_provisional_2025_2026"].values
        summary["dataset_counts"][b] = {
            "total": int(len(dfs[b])),
            "train_lt2020": int(len(tr[b])),
            "train_ri_rate": float(tr[b]["ri_24h"].mean()),
            "test_all_ge2020": int(len(tb)),
            "fin_2020_2024_all": int(f_all.sum()),
            "fin_2020_2024_all_ri": float(tb.loc[f_all, "ri_24h"].mean()),
            "fin_2020_2024_ow": int(f_ow.sum()),
            "fin_2020_2024_ow_storms": int(tb.loc[f_ow, "SID"].nunique()),
            "fin_2020_2024_ow_ri": float(tb.loc[f_ow, "ri_24h"].mean()),
            "prov_2025_2026": int(prov.sum()),
            "prov_2025_2026_ri": float(tb.loc[prov, "ri_24h"].mean()),
        }

    # --- 1. Symmetric Single-Basin Ablation Ladder (M1..M5 on ALL 3 basins: WP, NA, EP) ---
    single_preds = {b: {} for b in basins}
    single_thrs = {b: {} for b in basins}
    for b in basins:
        summary["ablation"][b] = {}
        y_tr_b = tr[b]["ri_24h"].astype(int).values
        g_tr_b = tr[b]["SEASON"].astype(int).values
        clim_b = float(y_tr_b.mean())
        tb = te[b]
        y_te_b = tb["ri_24h"].astype(int).values
        m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
        m_fin = tb["is_finalized_2020_2024"].values
        m_prov = tb["is_provisional_2025_2026"].values

        steps = list(LADDER) + [("M5_Plus_ResNet34_v3", M5_FEATS)]

        for sname, feats in steps:
            thr, pr_d = fit_or_load_ensemble(
                f"{cache_dir}/single_{b}_{sname}.npz",
                tr[b][feats], y_tr_b, g_tr_b, {b: tb[feats]}, lgb_params, s14, f"{b}->{b} {sname}",
            )
            p = pr_d[b]
            single_preds[b][sname] = p
            single_thrs[b][sname] = thr
            summary["ablation"][b][sname] = {
                "n_feats": len(feats),
                "fin_ow": eval_probs(y_te_b[m_ow], p[m_ow], thr, s11, s14, clim_b),
                "fin_all": eval_probs(y_te_b[m_fin], p[m_fin], thr, s11, s14, clim_b),
                "prov": eval_probs(y_te_b[m_prov], p[m_prov], thr, s11, s14, clim_b),
                "all_ge2020": eval_probs(y_te_b, p, thr, s11, s14, clim_b),
            }

        # Paired storm-block bootstraps on Primary Benchmark (Finalized Over-Water 2020-2024)
        sid_ow = tb.loc[m_ow, "SID"].values
        y_ow = y_te_b[m_ow]
        summary["ablation"][b]["boot_M4_vs_M2_ow"] = cached_boot(
            f"{cache_dir}/boot_{b}_M4_vs_M2.json", s7,
            y_ow, sid_ow, single_preds[b]["M2_Track_ERA5"][m_ow], single_preds[b]["M4_Phys_PMW_IR"][m_ow], args.n_boot
        )
        summary["ablation"][b]["boot_M5_vs_M2_ow"] = cached_boot(
            f"{cache_dir}/boot_{b}_M5_vs_M2.json", s7,
            y_ow, sid_ow, single_preds[b]["M2_Track_ERA5"][m_ow], single_preds[b]["M5_Plus_ResNet34_v3"][m_ow], args.n_boot
        )
        summary["ablation"][b]["boot_M5_vs_M4_ow"] = cached_boot(
            f"{cache_dir}/boot_{b}_M5_vs_M4.json", s7,
            y_ow, sid_ow, single_preds[b]["M4_Phys_PMW_IR"][m_ow], single_preds[b]["M5_Plus_ResNet34_v3"][m_ow], args.n_boot
        )

    # --- 2. Cross-Basin Leave-One-Basin-Out (LOBO) Zero-Shot Transfer + 3-Basin Pan-Basin Pooled ---
    # Strictly zero-shot EP test frame (uses WP+NA-trained ResNet34_v3 features, never EP-trained CNN)
    te_ep_zs = te["EP"].drop(columns=[c for c in SAT_V3_COMPACT if c in te["EP"].columns]).copy()
    zs_ep = pd.read_parquet(f"{BASE}/checkpoints/sat_oof_v3_zeroshot_EP.parquet")
    zs_ep["ISO_TIME"] = pd.to_datetime(zs_ep["ISO_TIME"]).astype("datetime64[ns]")
    te_ep_zs = te_ep_zs.merge(zs_ep[["SID", "ISO_TIME"] + SAT_V3_COMPACT].drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")

    lobo_specs = [
        ("WP+NA->EP_M4", wpna_tr, "EP", te["EP"], M4_FEATS),
        ("WP+EP->NA_M4", wpep_tr, "NA", te["NA"], M4_FEATS),
        ("NA+EP->WP_M4", naep_tr, "WP", te["WP"], M4_FEATS),
        ("WP+NA->EP_M5_ZeroShotCNN", wpna_tr, "EP", te_ep_zs, M5_FEATS),
    ]

    lobo_preds = {}
    for lname, df_tr_l, target_b, df_te_l, feats in lobo_specs:
        thr, pr_d = fit_or_load_ensemble(
            f"{cache_dir}/lobo_{lname}.npz",
            df_tr_l[feats], df_tr_l["ri_24h"].astype(int).values, df_tr_l["SEASON"].astype(int).values,
            {target_b: df_te_l[feats]}, lgb_params, s14, f"LOBO {lname}",
        )
        p = pr_d[target_b]
        lobo_preds[lname] = p
        tb = te[target_b]
        y_te_b = tb["ri_24h"].astype(int).values
        m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
        clim_b = float(tr[target_b]["ri_24h"].mean())
        summary["cross_basin"][lname] = {
            "target": target_b,
            "n_feats": len(feats),
            "fin_ow": eval_probs(y_te_b[m_ow], p[m_ow], thr, s11, s14, clim_b),
            "all_ge2020": eval_probs(y_te_b, p, thr, s11, s14, clim_b),
        }

    # Pairwise 3x3 single->other zero-shot (M4 56 feats) for full 3x3 transfer heatmap
    summary["cross_basin"]["matrix_3x3_ow_pr_auc"] = {}
    summary["cross_basin"]["matrix_3x3_ow_roc_auc"] = {}
    for src_b in basins:
        thr, pr_d = fit_or_load_ensemble(
            f"{cache_dir}/single3x3_{src_b}_M4.npz",
            tr[src_b][M4_FEATS], tr[src_b]["ri_24h"].astype(int).values, tr[src_b]["SEASON"].astype(int).values,
            {dst_b: te[dst_b][M4_FEATS] for dst_b in basins}, lgb_params, s14, f"3x3 {src_b}->ALL M4",
        )
        summary["cross_basin"]["matrix_3x3_ow_pr_auc"][src_b] = {}
        summary["cross_basin"]["matrix_3x3_ow_roc_auc"][src_b] = {}
        for dst_b in basins:
            tb = te[dst_b]
            m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
            ev = eval_probs(tb["ri_24h"].astype(int).values[m_ow], pr_d[dst_b][m_ow], thr, s11, s14, float(tr[dst_b]["ri_24h"].mean()))
            summary["cross_basin"]["matrix_3x3_ow_pr_auc"][src_b][dst_b] = ev["pr_auc"]
            summary["cross_basin"]["matrix_3x3_ow_roc_auc"][src_b][dst_b] = ev["roc_auc"]

    # 2b. 3-Basin Pan-Basin Pooled M4 (56 feats) AND Pan-3 M5 (WP+NA+EP + ResNet34_v3, 61 feats)
    thr_pan_m4, pan_m4_preds = fit_or_load_ensemble(
        f"{cache_dir}/pan3_M4.npz",
        pan_tr[M4_FEATS], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        {b: te[b][M4_FEATS] for b in basins}, lgb_params, s14, "Pan-3 (WP+NA+EP) M4",
    )
    thr_pan_m5, pan_m5_preds = fit_or_load_ensemble(
        f"{cache_dir}/pan3_WPNAEP_M5.npz",
        pan_tr[M5_FEATS], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        {b: te[b][M5_FEATS] for b in basins}, lgb_params, s14, "Pan-3 (WP+NA+EP) M5+ResNet34_v3",
    )

    for b in basins:
        tb = te[b]
        y_te_b = tb["ri_24h"].astype(int).values
        m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
        m_fin = tb["is_finalized_2020_2024"].values
        m_prov = tb["is_provisional_2025_2026"].values
        clim_b = float(tr[b]["ri_24h"].mean())
        p4 = pan_m4_preds[b]
        p5 = pan_m5_preds[b]
        summary["pan_basin"][b] = {
            "pan3_M4_fin_ow": eval_probs(y_te_b[m_ow], p4[m_ow], thr_pan_m4, s11, s14, clim_b),
            "pan3_M4_fin_all": eval_probs(y_te_b[m_fin], p4[m_fin], thr_pan_m4, s11, s14, clim_b),
            "pan3_M4_prov": eval_probs(y_te_b[m_prov], p4[m_prov], thr_pan_m4, s11, s14, clim_b),
            "pan3_M5_fin_ow": eval_probs(y_te_b[m_ow], p5[m_ow], thr_pan_m5, s11, s14, clim_b),
            "pan3_M5_fin_all": eval_probs(y_te_b[m_fin], p5[m_fin], thr_pan_m5, s11, s14, clim_b),
            "pan3_M5_prov": eval_probs(y_te_b[m_prov], p5[m_prov], thr_pan_m5, s11, s14, clim_b),
            "boot_pan3M4_vs_M2_ow": cached_boot(
                f"{cache_dir}/boot_{b}_pan3M4_vs_M2.json", s7,
                y_te_b[m_ow], tb.loc[m_ow, "SID"].values, single_preds[b]["M2_Track_ERA5"][m_ow], p4[m_ow], args.n_boot
            ),
            "boot_pan3M5_vs_M2_ow": cached_boot(
                f"{cache_dir}/boot_{b}_pan3M5_vs_M2.json", s7,
                y_te_b[m_ow], tb.loc[m_ow, "SID"].values, single_preds[b]["M2_Track_ERA5"][m_ow], p5[m_ow], args.n_boot
            ),
        }

    # Overall 3-Basin Pooled Finalized Over-Water (2020-2024)
    y_all_ow = np.concatenate([te[b].loc[te[b]["is_finalized_2020_2024"] & te[b]["over_water_24h"], "ri_24h"].astype(int).values for b in basins])
    sid_all_ow = np.concatenate([te[b].loc[te[b]["is_finalized_2020_2024"] & te[b]["over_water_24h"], "SID"].values for b in basins])
    p_m2_all_ow = np.concatenate([single_preds[b]["M2_Track_ERA5"][(te[b]["is_finalized_2020_2024"] & te[b]["over_water_24h"]).values] for b in basins])
    p_pan4_all_ow = np.concatenate([pan_m4_preds[b][(te[b]["is_finalized_2020_2024"] & te[b]["over_water_24h"]).values] for b in basins])
    p_pan5_all_ow = np.concatenate([pan_m5_preds[b][(te[b]["is_finalized_2020_2024"] & te[b]["over_water_24h"]).values] for b in basins])
    clim_pan = float(pan_tr["ri_24h"].mean())
    summary["pan_basin"]["ALL_3BASINS"] = {
        "single_M2_fin_ow": eval_probs(y_all_ow, p_m2_all_ow, 0.25, s11, s14, clim_pan),
        "pan3_M4_fin_ow": eval_probs(y_all_ow, p_pan4_all_ow, thr_pan_m4, s11, s14, clim_pan),
        "pan3_M5_fin_ow": eval_probs(y_all_ow, p_pan5_all_ow, thr_pan_m5, s11, s14, clim_pan),
        "boot_pan3M4_vs_M2_ow": cached_boot(f"{cache_dir}/boot_ALL_pan3M4_vs_M2.json", s7, y_all_ow, sid_all_ow, p_m2_all_ow, p_pan4_all_ow, args.n_boot),
        "boot_pan3M5_vs_M2_ow": cached_boot(f"{cache_dir}/boot_ALL_pan3M5_vs_M2.json", s7, y_all_ow, sid_all_ow, p_m2_all_ow, p_pan5_all_ow, args.n_boot),
    }

    # --- 3. Multi-Threshold RI Verification (25, 30, 35, 40 kt / 24h) using Pan-Basin M4 (56 feats) ---
    for kt in (25, 30, 35, 40):
        y_tr_kt = (pan_tr["dv_24h"].values >= kt).astype(int)
        thr_kt, pr_kt = fit_or_load_ensemble(
            f"{cache_dir}/pan3_M4_ri{kt}kt.npz",
            pan_tr[M4_FEATS], y_tr_kt, pan_tr["SEASON"].astype(int).values,
            {b: te[b][M4_FEATS] for b in basins}, lgb_params, s14, f"Pan-3 M4 RI>={kt}kt",
        )
        summary["multi_threshold"][f"{kt}kt"] = {}
        for b in basins:
            tb = te[b]
            m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
            y_b_kt = (tb["dv_24h"].values >= kt).astype(int)
            clim_b_kt = float((tr[b]["dv_24h"].values >= kt).mean())
            summary["multi_threshold"][f"{kt}kt"][b] = eval_probs(y_b_kt[m_ow], pr_kt[b][m_ow], thr_kt, s11, s14, clim_b_kt)

    # --- 4. Continuous dV_24h Regression (Pan-Basin M4, 56 feats) ---
    dv_preds = fit_or_load_dv24_ensemble(
        f"{cache_dir}/pan3_M4_dv24_reg.npz",
        pan_tr[M4_FEATS], pan_tr["dv_24h"].to_numpy(dtype=np.float32), pan_tr["SEASON"].astype(int).values,
        {b: te[b][M4_FEATS] for b in basins},
    )
    for b in basins:
        tb = te[b]
        m_ow = (tb["is_finalized_2020_2024"] & tb["over_water_24h"]).values
        yt = tb.loc[m_ow, "dv_24h"].to_numpy(dtype=np.float64)
        yp = dv_preds[b][m_ow]
        summary["dv24_regression"][b] = {
            "n_ow": int(len(yt)),
            "mae_kt": float(mean_absolute_error(yt, yp)),
            "rmse_kt": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)),
            "pearson_r": float(np.corrcoef(yt, yp)[0, 1]),
        }

    # --- 5. Fair Official CIRA SHIPS Benchmark Comparison across ALL 3 Basins (WP, NA, EP) ---
    for b in basins:
        sh_pq = f"{BASE}/checkpoints/ships_clean_{b}.parquet"
        if not os.path.exists(sh_pq):
            continue
        sh = pd.read_parquet(sh_pq)
        sh["ISO_TIME"] = pd.to_datetime(sh["ISO_TIME"]).astype("datetime64[ns]")
        avail_sh = [c for c in SHIPS_CLEAN_FEATURES if c in sh.columns]

        tr_sh = tr[b][["SID", "USA_ATCF_ID", "ISO_TIME", "SEASON", "ri_24h"]].merge(sh, on=["USA_ATCF_ID", "ISO_TIME"], how="inner")
        te_idx_df = te[b][["SID", "USA_ATCF_ID", "ISO_TIME", "SEASON", "ri_24h", "is_finalized_2020_2024", "over_water_24h"]].copy()
        te_idx_df["_row"] = np.arange(len(te_idx_df))
        te_sh = te_idx_df.merge(sh, on=["USA_ATCF_ID", "ISO_TIME"], how="inner")
        # Evaluate on Finalized Over-Water matched rows (2020-2021 for WP, 2020-2024 for NA & EP)
        te_sh_ow = te_sh[te_sh["is_finalized_2020_2024"] & te_sh["over_water_24h"]].reset_index(drop=True)
        if len(te_sh_ow) < 100:
            continue
        thr_sh, pr_sh = fit_or_load_ensemble(
            f"{cache_dir}/ships_ens_{b}.npz",
            tr_sh[avail_sh], tr_sh["ri_24h"].astype(int).values, tr_sh["SEASON"].astype(int).values,
            {b: te_sh_ow[avail_sh]}, lgb_params, s14, f"SHIPS-Ens {b}",
        )
        y_sh = te_sh_ow["ri_24h"].astype(int).values
        rows_idx = te_sh_ow["_row"].values
        clim_sh = float(tr_sh["ri_24h"].mean())
        p_our_m4 = pan_m4_preds[b][rows_idx]
        p_our_m5 = pan_m5_preds[b][rows_idx]
        p_s = pr_sh[b]
        summary["ships"][b] = {
            "n_train": int(len(tr_sh)),
            "n_test_ow": int(len(te_sh_ow)),
            "n_storms_test": int(te_sh_ow["SID"].nunique()),
            "years_test": f"{int(te_sh_ow['SEASON'].min())}–{int(te_sh_ow['SEASON'].max())}",
            "ships_ens": eval_probs(y_sh, p_s, thr_sh, s11, s14, clim_sh),
            "pan3_M4_same_rows": eval_probs(y_sh, p_our_m4, thr_pan_m4, s11, s14, clim_sh),
            "pan3_M5_same_rows": eval_probs(y_sh, p_our_m5, thr_pan_m5, s11, s14, clim_sh),
            "boot_pan3M4_vs_ships": cached_boot(f"{cache_dir}/boot_ships_{b}_pan3M4.json", s7, y_sh, te_sh_ow["SID"].values, p_s, p_our_m4, args.n_boot),
            "boot_pan3M5_vs_ships": cached_boot(f"{cache_dir}/boot_ships_{b}_pan3M5.json", s7, y_sh, te_sh_ow["SID"].values, p_s, p_our_m5, args.n_boot),
        }

    # --- 6. Regime Stratification & Pan-Basin SHAP (Finalized Over-Water 2020-2024) ---
    te_all = pd.concat([te[b] for b in basins], ignore_index=True)
    te_all["p_single_M2"] = np.concatenate([single_preds[b]["M2_Track_ERA5"] for b in basins])
    te_all["p_single_M4"] = np.concatenate([single_preds[b]["M4_Phys_PMW_IR"] for b in basins])
    te_all["p_pan3_M4"] = np.concatenate([pan_m4_preds[b] for b in basins])
    te_all["p_pan3_M5"] = np.concatenate([pan_m5_preds[b] for b in basins])
    te_all["dv24_pred_pan3"] = np.concatenate([dv_preds[b] for b in basins])

    ow_df = te_all[te_all["is_finalized_2020_2024"] & te_all["over_water_24h"]].reset_index(drop=True)
    regime_masks = [
        ("TD (<=33 kt)", ow_df["USA_WIND"] <= 33),
        ("TS (34-63 kt)", (ow_df["USA_WIND"] >= 34) & (ow_df["USA_WIND"] <= 63)),
        ("Cat 1-2 (64-95 kt)", (ow_df["USA_WIND"] >= 64) & (ow_df["USA_WIND"] <= 95)),
        ("Major (>=96 kt)", ow_df["USA_WIND"] >= 96),
        ("Low Shear (<=7.5 m/s)", ow_df["era5_shear_850_200"] <= 7.5),
        ("Mod Shear (7.5-12.5 m/s)", (ow_df["era5_shear_850_200"] > 7.5) & (ow_df["era5_shear_850_200"] <= 12.5)),
        ("High Shear (>12.5 m/s)", ow_df["era5_shear_850_200"] > 12.5),
    ]
    for rname, rmask in regime_masks:
        sub_r = ow_df[rmask]
        yr = sub_r["ri_24h"].astype(int).values
        if yr.sum() >= 5:
            summary["regimes"][rname] = {
                "n": int(len(yr)),
                "n_ri": int(yr.sum()),
                "m2": eval_probs(yr, sub_r["p_single_M2"].values, 0.25, s11, s14, clim_pan),
                "pan3_m4": eval_probs(yr, sub_r["p_pan3_M4"].values, thr_pan_m4, s11, s14, clim_pan),
                "pan3_m5": eval_probs(yr, sub_r["p_pan3_M5"].values, thr_pan_m5, s11, s14, clim_pan),
            }

    # Pan-Basin LightGBM TreeSHAP on Finalized Over-Water (Pan-3 M5, 61 feats across WP+NA+EP)
    shap_clf = lgb.LGBMClassifier(**lgb_params, n_estimators=400, n_jobs=-1, verbosity=-1, random_state=42)
    shap_clf.fit(pan_tr[M5_FEATS], pan_tr["ri_24h"].astype(int).values)
    explainer = shap.TreeExplainer(shap_clf)
    sv = explainer.shap_values(ow_df[M5_FEATS])
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(sv), axis=0)
    tot = float(np.sum(mean_abs))

    def _cat(f):
        if f in SAT_V3_COMPACT:
            return "ResNet34_v3 (11-ch Dual-Head)"
        if f in s7.TRACK_FEATURES:
            return "Track / Motion"
        if f in s7.ERA5_FEATURES or f in s13.PHYS_ERA5_FEATURES:
            return "ERA5 Physics (MPI/Vent/Shear)"
        if f in s11.OCEAN_FEATURES or f in s13.OCEAN_COUPLING_FEATURES:
            return "GODAS Ocean & Speed"
        if f in s11.PMW_FEATURES:
            return "TC-PRIMED PMW (89/37 GHz)"
        if f in s7.SAT_SUMMARY_FEATURES or f in s13.SHEAR_REL_IR_FEATURES:
            return "GridSat IR & Shear-Rel"
        return "Causal Tendencies"

    mod_totals = {}
    for f, v in zip(M5_FEATS, mean_abs):
        c = _cat(f)
        mod_totals[c] = mod_totals.get(c, 0.0) + float(v)
    summary["shap_modality_shares"] = {k: round(v / tot * 100.0, 2) for k, v in sorted(mod_totals.items(), key=lambda kv: -kv[1])}
    order = np.argsort(-mean_abs)
    summary["shap_top20"] = [
        {"rank": i + 1, "feature": M5_FEATS[idx], "category": _cat(M5_FEATS[idx]), "mean_abs_shap": float(mean_abs[idx]), "share_pct": float(mean_abs[idx] / tot * 100.0)}
        for i, idx in enumerate(order[:20])
    ]

    # Save test predictions & SHAP matrix for publication figures
    keep_pred_cols = [
        "SID", "NAME", "ISO_TIME", "SEASON", "_basin", "LAT", "LON", "USA_WIND", "dv_24h", "ri_24h",
        "is_finalized_2020_2024", "is_provisional_2025_2026", "over_water_24h",
        "era5_pot_gap_kt", "era5_vent_index", "era5_shear_850_200", "irwin_mean_100km", "irwin_up_minus_down_200km",
        "p_single_M2", "p_single_M4", "p_pan3_M4", "p_pan3_M5", "dv24_pred_pan3",
    ]
    te_all[[c for c in keep_pred_cols if c in te_all.columns]].to_parquet(
        f"{BASE}/checkpoints/pub_audit_test_preds.parquet", index=False
    )
    np.savez_compressed(
        f"{BASE}/checkpoints/pub_audit_shap_ow.npz",
        features=np.array(M5_FEATS),
        shap_values=sv.astype(np.float32),
        pot_gap=ow_df["era5_pot_gap_kt"].to_numpy(dtype=np.float32),
        vent=ow_df["era5_vent_index"].to_numpy(dtype=np.float32),
        ir_asym=ow_df["irwin_up_minus_down_200km"].to_numpy(dtype=np.float32),
    )

    # --- 7. Write Clean Publication-Grade Markdown Report & JSON ---
    md = [
        "# Three-Basin Publication-Hardening Audit (`WP × NA × EP`, `1980–2026`)",
        "",
        "## 1. Strict Dataset & Verification Split Audit",
        "- **Primary Evaluation Split:** **Finalized Best Track (`2020–2024`) & Strictly Over-Water across `[t, t+24h]`** (`DIST2LAND > 0` and `LANDFALL > 0` throughout the 24h window). Eliminates both provisional tracks and landfall-deceleration AUC inflation.",
        "- **Prospective Stress Test:** `2025–2026` near-real-time / provisional tracks audited separately.",
        "- **Architecture:** Identical OOF-stacked `LightGBM + XGBoost + CatBoost` ensemble (`GroupKFold(SEASON)` `<2020`, Platt-calibrated, OOF-selected F1 threshold).",
        "",
        "| Basin | Total (`1980–2026`) | Train (`<2020`) | Finalized `2020–2024` All | **Finalized Over-Water (`2020–2024`)** | OW Storms | OW RI Rate | Provisional `2025–2026` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in basins:
        c = summary["dataset_counts"][b]
        md.append(
            f"| `{b}` | {c['total']:,} | {c['train_lt2020']:,} | {c['fin_2020_2024_all']:,} | **{c['fin_2020_2024_ow']:,}** | {c['fin_2020_2024_ow_storms']} | {c['fin_2020_2024_ow_ri']*100:.2f}% | {c['prov_2025_2026']:,} |"
        )

    md += [
        "",
        "## 2. Symmetric Modality Ablation Ladder — Primary Benchmark (`Finalized Over-Water 2020–2024`)",
        "",
        "| Basin | Model Step | Feats | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in basins:
        for sname in ["M1_Track", "M2_Track_ERA5", "M3_FullPhysics_Ocean", "M4_Phys_PMW_IR", "M5_Plus_ResNet34_v3"]:
            if sname not in summary["ablation"][b]:
                continue
            d = summary["ablation"][b][sname]
            m = d["fin_ow"]
            md.append(
                f"| `{b}` | `{sname}` | {d['n_feats']} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['bss']:.4f} | {m['ece']:.4f} | {m['pod']:.4f} | {m['far']:.4f} | {m['csi']:.4f} | {m['f1']:.4f} |"
            )
        b_m4 = summary["ablation"][b]["boot_M4_vs_M2_ow"]
        md.append(f"| `{b}` | *Bootstrap ΔPR-AUC (`M4 − M2`)* | — | `{b_m4['point_delta']:+.4f}` | 95% CI `[{b_m4['ci_low']:+.4f}, {b_m4['ci_high']:+.4f}]` | `p={b_m4['p_value_one_sided']:.4f}` | | | | | |")
        if "boot_M5_vs_M2_ow" in summary["ablation"][b]:
            b_m5 = summary["ablation"][b]["boot_M5_vs_M2_ow"]
            md.append(f"| `{b}` | *Bootstrap ΔPR-AUC (`M5 − M2`)* | — | `{b_m5['point_delta']:+.4f}` | 95% CI `[{b_m5['ci_low']:+.4f}, {b_m5['ci_high']:+.4f}]` | `p={b_m5['p_value_one_sided']:.4f}` | | | | | |")

    md += [
        "",
        "## 3. Cross-Basin Leave-One-Basin-Out (LOBO) Zero-Shot Transfer & Pan-Basin Pooling (`Finalized Over-Water 2020–2024`)",
        "",
        "| Experiment | Feats | PR-AUC | ROC-AUC | BSS | ECE | CSI | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lname, d in summary["cross_basin"].items():
        if not isinstance(d, dict) or "fin_ow" not in d:
            continue
        m = d["fin_ow"]
        md.append(f"| LOBO `{lname}` | {d['n_feats']} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['bss']:.4f} | {m['ece']:.4f} | {m['csi']:.4f} | {m['f1']:.4f} |")
    for b in basins:
        p4 = summary["pan_basin"][b]["pan3_M4_fin_ow"]
        p5 = summary["pan_basin"][b]["pan3_M5_fin_ow"]
        md.append(f"| Pan-3 `WP+NA+EP -> {b}` (`M4`) | 56 | {p4['pr_auc']:.4f} | {p4['roc_auc']:.4f} | {p4['bss']:.4f} | {p4['ece']:.4f} | {p4['csi']:.4f} | {p4['f1']:.4f} |")
        md.append(f"| **Pan-3 `WP+NA+EP -> {b}` (`M5 + ResNet34_v3`)** | **61** | **{p5['pr_auc']:.4f}** | **{p5['roc_auc']:.4f}** | **{p5['bss']:.4f}** | **{p5['ece']:.4f}** | **{p5['csi']:.4f}** | **{p5['f1']:.4f}** |")
    pa = summary["pan_basin"]["ALL_3BASINS"]
    b_a4 = pa["boot_pan3M4_vs_M2_ow"]
    b_a5 = pa["boot_pan3M5_vs_M2_ow"]
    md.append(f"| **ALL 3 BASINS POOLED (`M2` Single)** | 15 | {pa['single_M2_fin_ow']['pr_auc']:.4f} | {pa['single_M2_fin_ow']['roc_auc']:.4f} | {pa['single_M2_fin_ow']['bss']:.4f} | {pa['single_M2_fin_ow']['ece']:.4f} | {pa['single_M2_fin_ow']['csi']:.4f} | {pa['single_M2_fin_ow']['f1']:.4f} |")
    md.append(f"| **ALL 3 BASINS POOLED (`Pan-3 M4`)** | 56 | **{pa['pan3_M4_fin_ow']['pr_auc']:.4f}** | **{pa['pan3_M4_fin_ow']['roc_auc']:.4f}** | **{pa['pan3_M4_fin_ow']['bss']:.4f}** | **{pa['pan3_M4_fin_ow']['ece']:.4f}** | **{pa['pan3_M4_fin_ow']['csi']:.4f}** | **{pa['pan3_M4_fin_ow']['f1']:.4f}** |")
    md.append(f"| **ALL 3 BASINS POOLED (`Pan-3 M5`)** | 61 | **{pa['pan3_M5_fin_ow']['pr_auc']:.4f}** | **{pa['pan3_M5_fin_ow']['roc_auc']:.4f}** | **{pa['pan3_M5_fin_ow']['bss']:.4f}** | **{pa['pan3_M5_fin_ow']['ece']:.4f}** | **{pa['pan3_M5_fin_ow']['csi']:.4f}** | **{pa['pan3_M5_fin_ow']['f1']:.4f}** |")
    md.append("")
    md.append(f"- **All-3-Basins Bootstrap `Pan-3 M4 − Single M2`:** `{b_a4['point_delta']:+.4f}` (95% CI: `[{b_a4['ci_low']:+.4f}, {b_a4['ci_high']:+.4f}]`, 1-sided `p={b_a4['p_value_one_sided']:.4f}`)")
    md.append(f"- **All-3-Basins Bootstrap `Pan-3 M5 − Single M2`:** `{b_a5['point_delta']:+.4f}` (95% CI: `[{b_a5['ci_low']:+.4f}, {b_a5['ci_high']:+.4f}]`, 1-sided `p={b_a5['p_value_one_sided']:.4f}`)")

    md += [
        "",
        "## 4. Official CIRA SHIPS Benchmark Comparison (`Finalized Over-Water`, Matched Fixes, Same Ensemble Family)",
        "",
        "| Basin (Years) | Matched Fixes (Storms) | SHIPS-Ens PR-AUC | **Pan-3 M4 PR-AUC** | **Pan-3 M5 PR-AUC** | Δ(Pan-3 M5 − SHIPS) | 95% CI | 1-sided p |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for b in basins:
        if b not in summary["ships"]:
            continue
        sc = summary["ships"][b]
        bs = sc["boot_pan3M5_vs_ships"]
        md.append(
            f"| `{b}` ({sc['years_test']}) | {sc['n_test_ow']:,} ({sc['n_storms_test']}) | {sc['ships_ens']['pr_auc']:.4f} | "
            f"**{sc['pan3_M4_same_rows']['pr_auc']:.4f}** | **{sc['pan3_M5_same_rows']['pr_auc']:.4f}** | "
            f"`{bs['point_delta']:+.4f}` | `[{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]` | `{bs['p_value_one_sided']:.4f}` |"
        )

    md += [
        "",
        "## 5. Multi-Threshold RI Verification (`25 / 30 / 35 / 40 kt` in 24h, `Finalized Over-Water 2020–2024`, Pan-3 `M4`)",
        "",
        "| Threshold | Basin | RI Rate | PR-AUC | ROC-AUC | BSS | CSI | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kt in (25, 30, 35, 40):
        for b in basins:
            m = summary["multi_threshold"][f"{kt}kt"][b]
            md.append(f"| `>= {kt} kt` | `{b}` | {m['ri_rate']*100:.2f}% | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['bss']:.4f} | {m['csi']:.4f} | {m['f1']:.4f} |")

    md += [
        "",
        "## 6. Continuous 24h Intensity Change (`ΔV_24h`) Regression (`Finalized Over-Water 2020–2024`, Pan-3 `M4`)",
        "",
        "| Basin | N (OW) | MAE (kt) | RMSE (kt) | $R^2$ | Pearson $r$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for b in basins:
        r = summary["dv24_regression"][b]
        md.append(f"| `{b}` | {r['n_ow']:,} | {r['mae_kt']:.2f} | {r['rmse_kt']:.2f} | {r['r2']:.3f} | {r['pearson_r']:.3f} |")

    md += [
        "",
        "## 7. Prospective Stress Test: Finalized (`2020–2024`) vs. Provisional (`2025–2026`, Pan-3 `M4`)",
        "",
        "| Basin | Finalized All (`2020–2024`) PR-AUC | Finalized OW (`2020–2024`) PR-AUC | Provisional (`2025–2026`) PR-AUC | Provisional ROC-AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for b in basins:
        pb = summary["pan_basin"][b]
        md.append(f"| `{b}` | {pb['pan3_M4_fin_all']['pr_auc']:.4f} | {pb['pan3_M4_fin_ow']['pr_auc']:.4f} | {pb['pan3_M4_prov']['pr_auc']:.4f} | {pb['pan3_M4_prov']['roc_auc']:.4f} |")

    md += [
        "",
        "## 8. Pan-Basin SHAP Modality Shares (`Finalized Over-Water 2020–2024`, `M5` 61 Feats)",
        "",
        "| Modality | Total SHAP Share (%) |",
        "|---|---:|",
    ]
    for k, v in summary["shap_modality_shares"].items():
        md.append(f"| {k} | {v:.2f}% |")

    report_text = "\n".join(md) + "\n"
    with open(f"{BASE}/results/publication_audit_3basin_report.md", "w") as f:
        f.write(report_text)
    with open(f"{BASE}/results/publication_audit_3basin_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(report_text, flush=True)
    print(f"Publication-hardening audit finished in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BudgetReached as exc:
        print(str(exc), flush=True)
