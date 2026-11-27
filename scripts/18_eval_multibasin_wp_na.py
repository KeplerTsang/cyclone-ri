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
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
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


def fit_eval_ensemble(X_tr, y_tr, g_tr, X_te, y_te, lgb_params, s11, s14, label: str) -> dict:
    bs_clim = float(np.mean((y_te - float(y_tr.mean())) ** 2))
    oof_l, te_l_f = s14.fit_lgbm_5fold(X_tr, y_tr, g_tr, X_te, lgb_params)
    cal_oof_l, cal_te_l, thr_l = s14.fit_platt_and_threshold(oof_l, y_tr, g_tr, te_l_f)

    oof_x, te_x_f = s14.fit_xgb_5fold(X_tr, y_tr, g_tr, X_te)
    cal_oof_x, cal_te_x, thr_x = s14.fit_platt_and_threshold(oof_x, y_tr, g_tr, te_x_f)

    oof_c, te_c_f = s14.fit_catboost_5fold(X_tr, y_tr, g_tr, X_te)
    cal_oof_c, cal_te_c, thr_c = s14.fit_platt_and_threshold(oof_c, y_tr, g_tr, te_c_f)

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
    cal_te_e_f = np.zeros((5, len(y_te)), dtype=np.float64)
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

    m = s11.compute_subset_metrics(y_te, cal_te_e, thr_e, bs_clim)
    m["ece"] = s14.expected_calibration_error(y_te, cal_te_e)
    m["threshold"] = thr_e
    m["cal_test"] = cal_te_e
    print(f"[{label}] PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} BSS={m['bss']:.4f} CSI={m['csi']:.4f}", flush=True)
    return m


def main():
    t0 = time.time()
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")
    s14 = _load_mod("s14", f"{BASE}/scripts/14_eval_bm5_ensemble_and_audits.py")

    # Universal Pan-Basin Physics + Satellite Physical + PMW + Ocean feature set (56 feats, zero CNN bias)
    phys_features = (
        s7.TRACK_FEATURES
        + s7.ERA5_FEATURES
        + s13.PHYS_ERA5_FEATURES
        + s11.OCEAN_FEATURES
        + s13.OCEAN_COUPLING_FEATURES
        + [f for f in s11.TENDENCY_FEATURES if "cnn" not in f]
        + s11.PMW_FEATURES
        + s7.SAT_SUMMARY_FEATURES
        + s13.SHEAR_REL_IR_FEATURES
    )

    wp = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_WP.parquet").dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
    na = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_NA.parquet").dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)

    wp_tr = wp[wp["SEASON"] < 2020].reset_index(drop=True)
    wp_te = wp[wp["SEASON"] >= 2020].reset_index(drop=True)
    na_tr = na[na["SEASON"] < 2020].reset_index(drop=True)
    na_te = na[na["SEASON"] >= 2020].reset_index(drop=True)
    pan_tr = pd.concat([wp_tr, na_tr], ignore_index=True)

    _, lgb_params = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP_v3.db")

    # 1. Track+Basic ERA5 baseline (BM2) on NA
    m_na_bm2 = fit_eval_ensemble(
        na_tr[s7.BM2_FEATURES], na_tr["ri_24h"].astype(int).values, na_tr["SEASON"].astype(int).values,
        na_te[s7.BM2_FEATURES], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "NA->NA (BM2 15 feats)"
    )
    # 2. Zero-Shot Cross-Basin Transfer: Train WP (<2020) -> Eval Held-Out NA (>=2020)
    m_wp_to_na = fit_eval_ensemble(
        wp_tr[phys_features], wp_tr["ri_24h"].astype(int).values, wp_tr["SEASON"].astype(int).values,
        na_te[phys_features], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP->NA Zero-Shot (56 feats)"
    )
    # 3. Single-Basin NA: Train NA (<2020) -> Eval Held-Out NA (>=2020)
    m_na_to_na = fit_eval_ensemble(
        na_tr[phys_features], na_tr["ri_24h"].astype(int).values, na_tr["SEASON"].astype(int).values,
        na_te[phys_features], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "NA->NA Full-Physics (56 feats)"
    )
    # 4. Pan-Basin Pooled Training: Train WP+NA (<2020) -> Eval Held-Out NA (>=2020) & Held-Out WP (>=2020)
    m_pan_to_na = fit_eval_ensemble(
        pan_tr[phys_features], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        na_te[phys_features], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP+NA->NA Pan-Basin (56 feats)"
    )
    m_pan_to_wp = fit_eval_ensemble(
        pan_tr[phys_features], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        wp_te[phys_features], wp_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP+NA->WP Pan-Basin (56 feats)"
    )
    m_wp_to_wp = fit_eval_ensemble(
        wp_tr[phys_features], wp_tr["ri_24h"].astype(int).values, wp_tr["SEASON"].astype(int).values,
        wp_te[phys_features], wp_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP->WP Full-Physics (56 feats)"
    )

    boot_na_phys_v_bm2 = s7.storm_block_bootstrap(
        na_te["ri_24h"].astype(int).values, na_te["SID"].values, m_na_bm2["cal_test"], m_pan_to_na["cal_test"], n_boot=10000
    )
    boot_na_pan_v_single = s7.storm_block_bootstrap(
        na_te["ri_24h"].astype(int).values, na_te["SID"].values, m_na_to_na["cal_test"], m_pan_to_na["cal_test"], n_boot=10000
    )

    for d in (m_na_bm2, m_wp_to_na, m_na_to_na, m_pan_to_na, m_pan_to_wp, m_wp_to_wp):
        d.pop("cal_test", None)

    lines = [
        "# Pan-Basin Generalization Benchmark: Western North Pacific (`WP`) × North Atlantic (`NA`)",
        "",
        f"- **Universal Physical + Satellite Feature Set (`{len(phys_features)}` features):** Track (`11`) + ERA5 Physics (`14`) + GODAS Ocean & Speed Coupling (`6`) + Causal Tendencies (`8`) + TC-PRIMED PMW (`8`) + GridSat Physical & Shear-Relative IR (`9`).",
        f"- **`NA` Dataset (`1980–2026`):** `{len(na):,}` fixes (`{len(na_tr):,}` train `<2020`, `{len(na_te):,}` held-out `>=2020`, RI rate = `{na_te['ri_24h'].mean()*100:.2f}%`).",
        f"- **`WP` Dataset (`1980–2026`):** `{len(wp):,}` fixes (`{len(wp_tr):,}` train `<2020`, `{len(wp_te):,}` held-out `>=2020`, RI rate = `{wp_te['ri_24h'].mean()*100:.2f}%`).",
        "",
        "| Experiment | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `NA -> NA` (`BM2` Track+ERA5, 15) | {m_na_bm2['pr_auc']:.4f} | {m_na_bm2['roc_auc']:.4f} | {m_na_bm2['bss']:.4f} | {m_na_bm2['ece']:.4f} | {m_na_bm2['pod']:.4f} | {m_na_bm2['far']:.4f} | {m_na_bm2['csi']:.4f} | {m_na_bm2['f1']:.4f} |",
        f"| `WP -> NA` Zero-Shot Transfer (56) | {m_wp_to_na['pr_auc']:.4f} | {m_wp_to_na['roc_auc']:.4f} | {m_wp_to_na['bss']:.4f} | {m_wp_to_na['ece']:.4f} | {m_wp_to_na['pod']:.4f} | {m_wp_to_na['far']:.4f} | {m_wp_to_na['csi']:.4f} | {m_wp_to_na['f1']:.4f} |",
        f"| `NA -> NA` Full-Physics (56) | {m_na_to_na['pr_auc']:.4f} | {m_na_to_na['roc_auc']:.4f} | {m_na_to_na['bss']:.4f} | {m_na_to_na['ece']:.4f} | {m_na_to_na['pod']:.4f} | {m_na_to_na['far']:.4f} | {m_na_to_na['csi']:.4f} | {m_na_to_na['f1']:.4f} |",
        f"| **`WP+NA -> NA` Pan-Basin (56)** | **{m_pan_to_na['pr_auc']:.4f}** | **{m_pan_to_na['roc_auc']:.4f}** | **{m_pan_to_na['bss']:.4f}** | **{m_pan_to_na['ece']:.4f}** | **{m_pan_to_na['pod']:.4f}** | **{m_pan_to_na['far']:.4f}** | **{m_pan_to_na['csi']:.4f}** | **{m_pan_to_na['f1']:.4f}** |",
        f"| `WP -> WP` Full-Physics (56) | {m_wp_to_wp['pr_auc']:.4f} | {m_wp_to_wp['roc_auc']:.4f} | {m_wp_to_wp['bss']:.4f} | {m_wp_to_wp['ece']:.4f} | {m_wp_to_wp['pod']:.4f} | {m_wp_to_wp['far']:.4f} | {m_wp_to_wp['csi']:.4f} | {m_wp_to_wp['f1']:.4f} |",
        f"| `WP+NA -> WP` Pan-Basin (56) | {m_pan_to_wp['pr_auc']:.4f} | {m_pan_to_wp['roc_auc']:.4f} | {m_pan_to_wp['bss']:.4f} | {m_pan_to_wp['ece']:.4f} | {m_pan_to_wp['pod']:.4f} | {m_pan_to_wp['far']:.4f} | {m_pan_to_wp['csi']:.4f} | {m_pan_to_wp['f1']:.4f} |",
        "",
        "## Storm-Block Bootstrap (`10,000` iterations on Held-Out `NA >= 2020`)",
        f"- **`(WP+NA->NA Pan-Basin) − (NA->NA BM2)`:** `{boot_na_phys_v_bm2['point_delta']:+.4f}` (95% CI: `[{boot_na_phys_v_bm2['ci_low']:+.4f}, {boot_na_phys_v_bm2['ci_high']:+.4f}]`, 1-sided p={boot_na_phys_v_bm2['p_value_one_sided']:.4f})",
        f"- **`(WP+NA->NA) − (NA->NA Single)`:** `{boot_na_pan_v_single['point_delta']:+.4f}` (95% CI: `[{boot_na_pan_v_single['ci_low']:+.4f}, {boot_na_pan_v_single['ci_high']:+.4f}]`, 1-sided p={boot_na_pan_v_single['p_value_one_sided']:.4f})",
    ]
    md = "\n".join(lines) + "\n"
    with open(f"{BASE}/results/evaluation_multibasin_wp_na_report.md", "w") as f:
        f.write(md)
    with open(f"{BASE}/results/evaluation_multibasin_wp_na_metrics.json", "w") as f:
        json.dump({
            "phys_features": phys_features,
            "na_bm2": m_na_bm2,
            "wp_to_na_zeroshot": m_wp_to_na,
            "na_to_na": m_na_to_na,
            "pan_to_na": m_pan_to_na,
            "wp_to_wp": m_wp_to_wp,
            "pan_to_wp": m_pan_to_wp,
            "boot_na_phys_vs_bm2": boot_na_phys_v_bm2,
            "boot_na_pan_vs_single": boot_na_pan_v_single,
        }, f, indent=2)
    print(md, flush=True)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
