import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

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


def main():
    t0 = time.time()
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")
    s14 = _load_mod("s14", f"{BASE}/scripts/14_eval_bm5_ensemble_and_audits.py")
    s16 = _load_mod("s16", f"{BASE}/scripts/16_integrate_and_eval_sat_v3.py")
    s18 = _load_mod("s18", f"{BASE}/scripts/18_eval_multibasin_wp_na.py")

    wp = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v4_WP.parquet").dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)
    na = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v4_NA.parquet").dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)

    phys56 = (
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
    uni77 = phys56 + s16.SAT_V3_FEATURES
    wp_bm5 = phys56 + s13.SAT_V2_FEATURES
    wp_bm6_compact = wp_bm5 + [
        "sat_v3_vis_logit", "sat_v3_dv24_pred",
        "sat_v3_vis_logit_tend_6h", "sat_v3_vis_logit_mean_12h", "sat_v3_dv24_tend_6h",
    ]

    wp_tr = wp[wp["SEASON"] < 2020].reset_index(drop=True)
    wp_te = wp[wp["SEASON"] >= 2020].reset_index(drop=True)
    na_tr = na[na["SEASON"] < 2020].reset_index(drop=True)
    na_te = na[na["SEASON"] >= 2020].reset_index(drop=True)
    pan_tr = pd.concat([wp_tr, na_tr], ignore_index=True)

    _, lgb_params = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP_v3.db")

    m_na_phys56 = s18.fit_eval_ensemble(
        na_tr[phys56], na_tr["ri_24h"].astype(int).values, na_tr["SEASON"].astype(int).values,
        na_te[phys56], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "NA->NA Physics (56)"
    )
    m_na_uni77 = s18.fit_eval_ensemble(
        na_tr[uni77], na_tr["ri_24h"].astype(int).values, na_tr["SEASON"].astype(int).values,
        na_te[uni77], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "NA->NA Physics+ResNet34_v3 (77)"
    )
    m_pan_uni77_na = s18.fit_eval_ensemble(
        pan_tr[uni77], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        na_te[uni77], na_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP+NA->NA Pan-Basin+ResNet34_v3 (77)"
    )
    m_pan_uni77_wp = s18.fit_eval_ensemble(
        pan_tr[uni77], pan_tr["ri_24h"].astype(int).values, pan_tr["SEASON"].astype(int).values,
        wp_te[uni77], wp_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP+NA->WP Pan-Basin+ResNet34_v3 (77)"
    )
    m_wp_compact = s18.fit_eval_ensemble(
        wp_tr[wp_bm6_compact], wp_tr["ri_24h"].astype(int).values, wp_tr["SEASON"].astype(int).values,
        wp_te[wp_bm6_compact], wp_te["ri_24h"].astype(int).values, lgb_params, s11, s14, "WP->WP BM5+SatV3_Compact (80)"
    )

    boot_na = s7.storm_block_bootstrap(
        na_te["ri_24h"].astype(int).values, na_te["SID"].values,
        m_na_phys56["cal_test"], m_pan_uni77_na["cal_test"], n_boot=10000,
    )
    boot_na_single = s7.storm_block_bootstrap(
        na_te["ri_24h"].astype(int).values, na_te["SID"].values,
        m_na_phys56["cal_test"], m_na_uni77["cal_test"], n_boot=10000,
    )

    for d in (m_na_phys56, m_na_uni77, m_pan_uni77_na, m_pan_uni77_wp, m_wp_compact):
        d.pop("cal_test", None)

    rows = [
        ("`NA -> NA` Physics Only (56)", m_na_phys56),
        ("`NA -> NA` Physics + 11-ch ResNet34 v3 (77)", m_na_uni77),
        ("**`WP+NA -> NA` Pan-Basin + 11-ch ResNet34 v3 (77)**", m_pan_uni77_na),
        ("`WP+NA -> WP` Pan-Basin + 11-ch ResNet34 v3 (77)", m_pan_uni77_wp),
        ("**`WP -> WP` BM5 + SatV3 Compact Dual-Head (80)**", m_wp_compact),
    ]
    lines = [
        "# Pan-Basin (`WP × NA`) + 11-Channel Shear-Coordinate Dual-Head `ResNet34` Evaluation (`v6`)",
        "",
        f"- **CNN OOF (`06c` Pan-Basin `WP+NA`):** 5-fold GroupKFold (`<2020`), `47,437` train / `7,424` held-out test (`WP+NA`).",
        "",
        "| Experiment | PR-AUC | ROC-AUC | BSS | ECE | POD | FAR | CSI | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        lines.append(
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['bss']:.4f} | {m['ece']:.4f} | "
            f"{m['pod']:.4f} | {m['far']:.4f} | {m['csi']:.4f} | {m['f1']:.4f} |"
        )
    lines += [
        "",
        "## Storm-Block Bootstrap (`10,000` iterations on Held-Out `NA >= 2020`)",
        f"- **`(WP+NA->NA ResNet34_v3 77) − (NA->NA Physics 56)`:** `{boot_na['point_delta']:+.4f}` (95% CI: `[{boot_na['ci_low']:+.4f}, {boot_na['ci_high']:+.4f}]`, 1-sided p={boot_na['p_value_one_sided']:.4f})",
        f"- **`(NA->NA ResNet34_v3 77) − (NA->NA Physics 56)`:** `{boot_na_single['point_delta']:+.4f}` (95% CI: `[{boot_na_single['ci_low']:+.4f}, {boot_na_single['ci_high']:+.4f}]`, 1-sided p={boot_na_single['p_value_one_sided']:.4f})",
    ]
    md = "\n".join(lines) + "\n"
    with open(f"{BASE}/results/evaluation_v6_panbasin_cnn_report.md", "w") as f:
        f.write(md)
    with open(f"{BASE}/results/evaluation_v6_panbasin_cnn_metrics.json", "w") as f:
        json.dump({
            "na_phys56": m_na_phys56,
            "na_uni77": m_na_uni77,
            "pan_uni77_na": m_pan_uni77_na,
            "pan_uni77_wp": m_pan_uni77_wp,
            "wp_compact80": m_wp_compact,
            "boot_na_pan_vs_phys56": boot_na,
            "boot_na_single_vs_phys56": boot_na_single,
        }, f, indent=2)
    print(md, flush=True)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
