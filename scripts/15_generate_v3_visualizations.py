import importlib.util
import json
import os
import warnings

import lightgbm as lgb
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)
FIG_DIR = f"{BASE}/results/figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.dpi": 150,
})

# Colorblind-safe Okabe-Ito palette
C_BM1 = "#7F7F7F"
C_BM2 = "#0072B2"
C_BM3 = "#E69F00"
C_BM4 = "#009E73"
C_BM5 = "#D55E00"

MOD_COLORS = {
    "ERA5 Physics": "#0072B2",
    "Track/Motion": "#6C757D",
    "TemporalResNet18 (GPU)": "#D55E00",
    "GridSat IR & Shear-Rel": "#E69F00",
    "GODAS Ocean & Speed": "#009E73",
    "Causal Tendencies": "#CC79A7",
    "TC-PRIMED PMW": "#56B4E9",
}


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_fig1(preds_v3: pd.DataFrame, preds_v4: pd.DataFrame, m3: dict, m4: dict):
    y = preds_v4["ri_24h"].astype(int).values
    models = [
        ("BM1 (Track, 11)", preds_v3["p_bm1"].values, m3["bm1"]["threshold"], C_BM1, ":"),
        ("BM2 (+ERA5, 15)", preds_v3["p_bm2"].values, m3["bm2"]["threshold"], C_BM2, "--"),
        ("BM3 (+GridSat, 24)", preds_v3["p_bm3"].values, m3["bm3"]["threshold"], C_BM3, "-."),
        ("BM4 (+OHC+Tend+PMW, 46)", preds_v3["p_bm4"].values, m3["bm4"]["threshold"], C_BM4, "-"),
        ("BM5-Ens (Full-Phys+GPU, 75)", preds_v4["p_bm5_ens"].values, m4["thresholds"]["bm5_ens"], C_BM5, "-"),
    ]

    fig = plt.figure(figsize=(16.5, 5.5))
    gs = gridspec.GridSpec(2, 3, height_ratios=[3.6, 1.0], hspace=0.14, wspace=0.26)

    # Panel A: Precision-Recall
    ax_pr = fig.add_subplot(gs[:, 0])
    r_grid = np.linspace(0.02, 0.99, 200)
    for f1_val in [0.2, 0.3, 0.4, 0.5, 0.6]:
        p_iso = (f1_val * r_grid) / (2 * r_grid - f1_val)
        mask = (p_iso > 0) & (p_iso <= 1.0) & ((2 * r_grid - f1_val) > 0)
        ax_pr.plot(r_grid[mask], p_iso[mask], color="#DDDDDD", lw=0.9, ls="--", zorder=1)
        if np.any(mask):
            idx_lbl = np.argmin(np.abs(r_grid[mask] - 0.86))
            ax_pr.text(r_grid[mask][idx_lbl], min(0.96, p_iso[mask][idx_lbl]), f"F1={f1_val:.1f}", fontsize=7.5, color="#888888")

    clim = float(y.mean())
    ax_pr.axhline(clim, color="#444444", ls=":", lw=1.1, label=f"RI Climatology ({clim*100:.2f}%)")
    for name, probs, thr, col, ls in models:
        prec, rec, thrs = precision_recall_curve(y, probs)
        ap = average_precision_score(y, probs)
        ax_pr.plot(rec, prec, color=col, ls=ls, lw=2.2 if "BM5" in name else 1.7, label=f"{name} (AP={ap:.4f})", zorder=3)
        pred_b = (probs >= thr).astype(int)
        tp = np.sum((pred_b == 1) & (y == 1))
        fp = np.sum((pred_b == 1) & (y == 0))
        fn = np.sum((pred_b == 0) & (y == 1))
        op_r = tp / (tp + fn) if (tp + fn) else 0
        op_p = tp / (tp + fp) if (tp + fp) else 0
        ax_pr.scatter([op_r], [op_p], color=col, edgecolor="black", s=55, zorder=5)

    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall (POD)")
    ax_pr.set_ylabel("Precision (1 − FAR)")
    ax_pr.set_title("A. Precision–Recall (Held-Out >= 2020)")
    ax_pr.legend(loc="upper right", fontsize=8)
    ax_pr.grid(alpha=0.25)

    # Panel B: ROC Curve + SHIPS inset
    ax_roc = fig.add_subplot(gs[:, 1])
    ax_roc.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1.0)
    for name, probs, _, col, ls in models:
        fpr, tpr, _ = roc_curve(y, probs)
        ra = roc_auc_score(y, probs)
        ax_roc.plot(fpr, tpr, color=col, ls=ls, lw=2.2 if "BM5" in name else 1.7, label=f"{name.split('(')[0].strip()} (AUC={ra:.4f})")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (POD)")
    ax_roc.set_title("B. ROC Curve & 2020–2021 SHIPS Inset")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    sc = m4.get("ships_comparison_ens", {})
    if sc:
        ins = ax_roc.inset_axes([0.42, 0.32, 0.54, 0.30])
        s_pr = sc["ships_lgbm"]["pr_auc"]
        e_pr = sc["bm4_on_same_rows"]["pr_auc"]
        ins.barh([0, 1], [s_pr, e_pr], color=["#8C564B", C_BM5], height=0.55)
        ins.set_yticks([0, 1])
        ins.set_yticklabels(["SHIPS-LGBM", "BM5-Ens"])
        ins.set_xlim(0, max(s_pr, e_pr) + 0.16)
        ins.set_title("2020–21 Matched PR-AUC", fontsize=8, fontweight="bold")
        ins.tick_params(labelsize=7.5)
        ins.text(s_pr + 0.01, 0, f"{s_pr:.4f}", va="center", fontsize=7.5)
        ins.text(e_pr + 0.01, 1, f"{e_pr:.4f}", va="center", fontsize=7.5, fontweight="bold")

    # Panel C: Calibration Reliability + Sub-histogram
    ax_cal = fig.add_subplot(gs[0, 2])
    ax_hist = fig.add_subplot(gs[1, 2], sharex=ax_cal)
    ax_cal.plot([0, 1], [0, 1], color="#666666", ls="--", lw=1.0, label="Perfect Calibration")
    for name, probs, _, col, ls in [models[0], models[1], models[3], models[4]]:
        prob_true, prob_pred = calibration_curve(y, probs, n_bins=10, strategy="uniform")
        ax_cal.plot(prob_pred, prob_true, marker="o", ms=4.5, color=col, ls=ls, lw=1.8, label=name.split("(")[0].strip())

    me = m4["bm5_ens"]
    ax_cal.text(
        0.05, 0.72,
        f"BM5-Ens:\nBrier = {me['brier']:.5f}\nBSS = {me['bss']:.4f}\nECE = {me['ece']:.4f}",
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6F0", edgecolor=C_BM5, alpha=0.92),
    )
    ax_cal.set_ylabel("Observed RI Frequency")
    ax_cal.set_ylim(0.0, 1.02)
    ax_cal.set_title("C. Platt-Scaled Reliability (10 Bins)")
    ax_cal.legend(loc="lower right", fontsize=7.8)
    ax_cal.grid(alpha=0.25)
    plt.setp(ax_cal.get_xticklabels(), visible=False)

    ax_hist.hist(preds_v4["p_bm5_ens"].values, bins=np.linspace(0, 1, 21), color=C_BM5, alpha=0.75, edgecolor="white")
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Predicted Calibrated P(RI)")
    ax_hist.set_ylabel("Count (log)")
    ax_hist.grid(alpha=0.2)

    out_path = f"{FIG_DIR}/fig1_v3_pr_roc_reliability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)


def make_fig2(df_clean: pd.DataFrame, m3: dict):
    s7 = _load_mod("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")
    s11 = _load_mod("s11", f"{BASE}/scripts/11_tune_and_eval_v2.py")
    s13 = _load_mod("s13", f"{BASE}/scripts/13_tune_and_eval_v3.py")

    bm5_features = m3["bm5_features"]
    test_df = df_clean[df_clean["SEASON"] >= 2020].reset_index(drop=True)
    bst = lgb.Booster(model_file=f"{BASE}/checkpoints/best_lgbm_WP_v3.txt")
    explainer = shap.TreeExplainer(bst)
    sv = explainer.shap_values(test_df[bm5_features])
    if isinstance(sv, list):
        sv = sv[1]

    def cat_short(f: str) -> str:
        if f in s7.TRACK_FEATURES:
            return "Track/Motion"
        if f in s7.ERA5_FEATURES or f in s13.PHYS_ERA5_FEATURES:
            return "ERA5 Physics"
        if f in s11.OCEAN_FEATURES or f in s13.OCEAN_COUPLING_FEATURES:
            return "GODAS Ocean & Speed"
        if f in s11.TENDENCY_FEATURES:
            return "Causal Tendencies"
        if f in s11.PMW_FEATURES:
            return "TC-PRIMED PMW"
        if f in s7.SAT_SUMMARY_FEATURES or f in s13.SHEAR_REL_IR_FEATURES:
            return "GridSat IR & Shear-Rel"
        return "TemporalResNet18 (GPU)"

    mean_abs = np.mean(np.abs(sv), axis=0)
    tot = float(np.sum(mean_abs))
    sdf = pd.DataFrame({
        "feature": bm5_features,
        "cat": [cat_short(f) for f in bm5_features],
        "mean_abs": mean_abs,
        "pct": 100.0 * mean_abs / tot,
    }).sort_values("mean_abs", ascending=False).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    top20 = sdf.head(20).iloc[::-1]
    colors = [MOD_COLORS[c] for c in top20["cat"]]
    bars = ax1.barh(top20["feature"], top20["mean_abs"], color=colors, edgecolor="none", height=0.72)
    for bar, pct in zip(bars, top20["pct"]):
        ax1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", fontsize=8)
    ax1.set_xlim(0, float(top20["mean_abs"].max()) * 1.18)
    ax1.set_xlabel("Mean |SHAP| on Held-Out >= 2020 (log-odds)")
    ax1.set_title("A. Top-20 BM5 Predictors & Modality Shares")
    ax1.grid(axis="x", alpha=0.25)

    cat_shares = sdf.groupby("cat")["pct"].sum().sort_values(ascending=False)
    handles = [Patch(facecolor=MOD_COLORS[k], label=f"{k}: {v:.1f}%") for k, v in cat_shares.items()]
    ax1.legend(handles=handles, loc="lower right", fontsize=8, title="Modality Share", title_fontsize=8.5)

    # Panel B: era5_pot_gap_kt vs SHAP(era5_pot_gap_kt), colored by era5_vent_index
    idx_pg = bm5_features.index("era5_pot_gap_kt")
    x_pg = test_df["era5_pot_gap_kt"].values
    y_pg = sv[:, idx_pg]
    c_vi = test_df["era5_vent_index"].values
    ok = np.isfinite(x_pg) & np.isfinite(y_pg) & np.isfinite(c_vi)
    vmax_vi = float(np.nanpercentile(c_vi[ok], 95))
    sc = ax2.scatter(
        x_pg[ok], y_pg[ok], c=np.clip(c_vi[ok], 0, vmax_vi),
        cmap="viridis_r", s=12, alpha=0.65, edgecolors="none",
    )
    ax2.axhline(0.0, color="#444444", ls="--", lw=1.0)
    ax2.axvline(40.0, color="#999999", ls=":", lw=1.0)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Tang–Emanuel Ventilation Index (era5_vent_index)")
    ax2.set_xlabel("Potential Intensity Headroom: V_MPI − V_max (kt)")
    ax2.set_ylabel("SHAP Contribution to RI Log-Odds")
    ax2.set_title("B. Thermodynamic Headroom × Ventilation Interaction")
    ax2.grid(alpha=0.25)

    out_path = f"{FIG_DIR}/fig2_v3_shap_physics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)


def make_fig3(m4: dict):
    yr_rows = m4["regimes"]["yearly"]
    int_rows = m4["regimes"]["intensity"]
    sh_rows = m4["regimes"]["shear"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"wspace": 0.24})

    # Panel A: Year-by-year PR-AUC (Finalized 2020-2024 vs Provisional 2025-2026)
    labels_y = [r["regime"].replace("Year ", "") for r in yr_rows]
    x = np.arange(len(labels_y))
    w = 0.27
    bm2_y = [r["bm2"]["pr_auc"] for r in yr_rows]
    lgb_y = [r["bm5_lgb"]["pr_auc"] for r in yr_rows]
    ens_y = [r["bm5_ens"]["pr_auc"] for r in yr_rows]
    ax1.axvspan(4.5, len(labels_y) - 0.5, color="#F2F2F2", zorder=0, label="Provisional IBTrACS (2025–2026)")
    ax1.bar(x - w, bm2_y, width=w, color=C_BM2, label="BM2 (+ERA5)")
    ax1.bar(x, lgb_y, width=w, color=C_BM4, label="BM5-LGBM")
    ax1.bar(x + w, ens_y, width=w, color=C_BM5, label="BM5-Ens")
    for xi, val in zip(x + w, ens_y):
        ax1.text(xi, val + 0.012, f"{val:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_y)
    ax1.set_ylim(0, max(ens_y + bm2_y) + 0.24)
    ax1.set_ylabel("PR-AUC")
    ax1.set_title("A. Season-by-Season Held-Out Generalization (2020–2026)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Intensity & Shear Regimes
    reg_rows = int_rows + sh_rows
    labels_r = [r["regime"].replace(" (", "\n(") for r in reg_rows]
    xr = np.arange(len(labels_r))
    bm2_r = [r["bm2"]["pr_auc"] for r in reg_rows]
    ens_r = [r["bm5_ens"]["pr_auc"] for r in reg_rows]
    w2 = 0.34
    ax2.axvline(len(int_rows) - 0.5, color="#777777", ls="--", lw=1.0)
    ax2.bar(xr - w2 / 2, bm2_r, width=w2, color=C_BM2, label="BM2 (Track + Basic ERA5)")
    ax2.bar(xr + w2 / 2, ens_r, width=w2, color=C_BM5, label="BM5-Ens (Full-Physics + GPU CNN + PMW)")
    for xi, b2, e5 in zip(xr, bm2_r, ens_r):
        ax2.text(xi + w2 / 2, e5 + 0.012, f"{e5 - b2:+.2f}", ha="center", fontsize=7.5, color=C_BM5, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(labels_r, fontsize=8)
    ax2.set_ylim(0, max(ens_r + bm2_r) + 0.14)
    ax2.set_ylabel("PR-AUC")
    ax2.set_title("B. Initial Intensity & Shear Regime Skill")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    out_path = f"{FIG_DIR}/fig3_v3_regime_and_yearly.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)


def make_fig4(preds_v4: pd.DataFrame, df_full: pd.DataFrame, m4: dict):
    s6 = _load_mod("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    patches, _ = s6.open_patches_array(f"{BASE}/checkpoints/gridsat_patches_WP.npz")
    thr_ens = m4["thresholds"]["bm5_ens"]

    # Attach global patch row index to test_preds_v4
    idx_map = df_full[["SID", "ISO_TIME"]].copy()
    idx_map["_patch_idx"] = np.arange(len(df_full))
    dfp = preds_v4.merge(idx_map, on=["SID", "ISO_TIME"], how="left")
    dfp["ISO_TIME"] = pd.to_datetime(dfp["ISO_TIME"])

    # Pick Case A (finalized RI typhoon with high BM5-Ens precision & >= 8 steps)
    fin = dfp[dfp["is_finalized_track"].astype(bool)]
    best_a, score_a = None, -1e9
    for sid, grp in fin.groupby("SID"):
        if len(grp) < 12 or grp["ri_24h"].sum() < 3 or grp["USA_WIND"].max() < 110:
            continue
        tp_prob = grp.loc[grp["ri_24h"] == 1, "p_bm5_ens"].max()
        bm2_tp = grp.loc[grp["ri_24h"] == 1, "p_bm2"].mean()
        sc = float(tp_prob - 0.3 * bm2_tp + 0.01 * grp["USA_WIND"].max())
        if sc > score_a:
            score_a, best_a = sc, sid

    # Pick Case B (False-alarm suppression: max(p_bm2 - p_bm5_ens) on non-RI storms)
    best_b, score_b = None, -1e9
    for sid, grp in fin.groupby("SID"):
        if len(grp) < 12 or grp["ri_24h"].sum() > 0:
            continue
        if grp["p_bm2"].max() < 0.35:
            continue
        sc = float((grp["p_bm2"] - grp["p_bm5_ens"]).max())
        if sc > score_b:
            score_b, best_b = sc, sid

    cases = [
        (best_a, "Case A: Early Major-Typhoon RI Detection"),
        (best_b, "Case B: High-Shear / Disorganized False-Alarm Suppression"),
    ]

    fig = plt.figure(figsize=(15.5, 11.5))
    outer = gridspec.GridSpec(1, 2, wspace=0.22)

    for col_i, (sid, title_prefix) in enumerate(cases):
        sub = dfp[dfp["SID"] == sid].sort_values("ISO_TIME").reset_index(drop=True)
        storm_name = str(sub["NAME"].iloc[0]) if pd.notna(sub["NAME"].iloc[0]) else sid
        season = int(sub["SEASON"].iloc[0])
        inner = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[col_i], height_ratios=[1.1, 1.1, 1.1, 1.15], hspace=0.35)
        t_vals = sub["ISO_TIME"]

        # 1. Wind & RI windows
        ax_w = fig.add_subplot(inner[0])
        ax_w.plot(t_vals, sub["USA_WIND"], color="#111111", lw=2.0, marker="o", ms=3, label="Best-Track V_max (kt)")
        for idx_r in np.where(sub["ri_24h"].values == 1)[0]:
            ax_w.axvspan(t_vals.iloc[idx_r], t_vals.iloc[min(idx_r + 1, len(sub) - 1)], color="#FFB38A", alpha=0.45)
        ax_w.set_ylabel("V_max (kt)")
        ax_w.set_title(f"{title_prefix}\n{storm_name} ({sid}, {season})")
        ax_w.grid(alpha=0.25)
        plt.setp(ax_w.get_xticklabels(), visible=False)

        # 2. P(RI) trajectories
        ax_p = fig.add_subplot(inner[1], sharex=ax_w)
        ax_p.plot(t_vals, sub["p_bm2"], color=C_BM2, ls="--", lw=1.6, label="BM2 (+ERA5)")
        ax_p.plot(t_vals, sub["p_bm4"], color=C_BM4, ls="-.", lw=1.6, label="BM4")
        ax_p.plot(t_vals, sub["p_bm5_ens"], color=C_BM5, ls="-", lw=2.2, label="BM5-Ens")
        ax_p.axhline(thr_ens, color="#444444", ls=":", lw=1.1, label=f"Threshold ({thr_ens:.2f})")
        ax_p.set_ylim(-0.02, 1.02)
        ax_p.set_ylabel("Calibrated P(RI)")
        ax_p.legend(loc="upper left", fontsize=7.5, ncol=2)
        ax_p.grid(alpha=0.25)
        plt.setp(ax_p.get_xticklabels(), visible=False)

        # 3. Physics drivers (V_MPI gap & Upshear-Left BT)
        ax_d = fig.add_subplot(inner[2], sharex=ax_w)
        ax_d2 = ax_d.twinx()
        l1 = ax_d.plot(t_vals, sub["era5_pot_gap_kt"], color="#0072B2", lw=1.6, label="V_MPI − V_max (kt)")
        l2 = ax_d2.plot(t_vals, sub["irwin_ul_200km"], color="#CC79A7", lw=1.6, label="Upshear-Left IR (K)")
        ax_d.set_ylabel("MPI Gap (kt)", color="#0072B2")
        ax_d2.set_ylabel("IR_UL (K)", color="#CC79A7")
        ax_d2.invert_yaxis()
        lines_all = l1 + l2
        ax_d.legend(lines_all, [l.get_label() for l in lines_all], loc="upper left" if col_i == 0 else "upper right", fontsize=7.5)
        ax_d.tick_params(axis="x", rotation=25, labelsize=8)
        ax_d.grid(alpha=0.25)

        # 4. 4 IR Thumbnails
        thumb_grid = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=inner[3], wspace=0.08)
        sample_idx = np.linspace(0, len(sub) - 1, 4, dtype=int)
        for ti, r_i in enumerate(sample_idx):
            ax_im = fig.add_subplot(thumb_grid[ti])
            p_idx = int(sub["_patch_idx"].iloc[r_i])
            ir_img = patches[p_idx, 0].astype(np.float32)
            ax_im.imshow(ir_img, cmap="inferno_r", vmin=190, vmax=295, origin="lower")
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            ts_str = sub["ISO_TIME"].iloc[r_i].strftime("%m-%d %Hz")
            ax_im.set_title(f"{ts_str}\nP={sub['p_bm5_ens'].iloc[r_i]:.2f}", fontsize=7.8)

    out_path = f"{FIG_DIR}/fig4_v3_typhoon_case_studies.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path} (Cases: A={best_a}, B={best_b})", flush=True)


def main():
    preds_v3 = pd.read_parquet(f"{BASE}/checkpoints/test_preds_v3_WP.parquet")
    preds_v4 = pd.read_parquet(f"{BASE}/checkpoints/test_preds_v4_WP.parquet")
    df_full = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_WP.parquet")
    df_clean = df_full.dropna(subset=["ri_24h", "SEASON", "dv_24h"]).reset_index(drop=True)
    with open(f"{BASE}/results/evaluation_v3_metrics.json") as f:
        m3 = json.load(f)
    with open(f"{BASE}/results/evaluation_v4_ensemble_metrics.json") as f:
        m4 = json.load(f)

    make_fig1(preds_v3, preds_v4, m3, m4)
    make_fig2(df_clean, m3)
    make_fig3(m4)
    make_fig4(preds_v4, df_full, m4)


if __name__ == "__main__":
    main()
