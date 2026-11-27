import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PAL = {
    "WP": "#0072B2",
    "NA": "#D55E00",
    "EP": "#009E73",
    "M2": "#7F7F7F",
    "M4": "#0072B2",
    "M5": "#D55E00",
    "SHIPS": "#CC79A7",
}


def make_fig1_ablation_and_pr_roc(metrics: dict, df_ow: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Symmetric Modality Ablation Ladder (Finalized Over-Water 2020-2024)
    ax = axes[0]
    steps = ["M1_Track", "M2_Track_ERA5", "M3_FullPhysics_Ocean", "M4_Phys_PMW_IR", "M5_Plus_ResNet34_v3"]
    labels = ["M1\nTrack\n(11)", "M2\n+ERA5\n(15)", "M3\n+Physics\n& Ocean", "M4\n+PMW &\nShear-IR", "M5\n+ResNet34\nv3"]
    x = np.arange(len(steps))
    for b, marker in [("WP", "o"), ("NA", "s"), ("EP", "^")]:
        ys, xs = [], []
        for idx, s in enumerate(steps):
            if s in metrics["ablation"][b]:
                xs.append(idx)
                ys.append(metrics["ablation"][b][s]["fin_ow"]["pr_auc"])
        ax.plot(xs, ys, marker=marker, lw=2.2, ms=7, color=PAL[b], label=f"{b} ({metrics['dataset_counts'][b]['fin_2020_2024_ow']:,} OW)")
        # Plot EP LOBO M5 zero-shot point as hollow triangle
        if b == "EP" and "WP+NA->EP_M5_ZeroShotCNN" in metrics["cross_basin"]:
            zs_pr = metrics["cross_basin"]["WP+NA->EP_M5_ZeroShotCNN"]["fin_ow"]["pr_auc"]
            ax.scatter([4], [zs_pr], marker="^", s=70, facecolors="none", edgecolors=PAL["EP"], lw=1.8, zorder=5, label="EP Zero-Shot M5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-Out PR-AUC (Finalized Over-Water 2020–2024)")
    ax.set_title("A. Symmetric Modality Ablation Across 3 Basins")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    # Panel B: Pooled 3-Basin PR Curve (Finalized Over-Water 2020-2024)
    ax = axes[1]
    y = df_ow["ri_24h"].astype(int).values
    base_rate = float(y.mean())
    r_grid = np.linspace(0.02, 0.99, 200)
    for f1v in [0.2, 0.3, 0.4, 0.5, 0.6]:
        p_iso = (f1v * r_grid) / (2.0 * r_grid - f1v)
        valid = (2.0 * r_grid - f1v) > 0
        valid &= (p_iso >= 0) & (p_iso <= 1.0)
        ax.plot(r_grid[valid], p_iso[valid], color="#DDDDDD", lw=0.9, ls="--", zorder=1)
        if np.any(valid):
            ax.text(r_grid[valid][-1] - 0.05, p_iso[valid][-1] + 0.015, f"F1={f1v:.1f}", fontsize=7, color="#888888")

    for col, nm, clr, ls in [
        ("p_single_M2", "Single-Basin M2 (Track+ERA5)", PAL["M2"], "--"),
        ("p_pan3_M4", "Pan-3 M4 (WP+NA+EP, 56)", PAL["M4"], "-"),
        ("p_pan3_M5", "Pan-3 M5 (+ResNet34 v3, 61)", PAL["M5"], "-"),
    ]:
        pr, rc, _ = precision_recall_curve(y, df_ow[col].values)
        ap = metrics["pan_basin"]["ALL_3BASINS"][
            "single_M2_fin_ow" if col == "p_single_M2" else ("pan3_M4_fin_ow" if col == "p_pan3_M4" else "pan3_M5_fin_ow")
        ]["pr_auc"]
        ax.plot(rc, pr, lw=2.2, ls=ls, color=clr, label=f"{nm}\n(PR-AUC = {ap:.4f})")
    ax.axhline(base_rate, color="#555555", ls=":", lw=1.1, label=f"3-Basin OW Baseline ({base_rate*100:.2f}%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (POD)")
    ax.set_ylabel("Precision (1 − FAR)")
    ax.set_title(f"B. Pooled 3-Basin PR Curve (n={len(y):,} OW)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=7.6)

    # Panel C: Calibration Reliability Diagram across WP, NA, EP (Pan-3 M4)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.6, label="Perfect Calibration")
    for b, marker in [("WP", "o"), ("NA", "s"), ("EP", "^")]:
        sb = df_ow[df_ow["_basin"] == b]
        pt, pp = calibration_curve(sb["ri_24h"].astype(int).values, sb["p_pan3_M4"].values, n_bins=10, strategy="quantile")
        ece = metrics["pan_basin"][b]["pan3_M4_fin_ow"]["ece"]
        bss = metrics["pan_basin"][b]["pan3_M4_fin_ow"]["bss"]
        ax.plot(pp, pt, marker=marker, lw=2.0, ms=5.5, color=PAL[b], label=f"{b}: ECE={ece:.4f}, BSS={bss:.3f}")
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("Forecast RI Probability")
    ax.set_ylabel("Observed RI Frequency")
    ax.set_title("C. Calibration Reliability (Pan-3 M4, OW)")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig1_paper_ablation_and_pr_roc.png")
    plt.close(fig)


def make_fig2_cross_basin_and_ships(metrics: dict, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: 3x3 Cross-Basin PR-AUC Transfer Heatmap (M4, 56 feats)
    ax = axes[0]
    basins = ["WP", "NA", "EP"]
    mat_pr = np.array([[metrics["cross_basin"]["matrix_3x3_ow_pr_auc"][r][c] for c in basins] for r in basins])
    mat_roc = np.array([[metrics["cross_basin"]["matrix_3x3_ow_roc_auc"][r][c] for c in basins] for r in basins])
    im = ax.imshow(mat_pr, cmap="YlGnBu", vmin=0.35, vmax=0.55)
    for i in range(3):
        for j in range(3):
            txt_c = "white" if mat_pr[i, j] > 0.46 else "black"
            ax.text(j, i, f"PR {mat_pr[i, j]:.3f}\nROC {mat_roc[i, j]:.3f}", ha="center", va="center", color=txt_c, fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"Test {b}" for b in basins])
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"Train {b}" for b in basins])
    ax.set_title("A. 3×3 Cross-Basin Zero-Shot Matrix (M4)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Held-Out OW PR-AUC")

    # Panel B: Single-Basin vs LOBO Zero-Shot vs Pan-Basin Pooled
    ax = axes[1]
    x = np.arange(3)
    w = 0.21
    v_m2 = [metrics["ablation"][b]["M2_Track_ERA5"]["fin_ow"]["pr_auc"] for b in basins]
    v_lobo = [
        metrics["cross_basin"]["NA+EP->WP_M4"]["fin_ow"]["pr_auc"],
        metrics["cross_basin"]["WP+EP->NA_M4"]["fin_ow"]["pr_auc"],
        metrics["cross_basin"].get("WP+NA->EP_M5_ZeroShotCNN", metrics["cross_basin"]["WP+NA->EP_M4"])["fin_ow"]["pr_auc"],
    ]
    v_pan4 = [metrics["pan_basin"][b]["pan3_M4_fin_ow"]["pr_auc"] for b in basins]
    v_pan5 = [metrics["pan_basin"][b]["pan3_M5_fin_ow"]["pr_auc"] for b in basins]
    ax.bar(x - 1.5 * w, v_m2, w, color="#999999", label="Single M2 (Track+ERA5)")
    ax.bar(x - 0.5 * w, v_lobo, w, color="#E69F00", label="LOBO Zero-Shot (Unseen Basin)")
    ax.bar(x + 0.5 * w, v_pan4, w, color=PAL["M4"], label="Pan-3 M4 (WP+NA+EP)")
    ax.bar(x + 1.5 * w, v_pan5, w, color=PAL["M5"], label="Pan-3 M5 (+ResNet34 v3)")
    for i in range(3):
        ax.text(x[i] - 1.5 * w, v_m2[i] + 0.008, f"{v_m2[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(x[i] - 0.5 * w, v_lobo[i] + 0.008, f"{v_lobo[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(x[i] + 0.5 * w, v_pan4[i] + 0.008, f"{v_pan4[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(x[i] + 1.5 * w, v_pan5[i] + 0.008, f"{v_pan5[i]:.2f}", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(basins)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Held-Out OW PR-AUC (2020–2024)")
    ax.set_title("B. Zero-Shot LOBO vs. Pan-Basin Skill")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3, loc="upper center", ncol=2)

    # Panel C: Official CIRA SHIPS Benchmark Comparison across WP, NA, EP
    ax = axes[2]
    sh_basins = [b for b in basins if b in metrics["ships"]]
    xs = np.arange(len(sh_basins))
    w2 = 0.25
    sh_v = [metrics["ships"][b]["ships_ens"]["pr_auc"] for b in sh_basins]
    m4_v = [metrics["ships"][b]["pan3_M4_same_rows"]["pr_auc"] for b in sh_basins]
    m5_v = [metrics["ships"][b]["pan3_M5_same_rows"]["pr_auc"] for b in sh_basins]
    ax.bar(xs - w2, sh_v, w2, color=PAL["SHIPS"], label="CIRA SHIPS-Ens (Same Rows)")
    ax.bar(xs, m4_v, w2, color=PAL["M4"], label="Pan-3 M4 (56)")
    ax.bar(xs + w2, m5_v, w2, color=PAL["M5"], label="Pan-3 M5 (+ResNet34 v3)")
    for i, b in enumerate(sh_basins):
        p_val = metrics["ships"][b]["boot_pan3M5_vs_ships"]["p_value_one_sided"]
        ax.text(xs[i] - w2, sh_v[i] + 0.01, f"{sh_v[i]:.3f}", ha="center", fontsize=7.3)
        ax.text(xs[i], m4_v[i] + 0.01, f"{m4_v[i]:.3f}", ha="center", fontsize=7.3)
        ax.text(xs[i] + w2, m5_v[i] + 0.01, f"{m5_v[i]:.3f}", ha="center", fontsize=7.3)
        ax.text(xs[i], max(sh_v[i], m4_v[i], m5_v[i]) + 0.048, f"M5 vs SHIPS\np={p_val:.4f}", ha="center", fontsize=7.3, fontweight="bold", color="#333333")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b}\n({metrics['ships'][b]['years_test']},\nn={metrics['ships'][b]['n_test_ow']:,})" for b in sh_basins])
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Matched Finalized OW PR-AUC")
    ax.set_title("C. Official CIRA SHIPS Benchmark (3 Basins)")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3, loc="upper right")

    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig2_paper_cross_basin_transfer.png")
    plt.close(fig)


def make_fig3_shap_and_physics(metrics: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Top 15 Pan-Basin SHAP features color-coded by modality
    ax = axes[0]
    cat_colors = {
        "ERA5 Physics (MPI/Vent/Shear)": "#0072B2",
        "Track / Motion": "#666666",
        "ResNet34_v3 (11-ch Dual-Head)": "#D55E00",
        "GridSat IR & Shear-Rel": "#E69F00",
        "GODAS Ocean & Speed": "#009E73",
        "TC-PRIMED PMW (89/37 GHz)": "#CC79A7",
        "Causal Tendencies": "#56B4E9",
    }
    top15 = metrics["shap_top20"][:15][::-1]
    ys = np.arange(len(top15))
    vals = [r["share_pct"] for r in top15]
    clrs = [cat_colors.get(r["category"], "#888888") for r in top15]
    ax.barh(ys, vals, color=clrs, edgecolor="white", lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["feature"] for r in top15], fontsize=8.3)
    for idx, v in enumerate(vals):
        ax.text(v + 0.15, idx, f"{v:.2f}%", va="center", fontsize=7.6)
    ax.set_xlabel("Share of Mean |SHAP| Attribution (%)")
    ax.set_title("A. Top 15 Pan-Basin RI Predictors (OW 2020–2024)")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(axis="x", alpha=0.25, ls="--")

    # Modality share inset box
    shares_txt = "Modality Shares:\n" + "\n".join([f"• {k.split(' (')[0]}: {v:.1f}%" for k, v in metrics["shap_modality_shares"].items()])
    ax.text(
        0.97, 0.05, shares_txt, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
    )

    # Panel B: 2D Physical Interaction — Potential Intensity Gap vs SHAP colored by Ventilation Index
    ax = axes[1]
    with np.load(f"{BASE}/checkpoints/pub_audit_shap_ow.npz", allow_pickle=False) as d:
        feats = list(d["features"])
        sv = d["shap_values"]
        pot_gap = d["pot_gap"]
        vent = d["vent"]
    idx_pg = feats.index("era5_pot_gap_kt")
    sv_pg = sv[:, idx_pg]
    ok = np.isfinite(pot_gap) & np.isfinite(vent) & np.isfinite(sv_pg)
    sc = ax.scatter(
        pot_gap[ok], sv_pg[ok], c=np.clip(vent[ok], 0.0, 0.35),
        cmap="viridis_r", s=10, alpha=0.55, edgecolors="none",
    )
    ax.axhline(0, color="#333333", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel("Potential Intensity Disequilibrium ($V_{MPI} - V_{max}$, kt)")
    ax.set_ylabel("SHAP Impact on RI Log-Odds")
    ax.set_title("B. Thermodynamic Fuel × Ventilation Interaction")
    ax.grid(alpha=0.25, ls="--")
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Tang–Emanuel Ventilation Index (clipped 0–0.35)")

    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig3_paper_shap_and_physics.png")
    plt.close(fig)


def make_fig4_thresholds_regimes_dv24(metrics: dict, df_ow: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    basins = ["WP", "NA", "EP"]

    # Panel A: Multi-Threshold RI Skill (25, 30, 35, 40 kt / 24h)
    ax = axes[0]
    kts = [25, 30, 35, 40]
    for b, mk in [("WP", "o"), ("NA", "s"), ("EP", "^")]:
        prs = [metrics["multi_threshold"][f"{k}kt"][b]["pr_auc"] for k in kts]
        rocs = [metrics["multi_threshold"][f"{k}kt"][b]["roc_auc"] for k in kts]
        ax.plot(kts, prs, marker=mk, lw=2.2, color=PAL[b], label=f"{b} PR-AUC (ROC {rocs[1]:.2f}–{rocs[-1]:.2f})")
    ax.set_xticks(kts)
    ax.set_xticklabels([f"≥{k} kt" for k in kts])
    ax.set_ylim(0.40, 0.62)
    ax.set_ylabel("Held-Out OW PR-AUC (Pan-3 M4)")
    ax.set_xlabel("24-Hour Intensification Threshold")
    ax.set_title("A. Multi-Threshold RI Skill (25–40 kt / 24h)")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.6)

    # Panel B: Regime Stratification (M2 vs Pan-3 M4 vs Pan-2 M5)
    ax = axes[1]
    rnames = [r for r in ["TD (<=33 kt)", "TS (34-63 kt)", "Cat 1-2 (64-95 kt)", "Major (>=96 kt)", "Low Shear (<=7.5 m/s)", "Mod Shear (7.5-12.5 m/s)"] if r in metrics["regimes"]]
    y_pos = np.arange(len(rnames))
    h = 0.27
    m2_r = [metrics["regimes"][r]["m2"]["pr_auc"] for r in rnames]
    m4_r = [metrics["regimes"][r]["pan3_m4"]["pr_auc"] for r in rnames]
    m5_r = [metrics["regimes"][r]["pan3_m5"]["pr_auc"] for r in rnames]
    ax.barh(y_pos - h, m2_r, h, color="#999999", label="Single M2")
    ax.barh(y_pos, m4_r, h, color=PAL["M4"], label="Pan-3 M4")
    ax.barh(y_pos + h, m5_r, h, color=PAL["M5"], label="Pan-3 M5")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r}\n(n={metrics['regimes'][r]['n']:,}, RI={metrics['regimes'][r]['n_ri']})" for r in rnames], fontsize=7.6)
    ax.set_xlabel("Held-Out 3-Basin OW PR-AUC")
    ax.set_title("B. Skill Across Intensity & Shear Regimes")
    ax.grid(axis="x", alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=7.5)

    # Panel C: Continuous dV_24h Predicted vs Observed Scatter (Finalized Over-Water 2020-2024)
    ax = axes[2]
    for b, alpha in [("WP", 0.28), ("NA", 0.28), ("EP", 0.28)]:
        sb = df_ow[df_ow["_basin"] == b]
        r = metrics["dv24_regression"][b]
        ax.scatter(sb["dv24_pred_pan3"], sb["dv_24h"], s=7, alpha=alpha, color=PAL[b], edgecolors="none",
                   label=f"{b}: MAE={r['mae_kt']:.1f} kt, r={r['pearson_r']:.2f}")
    ax.plot([-55, 75], [-55, 75], "k--", lw=1.1, alpha=0.7)
    ax.axhline(30, color="#B22222", ls=":", lw=1.0, alpha=0.75)
    ax.axvline(30, color="#B22222", ls=":", lw=1.0, alpha=0.75)
    ax.set_xlim(-55, 75)
    ax.set_ylim(-65, 85)
    ax.set_xlabel("Predicted 24h Intensity Change (kt)")
    ax.set_ylabel("Observed 24h Intensity Change (kt)")
    ax.set_title("C. Continuous ΔV_24h Regression (OW 2020–2024)")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left", fontsize=7.7)

    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig4_paper_thresholds_and_regimes.png")
    plt.close(fig)


def main():
    out_dir = f"{BASE}/results/figures_paper"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{BASE}/results/publication_audit_3basin_metrics.json") as f:
        metrics = json.load(f)
    df = pd.read_parquet(f"{BASE}/checkpoints/pub_audit_test_preds.parquet")
    df_ow = df[df["is_finalized_2020_2024"] & df["over_water_24h"]].reset_index(drop=True)

    make_fig1_ablation_and_pr_roc(metrics, df_ow, out_dir)
    make_fig2_cross_basin_and_ships(metrics, out_dir)
    make_fig3_shap_and_physics(metrics, out_dir)
    make_fig4_thresholds_regimes_dv24(metrics, df_ow, out_dir)
    print(f"Generated 4 300-DPI paper figures -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
