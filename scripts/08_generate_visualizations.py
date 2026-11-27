import argparse
import gc
import importlib.util
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)
FIG_DIR = f"{BASE}/results/figures"

# Colorblind-safe Okabe-Ito publication palette
COL_BM1 = "#64748B"   # Slate gray-blue
COL_BM2 = "#0072B2"   # Deep blue
COL_BM3 = "#D55E00"   # Vermilion / orange-red

COL_MOD_TRACK = "#0072B2"
COL_MOD_ERA5 = "#009E73"
COL_MOD_SAT = "#D55E00"


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def ensure_cnn_fold_weights(s6, df_clean: pd.DataFrame, fold_filter: int | None = None):
    """Cache fold SatCNN(arch='tiny') weight checkpoints if not yet saved alongside .npz outputs."""
    fold_dir = f"{BASE}/checkpoints/sat_cnn_folds"
    os.makedirs(fold_dir, exist_ok=True)
    needed = [fold_filter] if fold_filter is not None else list(range(5))
    missing = [k for k in needed if not os.path.exists(f"{fold_dir}/fold_{k}_tiny_weights.pt")]
    if not missing:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 2))

    # Align clean rows with patches row indices in enriched_WP.parquet
    enriched = pd.read_parquet(f"{BASE}/checkpoints/enriched_WP.parquet")
    keep_mask = (enriched["ri_24h"].notna() & enriched["SEASON"].notna()).values
    row_to_patch = np.where(keep_mask)[0]
    train_mask = (df_clean["SEASON"] < 2020).values
    train_df = df_clean[train_mask].reset_index(drop=True)
    tr_patch_all = row_to_patch[train_mask]
    y_train = train_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    patches, valid_mask = s6.open_patches_array(f"{BASE}/checkpoints/gridsat_patches_WP.npz")
    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(42)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y_train, groups=groups)):
        if fold not in missing:
            continue
        t0 = time.time()
        w_path = f"{fold_dir}/fold_{fold}_tiny_weights.pt"
        tr_p_idx = tr_patch_all[tr_idx]
        va_p_idx = tr_patch_all[va_idx]
        mean, std = s6.compute_fold_stats(patches, tr_p_idx, valid_mask)

        tr_buf = s6.load_clipped_float16_subset(patches, tr_p_idx, valid_mask)
        va_buf = s6.load_clipped_float16_subset(patches, va_p_idx, valid_mask)
        tr_valid = valid_mask[tr_p_idx]
        va_valid = valid_mask[va_p_idx]

        s6.set_seed(42 + fold)
        model = s6.SatCNN(arch="tiny", dropout=0.3).to(device)
        y_tr = y_train[tr_idx]
        pos_local = np.where(y_tr == 1)[0]
        neg_local = np.where(y_tr == 0)[0]
        # 2.5x negative subsampling per epoch preserves balanced pos/neg weighting at ~5x faster CPU speed
        pos_weight = torch.tensor([2.5], dtype=torch.float32, device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-2)
        epochs = 8
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        best_val_pr = -1.0
        best_state = None
        no_imp = 0
        y_tr_f = y_tr.astype(np.float32)

        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            neg_sub = rng.choice(neg_local, size=min(len(neg_local), int(2.5 * len(pos_local))), replace=False)
            ep_idx = np.concatenate([pos_local, neg_sub])
            rng.shuffle(ep_idx)
            tr_loss = 0.0
            for start in range(0, len(ep_idx), 128):
                b_idx = ep_idx[start : min(start + 128, len(ep_idx))]
                xb = s6.prepare_batch_tensor(tr_buf, b_idx, tr_valid[b_idx], mean, std, augment=True).to(device)
                yb = torch.from_numpy(y_tr_f[b_idx]).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * len(xb)
            scheduler.step()

            va_logits, _ = s6.predict_buffer(model, va_buf, va_valid, mean, std, 256, device)
            va_probs = 1.0 / (1.0 + np.exp(-va_logits))
            va_pr = float(average_precision_score(y_train[va_idx], va_probs))
            if va_pr > best_val_pr:
                best_val_pr = va_pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            print(
                f"[Weight Cache Fold {fold} Ep {ep:02d}/{epochs}] loss={tr_loss/len(ep_idx):.4f} "
                f"val_PR-AUC={va_pr:.4f} (best={best_val_pr:.4f}, {time.time()-t_ep:.1f}s)",
                flush=True,
            )
            if no_imp >= 4:
                break

        tmp_w = f"{w_path}.tmp"
        torch.save({
            "fold": fold,
            "arch": "tiny",
            "model_state": best_state,
            "mean": mean,
            "std": std,
            "val_pr_auc": best_val_pr,
        }, tmp_w)
        os.replace(tmp_w, w_path)
        print(f"Saved weight checkpoint ({time.time()-t0:.1f}s) -> {w_path}", flush=True)
        del tr_buf, va_buf
        gc.collect()


def plot_fig1_pr_roc_reliability(y_test: np.ndarray, res1: dict, res2: dict, res3: dict, ri_rate: float):
    fig = plt.figure(figsize=(17.2, 5.6))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.28)

    # Panel A: Precision-Recall Curve
    ax_pr = fig.add_subplot(outer[0, 0])
    rec_grid = np.linspace(0.01, 0.99, 300)
    for f1_val in [0.2, 0.3, 0.4, 0.5, 0.6]:
        valid = rec_grid > (f1_val / 2.0 + 1e-4)
        r_v = rec_grid[valid]
        p_v = (f1_val * r_v) / (2.0 * r_v - f1_val)
        mask = (p_v >= 0.0) & (p_v <= 1.0)
        ax_pr.plot(r_v[mask], p_v[mask], color="#CBD5E1", lw=0.9, ls=":", zorder=1)
        # Label iso-F1 line near right boundary
        if np.any(mask):
            idx_lbl = np.argmin(np.abs(r_v[mask] - 0.92))
            lx, ly = r_v[mask][idx_lbl], p_v[mask][idx_lbl]
            if ly < 0.96:
                ax_pr.text(lx, ly + 0.012, f"F1={f1_val:.1f}", fontsize=7.5, color="#64748B", ha="center")

    ax_pr.axhline(ri_rate, color="#475569", ls="--", lw=1.2, label=f"Climatology ({ri_rate*100:.2f}%)", zorder=2)

    specs = [
        ("BM1 (Track, 11)", res1, COL_BM1, "-", "o", (-46, -16)),
        ("BM2 (Track + ERA5, 15)", res2, COL_BM2, "-.", "s", (10, -14)),
        ("BM3 (Track + ERA5 + Sat, 24)", res3, COL_BM3, "-", "D", (10, 8)),
    ]
    for label, res, col, ls, marker, offset in specs:
        p_cal = res["cal_test"]
        m = res["metrics"]
        prec, rec, _ = precision_recall_curve(y_test, p_cal)
        ax_pr.plot(rec, prec, color=col, lw=2.2, ls=ls, label=f"{label} | PR-AUC={m['pr_auc_cal']:.4f}", zorder=3)
        op_rec = m["pod"]
        op_prec = 1.0 - m["far"]
        ax_pr.scatter([op_rec], [op_prec], color=col, edgecolor="white", s=70, marker=marker, zorder=5, lw=1.1)
        ax_pr.annotate(
            f"thr={m['threshold']:.3f}\n(F1={m['f1']:.3f})",
            xy=(op_rec, op_prec),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.6,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.88, lw=0.7),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7),
            zorder=6,
        )

    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall (POD)")
    ax_pr.set_ylabel("Precision (1 − FAR)")
    ax_pr.set_title("A. Precision–Recall Curve (Held-Out ≥ 2020)")
    ax_pr.grid(alpha=0.22, lw=0.6)
    ax_pr.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel B: ROC Curve
    ax_roc = fig.add_subplot(outer[0, 1])
    ax_roc.plot([0, 1], [0, 1], color="#64748B", ls="--", lw=1.1, label="No-Skill (AUC=0.5000)")
    for label, res, col, ls, marker, _ in specs:
        p_cal = res["cal_test"]
        m = res["metrics"]
        fpr, tpr, _ = roc_curve(y_test, p_cal)
        ax_roc.plot(fpr, tpr, color=col, lw=2.2, ls=ls, label=f"{label} | ROC-AUC={m['roc_auc_cal']:.4f}")
        y_pred = (p_cal >= m["threshold"]).astype(int)
        fp_rate = float(((y_pred == 1) & (y_test == 0)).sum() / max(1, (y_test == 0).sum()))
        ax_roc.scatter([fp_rate], [m["pod"]], color=col, edgecolor="white", s=65, marker=marker, zorder=5, lw=1.1)

    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (POD)")
    ax_roc.set_title("B. ROC Curve (Platt-Calibrated)")
    ax_roc.grid(alpha=0.22, lw=0.6)
    ax_roc.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel C: Calibration Reliability Diagram + Sub-Histogram
    c_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[3.1, 1.05], hspace=0.08)
    ax_rel = fig.add_subplot(c_gs[0])
    ax_hist = fig.add_subplot(c_gs[1], sharex=ax_rel)

    ax_rel.plot([0, 1], [0, 1], color="#475569", ls="--", lw=1.1, label="Perfect Calibration")
    bins = np.linspace(0.0, 1.0, 11)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    width = 0.025

    for idx_m, (label, res, col, ls, marker, _) in enumerate(specs):
        p_cal = res["cal_test"]
        m = res["metrics"]
        prob_true, prob_pred = calibration_curve(y_test, p_cal, n_bins=10, strategy="uniform")
        short_lbl = label.split(" (")[0]
        ax_rel.plot(
            prob_pred,
            prob_true,
            marker=marker,
            markersize=5.2,
            color=col,
            lw=2.0,
            ls=ls,
            label=f"{short_lbl}: Brier={m['brier_score']:.5f}, BSS={m['bss']:.4f}",
        )
        counts, _ = np.histogram(p_cal, bins=bins)
        ax_hist.bar(bin_centers + (idx_m - 1) * width, counts, width=width, color=col, alpha=0.82, edgecolor="white", lw=0.4)

    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.02)
    ax_rel.set_ylabel("Observed RI Frequency")
    ax_rel.set_title("C. Calibration Reliability & Prediction Density")
    ax_rel.grid(alpha=0.22, lw=0.6)
    ax_rel.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.9)
    plt.setp(ax_rel.get_xticklabels(), visible=False)

    ax_rel.text(
        0.97,
        0.06,
        f"BM3 Platt Scaling\nBrier = {res3['metrics']['brier_score']:.5f}\nBSS = {res3['metrics']['bss']:.4f}",
        transform=ax_rel.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=COL_BM3, lw=1.0),
    )

    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Forecast Calibrated RI Probability")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(alpha=0.22, lw=0.6)
    ax_hist.set_xlim(0.0, 1.0)

    fig.suptitle(
        f"Western North Pacific Tropical Cyclone Rapid Intensification: Held-Out Benchmark Evaluation (SEASON ≥ 2020, n = {len(y_test):,})",
        y=1.01,
    )
    out_path = f"{FIG_DIR}/fig1_pr_roc_reliability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)


def plot_fig2_shap_multimodal(
    X_test_bm3: pd.DataFrame,
    bm3_booster,
    track_feats: list[str],
    era5_feats: list[str],
):
    explainer = shap.TreeExplainer(bm3_booster)
    sv = explainer.shap_values(X_test_bm3)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv, dtype=np.float64)

    mean_abs = np.mean(np.abs(sv), axis=0)
    total_shap = float(np.sum(mean_abs))

    def get_modality(f: str) -> str:
        if f in track_feats:
            return "Track/Motion"
        if f in era5_feats:
            return "ERA5 Environment"
        return "Satellite IR & CNN"

    rows = []
    for f, mval in zip(X_test_bm3.columns, mean_abs):
        rows.append({
            "feature": f,
            "modality": get_modality(f),
            "mean_abs_shap": float(mval),
            "share_pct": float(100.0 * mval / total_shap),
        })
    shap_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    mod_shares = shap_df.groupby("modality")["share_pct"].sum().to_dict()

    fig, (ax_bar, ax_dep) = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.05, 1.1], "wspace": 0.25})

    # Panel A: Top 15 grouped modality SHAP bar chart
    top15 = shap_df.head(15).iloc[::-1]
    mod_colors = {
        "Track/Motion": COL_MOD_TRACK,
        "ERA5 Environment": COL_MOD_ERA5,
        "Satellite IR & CNN": COL_MOD_SAT,
    }
    colors = [mod_colors[m] for m in top15["modality"]]
    y_pos = np.arange(len(top15))
    bars = ax_bar.barh(y_pos, top15["mean_abs_shap"], color=colors, edgecolor="white", height=0.72, alpha=0.92)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(top15["feature"], fontsize=9.2)
    ax_bar.set_xlabel("Mean |SHAP Value| (Impact on RI Log-Odds)")
    ax_bar.set_title("A. Top 15 Multimodal Predictors by Modality (BM3)")
    ax_bar.grid(axis="x", alpha=0.22, lw=0.6)
    max_x = float(top15["mean_abs_shap"].max())
    ax_bar.set_xlim(0.0, max_x * 1.24)

    for bar, (_, r) in zip(bars, top15.iterrows()):
        ax_bar.text(
            bar.get_width() + max_x * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['mean_abs_shap']:.3f} ({r['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1E293B",
        )

    legend_handles = [
        Patch(facecolor=COL_MOD_TRACK, label=f"Track/Motion ({mod_shares.get('Track/Motion', 0.0):.2f}%)"),
        Patch(facecolor=COL_MOD_SAT, label=f"Satellite IR & CNN ({mod_shares.get('Satellite IR & CNN', 0.0):.2f}%)"),
        Patch(facecolor=COL_MOD_ERA5, label=f"ERA5 Environment ({mod_shares.get('ERA5 Environment', 0.0):.2f}%)"),
    ]
    ax_bar.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.94, title="Modality Share (All 24 Feats)", title_fontsize=8.5)

    sat_share = mod_shares.get("Satellite IR & CNN", 0.0)
    ax_bar.text(
        0.97,
        0.31,
        f"Total Satellite Share:\n{sat_share:.2f}%\n(Top 15 covers {shap_df.head(15)['share_pct'].sum():.1f}%)",
        transform=ax_bar.transAxes,
        ha="right",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=COL_MOD_SAT, lw=1.0),
    )

    # Panel B: 2D Physical Interaction Dependence (era5_sst_c vs SHAP(era5_sst_c), colored by irwin_mean_100km)
    sst_idx = list(X_test_bm3.columns).index("era5_sst_c")
    x_sst = X_test_bm3["era5_sst_c"].values.astype(np.float64)
    y_shap = sv[:, sst_idx]
    c_ir = X_test_bm3["irwin_mean_100km"].values.astype(np.float64)

    valid = np.isfinite(x_sst) & np.isfinite(y_shap) & np.isfinite(c_ir)
    x_sst_v, y_shap_v, c_ir_v = x_sst[valid], y_shap[valid], c_ir[valid]
    # Plot warm/disorganized first, cold intense convection on top so physical pattern stands out
    order = np.argsort(-c_ir_v)
    sc = ax_dep.scatter(
        x_sst_v[order],
        y_shap_v[order],
        c=c_ir_v[order],
        cmap="RdYlBu_r",
        vmin=195.0,
        vmax=280.0,
        s=14,
        alpha=0.72,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax_dep, pad=0.02, aspect=28)
    cbar.set_label("Inner-Core 11 µm IR Mean BT (irwin_mean_100km, K)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.5)

    ax_dep.axhline(0.0, color="#475569", ls="--", lw=1.0)
    ax_dep.axvline(26.5, color="#64748B", ls=":", lw=1.0)

    # Annotate binned means over warm SST (>=27.5C) for cold (<220K) vs warm (>250K) tops
    warm_ocean = x_sst_v >= 27.5
    cold_cloud = warm_ocean & (c_ir_v < 220.0)
    warm_cloud = warm_ocean & (c_ir_v > 250.0)
    if np.any(cold_cloud) and np.any(warm_cloud):
        ax_dep.text(
            0.04,
            0.95,
            f"SST ≥ 27.5 °C regimes:\n"
            f"• Cold CDO (<220 K): mean SHAP = {y_shap_v[cold_cloud].mean():+.3f}\n"
            f"• Warm/Disorg (>250 K): mean SHAP = {y_shap_v[warm_cloud].mean():+.3f}",
            transform=ax_dep.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94A3B8", alpha=0.92),
        )

    ax_dep.set_xlabel("ERA5 Sea Surface Temperature (era5_sst_c, °C)")
    ax_dep.set_ylabel("SHAP Value for era5_sst_c (RI Log-Odds)")
    ax_dep.set_title("B. Physical Interaction: SST × Inner-Core IR Cloud-Top Temp")
    ax_dep.grid(alpha=0.22, lw=0.6)

    fig.suptitle("Benchmark #3 Multimodal Feature Attribution & Convective-Ocean Coupling (SEASON ≥ 2020)", y=0.99)
    out_path = f"{FIG_DIR}/fig2_shap_multimodal.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)
    return shap_df, mod_shares


def compute_fold_avg_gradcam(s6, patch_f16: np.ndarray, fold_checkpoints: list[dict], device: torch.device) -> np.ndarray:
    """Hook final conv block (backbone[-1]) across all 5 fold TinySatCNN checkpoints and return 128x128 Grad-CAM."""
    cams = []
    for ckpt in fold_checkpoints:
        model = s6.SatCNN(arch="tiny", dropout=0.3).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        acts_holder = []
        grads_holder = []

        def fwd_hook(_mod, _inp, out):
            acts_holder.append(out)

        def bwd_hook(_mod, _grad_in, grad_out):
            grads_holder.append(grad_out[0])

        h1 = model.backbone[-1].register_forward_hook(fwd_hook)
        h2 = model.backbone[-1].register_full_backward_hook(bwd_hook)

        mean = ckpt["mean"]
        std = ckpt["std"]
        x = patch_f16.astype(np.float32).copy()
        x[0] = np.clip(x[0], s6.RAW_LOW, s6.RAW_HIGH)
        x[1] = np.clip(x[1], s6.RAW_LOW, s6.RAW_HIGH)
        x[2] = np.clip(x[2], s6.DIFF_LOW, s6.DIFF_HIGH)
        x[3] = np.clip(x[3], s6.DIFF_LOW, s6.DIFF_HIGH)
        x = (x - mean[:, None, None]) / (std[:, None, None] + 1e-6)
        x = np.nan_to_num(x, nan=0.0)
        xt = torch.from_numpy(x).unsqueeze(0).to(device)

        model.zero_grad(set_to_none=True)
        logit = model(xt)
        logit.backward()

        acts = acts_holder[0].detach()
        grads = grads_holder[0].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(128, 128), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        cmax = float(cam_up.max())
        if cmax > 1e-8:
            cam_up = cam_up / cmax
        cams.append(cam_up)
        h1.remove()
        h2.remove()

    avg_cam = np.mean(cams, axis=0)
    amax = float(avg_cam.max())
    if amax > 1e-8:
        avg_cam = avg_cam / amax
    return avg_cam


def add_range_rings(ax, lat_deg: float, col: str = "white"):
    cos_lat = max(0.1, float(np.cos(np.radians(lat_deg))))
    px_per_km_y = 1.0 / (0.07 * 111.195)
    px_per_km_x = 1.0 / (0.07 * 111.195 * cos_lat)
    for r_km, ls in [(100.0, "-"), (200.0, "--")]:
        ell = Ellipse(
            (64.0, 64.0),
            width=2.0 * r_km * px_per_km_x,
            height=2.0 * r_km * px_per_km_y,
            fill=False,
            edgecolor=col,
            lw=1.1,
            ls=ls,
            alpha=0.88,
        )
        ax.add_patch(ell)
    ax.plot(64.0, 64.0, marker="+", color=col, markersize=7, mew=1.4)


def plot_fig3_gradcam_overlays(
    s6,
    df_full_clean: pd.DataFrame,
    test_df: pd.DataFrame,
    patches,
    valid_mask: np.ndarray,
    thr_bm2: float,
    thr_bm3: float,
) -> list[dict]:
    fold_dir = f"{BASE}/checkpoints/sat_cnn_folds"
    fold_checkpoints = [
        torch.load(f"{fold_dir}/fold_{k}_tiny_weights.pt", map_location="cpu", weights_only=False)
        for k in range(5)
    ]
    device = torch.device("cpu")

    # Map clean test_df rows back to original patches indices
    enriched = pd.read_parquet(f"{BASE}/checkpoints/enriched_WP.parquet", columns=["SID", "ISO_TIME", "ri_24h", "SEASON"])
    keep_mask = (enriched["ri_24h"].notna() & enriched["SEASON"].notna()).values
    row_to_patch = np.where(keep_mask)[0]
    test_mask = (df_full_clean["SEASON"] >= 2020).values
    te_patch_idx = row_to_patch[test_mask]
    test_df = test_df.copy()
    test_df["_patch_idx"] = te_patch_idx

    # Select 2 distinct TP storms + 2 distinct Satellite FA-Save storms
    tp_pool = test_df[
        (test_df["ri_24h"] == 1)
        & (test_df["sat_valid_mask"] == True)
        & (test_df["p_bm3"] >= thr_bm3)
        & (test_df["irwin_mean_100km"] < 215.0)
    ].sort_values("p_bm3", ascending=False)
    tp_sel = tp_pool.drop_duplicates("SID").head(2)

    fa_pool = test_df[
        (test_df["ri_24h"] == 0)
        & (test_df["sat_valid_mask"] == True)
        & (test_df["p_bm2"] >= thr_bm2)
        & (test_df["p_bm3"] < thr_bm3)
    ].copy()
    fa_pool["_save_gap"] = fa_pool["p_bm2"] - fa_pool["p_bm3"]
    fa_pool = fa_pool[~fa_pool["SID"].isin(tp_sel["SID"])].sort_values("_save_gap", ascending=False)
    fa_sel = fa_pool.drop_duplicates("SID").head(2)

    selected = pd.concat([tp_sel.assign(_role="True Positive (RI=1)"), fa_sel.assign(_role="Satellite FP-Save (RI=0)")], ignore_index=True)

    fig, axes = plt.subplots(4, 3, figsize=(13.8, 16.2), gridspec_kw={"wspace": 0.18, "hspace": 0.24})
    col_titles = [
        "11 µm IR Brightness Temp (irwin_cdr, K)",
        "6-h IR Cooling (Δirwin_6h, K)",
        "11 µm IR + Fold-Avg Grad-CAM Overlay",
    ]
    records = []

    for r_i, row in selected.iterrows():
        p_idx = int(row["_patch_idx"])
        patch = np.asarray(patches[p_idx], dtype=np.float32)
        ir_t = np.nan_to_num(patch[0], nan=280.0)
        d_ir = np.nan_to_num(patch[2], nan=0.0)
        cam = compute_fold_avg_gradcam(s6, patches[p_idx], fold_checkpoints, device)

        sname = str(row["NAME"]) if pd.notna(row["NAME"]) and str(row["NAME"]).strip() else "UNNAMED"
        ts_str = pd.Timestamp(row["ISO_TIME"]).strftime("%Y-%m-%d %H UTC")

        ax0, ax1, ax2 = axes[r_i]
        im0 = ax0.imshow(ir_t, origin="lower", cmap="turbo_r", vmin=185.0, vmax=300.0)
        add_range_rings(ax0, float(row["LAT"]), col="white")

        im1 = ax1.imshow(d_ir, origin="lower", cmap="RdBu_r", vmin=-50.0, vmax=50.0)
        add_range_rings(ax1, float(row["LAT"]), col="#0F172A")

        ax2.imshow(ir_t, origin="lower", cmap="Greys_r", vmin=185.0, vmax=300.0)
        im2 = ax2.imshow(cam, origin="lower", cmap="inferno", alpha=0.52, vmin=0.0, vmax=1.0)
        add_range_rings(ax2, float(row["LAT"]), col="cyan")

        for c_i, ax in enumerate([ax0, ax1, ax2]):
            ax.set_xticks([0, 32, 64, 96, 127])
            ax.set_yticks([0, 32, 64, 96, 127])
            ax.set_xticklabels(["-4.5°", "-2.2°", "0°", "+2.2°", "+4.5°"], fontsize=7.8)
            ax.set_yticklabels(["-4.5°", "-2.2°", "0°", "+2.2°", "+4.5°"], fontsize=7.8)
            if r_i == 0:
                ax.set_title(col_titles[c_i], pad=10, fontsize=10.8)

        badge_col = COL_MOD_ERA5 if int(row["ri_24h"]) == 1 else COL_BM2
        ax0.set_ylabel(
            f"{row['_role']}\n{sname} ({row['SID']})\n{ts_str}\n"
            f"BM2 P={row['p_bm2']:.3f} | BM3 P={row['p_bm3']:.3f}",
            fontsize=8.6,
            fontweight="bold",
            color=badge_col,
            labelpad=8,
        )

        if r_i == 3:
            c0 = fig.colorbar(im0, ax=axes[:, 0], orientation="horizontal", fraction=0.024, pad=0.04, aspect=28)
            c0.set_label("11 µm Brightness Temperature (K)", fontsize=8.8)
            c1 = fig.colorbar(im1, ax=axes[:, 1], orientation="horizontal", fraction=0.024, pad=0.04, aspect=28)
            c1.set_label("6-h IR Tendency (K, blue = cooling)", fontsize=8.8)
            c2 = fig.colorbar(im2, ax=axes[:, 2], orientation="horizontal", fraction=0.024, pad=0.04, aspect=28)
            c2.set_label("Normalized Grad-CAM Relevance [0, 1]", fontsize=8.8)

        records.append({
            "role": str(row["_role"]),
            "SID": str(row["SID"]),
            "NAME": sname,
            "SEASON": int(row["SEASON"]),
            "ISO_TIME": pd.Timestamp(row["ISO_TIME"]).isoformat(),
            "ri_24h": int(row["ri_24h"]),
            "USA_WIND_kt": float(row["USA_WIND"]),
            "irwin_mean_100km_K": float(row["irwin_mean_100km"]),
            "bm2_prob": float(row["p_bm2"]),
            "bm3_prob": float(row["p_bm3"]),
        })

    fig.suptitle(
        "Satellite CNN Grad-CAM Spatial Attribution (SEASON ≥ 2020, Rings = 100 km Solid / 200 km Dashed)",
        y=0.985,
    )
    out_path = f"{FIG_DIR}/fig3_gradcam_ir_overlays.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)
    return records


def plot_fig4_case_studies(
    df_full_clean: pd.DataFrame,
    test_df: pd.DataFrame,
    patches,
    thr_bm1: float,
    thr_bm2: float,
    thr_bm3: float,
) -> dict:
    enriched = pd.read_parquet(f"{BASE}/checkpoints/enriched_WP.parquet", columns=["SID", "ISO_TIME", "ri_24h", "SEASON"])
    keep_mask = (enriched["ri_24h"].notna() & enriched["SEASON"].notna()).values
    row_to_patch = np.where(keep_mask)[0]
    test_mask = (df_full_clean["SEASON"] >= 2020).values
    te_patch_idx = row_to_patch[test_mask]
    test_df = test_df.copy()
    test_df["_patch_idx"] = te_patch_idx

    # Aggregate storm statistics for automatic Case A & Case B selection
    storm_stats = []
    for sid, g in test_df.groupby("SID"):
        g = g.sort_values("ISO_TIME")
        sname = str(g["NAME"].iloc[0]) if pd.notna(g["NAME"].iloc[0]) and str(g["NAME"].iloc[0]).strip() else "UNNAMED"
        storm_stats.append({
            "SID": sid,
            "NAME": sname,
            "SEASON": int(g["SEASON"].iloc[0]),
            "n": len(g),
            "n_ri": int(g["ri_24h"].sum()),
            "max_wind": float(g["USA_WIND"].max()),
            "bm2_fp": int(((g["p_bm2"] >= thr_bm2) & (g["ri_24h"] == 0)).sum()),
            "bm3_fp": int(((g["p_bm3"] >= thr_bm3) & (g["ri_24h"] == 0)).sum()),
            "bm3_tp": int(((g["p_bm3"] >= thr_bm3) & (g["ri_24h"] == 1)).sum()),
            "valid_sat": float(g["sat_valid_mask"].mean()),
        })
    sdf = pd.DataFrame(storm_stats)

    # Case A: Major typhoon with strong RI episode cleanly detected by BM3 (prefer named storms <=2024 or highest TP-FP)
    cand_a = sdf[(sdf["n_ri"] >= 4) & (sdf["max_wind"] >= 115.0) & (sdf["bm3_tp"] >= 4) & (sdf["valid_sat"] > 0.90)].copy()
    cand_a["_score"] = cand_a["bm3_tp"] - cand_a["bm3_fp"] + 0.01 * cand_a["max_wind"]
    case_a_row = cand_a.sort_values(["_score", "n_ri"], ascending=False).iloc[0]

    # Case B: Non-RI storm in favorable env where BM2 triggers multiple false alarms while BM3 stays suppressed
    cand_b = sdf[(sdf["n_ri"] == 0) & (sdf["n"] >= 12) & (sdf["bm2_fp"] >= 4) & (sdf["bm3_fp"] <= 1) & (sdf["valid_sat"] > 0.90)].copy()
    cand_b["_gap"] = cand_b["bm2_fp"] - cand_b["bm3_fp"]
    case_b_row = cand_b.sort_values(["_gap", "n"], ascending=False).iloc[0]

    fig = plt.figure(figsize=(18.2, 12.6))
    outer = gridspec.GridSpec(1, 2, wspace=0.22)
    summary_out = {}

    cases = [
        ("Case A — Early RI Detection", case_a_row),
        ("Case B — False-Alarm Suppression", case_b_row),
    ]

    for c_idx, (title_prefix, srow) in enumerate(cases):
        g = test_df[test_df["SID"] == srow["SID"]].sort_values("ISO_TIME").reset_index(drop=True)
        times = pd.to_datetime(g["ISO_TIME"])
        # Pick 5 evenly/structurally key thumbnail indices
        if c_idx == 0 and (g["ri_24h"] == 1).any():
            ri_idx = np.where(g["ri_24h"].values == 1)[0]
            peak_idx = int(np.argmax(g["USA_WIND"].values))
            raw_picks = [
                max(0, ri_idx[0] - 2),
                int(ri_idx[0]),
                int(ri_idx[len(ri_idx) // 2]),
                int(ri_idx[-1]),
                min(len(g) - 1, max(peak_idx, ri_idx[-1] + 2)),
            ]
            # Ensure strictly increasing unique 5 indices
            thumb_idx = sorted(list(dict.fromkeys(raw_picks)))
            while len(thumb_idx) < 5:
                for cand in np.linspace(0, len(g) - 1, 5, dtype=int):
                    if cand not in thumb_idx and len(thumb_idx) < 5:
                        thumb_idx.append(int(cand))
                thumb_idx.sort()
            thumb_idx = thumb_idx[:5]
        else:
            fp_idx = np.where((g["p_bm2"].values >= thr_bm2) & (g["ri_24h"].values == 0))[0]
            if len(fp_idx) >= 2:
                raw_picks = [0, int(fp_idx[0]), int(fp_idx[len(fp_idx) // 2]), int(fp_idx[-1]), len(g) - 1]
            else:
                raw_picks = list(np.linspace(0, len(g) - 1, 5, dtype=int))
            thumb_idx = sorted(list(dict.fromkeys(raw_picks)))
            while len(thumb_idx) < 5:
                for cand in np.linspace(0, len(g) - 1, 5, dtype=int):
                    if cand not in thumb_idx and len(thumb_idx) < 5:
                        thumb_idx.append(int(cand))
                thumb_idx.sort()
            thumb_idx = thumb_idx[:5]

        inner = gridspec.GridSpecFromSubplotSpec(
            4, 1, subplot_spec=outer[0, c_idx], height_ratios=[1.05, 1.05, 1.05, 1.1], hspace=0.22
        )
        ax1 = fig.add_subplot(inner[0])
        ax2 = fig.add_subplot(inner[1], sharex=ax1)
        ax3 = fig.add_subplot(inner[2], sharex=ax1)
        thumb_gs = gridspec.GridSpecFromSubplotSpec(1, len(thumb_idx), subplot_spec=inner[3], wspace=0.08)

        # Panel 1: Intensity + shaded RI ground truth
        ax1.plot(times, g["USA_WIND"], color="#0F172A", lw=2.2, marker="o", ms=3.0, label="Best-Track Vmax (kt)")
        in_ri = False
        ri_start = None
        for i_t in range(len(g)):
            if g["ri_24h"].iloc[i_t] == 1 and not in_ri:
                in_ri = True
                ri_start = times.iloc[i_t]
            elif g["ri_24h"].iloc[i_t] == 0 and in_ri:
                in_ri = False
                for a in (ax1, ax2, ax3):
                    a.axvspan(ri_start, times.iloc[i_t], color="#FDE68A", alpha=0.45, zorder=0)
        if in_ri:
            for a in (ax1, ax2, ax3):
                a.axvspan(ri_start, times.iloc[-1], color="#FDE68A", alpha=0.45, zorder=0)

        ax1.set_ylim(bottom=max(15.0, float(g["USA_WIND"].min()) - 5.0), top=float(g["USA_WIND"].max()) * 1.18)
        ax1.set_ylabel("Vmax (kt)")
        ax1.set_title(f"{title_prefix}: {srow['NAME']} ({srow['SID']}, {srow['SEASON']})", pad=14)
        ax1.grid(alpha=0.22, lw=0.6)
        ri_patch = Patch(facecolor="#FDE68A", alpha=0.65, label="Ground-Truth RI (≥30 kt / 24h)")
        h1, l1 = ax1.get_legend_handles_labels()
        ax1.legend(h1 + [ri_patch], l1 + ["Ground-Truth RI Window"], loc="upper left", fontsize=8.0, framealpha=0.92)
        plt.setp(ax1.get_xticklabels(), visible=False)

        # Panel 2: P(RI) trajectories
        ax2.plot(times, g["p_bm1"], color=COL_BM1, lw=1.6, ls=":", label=f"BM1 Track (thr={thr_bm1:.3f})")
        ax2.plot(times, g["p_bm2"], color=COL_BM2, lw=1.9, ls="-.", label=f"BM2 +ERA5 (thr={thr_bm2:.3f})")
        ax2.plot(times, g["p_bm3"], color=COL_BM3, lw=2.3, ls="-", label=f"BM3 +Sat (thr={thr_bm3:.3f})")
        ax2.axhline(thr_bm3, color=COL_BM3, ls="--", lw=1.0, alpha=0.75)
        ax2.axhline(thr_bm2, color=COL_BM2, ls=":", lw=0.9, alpha=0.65)
        ax2.set_ylim(-0.02, 0.90)
        ax2.set_ylabel("Calibrated P(RI)")
        ax2.grid(alpha=0.22, lw=0.6)
        ax2.legend(loc="upper right", fontsize=7.9, ncol=1, framealpha=0.92)
        plt.setp(ax2.get_xticklabels(), visible=False)

        # Panel 3: Environmental shear (left) + IR min BT (right)
        l_sh = ax3.plot(times, g["era5_shear_850_200"], color="#0284C7", lw=1.9, label="Shear 850–200 hPa (m/s)")
        ax3.set_ylabel("Vertical Shear (m/s)", color="#0284C7")
        ax3.tick_params(axis="y", labelcolor="#0284C7")
        ax3.set_ylim(-0.5, max(16.0, float(g["era5_shear_850_200"].max()) * 1.25))
        ax3.grid(alpha=0.22, lw=0.6)

        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        l_ir = ax3_r.plot(times, g["irwin_min_100km"], color="#B91C1C", lw=1.8, ls="--", label="IR Min BT 100 km (K)")
        ax3_r.set_ylabel("IR Min BT (K)", color="#B91C1C")
        ax3_r.tick_params(axis="y", labelcolor="#B91C1C")
        ir_min_v = float(g["irwin_min_100km"].min())
        ir_max_v = float(g["irwin_min_100km"].max())
        ax3_r.set_ylim(ir_max_v + 12.0, ir_min_v - 22.0)
        lines_all = l_sh + l_ir
        ax3.legend(lines_all, [l.get_label() for l in lines_all], loc="lower left", fontsize=8.0, framealpha=0.94)
        ax3.tick_params(axis="x", rotation=22)

        # Vertical guide lines + IR thumbnails
        sampled_ts = []
        last_im = None
        for k_t, t_i in enumerate(thumb_idx):
            ts_k = times.iloc[t_i]
            for a in (ax1, ax2, ax3):
                a.axvline(ts_k, color="#475569", ls=":", lw=0.95, alpha=0.85)
            ax2.text(
                ts_k,
                0.86,
                f"t{k_t+1}",
                ha="center",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#94A3B8", alpha=0.88, lw=0.6),
            )

            ax_th = fig.add_subplot(thumb_gs[0, k_t])
            p_idx = int(g["_patch_idx"].iloc[t_i])
            ir_patch = np.nan_to_num(np.asarray(patches[p_idx, 0], dtype=np.float32), nan=280.0)
            last_im = ax_th.imshow(ir_patch, origin="lower", cmap="turbo_r", vmin=185.0, vmax=300.0)
            add_range_rings(ax_th, float(g["LAT"].iloc[t_i]), col="white")
            ax_th.set_xticks([])
            ax_th.set_yticks([])
            ax_th.set_title(
                f"t{k_t+1}: {ts_k.strftime('%m-%d %HZ')}\nV={g['USA_WIND'].iloc[t_i]:.0f}kt | P3={g['p_bm3'].iloc[t_i]:.2f}",
                fontsize=7.7,
                pad=4,
            )
            sampled_ts.append({
                "label": f"t{k_t+1}",
                "ISO_TIME": ts_k.isoformat(),
                "USA_WIND_kt": float(g["USA_WIND"].iloc[t_i]),
                "ri_24h": int(g["ri_24h"].iloc[t_i]),
                "bm2_prob": float(g["p_bm2"].iloc[t_i]),
                "bm3_prob": float(g["p_bm3"].iloc[t_i]),
                "era5_shear_ms": float(g["era5_shear_850_200"].iloc[t_i]),
                "irwin_min_100km_K": float(g["irwin_min_100km"].iloc[t_i]),
            })

        if c_idx == 1 and last_im is not None:
            cbar_ax = fig.add_axes([0.92, 0.115, 0.011, 0.16])
            cb = fig.colorbar(last_im, cax=cbar_ax)
            cb.set_label("11 µm IR (K)", fontsize=8.5)

        summary_out[title_prefix] = {
            "SID": str(srow["SID"]),
            "NAME": str(srow["NAME"]),
            "SEASON": int(srow["SEASON"]),
            "n_steps": int(srow["n"]),
            "n_ri_steps": int(srow["n_ri"]),
            "max_wind_kt": float(srow["max_wind"]),
            "bm2_fp": int(srow["bm2_fp"]),
            "bm3_fp": int(srow["bm3_fp"]),
            "bm3_tp": int(srow["bm3_tp"]),
            "sampled_thumbnails": sampled_ts,
        }

    fig.suptitle("Post-2020 Western North Pacific Typhoon Case Studies: Multimodal RI Detection vs. False-Alarm Suppression", y=0.985)
    out_path = f"{FIG_DIR}/fig4_typhoon_case_studies.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}", flush=True)
    return summary_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-cnn-fold", type=int, default=-1, help="Only train/cache SatCNN weight checkpoint for fold K and exit")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    set_pub_style()

    s6 = _load_module("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    s7 = _load_module("s7", f"{BASE}/scripts/07_tune_and_eval_multimodal.py")

    df = pd.read_parquet(f"{BASE}/checkpoints/multimodal_WP.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    clean = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)

    if args.cache_cnn_fold >= 0:
        ensure_cnn_fold_weights(s6, clean, fold_filter=args.cache_cnn_fold)
        return

    ensure_cnn_fold_weights(s6, clean, fold_filter=None)

    train_df = clean[clean["SEASON"] < 2020].reset_index(drop=True)
    test_df = clean[clean["SEASON"] >= 2020].reset_index(drop=True)
    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values
    bs_clim = float(np.mean((y_test - float(y_train.mean())) ** 2))
    ri_rate_test = float(y_test.mean())

    _, params1 = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP.db")
    _, params2 = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP_enriched.db")
    _, params3 = s7.load_best_params(f"{BASE}/checkpoints/optuna_WP_multimodal.db")

    res1 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM1_FEATURES], y_train, groups, test_df[s7.BM1_FEATURES], y_test, params1, bs_clim
    )
    res2 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM2_FEATURES], y_train, groups, test_df[s7.BM2_FEATURES], y_test, params2, bs_clim
    )
    res3 = s7.evaluate_model_with_early_stop(
        train_df[s7.BM3_FEATURES], y_train, groups, test_df[s7.BM3_FEATURES], y_test, params3, bs_clim
    )

    with open(f"{BASE}/results/evaluation_metrics.json", "r") as f:
        eval_json = json.load(f)
    m3_ref = eval_json["three_way_comparison"]["benchmark_3"]
    assert abs(res3["metrics"]["pr_auc_cal"] - m3_ref["pr_auc_cal"]) < 1e-6, "BM3 PR-AUC mismatch"

    test_df["p_bm1"] = res1["cal_test"]
    test_df["p_bm2"] = res2["cal_test"]
    test_df["p_bm3"] = res3["cal_test"]

    plot_fig1_pr_roc_reliability(y_test, res1, res2, res3, ri_rate_test)
    shap_df, mod_shares = plot_fig2_shap_multimodal(
        test_df[s7.BM3_FEATURES], res3["booster"], s7.TRACK_FEATURES, s7.ERA5_FEATURES
    )

    patches, valid_mask = s6.open_patches_array(f"{BASE}/checkpoints/gridsat_patches_WP.npz")
    gradcam_records = plot_fig3_gradcam_overlays(
        s6,
        clean,
        test_df,
        patches,
        valid_mask,
        res2["metrics"]["threshold"],
        res3["metrics"]["threshold"],
    )
    case_studies = plot_fig4_case_studies(
        clean,
        test_df,
        patches,
        res1["metrics"]["threshold"],
        res2["metrics"]["threshold"],
        res3["metrics"]["threshold"],
    )

    summary_payload = {
        "test_rows": int(len(y_test)),
        "test_ri_rate": ri_rate_test,
        "benchmarks": {
            "bm1": res1["metrics"],
            "bm2": res2["metrics"],
            "bm3": res3["metrics"],
        },
        "bm3_modality_shap_shares_pct": mod_shares,
        "fig3_gradcam_snapshots": gradcam_records,
        "fig4_case_studies": case_studies,
    }
    sum_path = f"{FIG_DIR}/case_studies_summary.json"
    with open(sum_path, "w") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
