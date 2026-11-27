import argparse
import gc
import importlib.util
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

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


class ShearCoordConvNeXt(nn.Module):
    """11-ch Multi-Timestep + Shear-Coordinate Dual-Head (RI + dV24h) ConvNeXt-Tiny / ResNet34."""

    def __init__(self, arch: str = "convnext_tiny", in_ch: int = 11, dropout: float = 0.35, emb_dim: int = 64):
        super().__init__()
        if arch == "convnext_tiny":
            from torchvision.models import convnext_tiny

            base = convnext_tiny(weights=None)
            old_conv = base.features[0][0]
            base.features[0][0] = nn.Conv2d(
                in_ch, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                stride=old_conv.stride, padding=old_conv.padding, bias=True,
            )
            self.backbone = base.features
            feat_dim = 768
        else:
            from torchvision.models import resnet34

            base = resnet34(weights=None)
            base.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            feat_dim = 512

        self.drop = nn.Dropout(dropout)
        self.bottleneck = nn.Sequential(
            nn.Linear(feat_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(inplace=True),
        )
        self.ri_head = nn.Linear(emb_dim, 1)
        self.dv_head = nn.Linear(emb_dim, 1)

    def forward_features(self, x):
        h = self.backbone(x)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        pooled = self.drop(torch.cat([avg_p, max_p], dim=1))
        emb = self.bottleneck(pooled)
        z = self.drop(emb)
        ri_logit = self.ri_head(z).squeeze(-1)
        dv_pred = self.dv_head(z).squeeze(-1)
        return ri_logit, dv_pred, emb

    def forward(self, x):
        ri_logit, dv_pred, _ = self.forward_features(x)
        return ri_logit, dv_pred


def precompute_base_grids(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dy_px = torch.arange(128, dtype=torch.float32, device=device).sub_(64.0).view(1, 1, 128, 1)
    dx_px = torch.arange(128, dtype=torch.float32, device=device).sub_(64.0).view(1, 1, 1, 128)
    scale = 0.07 * 111.195
    return dx_px * scale, dy_px * scale


def make_gpu_batch_v3(
    patches_list: list,
    valid_list: list,
    basin_ids: np.ndarray,
    cur_idx: np.ndarray,
    lag6_idx: np.ndarray,
    lats: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    km_x_unit: torch.Tensor,
    km_y: torch.Tensor,
    mean8_t: torch.Tensor,
    std8_t: torch.Tensor,
    raw_low: float,
    raw_high: float,
    diff_low: float,
    diff_high: float,
    device: torch.device,
    augment: bool = False,
) -> torch.Tensor:
    b = len(cur_idx)
    x_sat = np.zeros((b, 8, 128, 128), dtype=np.float16)

    for bid in np.unique(basin_ids):
        bm = basin_ids == bid
        ci = cur_idx[bm]
        li = lag6_idx[bm]
        vm_cur = valid_list[bid][ci]
        if np.any(vm_cur):
            rows_cur = np.where(bm)[0][vm_cur]
            x_sat[rows_cur, 0:4] = patches_list[bid][ci[vm_cur]]
        has_l6 = li >= 0
        if np.any(has_l6):
            vm_l6 = np.zeros_like(has_l6, dtype=bool)
            vm_l6[has_l6] = valid_list[bid][li[has_l6]]
            if np.any(vm_l6):
                rows_l6 = np.where(bm)[0][vm_l6]
                x_sat[rows_l6, 4:8] = patches_list[bid][li[vm_l6]]

    xt_sat = torch.from_numpy(x_sat).to(device, non_blocking=True).float()
    xt_sat = torch.nan_to_num(xt_sat, nan=0.0)
    xt_sat[:, [0, 1, 4, 5]] = xt_sat[:, [0, 1, 4, 5]].clamp(raw_low, raw_high)
    xt_sat[:, [2, 3, 6, 7]] = xt_sat[:, [2, 3, 6, 7]].clamp(diff_low, diff_high)
    xt_sat = (xt_sat - mean8_t) / std8_t

    cos_lat = np.clip(np.cos(np.radians(lats)), 0.1, 1.0).astype(np.float32)
    su_clean = np.where(np.isfinite(su), su, 1.0).astype(np.float32)
    sv_clean = np.where(np.isfinite(sv), sv, 0.0).astype(np.float32)
    mag = np.hypot(su_clean, sv_clean)
    low_mag = (~np.isfinite(su)) | (~np.isfinite(sv)) | (mag < 1e-3)
    ux = np.where(low_mag, 1.0, su_clean / np.maximum(mag, 1e-6)).astype(np.float32)
    uy = np.where(low_mag, 0.0, sv_clean / np.maximum(mag, 1e-6)).astype(np.float32)

    t_cos = torch.from_numpy(cos_lat).to(device, non_blocking=True).view(b, 1, 1, 1)
    t_ux = torch.from_numpy(ux).to(device, non_blocking=True).view(b, 1, 1, 1)
    t_uy = torch.from_numpy(uy).to(device, non_blocking=True).view(b, 1, 1, 1)
    kx = km_x_unit * t_cos
    ky = km_y.expand(b, 1, 128, 128)
    s_along = (kx * t_ux + ky * t_uy) / 450.0
    s_left = (kx * (-t_uy) + ky * t_ux) / 450.0
    r_norm = torch.hypot(kx, ky) / 450.0
    xt = torch.cat([xt_sat, s_along, s_left, r_norm], dim=1)  # (B, 11, 128, 128)

    if augment:
        k = int(torch.randint(0, 4, (1,)).item())
        if k > 0:
            xt = torch.rot90(xt, k=k, dims=(2, 3))
        if torch.rand(1).item() < 0.5:
            xt = torch.flip(xt, dims=(3,))
        if torch.rand(1).item() < 0.5:
            xt = torch.flip(xt, dims=(2,))
    return xt


@torch.no_grad()
def predict_v3(
    s6,
    model: nn.Module,
    patches_list: list,
    valid_list: list,
    basin_ids: np.ndarray,
    idx_arr: np.ndarray,
    lag6_arr: np.ndarray,
    lats: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    km_x_unit: torch.Tensor,
    km_y: torch.Tensor,
    mean8_t: torch.Tensor,
    std8_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
):
    model.eval()
    n = len(idx_arr)
    ri_logits = np.zeros(n, dtype=np.float32)
    dv_preds = np.zeros(n, dtype=np.float32)
    embs = np.zeros((n, 64), dtype=np.float32)
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        xb = make_gpu_batch_v3(
            patches_list, valid_list, basin_ids[sl], idx_arr[sl], lag6_arr[sl],
            lats[sl], su[sl], sv[sl], km_x_unit, km_y,
            mean8_t, std8_t, s6.RAW_LOW, s6.RAW_HIGH, s6.DIFF_LOW, s6.DIFF_HIGH, device, augment=False,
        )
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lg, dv, eb = model.forward_features(xb)
        ri_logits[sl] = lg.float().cpu().numpy()
        dv_preds[sl] = (dv.float().cpu().numpy() * 30.0)
        embs[sl] = eb.float().cpu().numpy()
    return ri_logits, dv_preds, embs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basins", nargs="+", default=["WP"], help="One or more basins, e.g. WP or WP NA EP")
    parser.add_argument("--arch", default="resnet34", choices=["resnet34", "convnext_tiny"])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dv-weight", type=float, default=0.18, help="Auxiliary dV24h regression loss weight")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"06c Dual-Head Shear-Coord {args.arch} on {device} (basins={args.basins}, AMP={use_amp})", flush=True)

    s6 = _load_mod("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    s6b = _load_mod("s6b", f"{BASE}/scripts/06b_train_sat_cnn_gpu.py")

    dfs, patches_list, valid_list = [], [], []
    for bid, bname in enumerate(args.basins):
        pq_v3 = f"{BASE}/checkpoints/multimodal_v3_{bname}.parquet"
        pq_path = pq_v3 if os.path.exists(pq_v3) else f"{BASE}/checkpoints/multimodal_{bname}.parquet"
        dfb = pd.read_parquet(pq_path)
        dfb["ISO_TIME"] = pd.to_datetime(dfb["ISO_TIME"])
        dfb["_basin"] = bname
        dfb["_bid"] = bid
        dfb["_patch_idx"] = np.arange(len(dfb), dtype=np.int64)
        dfb["_lag6_idx"] = s6b.build_lag6_map(dfb)
        if "era5_shear_u" not in dfb.columns:
            dfb["era5_shear_u"] = np.nan
            dfb["era5_shear_v"] = np.nan
        dfs.append(dfb)

        npz_src = s6b.resolve_fast_patches_path(f"{BASE}/checkpoints/gridsat_patches_{bname}.npz")
        p_arr, v_arr = s6.open_patches_array(npz_src)
        p_arr = s6b.maybe_load_ram_patches(p_arr)
        patches_list.append(p_arr)
        valid_list.append(v_arr)
        print(f"Loaded {bname}: {len(dfb)} rows, valid patches={int(v_arr.sum())}", flush=True)

    df = pd.concat(dfs, ignore_index=True)
    clean_mask = df["ri_24h"].notna() & df["SEASON"].notna() & df["dv_24h"].notna()
    train_mask = clean_mask & (df["SEASON"].astype(int) < 2020)
    test_mask = clean_mask & (df["SEASON"].astype(int) >= 2020)

    if args.dry_run:
        print(f"Dry-run OK: total={len(df)}, train={int(train_mask.sum())}, test={int(test_mask.sum())}", flush=True)
        km_x, km_y = precompute_base_grids(device)
        m = ShearCoordConvNeXt(arch=args.arch, in_ch=11).to(device)
        m8 = torch.zeros((1, 8, 1, 1), device=device)
        s8 = torch.ones((1, 8, 1, 1), device=device)
        xb = make_gpu_batch_v3(
            patches_list, valid_list, df["_bid"].values[:4], df["_patch_idx"].values[:4],
            df["_lag6_idx"].values[:4], df["LAT"].values[:4], df["era5_shear_u"].values[:4],
            df["era5_shear_v"].values[:4], km_x, km_y, m8, s8,
            s6.RAW_LOW, s6.RAW_HIGH, s6.DIFF_LOW, s6.DIFF_HIGH, device, augment=True,
        )
        lg, dv, eb = m.forward_features(xb)
        print(f"Dry-run forward OK: xb={tuple(xb.shape)} logit={tuple(lg.shape)} dv={tuple(dv.shape)} emb={tuple(eb.shape)}", flush=True)
        return

    train_df = df.loc[train_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)
    y_train = train_df["ri_24h"].astype(int).values
    dv_train = (train_df["dv_24h"].to_numpy(dtype=np.float32) / 30.0)
    y_test = test_df["ri_24h"].astype(int).values
    dv_test_kt = test_df["dv_24h"].to_numpy(dtype=np.float32)
    groups = train_df["SEASON"].astype(int).values

    km_x_unit, km_y = precompute_base_grids(device)
    oof_logits = np.zeros(len(train_df), dtype=np.float32)
    oof_dv24 = np.zeros(len(train_df), dtype=np.float32)
    oof_pcs = np.zeros((len(train_df), 16), dtype=np.float32)
    te_logits_folds, te_dv_folds, te_pcs_folds, fold_metrics = [], [], [], []

    tag = "_".join(args.basins)
    fold_dir = f"{BASE}/checkpoints/sat_cnn_v3_{args.arch}_{tag}_folds"
    os.makedirs(fold_dir, exist_ok=True)
    os.makedirs(f"{BASE}/results", exist_ok=True)

    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(42)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y_train, groups=groups)):
        fold_npz = f"{fold_dir}/fold_{fold}_oof.npz"
        if os.path.exists(fold_npz):
            with np.load(fold_npz, allow_pickle=False) as fd:
                oof_logits[va_idx] = fd["va_logits"]
                oof_dv24[va_idx] = fd["va_dv24"]
                oof_pcs[va_idx] = fd["va_pc"]
                te_logits_folds.append(fd["te_logits"])
                te_dv_folds.append(fd["te_dv24"])
                te_pcs_folds.append(fd["te_pc"])
                fold_metrics.append(json.loads(str(fd["metric_json"])))
            print(f"[Fold {fold}] Loaded cached checkpoint.", flush=True)
            continue

        t_f = time.time()
        # Compute normalization stats from fold training patches (bid=0 WP stats if multi-basin, or pooled)
        if len(args.basins) == 1:
            mean4, std4 = s6.compute_fold_stats(patches_list[0], train_df["_patch_idx"].values[tr_idx], valid_list[0])
        else:
            # Stratified sample across basins
            means, vars_ = [], []
            for bid in range(len(args.basins)):
                bm = tr_idx[train_df["_bid"].values[tr_idx] == bid]
                if len(bm) > 0:
                    m4, s4 = s6.compute_fold_stats(patches_list[bid], train_df["_patch_idx"].values[bm], valid_list[bid])
                    means.append(m4)
                    vars_.append(s4 ** 2)
            mean4 = np.mean(means, axis=0).astype(np.float32)
            std4 = np.sqrt(np.mean(vars_, axis=0)).astype(np.float32)

        mean8 = np.concatenate([mean4, mean4]).astype(np.float32)
        std8 = np.concatenate([std4, std4]).astype(np.float32)
        mean8_t = torch.from_numpy(mean8).view(1, 8, 1, 1).to(device)
        std8_t = torch.from_numpy(std8).view(1, 8, 1, 1).to(device)

        model = ShearCoordConvNeXt(arch=args.arch, in_ch=11, dropout=0.35, emb_dim=64).to(device)
        n_pos = max(1, int(y_train[tr_idx].sum()))
        n_neg = max(1, len(tr_idx) - n_pos)
        bce_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device))
        huber_crit = nn.SmoothL1Loss(beta=0.5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_pr, best_state, no_imp = -1.0, None, 0
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            perm = rng.permutation(len(tr_idx))
            tr_loss = 0.0
            for start in range(0, len(tr_idx), args.batch_size):
                b = tr_idx[perm[start : min(start + args.batch_size, len(tr_idx))]]
                xb = make_gpu_batch_v3(
                    patches_list, valid_list,
                    train_df["_bid"].values[b], train_df["_patch_idx"].values[b], train_df["_lag6_idx"].values[b],
                    train_df["LAT"].values[b], train_df["era5_shear_u"].values[b], train_df["era5_shear_v"].values[b],
                    km_x_unit, km_y, mean8_t, std8_t, s6.RAW_LOW, s6.RAW_HIGH, s6.DIFF_LOW, s6.DIFF_HIGH, device, augment=True,
                )
                yb = torch.from_numpy(y_train[b].astype(np.float32)).to(device, non_blocking=True)
                dvb = torch.from_numpy(dv_train[b]).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    lg, dv_p = model(xb)
                    loss = (1.0 - args.dv_weight) * bce_crit(lg, yb) + args.dv_weight * huber_crit(dv_p, dvb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item()) * len(xb)
            scheduler.step()

            va_lg, _, _ = predict_v3(
                s6, model, patches_list, valid_list,
                train_df["_bid"].values[va_idx], train_df["_patch_idx"].values[va_idx], train_df["_lag6_idx"].values[va_idx],
                train_df["LAT"].values[va_idx], train_df["era5_shear_u"].values[va_idx], train_df["era5_shear_v"].values[va_idx],
                km_x_unit, km_y, mean8_t, std8_t, args.batch_size * 2, device,
            )
            va_pr = float(average_precision_score(y_train[va_idx], 1.0 / (1.0 + np.exp(-va_lg))))
            if va_pr > best_pr:
                best_pr = va_pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            print(f"[Fold {fold} Ep {ep:02d}] loss={tr_loss/len(tr_idx):.4f} val_PR-AUC={va_pr:.4f} (best={best_pr:.4f}, {time.time()-t_ep:.1f}s)", flush=True)
            if no_imp >= args.patience:
                break

        model.load_state_dict(best_state)
        torch.save({"model_state": best_state, "mean8": mean8, "std8": std8, "val_pr_auc": best_pr}, f"{fold_dir}/fold_{fold}.pt")

        tr_lg, _, tr_emb = predict_v3(
            s6, model, patches_list, valid_list,
            train_df["_bid"].values[tr_idx], train_df["_patch_idx"].values[tr_idx], train_df["_lag6_idx"].values[tr_idx],
            train_df["LAT"].values[tr_idx], train_df["era5_shear_u"].values[tr_idx], train_df["era5_shear_v"].values[tr_idx],
            km_x_unit, km_y, mean8_t, std8_t, args.batch_size * 2, device,
        )
        va_lg, va_dv, va_emb = predict_v3(
            s6, model, patches_list, valid_list,
            train_df["_bid"].values[va_idx], train_df["_patch_idx"].values[va_idx], train_df["_lag6_idx"].values[va_idx],
            train_df["LAT"].values[va_idx], train_df["era5_shear_u"].values[va_idx], train_df["era5_shear_v"].values[va_idx],
            km_x_unit, km_y, mean8_t, std8_t, args.batch_size * 2, device,
        )
        te_lg, te_dv, te_emb = predict_v3(
            s6, model, patches_list, valid_list,
            test_df["_bid"].values, test_df["_patch_idx"].values, test_df["_lag6_idx"].values,
            test_df["LAT"].values, test_df["era5_shear_u"].values, test_df["era5_shear_v"].values,
            km_x_unit, km_y, mean8_t, std8_t, args.batch_size * 2, device,
        )

        pca = PCA(n_components=16, random_state=42)
        tr_pc = pca.fit_transform(tr_emb)
        va_pc = pca.transform(va_emb)
        te_pc = pca.transform(te_emb)
        for j in range(16):
            if np.std(tr_pc[:, j]) > 1e-8 and np.corrcoef(tr_pc[:, j], tr_lg)[0, 1] < 0:
                va_pc[:, j] *= -1.0
                te_pc[:, j] *= -1.0

        oof_logits[va_idx] = va_lg
        oof_dv24[va_idx] = va_dv
        oof_pcs[va_idx] = va_pc
        te_logits_folds.append(te_lg)
        te_dv_folds.append(te_dv)
        te_pcs_folds.append(te_pc)
        fm = {
            "fold": fold,
            "val_pr_auc": best_pr,
            "val_roc_auc": float(roc_auc_score(y_train[va_idx], 1.0 / (1.0 + np.exp(-va_lg)))),
            "elapsed_sec": round(time.time() - t_f, 1),
        }
        fold_metrics.append(fm)
        np.savez(fold_npz, va_logits=va_lg, va_dv24=va_dv, va_pc=va_pc, te_logits=te_lg, te_dv24=te_dv, te_pc=te_pc, metric_json=np.array(json.dumps(fm)))
        gc.collect()

    te_lg_mean = np.mean(te_logits_folds, axis=0)
    te_dv_mean = np.mean(te_dv_folds, axis=0)
    te_pc_mean = np.mean(te_pcs_folds, axis=0)
    te_probs = 1.0 / (1.0 + np.exp(-te_lg_mean))
    oof_probs = 1.0 / (1.0 + np.exp(-oof_logits))

    # Write per-basin parquet outputs cleanly
    train_df["sat_v3_vis_logit"] = oof_logits
    train_df["sat_v3_vis_prob"] = oof_probs
    train_df["sat_v3_dv24_pred"] = oof_dv24
    for j in range(16):
        train_df[f"sat_v3_pc{j+1}"] = oof_pcs[:, j]

    test_df["sat_v3_vis_logit"] = te_lg_mean
    test_df["sat_v3_vis_prob"] = te_probs
    test_df["sat_v3_dv24_pred"] = te_dv_mean
    for j in range(16):
        test_df[f"sat_v3_pc{j+1}"] = te_pc_mean[:, j]

    comb = pd.concat([train_df, test_df], ignore_index=True)
    sat_cols = ["sat_v3_vis_logit", "sat_v3_vis_prob", "sat_v3_dv24_pred"] + [f"sat_v3_pc{j+1}" for j in range(16)]
    for bname in args.basins:
        sub_b = df[df["_basin"] == bname][["SID", "ISO_TIME", "SEASON"]].merge(
            comb[comb["_basin"] == bname][["SID", "ISO_TIME"] + sat_cols],
            on=["SID", "ISO_TIME"],
            how="left",
        )
        out_pq = f"{BASE}/checkpoints/sat_oof_v3_{bname}.parquet"
        sub_b.to_parquet(out_pq, index=False)
        print(f"Saved -> {out_pq} ({len(sub_b)} rows)", flush=True)

    summary = {
        "arch": f"{args.arch}_11ch_shear_coord_dualhead",
        "basins": args.basins,
        "device": str(device),
        "oof_pr_auc": float(average_precision_score(y_train, oof_probs)),
        "oof_roc_auc": float(roc_auc_score(y_train, oof_probs)),
        "test_pr_auc": float(average_precision_score(y_test, te_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, te_probs)),
        "test_dv24_mae_kt": float(mean_absolute_error(dv_test_kt, te_dv_mean)),
        "elapsed_total_min": round((time.time() - t0) / 60.0, 2),
        "folds": fold_metrics,
    }
    with open(f"{BASE}/results/sat_cnn_v3_{tag}_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
