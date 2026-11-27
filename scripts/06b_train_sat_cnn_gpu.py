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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)


def _load_s6():
    spec = importlib.util.spec_from_file_location("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TemporalResNet18(nn.Module):
    """8-channel multi-timestep (t and t-6h IR+WV + tendencies) ResNet18 RI encoder."""

    def __init__(self, in_ch: int = 8, dropout: float = 0.35, emb_dim: int = 64):
        super().__init__()
        from torchvision.models import resnet18

        base = resnet18(weights=None)
        base.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.drop = nn.Dropout(dropout)
        self.bottleneck = nn.Sequential(
            nn.Linear(512 * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(emb_dim, 1)

    def forward_features(self, x):
        h = self.backbone(x)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        pooled = self.drop(torch.cat([avg_p, max_p], dim=1))
        emb = self.bottleneck(pooled)
        logit = self.head(self.drop(emb)).squeeze(-1)
        return logit, emb

    def forward(self, x):
        logit, _ = self.forward_features(x)
        return logit


def build_lag6_map(df_full: pd.DataFrame) -> np.ndarray:
    """Return array of patch indices at (SID, ISO_TIME - 6h), or -1 if missing."""
    df_full = df_full.copy()
    df_full["_row_idx"] = np.arange(len(df_full), dtype=np.int64)
    shifted = df_full[["SID", "ISO_TIME", "_row_idx"]].copy()
    shifted["ISO_TIME"] = shifted["ISO_TIME"] + pd.Timedelta(hours=6)
    shifted = shifted.rename(columns={"_row_idx": "_lag6_idx"})
    m = df_full[["SID", "ISO_TIME"]].merge(shifted, on=["SID", "ISO_TIME"], how="left")
    return m["_lag6_idx"].fillna(-1).astype(np.int64).values


def resolve_fast_patches_path(drive_npz: str, local_override: str = "") -> str:
    """Avoid slow Google Drive FUSE random seeks by staging the .npz on local Colab SSD."""
    if local_override and os.path.exists(local_override):
        return local_override
    if drive_npz.startswith("/content/drive"):
        local_ssd = f"/content/{os.path.basename(drive_npz)}"
        if not os.path.exists(local_ssd) or os.path.getsize(local_ssd) != os.path.getsize(drive_npz):
            print(f"Staging {drive_npz} -> {local_ssd} for fast local I/O...", flush=True)
            t0 = time.time()
            shutil.copy2(drive_npz, local_ssd)
            print(f"Staged in {time.time() - t0:.1f}s", flush=True)
        return local_ssd
    return drive_npz


def maybe_load_ram_patches(patches, ram_min_gb: float = 11.5):
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        avail_ram_gb = total_ram / (1024.0 ** 3)
        if avail_ram_gb >= ram_min_gb:
            t0 = time.time()
            print(f"Loading float16 patches ({patches.nbytes / 1e9:.2f} GB) into {avail_ram_gb:.1f} GB RAM...", flush=True)
            arr = np.array(patches, dtype=np.float16, copy=True)
            print(f"Loaded into RAM in {time.time() - t0:.1f}s", flush=True)
            return arr
    except Exception:
        pass
    return patches


def make_gpu_batch(
    patches,
    valid_mask: np.ndarray,
    cur_idx: np.ndarray,
    lag6_idx: np.ndarray,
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
    x_f16 = np.zeros((b, 8, 128, 128), dtype=np.float16)

    vm_cur = valid_mask[cur_idx]
    if np.any(vm_cur):
        x_f16[vm_cur, 0:4] = patches[cur_idx[vm_cur]]

    has_l6 = lag6_idx >= 0
    valid_l6 = np.zeros(b, dtype=bool)
    if np.any(has_l6):
        valid_l6[has_l6] = valid_mask[lag6_idx[has_l6]]
    if np.any(valid_l6):
        x_f16[valid_l6, 4:8] = patches[lag6_idx[valid_l6]]

    xt = torch.from_numpy(x_f16).to(device=device, dtype=torch.float32, non_blocking=True)
    xt[:, [0, 1, 4, 5]] = xt[:, [0, 1, 4, 5]].clamp_(raw_low, raw_high)
    xt[:, [2, 3, 6, 7]] = xt[:, [2, 3, 6, 7]].clamp_(diff_low, diff_high)
    xt = (xt - mean8_t) / (std8_t + 1e-6)
    xt = torch.nan_to_num(xt, nan=0.0)

    if not np.all(vm_cur):
        m_cur = torch.from_numpy(~vm_cur).to(device=device)
        xt[m_cur, 0:4] = 0.0
    if not np.all(valid_l6):
        m_l6 = torch.from_numpy(~valid_l6).to(device=device)
        xt[m_l6, 4:8] = 0.0

    if augment:
        k = int(torch.randint(0, 4, (1,)).item())
        if k > 0:
            xt = torch.rot90(xt, k, dims=(2, 3))
        if torch.rand(1).item() < 0.5:
            xt = torch.flip(xt, dims=(2,))
        if torch.rand(1).item() < 0.5:
            xt = torch.flip(xt, dims=(3,))
    return xt


@torch.no_grad()
def predict_8ch(s6, model, patches, valid_mask, cur_idx, lag6_idx, mean8_t, std8_t, batch_size, device):
    model.eval()
    logits_all, emb_all = [], []
    use_amp = device.type == "cuda"
    for start in range(0, len(cur_idx), batch_size):
        end = min(start + batch_size, len(cur_idx))
        xb = make_gpu_batch(
            patches,
            valid_mask,
            cur_idx[start:end],
            lag6_idx[start:end],
            mean8_t,
            std8_t,
            s6.RAW_LOW,
            s6.RAW_HIGH,
            s6.DIFF_LOW,
            s6.DIFF_HIGH,
            device,
            augment=False,
        )
        with torch.amp.autocast("cuda", enabled=use_amp):
            logit, emb = model.forward_features(xb)
        logits_all.append(logit.float().cpu().numpy())
        emb_all.append(emb.float().cpu().numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(emb_all, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--patches-path", default="", help="Optional local .npz path override")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--dry-run", action="store_true", help="Smoke test model & batch pipeline on 16 samples")
    args = parser.parse_args()

    s6 = _load_s6()
    s6.set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"TemporalResNet18 (8-ch) on device={device}, batch_size={args.batch_size}", flush=True)

    df_full = pd.read_parquet(f"{BASE}/checkpoints/enriched_{args.basin}.parquet")
    df_full["ISO_TIME"] = pd.to_datetime(df_full["ISO_TIME"])
    drive_npz = f"{BASE}/checkpoints/gridsat_patches_{args.basin}.npz"
    fast_npz = resolve_fast_patches_path(drive_npz, args.patches_path)
    patches, valid_mask = s6.open_patches_array(fast_npz)

    if args.dry_run:
        lag6_all = build_lag6_map(df_full.iloc[:32].copy())
        m8 = torch.zeros((1, 8, 1, 1), device=device)
        s8 = torch.ones((1, 8, 1, 1), device=device)
        xb = make_gpu_batch(
            patches, valid_mask, np.arange(16), lag6_all[:16], m8, s8,
            s6.RAW_LOW, s6.RAW_HIGH, s6.DIFF_LOW, s6.DIFF_HIGH, device, augment=True,
        )
        mod = TemporalResNet18().to(device)
        logit, emb = mod.forward_features(xb)
        print(f"DRY RUN OK: xb={tuple(xb.shape)}, logit={tuple(logit.shape)}, emb={tuple(emb.shape)}", flush=True)
        return

    patches = maybe_load_ram_patches(patches)
    lag6_all = build_lag6_map(df_full)

    keep_mask = (df_full["ri_24h"].notna() & df_full["SEASON"].notna()).values
    row_to_patch = np.where(keep_mask)[0]
    df = df_full.loc[keep_mask].reset_index(drop=True)

    train_mask = (df["SEASON"] < 2020).values
    test_mask = (df["SEASON"] >= 2020).values
    train_df = df[train_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)

    tr_patch_all = row_to_patch[train_mask]
    te_patch_all = row_to_patch[test_mask]
    tr_lag6_all = lag6_all[tr_patch_all]
    te_lag6_all = lag6_all[te_patch_all]

    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values
    groups = train_df["SEASON"].astype(int).values

    oof_logits = np.zeros(len(train_df), dtype=np.float32)
    oof_pcs = np.zeros((len(train_df), 16), dtype=np.float32)
    te_logits_folds = []
    te_pcs_folds = []
    fold_metrics = []

    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(42)
    fold_dir = f"{BASE}/checkpoints/sat_cnn_v2_folds"
    os.makedirs(fold_dir, exist_ok=True)
    os.makedirs(f"{BASE}/results", exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y_train, groups=groups)):
        fold_npz = f"{fold_dir}/fold_{fold}_resnet18_oof.npz"
        if os.path.exists(fold_npz):
            with np.load(fold_npz, allow_pickle=False) as fd:
                oof_logits[va_idx] = fd["va_logits"]
                oof_pcs[va_idx] = fd["va_pc"]
                te_logits_folds.append(fd["te_logits"])
                te_pcs_folds.append(fd["te_pc"])
                fm = json.loads(str(fd["metric_json"]))
                fold_metrics.append(fm)
            print(f"[Fold {fold}] Loaded cached checkpoint -> val_PR-AUC={fm['val_pr_auc']:.4f}", flush=True)
            continue

        t_f = time.time()
        tr_p, tr_l6 = tr_patch_all[tr_idx], tr_lag6_all[tr_idx]
        va_p, va_l6 = tr_patch_all[va_idx], tr_lag6_all[va_idx]

        mean4, std4 = s6.compute_fold_stats(patches, tr_p, valid_mask)
        mean8 = np.concatenate([mean4, mean4]).astype(np.float32)
        std8 = np.concatenate([std4, std4]).astype(np.float32)
        mean8_t = torch.from_numpy(mean8).view(1, 8, 1, 1).to(device)
        std8_t = torch.from_numpy(std8).view(1, 8, 1, 1).to(device)

        model = TemporalResNet18(in_ch=8, dropout=0.35, emb_dim=64).to(device)
        n_pos = max(1, int(y_train[tr_idx].sum()))
        n_neg = max(1, len(tr_idx) - n_pos)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_pr = -1.0
        best_state = None
        no_imp = 0
        y_tr_f = y_train[tr_idx].astype(np.float32)

        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            perm = rng.permutation(len(tr_idx))
            tr_loss = 0.0
            for start in range(0, len(tr_idx), args.batch_size):
                b = perm[start : min(start + args.batch_size, len(tr_idx))]
                xb = make_gpu_batch(
                    patches, valid_mask, tr_p[b], tr_l6[b], mean8_t, std8_t,
                    s6.RAW_LOW, s6.RAW_HIGH, s6.DIFF_LOW, s6.DIFF_HIGH, device, augment=True,
                )
                yb = torch.from_numpy(y_tr_f[b]).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item()) * len(xb)
            scheduler.step()

            va_logits, _ = predict_8ch(
                s6, model, patches, valid_mask, va_p, va_l6, mean8_t, std8_t, args.batch_size * 2, device
            )
            va_probs = 1.0 / (1.0 + np.exp(-va_logits))
            va_pr = float(average_precision_score(y_train[va_idx], va_probs))
            if va_pr > best_pr:
                best_pr = va_pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            print(
                f"[Fold {fold} Ep {ep:02d}/{args.epochs}] loss={tr_loss/len(tr_idx):.4f} "
                f"val_PR-AUC={va_pr:.4f} (best={best_pr:.4f}, {time.time()-t_ep:.1f}s)",
                flush=True,
            )
            if no_imp >= args.patience:
                break

        model.load_state_dict(best_state)
        torch.save(
            {"model_state": best_state, "mean8": mean8, "std8": std8, "val_pr_auc": best_pr},
            f"{fold_dir}/fold_{fold}_resnet18.pt",
        )

        tr_logits, tr_emb = predict_8ch(
            s6, model, patches, valid_mask, tr_p, tr_l6, mean8_t, std8_t, args.batch_size * 2, device
        )
        va_logits, va_emb = predict_8ch(
            s6, model, patches, valid_mask, va_p, va_l6, mean8_t, std8_t, args.batch_size * 2, device
        )
        te_logits, te_emb = predict_8ch(
            s6, model, patches, valid_mask, te_patch_all, te_lag6_all, mean8_t, std8_t, args.batch_size * 2, device
        )

        pca = PCA(n_components=16, random_state=42)
        tr_pc = pca.fit_transform(tr_emb)
        va_pc = pca.transform(va_emb)
        te_pc = pca.transform(te_emb)
        for j in range(16):
            if np.std(tr_pc[:, j]) > 1e-8 and np.corrcoef(tr_pc[:, j], tr_logits)[0, 1] < 0:
                va_pc[:, j] *= -1.0
                te_pc[:, j] *= -1.0

        oof_logits[va_idx] = va_logits
        oof_pcs[va_idx] = va_pc
        te_logits_folds.append(te_logits)
        te_pcs_folds.append(te_pc)
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        fm = {
            "fold": fold,
            "val_pr_auc": best_pr,
            "val_roc_auc": float(roc_auc_score(y_train[va_idx], va_probs)),
            "elapsed_sec": round(time.time() - t_f, 1),
        }
        fold_metrics.append(fm)
        np.savez(
            fold_npz,
            va_logits=va_logits,
            va_pc=va_pc,
            te_logits=te_logits,
            te_pc=te_pc,
            metric_json=np.array(json.dumps(fm)),
        )
        gc.collect()

    te_logits_mean = np.mean(te_logits_folds, axis=0)
    te_pcs_mean = np.mean(te_pcs_folds, axis=0)
    te_probs = 1.0 / (1.0 + np.exp(-te_logits_mean))
    oof_probs = 1.0 / (1.0 + np.exp(-oof_logits))

    out_oof = pd.DataFrame({
        "SID": df["SID"].values,
        "ISO_TIME": df["ISO_TIME"].values,
        "SEASON": df["SEASON"].astype(int).values,
    })
    logits_all = np.zeros(len(df), dtype=np.float32)
    probs_all = np.zeros(len(df), dtype=np.float32)
    pcs_all = np.zeros((len(df), 16), dtype=np.float32)
    logits_all[train_mask] = oof_logits
    logits_all[test_mask] = te_logits_mean
    probs_all[train_mask] = oof_probs
    probs_all[test_mask] = te_probs
    pcs_all[train_mask] = oof_pcs
    pcs_all[test_mask] = te_pcs_mean

    out_oof["sat_v2_cnn_logit"] = logits_all
    out_oof["sat_v2_cnn_prob"] = probs_all
    for j in range(16):
        out_oof[f"sat_v2_pc{j+1}"] = pcs_all[:, j]
    out_path = f"{BASE}/checkpoints/sat_oof_v2_{args.basin}.parquet"
    out_oof.to_parquet(out_path, index=False)

    summary = {
        "arch": "resnet18_8ch_temporal",
        "device": str(device),
        "oof_pr_auc": float(average_precision_score(y_train, oof_probs)),
        "oof_roc_auc": float(roc_auc_score(y_train, oof_probs)),
        "test_pr_auc": float(average_precision_score(y_test, te_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, te_probs)),
        "folds": fold_metrics,
    }
    with open(f"{BASE}/results/sat_cnn_v2_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
