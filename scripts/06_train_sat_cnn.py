import argparse
import gc
import json
import os
import time
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

RAW_LOW, RAW_HIGH = 170.0, 315.0
DIFF_LOW, DIFF_HIGH = -60.0, 60.0


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_npy_header(f, version):
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    return np.lib.format._read_array_header(f, version)


def open_patches_array(npz_path: str):
    """Return (patches_array_or_memmap, sat_valid_mask) with minimal RAM for ZIP_STORED .npz."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        info = zf.getinfo("patches.npy")
        if info.compress_type == zipfile.ZIP_STORED:
            with open(npz_path, "rb") as rawf:
                rawf.seek(info.header_offset)
                lfname_len = int.from_bytes(rawf.read(30)[26:28], "little")
                rawf.seek(info.header_offset + 28)
                extra_len = int.from_bytes(rawf.read(2), "little")
                npy_start = info.header_offset + 30 + lfname_len + extra_len
                rawf.seek(npy_start)
                v = np.lib.format.read_magic(rawf)
                shape, fortran_order, dtype = _read_npy_header(rawf, v)
                arr_start = rawf.tell()
            patches = np.memmap(npz_path, dtype=dtype, mode="r", offset=arr_start, shape=shape)
            with np.load(npz_path) as d:
                valid_mask = d["sat_valid_mask"].astype(bool)
            return patches, valid_mask

    d = np.load(npz_path)
    return d["patches"], d["sat_valid_mask"].astype(bool)


class DWSepBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x):
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        return self.act(h + self.skip(x))


class SatCNN(nn.Module):
    def __init__(self, arch: str = "tiny", dropout: float = 0.3):
        super().__init__()
        if arch == "resnet18":
            from torchvision.models import resnet18
            base = resnet18(weights=None)
            base.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            feat_dim = 512
        else:
            # Lightweight depthwise-separable residual CNN with 4-ch stem, avg+max pool, 32-dim bottleneck
            self.backbone = nn.Sequential(
                nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(inplace=True),
                nn.MaxPool2d(2, 2),
                DWSepBlock(16, 32, stride=2),
                DWSepBlock(32, 48, stride=2),
                DWSepBlock(48, 64, stride=2),
            )
            feat_dim = 64

        self.drop = nn.Dropout(dropout)
        self.bottleneck = nn.Sequential(
            nn.Linear(feat_dim * 2, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(32, 1)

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


def compute_fold_stats(patches, tr_patch_idx: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel mean/std strictly on valid samples inside the training fold."""
    valid_tr = tr_patch_idx[valid_mask[tr_patch_idx]]
    if len(valid_tr) == 0:
        return np.array([251.0, 228.0, 0.0, 0.0], dtype=np.float32), np.array([30.5, 13.5, 25.7, 11.7], dtype=np.float32)

    if len(valid_tr) > 4000:
        rng = np.random.default_rng(42)
        valid_tr = rng.choice(valid_tr, size=4000, replace=False)

    s1 = np.zeros(4, dtype=np.float64)
    s2 = np.zeros(4, dtype=np.float64)
    cnt = np.zeros(4, dtype=np.float64)
    for start in range(0, len(valid_tr), 256):
        batch = np.asarray(patches[valid_tr[start : start + 256]], dtype=np.float32)
        batch[:, 0] = np.clip(batch[:, 0], RAW_LOW, RAW_HIGH)
        batch[:, 1] = np.clip(batch[:, 1], RAW_LOW, RAW_HIGH)
        batch[:, 2] = np.clip(batch[:, 2], DIFF_LOW, DIFF_HIGH)
        batch[:, 3] = np.clip(batch[:, 3], DIFF_LOW, DIFF_HIGH)
        finite = np.isfinite(batch)
        clean = np.where(finite, batch, 0.0)
        s1 += clean.sum(axis=(0, 2, 3))
        s2 += (clean.astype(np.float64) ** 2).sum(axis=(0, 2, 3))
        cnt += finite.sum(axis=(0, 2, 3))
    cnt = np.maximum(1.0, cnt)
    mean = (s1 / cnt).astype(np.float32)
    var = np.maximum(1e-6, (s2 / cnt) - mean.astype(np.float64) ** 2)
    std = np.sqrt(var).astype(np.float32)
    return mean, std


def load_clipped_float16_subset(patches, patch_idx: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Sequentially load fold patches into a contiguous float16 array (~3.4 GB max) to eliminate random disk seeks."""
    n = len(patch_idx)
    buf = np.zeros((n, 4, 128, 128), dtype=np.float16)
    for start in range(0, n, 512):
        end = min(start + 512, n)
        b_idx = patch_idx[start:end]
        vm = valid_mask[b_idx]
        if np.any(vm):
            raw = np.asarray(patches[b_idx[vm]], dtype=np.float16)
            sub = buf[start:end]
            sub[vm] = raw
    return buf


def prepare_batch_tensor(
    buf_f16: np.ndarray,
    sub_idx: np.ndarray,
    is_valid_sub: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    augment: bool = False,
) -> torch.Tensor:
    x = np.asarray(buf_f16[sub_idx], dtype=np.float32)
    x[:, 0] = np.clip(x[:, 0], RAW_LOW, RAW_HIGH)
    x[:, 1] = np.clip(x[:, 1], RAW_LOW, RAW_HIGH)
    x[:, 2] = np.clip(x[:, 2], DIFF_LOW, DIFF_HIGH)
    x[:, 3] = np.clip(x[:, 3], DIFF_LOW, DIFF_HIGH)
    x = (x - mean[:, None, None]) / (std[:, None, None] + 1e-6)
    x = np.nan_to_num(x, nan=0.0)
    if not np.all(is_valid_sub):
        x[~is_valid_sub] = 0.0
    xt = torch.from_numpy(x)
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
def predict_buffer(
    model: nn.Module,
    buf_f16: np.ndarray,
    valid_flags: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, emb_all = [], []
    use_amp = device.type == "cuda"
    n = len(buf_f16)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub_idx = np.arange(start, end)
        xb = prepare_batch_tensor(buf_f16, sub_idx, valid_flags[sub_idx], mean, std, augment=False).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logit, emb = model.forward_features(xb)
        logits_all.append(logit.float().cpu().numpy())
        emb_all.append(emb.float().cpu().numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(emb_all, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--smoke-season", type=int, default=0, help="If >0 (e.g. 2019), run smoke test on single season")
    parser.add_argument("--arch", default="auto", choices=["auto", "tiny", "resnet18"])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Soft time budget before saving mid-fold/fold checkpoint")
    args = parser.parse_args()

    t_run_start = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 2))
    arch = ("resnet18" if device.type == "cuda" else "tiny") if args.arch == "auto" else args.arch
    print(f"Device={device}, arch={arch}, batch_size={args.batch_size}, epochs={args.epochs}", flush=True)

    os.makedirs(f"{BASE}/results", exist_ok=True)
    fold_dir = f"{BASE}/checkpoints/sat_cnn_folds"
    os.makedirs(fold_dir, exist_ok=True)
    smoke = args.smoke_season > 0
    suffix = f"_{args.smoke_season}_smoke" if smoke else ""

    df_full = pd.read_parquet(f"{BASE}/checkpoints/enriched_{args.basin}.parquet")
    df_full["ISO_TIME"] = pd.to_datetime(df_full["ISO_TIME"])

    if smoke:
        df = df_full[df_full["SEASON"].astype(int) == args.smoke_season].reset_index(drop=True)
        npz_path = f"{BASE}/checkpoints/gridsat_patches_{args.basin}_{args.smoke_season}_smoke.npz"
        patches, valid_mask = open_patches_array(npz_path)
        assert len(df) == len(patches), f"Smoke row mismatch: {len(df)} vs {len(patches)}"
        df = df.dropna(subset=["ri_24h", "SEASON"]).reset_index(drop=True)
        row_to_patch = np.arange(len(df), dtype=np.int64)
        sids = df["SID"].unique()
        cut = max(1, int(len(sids) * 0.8))
        train_mask = df["SID"].isin(sids[:cut]).values
        test_mask = ~train_mask
        train_df = df[train_mask].reset_index(drop=True)
        test_df = df[test_mask].reset_index(drop=True)
        tr_patch_all = row_to_patch[train_mask]
        te_patch_all = row_to_patch[test_mask]
        groups = train_df["SID"].values
        n_splits = min(5, len(np.unique(groups)))
        epochs = min(args.epochs, 4)
    else:
        npz_path = f"{BASE}/checkpoints/gridsat_patches_{args.basin}.npz"
        patches, valid_mask = open_patches_array(npz_path)
        assert len(df_full) == len(patches), f"Row mismatch: {len(df_full)} vs {len(patches)}"
        keep_mask = df_full["ri_24h"].notna() & df_full["SEASON"].notna()
        row_to_patch = np.where(keep_mask.values)[0]
        df = df_full.loc[keep_mask].reset_index(drop=True)

        train_mask = (df["SEASON"] < 2020).values
        test_mask = (df["SEASON"] >= 2020).values
        train_df = df[train_mask].reset_index(drop=True)
        test_df = df[test_mask].reset_index(drop=True)
        tr_patch_all = row_to_patch[train_mask]
        te_patch_all = row_to_patch[test_mask]
        groups = train_df["SEASON"].astype(int).values
        n_splits = 5
        epochs = args.epochs

    y_train = train_df["ri_24h"].astype(int).values
    y_test = test_df["ri_24h"].astype(int).values

    # Load test buffer once (~530 MB float16)
    te_buf = load_clipped_float16_subset(patches, te_patch_all, valid_mask)
    te_valid_flags = valid_mask[te_patch_all]

    oof_logits = np.zeros(len(train_df), dtype=np.float32)
    oof_pcs = np.zeros((len(train_df), 4), dtype=np.float32)
    test_logits_folds = []
    test_pcs_folds = []
    fold_metrics = []

    gkf = GroupKFold(n_splits=n_splits)
    use_amp = device.type == "cuda"
    rng = np.random.default_rng(42)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y_train, groups=groups)):
        fold_npz = f"{fold_dir}/fold_{fold}_{arch}{suffix}.npz"
        resume_pt = f"{fold_dir}/fold_{fold}_{arch}{suffix}_resume.pt"

        if os.path.exists(fold_npz):
            with np.load(fold_npz, allow_pickle=False) as fd:
                oof_logits[va_idx] = fd["va_logits"]
                oof_pcs[va_idx] = fd["va_pc"]
                test_logits_folds.append(fd["te_logits"])
                test_pcs_folds.append(fd["te_pc"])
                fm = json.loads(str(fd["metric_json"]))
                fold_metrics.append(fm)
            print(f"[Fold {fold}] Loaded completed checkpoint -> val_PR-AUC={fm['val_pr_auc']:.4f}", flush=True)
            continue

        if args.max_minutes > 0 and (time.time() - t_run_start) >= args.max_minutes * 60.0:
            print(f"[TIME BUDGET] Reached {args.max_minutes:.1f}m before Fold {fold}; stopping cleanly.", flush=True)
            return

        t_fold = time.time()
        tr_p_idx = tr_patch_all[tr_idx]
        va_p_idx = tr_patch_all[va_idx]

        if os.path.exists(resume_pt):
            ckpt = torch.load(resume_pt, map_location="cpu", weights_only=False)
            mean, std = ckpt["mean"], ckpt["std"]
            start_ep = int(ckpt["epoch"]) + 1
            best_val_prauc = float(ckpt["best_val_prauc"])
            best_state = ckpt["best_state"]
            no_improve = int(ckpt["no_improve"])
            print(f"[Fold {fold}] Resuming from epoch {start_ep}/{epochs} (best_val_PR-AUC={best_val_prauc:.4f})", flush=True)
        else:
            ckpt = None
            mean, std = compute_fold_stats(patches, tr_p_idx, valid_mask)
            start_ep = 1
            best_val_prauc = -1.0
            best_state = None
            no_improve = 0

        # Load fold buffers sequentially into RAM (~3.4 GB tr + ~0.8 GB va)
        t_load = time.time()
        tr_buf = load_clipped_float16_subset(patches, tr_p_idx, valid_mask)
        va_buf = load_clipped_float16_subset(patches, va_p_idx, valid_mask)
        tr_valid_flags = valid_mask[tr_p_idx]
        va_valid_flags = valid_mask[va_p_idx]
        print(f"[Fold {fold}] Loaded train={tr_buf.shape} val={va_buf.shape} in {time.time()-t_load:.1f}s", flush=True)

        model = SatCNN(arch=arch, dropout=0.3).to(device)
        n_pos = max(1, int(y_train[tr_idx].sum()))
        n_neg = max(1, len(tr_idx) - n_pos)
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if ckpt is not None:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["opt_state"])
            scheduler.load_state_dict(ckpt["sched_state"])

        n_tr = len(tr_buf)
        y_tr_f = y_train[tr_idx].astype(np.float32)

        for ep in range(start_ep, epochs + 1):
            t_ep = time.time()
            model.train()
            perm = rng.permutation(n_tr)
            tr_loss = 0.0
            for start in range(0, n_tr, args.batch_size):
                b_idx = perm[start : min(start + args.batch_size, n_tr)]
                xb = prepare_batch_tensor(tr_buf, b_idx, tr_valid_flags[b_idx], mean, std, augment=True).to(device)
                yb = torch.from_numpy(y_tr_f[b_idx]).to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item()) * len(xb)
            scheduler.step()

            va_logits, _ = predict_buffer(model, va_buf, va_valid_flags, mean, std, args.batch_size * 2, device)
            va_probs = 1.0 / (1.0 + np.exp(-va_logits))
            va_prauc = float(average_precision_score(y_train[va_idx], va_probs)) if y_train[va_idx].sum() > 0 else 0.0
            if va_prauc > best_val_prauc:
                best_val_prauc = va_prauc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"[Fold {fold} Ep {ep:02d}/{epochs}] loss={tr_loss/n_tr:.4f} val_PR-AUC={va_prauc:.4f} (best={best_val_prauc:.4f}, {time.time()-t_ep:.1f}s)",
                flush=True,
            )
            if no_improve >= args.patience:
                print(f"[Fold {fold}] Early stopping at epoch {ep}", flush=True)
                break

            if args.max_minutes > 0 and ep < epochs and (time.time() - t_run_start) >= args.max_minutes * 60.0:
                tmp_pt = f"{resume_pt}.tmp"
                torch.save({
                    "epoch": ep,
                    "mean": mean,
                    "std": std,
                    "best_val_prauc": best_val_prauc,
                    "best_state": best_state,
                    "no_improve": no_improve,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt_state": optimizer.state_dict(),
                    "sched_state": scheduler.state_dict(),
                }, tmp_pt)
                os.replace(tmp_pt, resume_pt)
                del tr_buf, va_buf
                gc.collect()
                print(f"[TIME BUDGET] Saved Fold {fold} epoch {ep} resume checkpoint; re-run to continue.", flush=True)
                return

        model.load_state_dict(best_state)
        tr_logits, tr_emb = predict_buffer(model, tr_buf, tr_valid_flags, mean, std, args.batch_size * 2, device)
        va_logits, va_emb = predict_buffer(model, va_buf, va_valid_flags, mean, std, args.batch_size * 2, device)
        te_logits, te_emb = predict_buffer(model, te_buf, te_valid_flags, mean, std, args.batch_size * 2, device)

        del tr_buf, va_buf
        gc.collect()

        pca = PCA(n_components=4, random_state=42)
        tr_pc = pca.fit_transform(tr_emb)
        va_pc = pca.transform(va_emb)
        te_pc = pca.transform(te_emb)
        for j in range(4):
            if np.std(tr_pc[:, j]) > 1e-8 and np.std(tr_logits) > 1e-8:
                if np.corrcoef(tr_pc[:, j], tr_logits)[0, 1] < 0:
                    va_pc[:, j] *= -1.0
                    te_pc[:, j] *= -1.0

        oof_logits[va_idx] = va_logits
        oof_pcs[va_idx] = va_pc
        test_logits_folds.append(te_logits)
        test_pcs_folds.append(te_pc)

        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        va_roc = float(roc_auc_score(y_train[va_idx], va_probs)) if len(np.unique(y_train[va_idx])) > 1 else 0.0
        fm = {
            "fold": fold,
            "val_rows": int(len(va_idx)),
            "val_pos": int(y_train[va_idx].sum()),
            "val_pr_auc": float(best_val_prauc),
            "val_roc_auc": va_roc,
            "elapsed_sec": round(time.time() - t_fold, 1),
        }
        fold_metrics.append(fm)

        tmp_fnpz = f"{fold_npz}.tmp.npz"
        np.savez(
            tmp_fnpz,
            va_logits=va_logits,
            va_pc=va_pc,
            te_logits=te_logits,
            te_pc=te_pc,
            metric_json=np.array(json.dumps(fm)),
        )
        os.replace(tmp_fnpz, fold_npz)
        if os.path.exists(resume_pt):
            os.remove(resume_pt)

    oof_probs = 1.0 / (1.0 + np.exp(-oof_logits))
    test_logits_mean = np.mean(test_logits_folds, axis=0)
    test_probs_mean = 1.0 / (1.0 + np.exp(-test_logits_mean))
    test_pcs_mean = np.mean(test_pcs_folds, axis=0)

    def safe_scores(y, p):
        if len(np.unique(y)) < 2:
            return {"pr_auc": 0.0, "roc_auc": 0.0}
        return {
            "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
        }

    tr_valid = valid_mask[tr_patch_all]
    te_valid = valid_mask[te_patch_all]

    metrics = {
        "arch": arch,
        "device": str(device),
        "smoke_season": args.smoke_season,
        "train_rows": int(len(train_df)),
        "train_valid_sat": int(tr_valid.sum()),
        "test_rows": int(len(test_df)),
        "test_valid_sat": int(te_valid.sum()),
        "oof_all": safe_scores(y_train, oof_probs),
        "oof_sat_valid_only": safe_scores(y_train[tr_valid], oof_probs[tr_valid]),
        "test_all": safe_scores(y_test, test_probs_mean),
        "test_sat_valid_only": safe_scores(y_test[te_valid], test_probs_mean[te_valid]),
        "folds": fold_metrics,
    }

    tr_out = pd.DataFrame({
        "SID": train_df["SID"].values,
        "ISO_TIME": train_df["ISO_TIME"].values,
        "SEASON": train_df["SEASON"].astype(int).values,
        "sat_valid_mask": tr_valid,
        "sat_cnn_logit": oof_logits,
        "sat_cnn_prob": oof_probs,
        "sat_emb_pc1": oof_pcs[:, 0],
        "sat_emb_pc2": oof_pcs[:, 1],
        "sat_emb_pc3": oof_pcs[:, 2],
        "sat_emb_pc4": oof_pcs[:, 3],
    })
    te_out = pd.DataFrame({
        "SID": test_df["SID"].values,
        "ISO_TIME": test_df["ISO_TIME"].values,
        "SEASON": test_df["SEASON"].astype(int).values,
        "sat_valid_mask": te_valid,
        "sat_cnn_logit": test_logits_mean,
        "sat_cnn_prob": test_probs_mean,
        "sat_emb_pc1": test_pcs_mean[:, 0],
        "sat_emb_pc2": test_pcs_mean[:, 1],
        "sat_emb_pc3": test_pcs_mean[:, 2],
        "sat_emb_pc4": test_pcs_mean[:, 3],
    })
    oof_df = pd.concat([tr_out, te_out], ignore_index=True)

    key_order = df[["SID", "ISO_TIME"]].copy()
    key_order["_order"] = np.arange(len(df))
    oof_df = key_order.merge(oof_df, on=["SID", "ISO_TIME"], how="left").sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    oof_path = f"{BASE}/checkpoints/sat_oof_{args.basin}{suffix}.parquet"
    oof_df.to_parquet(oof_path, index=False)

    metrics_path = f"{BASE}/results/sat_cnn_metrics{suffix}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Satellite CNN Standalone Summary ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Saved OOF features -> {oof_path}", flush=True)
    print(f"Saved metrics      -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
