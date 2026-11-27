import argparse
import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="EP")
    parser.add_argument("--min-season", type=int, default=2020)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-minutes", type=float, default=6.5)
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s6 = _load_mod("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    s6b = _load_mod("s6b", f"{BASE}/scripts/06b_train_sat_cnn_gpu.py")
    s6c = _load_mod("s6c", f"{BASE}/scripts/06c_train_sat_cnn_v3_gpu.py")

    df = pd.read_parquet(f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"]).astype("datetime64[ns]")
    df["_patch_idx"] = np.arange(len(df), dtype=np.int64)
    df["_lag6_idx"] = s6b.build_lag6_map(df)

    sub = df[df["SEASON"].astype(int) >= args.min_season].reset_index(drop=True)
    patches, valid_mask = s6.open_patches_array(f"{BASE}/checkpoints/gridsat_patches_{args.basin}.npz")
    km_x_unit, km_y = s6c.precompute_base_grids(device)

    ckpt_dir = f"{BASE}/checkpoints/sat_cnn_v3_resnet34_WP_NA_folds"
    cache_dir = f"{BASE}/checkpoints/sat_v3_zeroshot_{args.basin}_cache"
    os.makedirs(cache_dir, exist_ok=True)

    bids = np.zeros(len(sub), dtype=np.int64)
    pidx = sub["_patch_idx"].values
    l6idx = sub["_lag6_idx"].values
    lats = sub["LAT"].to_numpy(dtype=np.float32)
    su = sub["era5_shear_u"].to_numpy(dtype=np.float32)
    sv = sub["era5_shear_v"].to_numpy(dtype=np.float32)

    stopped_early = False
    for fold in range(5):
        out_f = f"{cache_dir}/fold_{fold}.npz"
        if os.path.exists(out_f):
            print(f"[Fold {fold}] Already cached -> skipping.", flush=True)
            continue
        if args.max_minutes > 0 and (time.time() - t_start) >= args.max_minutes * 60.0:
            print(f"[TIME BUDGET] Stopping cleanly before fold {fold}.", flush=True)
            stopped_early = True
            break
        tf = time.time()
        ckpt = torch.load(f"{ckpt_dir}/fold_{fold}.pt", map_location=device, weights_only=False)
        model = s6c.ShearCoordConvNeXt(arch="resnet34", in_ch=11).to(device)
        model.load_state_dict(ckpt["model_state"])
        mean8_t = torch.tensor(ckpt["mean8"], dtype=torch.float32, device=device).view(1, 8, 1, 1)
        std8_t = torch.tensor(ckpt["std8"], dtype=torch.float32, device=device).view(1, 8, 1, 1)
        lg, dv, _ = s6c.predict_v3(
            s6, model, [patches], [valid_mask], bids, pidx, l6idx,
            lats, su, sv, km_x_unit, km_y, mean8_t, std8_t, args.batch_size, device,
        )
        np.savez(out_f, logits=lg, dv24=dv)
        print(f"[Fold {fold}] Zero-shot inferred {len(sub)} {args.basin} rows in {time.time()-tf:.1f}s", flush=True)

    cached = [f"{cache_dir}/fold_{f}.npz" for f in range(5) if os.path.exists(f"{cache_dir}/fold_{f}.npz")]
    if stopped_early or len(cached) < 5:
        print(f"Zero-shot {args.basin}: {len(cached)}/5 folds cached.", flush=True)
        return

    lgs, dvs = [], []
    for f in range(5):
        with np.load(f"{cache_dir}/fold_{f}.npz") as d:
            lgs.append(d["logits"])
            dvs.append(d["dv24"])
    lg_mean = np.mean(lgs, axis=0).astype(np.float32)
    dv_mean = np.mean(dvs, axis=0).astype(np.float32)
    probs = (1.0 / (1.0 + np.exp(-lg_mean))).astype(np.float32)

    out_df = sub[["SID", "ISO_TIME", "SEASON"]].copy()
    out_df["sat_v3_vis_logit"] = lg_mean
    out_df["sat_v3_vis_prob"] = probs
    out_df["sat_v3_dv24_pred"] = dv_mean

    # Add causal 6h/12h tendencies on zero-shot predictions
    out_df["_orig"] = np.arange(len(out_df))
    dfs = out_df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    base = dfs[["SID", "ISO_TIME", "sat_v3_vis_logit", "sat_v3_dv24_pred"]].copy()
    for h in (6, 12):
        sh = base.copy()
        sh["ISO_TIME"] = sh["ISO_TIME"] + pd.Timedelta(hours=h)
        sh = sh.rename(columns={"sat_v3_vis_logit": f"lg_{h}", "sat_v3_dv24_pred": f"dv_{h}"})
        dfs = dfs.merge(sh, on=["SID", "ISO_TIME"], how="left")
    dfs["sat_v3_vis_logit_tend_6h"] = (dfs["sat_v3_vis_logit"] - dfs["lg_6"]).astype(np.float32)
    dfs["sat_v3_vis_logit_mean_12h"] = np.nanmean(
        np.vstack([dfs["sat_v3_vis_logit"], dfs["lg_6"], dfs["lg_12"]]), axis=0
    ).astype(np.float32)
    dfs["sat_v3_dv24_tend_6h"] = (dfs["sat_v3_dv24_pred"] - dfs["dv_6"]).astype(np.float32)
    dfs = dfs.drop(columns=["lg_6", "dv_6", "lg_12", "dv_12"]).sort_values("_orig").drop(columns=["_orig"]).reset_index(drop=True)

    out_pq = f"{BASE}/checkpoints/sat_oof_v3_zeroshot_{args.basin}.parquet"
    dfs.to_parquet(out_pq, index=False)

    clean_m = sub["ri_24h"].notna() & sub["dv_24h"].notna()
    y = sub.loc[clean_m, "ri_24h"].astype(int).values
    dv_true = sub.loc[clean_m, "dv_24h"].to_numpy(dtype=np.float32)
    p_eval = probs[clean_m.values]
    dv_eval = dv_mean[clean_m.values]
    metrics = {
        "basin": args.basin,
        "mode": "zero_shot_from_WP_NA_resnet34_v3",
        "n_rows": int(len(y)),
        "ri_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p_eval)),
        "roc_auc": float(roc_auc_score(y, p_eval)),
        "dv24_mae_kt": float(mean_absolute_error(dv_true, dv_eval)),
    }
    with open(f"{BASE}/results/sat_cnn_v3_zeroshot_{args.basin}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved -> {out_pq}\n{json.dumps(metrics, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
