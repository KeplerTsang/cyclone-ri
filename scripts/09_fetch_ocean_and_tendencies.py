import argparse
import concurrent.futures as cf
import os
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

GODAS_URL = "https://downloads.psl.noaa.gov/Datasets/godas/pottmp.{year}.nc"
LAT_MIN, LAT_MAX = -8.0, 63.0
LON_MIN, LON_MAX = 83.0, 202.0
# Leipper & Volgenau (1972): rho * cp ≈ 4.178e6 J m^-3 K^-1 -> 0.4178 kJ cm^-2 per (K * m)
TCHP_FACTOR = 0.4178


def compute_godas_year_fields(year: int, out_npz: str) -> str:
    if os.path.exists(out_npz):
        return out_npz

    tmp_nc = f"{out_npz}.raw.nc"
    url = GODAS_URL.format(year=year)
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, tmp_nc)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))

    with xr.open_dataset(tmp_nc) as ds:
        sub = ds["pottmp"].sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
        levels = sub["level"].values.astype(np.float64)
        # Keep top ~300 m for Z26 and TCHP (first 28 levels cover 5 m to 285 m)
        keep_lv = levels <= 305.0
        sub = sub.isel(level=keep_lv)
        lv = sub["level"].values.astype(np.float64)
        # Layer interfaces: [0, 10, 20, ..., 300] m
        edges = np.empty(len(lv) + 1, dtype=np.float64)
        edges[0] = 0.0
        edges[1:-1] = 0.5 * (lv[:-1] + lv[1:])
        edges[-1] = lv[-1] + 0.5 * (lv[-1] - lv[-2])
        dz = np.diff(edges)  # (L,)

        temp_k = sub.values.astype(np.float32)  # (T, L, Y, X)
        temp_c = temp_k - 273.15
        times = pd.to_datetime(sub["time"].values)
        lats = sub["lat"].values.astype(np.float32)
        lons = sub["lon"].values.astype(np.float32)

    if os.path.exists(tmp_nc):
        os.remove(tmp_nc)

    ocean_mask = np.isfinite(temp_c[:, 0, :, :])  # (T, Y, X)
    # TCHP: integrate max(T - 26, 0) * dz
    excess = np.maximum(np.where(np.isfinite(temp_c), temp_c - 26.0, 0.0), 0.0)
    tchp = TCHP_FACTOR * np.tensordot(excess, dz, axes=([1], [0]))  # (T, Y, X)
    tchp = np.where(ocean_mask, tchp, np.nan).astype(np.float32)

    # Z26: total thickness where T >= 26 C (linear interpolation across crossing layer)
    above26 = np.where(np.isfinite(temp_c), (temp_c >= 26.0).astype(np.float32), 0.0)
    z26 = np.tensordot(above26, dz, axes=([1], [0])).astype(np.float32)
    z26 = np.where(ocean_mask, z26, np.nan).astype(np.float32)

    # Top-100m layer-mean ocean temperature (levels <= 100 m -> first 10 levels: 5..95 m)
    lv100 = lv <= 100.0
    dz100 = dz[lv100]
    w100 = dz100 / np.sum(dz100)
    t100 = np.tensordot(np.where(np.isfinite(temp_c[:, lv100]), temp_c[:, lv100], 0.0), w100, axes=([1], [0]))
    valid100 = np.all(np.isfinite(temp_c[:, lv100]), axis=1)
    t100 = np.where(valid100, t100, np.where(ocean_mask, temp_c[:, 0], np.nan)).astype(np.float32)

    tmp_npz = f"{out_npz}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        year=np.array([year], dtype=np.int32),
        months=times.month.values.astype(np.int32),
        lats=lats,
        lons=lons,
        tchp=tchp,
        z26=z26,
        t100=t100,
    )
    os.replace(tmp_npz, out_npz)
    return out_npz


def interp_grid_2d(field: np.ndarray, lats: np.ndarray, lons: np.ndarray, q_lat: float, q_lon: float) -> float:
    """Bilinear interpolation on regular 2D grid with coastal nearest-valid fallback."""
    if not (lats[0] <= q_lat <= lats[-1]) or not (lons[0] <= q_lon <= lons[-1]):
        return np.nan
    iy = int(np.searchsorted(lats, q_lat)) - 1
    ix = int(np.searchsorted(lons, q_lon)) - 1
    iy = max(0, min(iy, len(lats) - 2))
    ix = max(0, min(ix, len(lons) - 2))

    wy = (q_lat - lats[iy]) / max(1e-6, (lats[iy + 1] - lats[iy]))
    wx = (q_lon - lons[ix]) / max(1e-6, (lons[ix + 1] - lons[ix]))
    corners = np.array([
        field[iy, ix],
        field[iy, ix + 1],
        field[iy + 1, ix],
        field[iy + 1, ix + 1],
    ], dtype=np.float64)
    weights = np.array([
        (1.0 - wy) * (1.0 - wx),
        (1.0 - wy) * wx,
        wy * (1.0 - wx),
        wy * wx,
    ], dtype=np.float64)

    ok = np.isfinite(corners)
    if np.any(ok):
        return float(np.sum(corners[ok] * weights[ok]) / np.sum(weights[ok]))

    # 5x5 coastal ocean fallback
    y0, y1 = max(0, iy - 2), min(len(lats), iy + 4)
    x0, x1 = max(0, ix - 2), min(len(lons), ix + 4)
    patch = field[y0:y1, x0:x1]
    if np.any(np.isfinite(patch)):
        return float(np.nanmean(patch))
    return np.nan


def add_causal_tendencies(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking storm-track tendencies matched on exact lag hours."""
    df = df.copy()
    df["_orig_idx"] = np.arange(len(df))
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    # Exact lookup by (SID, ISO_TIME) via self-merge on shifted timestamps
    lookup_cols = [
        "dv_past_6h",
        "era5_shear_850_200",
        "era5_rh_700",
        "era5_sst_c",
        "irwin_mean_100km",
        "irwin_azimuthal_sym_200km",
        "sat_cnn_logit",
    ]
    base_lut = df[["SID", "ISO_TIME"] + lookup_cols].copy()

    def get_lag(hours: int, cols: list[str]) -> pd.DataFrame:
        shifted = base_lut[["SID", "ISO_TIME"] + cols].copy()
        shifted["ISO_TIME"] = shifted["ISO_TIME"] + pd.Timedelta(hours=hours)
        renamed = {c: f"{c}_lag{hours}h" for c in cols}
        shifted = shifted.rename(columns=renamed)
        merged = df[["SID", "ISO_TIME"]].merge(shifted, on=["SID", "ISO_TIME"], how="left")
        return merged[[f"{c}_lag{hours}h" for c in cols]]

    lag6 = get_lag(6, ["dv_past_6h", "irwin_mean_100km", "irwin_azimuthal_sym_200km", "sat_cnn_logit"])
    lag12 = get_lag(12, ["era5_shear_850_200", "era5_rh_700", "era5_sst_c", "irwin_mean_100km", "sat_cnn_logit"])
    lag24 = get_lag(24, ["era5_shear_850_200"])

    df["dv_accel_6h"] = df["dv_past_6h"] - lag6["dv_past_6h_lag6h"]
    df["shear_tend_12h"] = df["era5_shear_850_200"] - lag12["era5_shear_850_200_lag12h"]
    df["shear_tend_24h"] = df["era5_shear_850_200"] - lag24["era5_shear_850_200_lag24h"]
    df["rh_tend_12h"] = df["era5_rh_700"] - lag12["era5_rh_700_lag12h"]
    df["sst_tend_12h"] = df["era5_sst_c"] - lag12["era5_sst_c_lag12h"]

    df["irwin_mean_tend_6h"] = df["irwin_mean_100km"] - lag6["irwin_mean_100km_lag6h"]
    df["irwin_mean_tend_12h"] = df["irwin_mean_100km"] - lag12["irwin_mean_100km_lag12h"]
    df["irwin_sym_tend_6h"] = df["irwin_azimuthal_sym_200km"] - lag6["irwin_azimuthal_sym_200km_lag6h"]
    df["sat_cnn_logit_tend_6h"] = df["sat_cnn_logit"] - lag6["sat_cnn_logit_lag6h"]

    # Causal 12h mean of available [t, t-6h, t-12h] OOF CNN logits
    logit_stack = np.column_stack([
        df["sat_cnn_logit"].values,
        lag6["sat_cnn_logit_lag6h"].values,
        lag12["sat_cnn_logit_lag12h"].values,
    ])
    df["sat_cnn_logit_mean_12h"] = np.nanmean(logit_stack, axis=1)

    df = df.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    in_path = f"{BASE}/checkpoints/multimodal_{args.basin}.parquet"
    df = pd.read_parquet(in_path)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    print(f"Loaded {in_path}: {df.shape}", flush=True)

    godas_dir = f"{BASE}/checkpoints/godas_yearly"
    os.makedirs(godas_dir, exist_ok=True)

    # Strictly causal ocean conditioning: prior completed calendar month (1980..2026)
    min_year = max(1980, int(df["ISO_TIME"].dt.year.min()))
    max_year = int(df["ISO_TIME"].dt.year.max())
    years = list(range(min_year, max_year + 1))

    print(f"Fetching/caching NOAA GODAS {min_year}–{max_year} ({len(years)} years, workers={args.workers})...", flush=True)
    tasks = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for y in years:
            out_npz = f"{godas_dir}/godas_WP_{y}.npz"
            tasks[pool.submit(compute_godas_year_fields, y, out_npz)] = y
        for fut in cf.as_completed(tasks):
            y = tasks[fut]
            fut.result()
    print(f"GODAS cache ready in {time.time()-t0:.1f}s", flush=True)

    # Load all cached GODAS monthly fields into RAM (~30 MB total!)
    godas_cache = {}
    for y in years:
        with np.load(f"{godas_dir}/godas_WP_{y}.npz") as d:
            months = d["months"]
            lats = d["lats"]
            lons = d["lons"]
            for idx_m, m in enumerate(months):
                godas_cache[(y, int(m))] = (lats, lons, d["tchp"][idx_m], d["z26"][idx_m], d["t100"][idx_m])

    # Interpolate strictly prior completed month (prev_ts = ISO_TIME - 1 month) for each row
    n = len(df)
    tchp_arr = np.full(n, np.nan, dtype=np.float32)
    z26_arr = np.full(n, np.nan, dtype=np.float32)
    t100_arr = np.full(n, np.nan, dtype=np.float32)

    for i, row in df.iterrows():
        ts = row["ISO_TIME"]
        # Prior calendar month
        py, pm = (ts.year - 1, 12) if ts.month == 1 else (ts.year, ts.month - 1)
        if (py, pm) not in godas_cache:
            # Fallback for Jan 1980 or latest 2026 month if Nov/Dec not yet released
            avail = sorted([k for k in godas_cache.keys() if k <= (ts.year, ts.month)])
            key = avail[-1] if avail else (ts.year, ts.month)
        else:
            key = (py, pm)

        lats, lons, f_tchp, f_z26, f_t100 = godas_cache[key]
        qlat = float(row["LAT"])
        qlon = float(row["LON"]) % 360.0
        tchp_arr[i] = interp_grid_2d(f_tchp, lats, lons, qlat, qlon)
        z26_arr[i] = interp_grid_2d(f_z26, lats, lons, qlat, qlon)
        t100_arr[i] = interp_grid_2d(f_t100, lats, lons, qlat, qlon)

    df["godas_tchp_kj"] = tchp_arr
    df["godas_z26_m"] = z26_arr
    df["godas_t100_c"] = t100_arr
    df["godas_sst_diff_c"] = df["era5_sst_c"] - df["godas_t100_c"]
    df["is_finalized_track"] = ~df["TRACK_TYPE"].astype(str).str.contains("PROVISIONAL", na=False)

    df = add_causal_tendencies(df)

    out_path = f"{BASE}/checkpoints/multimodal_v2_{args.basin}.parquet"
    tmp_path = f"{out_path}.tmp"
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)

    print(f"Saved {df.shape} -> {out_path} in {time.time()-t0:.1f}s", flush=True)
    for col in [
        "godas_tchp_kj", "godas_z26_m", "godas_t100_c", "godas_sst_diff_c",
        "dv_accel_6h", "shear_tend_12h", "shear_tend_24h", "rh_tend_12h", "sst_tend_12h",
        "irwin_mean_tend_6h", "irwin_mean_tend_12h", "irwin_sym_tend_6h",
        "sat_cnn_logit_tend_6h", "sat_cnn_logit_mean_12h",
    ]:
        non_null = int(df[col].notna().sum())
        print(f"  {col:26s}: valid={non_null}/{n} ({100*non_null/n:.1f}%), mean={df[col].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
