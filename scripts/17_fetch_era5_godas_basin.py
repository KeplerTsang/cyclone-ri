import argparse
import concurrent.futures as cf
import gc
import importlib.util
import os
import threading
import time
import urllib.request
import warnings

_NC_LOCK = threading.Lock()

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
TCHP_FACTOR = 0.4178
R_E = 6371000.0
P_T_LVLS = [1000, 700, 600, 200, 100]
P_Q_LVLS = [1000, 700, 600]
MPI_T_IDX = [P_T_LVLS.index(lv) for lv in [1000, 600, 200, 100]]
MPI_Q_IDX = [P_Q_LVLS.index(lv) for lv in [1000, 600]]
MPI_P_ARR = np.array([1000.0, 600.0, 200.0, 100.0], dtype=np.float64)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def slice_box_wrap(arr2d: np.ndarray, sub_lats: np.ndarray, full_lons: np.ndarray, lat: float, lon: float, radius: float) -> np.ndarray:
    """Wrap-safe spatial box slicing across Prime Meridian (0/360) and Date Line (180)."""
    lat_mask = (sub_lats >= lat - radius) & (sub_lats <= lat + radius)
    lon_360 = lon % 360.0
    dlon = ((full_lons - lon_360 + 180.0) % 360.0) - 180.0
    lon_mask = np.abs(dlon) <= radius
    return arr2d[np.ix_(lat_mask, lon_mask)]


def fetch_global_godas_year(year: int, out_npz: str) -> str:
    if os.path.exists(out_npz):
        return out_npz
    tmp_nc = f"{out_npz}.raw.nc"
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(GODAS_URL.format(year=year), tmp_nc)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))

    with _NC_LOCK:
        with xr.open_dataset(tmp_nc) as ds:
            sub = ds["pottmp"].sel(lat=slice(-8.0, 63.0))
            levels = sub["level"].values.astype(np.float64)
            sub = sub.isel(level=(levels <= 305.0))
            lv = sub["level"].values.astype(np.float64)
            edges = np.empty(len(lv) + 1, dtype=np.float64)
            edges[0] = 0.0
            edges[1:-1] = 0.5 * (lv[:-1] + lv[1:])
            edges[-1] = lv[-1] + 0.5 * (lv[-1] - lv[-2])
            dz = np.diff(edges)
            temp_c = sub.values.astype(np.float32) - 273.15
            times = pd.to_datetime(sub["time"].values)
            lats = sub["lat"].values.astype(np.float32)
            lons = sub["lon"].values.astype(np.float32)
    if os.path.exists(tmp_nc):
        os.remove(tmp_nc)

    ocean_mask = np.isfinite(temp_c[:, 0, :, :])
    excess = np.maximum(np.where(np.isfinite(temp_c), temp_c - 26.0, 0.0), 0.0)
    tchp = np.where(ocean_mask, TCHP_FACTOR * np.tensordot(excess, dz, axes=([1], [0])), np.nan).astype(np.float32)
    above26 = np.where(np.isfinite(temp_c), (temp_c >= 26.0).astype(np.float32), 0.0)
    z26 = np.where(ocean_mask, np.tensordot(above26, dz, axes=([1], [0])), np.nan).astype(np.float32)
    lv100 = lv <= 100.0
    w100 = dz[lv100] / np.sum(dz[lv100])
    t100 = np.tensordot(np.where(np.isfinite(temp_c[:, lv100]), temp_c[:, lv100], 0.0), w100, axes=([1], [0]))
    t100 = np.where(np.all(np.isfinite(temp_c[:, lv100]), axis=1), t100, np.where(ocean_mask, temp_c[:, 0], np.nan)).astype(np.float32)

    tmp_npz = f"{out_npz}.tmp.npz"
    np.savez_compressed(tmp_npz, months=times.month.values.astype(np.int32), lats=lats, lons=lons, tchp=tchp, z26=z26, t100=t100)
    os.replace(tmp_npz, out_npz)
    return out_npz


def process_era5_year(
    pool: cf.ThreadPoolExecutor,
    s2,
    s12,
    clean_ns: np.ndarray,
    valid_t_positions: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    lvl_map: dict[int, int],
    max_ts: pd.Timestamp,
    year: int,
    year_df: pd.DataFrame,
    basin: str,
    ref_lon_360: float,
) -> pd.DataFrame:
    yearly_dir = f"{BASE}/checkpoints/era5_unified_{basin}"
    os.makedirs(yearly_dir, exist_ok=True)
    out_pq = f"{yearly_dir}/era5_uni_{basin}_{year}.parquet"
    if os.path.exists(out_pq):
        print(f"[{year}] Cached -> skipping.", flush=True)
        return pd.read_parquet(out_pq)

    t0 = time.time()
    year_df = year_df.reset_index(drop=True)
    valid_df = year_df[year_df["ISO_TIME"] <= max_ts].reset_index(drop=True)
    expired_df = year_df[year_df["ISO_TIME"] > max_ts].reset_index(drop=True)

    dlat_rad = float(np.radians(lats[1] - lats[0]))
    dlon_rad = float(np.radians(lons[1] - lons[0]))
    t_lvl_indices = [lvl_map[lv] for lv in P_T_LVLS]
    q_lvl_indices = [lvl_map[lv] for lv in P_Q_LVLS]
    idx_700_t = P_T_LVLS.index(700)
    idx_700_q = P_Q_LVLS.index(700)

    frames = []
    if len(valid_df) > 0:
        n = len(valid_df)
        unique_ts = np.sort(valid_df["ISO_TIME"].unique())
        target_ns = unique_ts.astype("datetime64[ns]").view("int64")
        idx = np.clip(np.searchsorted(clean_ns, target_ns), 0, len(clean_ns) - 1)
        prev_idx = np.clip(idx - 1, 0, len(clean_ns) - 1)
        use_prev = np.abs(clean_ns[prev_idx] - target_ns) < np.abs(clean_ns[idx] - target_ns)
        t_positions = valid_t_positions[np.where(use_prev, prev_idx, idx)]
        ts_to_tpos = {pd.Timestamp(ts): int(tp) for ts, tp in zip(unique_ts, t_positions)}

        ts_groups = []
        for ts_val, grp in valid_df.groupby("ISO_TIME", sort=True):
            ts_groups.append((ts_to_tpos[pd.Timestamp(ts_val)], grp.index.to_numpy(), grp["LAT"].to_numpy(dtype=np.float64), grp["LON"].to_numpy(dtype=np.float64)))

        def lat_bounds(r_lats: np.ndarray, rad: float):
            lmin = max(-10.0, float(r_lats.min()) - rad)
            lmax = min(72.0, float(r_lats.max()) + rad)
            inds = np.where((lats >= lmin) & (lats <= lmax))[0]
            ls, le = int(inds[0]), int(inds[-1])
            return ls, le, lats[ls : le + 1]

        sst_c = np.full(n, np.nan, dtype=np.float64)
        sst_anom = np.full(n, np.nan, dtype=np.float64)
        rh700 = np.full(n, np.nan, dtype=np.float64)
        shear_mag = np.full(n, np.nan, dtype=np.float64)
        shear_u = np.full(n, np.nan, dtype=np.float64)
        shear_v = np.full(n, np.nan, dtype=np.float64)
        shear_dir = np.full(n, np.nan, dtype=np.float64)
        div_200 = np.full(n, np.nan, dtype=np.float64)
        vor_850 = np.full(n, np.nan, dtype=np.float64)
        vmpi_arr = np.full(n, np.nan, dtype=np.float32)
        chi_arr = np.full(n, np.nan, dtype=np.float32)
        vent_arr = np.full(n, np.nan, dtype=np.float32)
        tout_arr = np.full(n, np.nan, dtype=np.float32)

        def _worker(item):
            t_pos, r_idx, r_lats, r_lons = item
            ls_w, le_w, sub_lats_w = lat_bounds(r_lats, 5.25)
            ls_t, le_t, sub_lats_t = lat_bounds(r_lats, 2.5)
            sst_slab = s2.read_blosc_wp_slab("sea_surface_temperature", t_pos, [], ls_t, le_t, 0, 1439, is_3d=False)[0]
            mslp_s = s2.read_blosc_wp_slab("mean_sea_level_pressure", t_pos, [], ls_t, le_t, 0, 1439, is_3d=False)[0]
            us = s2.read_blosc_wp_slab("u_component_of_wind", t_pos, [lvl_map[850], lvl_map[200]], ls_w, le_w, 0, 1439, is_3d=True)
            vs = s2.read_blosc_wp_slab("v_component_of_wind", t_pos, [lvl_map[850], lvl_map[200]], ls_w, le_w, 0, 1439, is_3d=True)
            ts = s2.read_blosc_wp_slab("temperature", t_pos, t_lvl_indices, ls_t, le_t, 0, 1439, is_3d=True)
            qs = s2.read_blosc_wp_slab("specific_humidity", t_pos, q_lvl_indices, ls_t, le_t, 0, 1439, is_3d=True)

            u8, u2 = us[lvl_map[850]], us[lvl_map[200]]
            v8, v2 = vs[lvl_map[850]], vs[lvl_map[200]]
            cos_2d = np.cos(np.radians(sub_lats_w))[:, None]
            tan_2d = np.tan(np.radians(sub_lats_w))[:, None]
            # Wrap-safe zonal gradient via np.roll across 1440 longitudes
            du2_dx = (np.roll(u2, -1, axis=1) - np.roll(u2, 1, axis=1)) / (2.0 * dlon_rad * R_E * cos_2d)
            dv8_dx = (np.roll(v8, -1, axis=1) - np.roll(v8, 1, axis=1)) / (2.0 * dlon_rad * R_E * cos_2d)
            dv2_dy = np.gradient(v2, dlat_rad, axis=0) / R_E
            du8_dy = np.gradient(u8, dlat_rad, axis=0) / R_E
            div2_field = du2_dx + dv2_dy - (v2 * tan_2d) / R_E
            vor8_field = dv8_dx - du8_dy + (u8 * tan_2d) / R_E

            out = []
            for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                try:
                    sc = float(np.nanmean(slice_box_wrap(sst_slab, sub_lats_t, lons, float(lat), float(lon), 2.0))) - 273.15
                    lb = float(np.nanmean(slice_box_wrap(sst_slab, sub_lats_t, lons, float(lat), ref_lon_360, 2.0))) - 273.15
                    p_msl = float(np.nanmean(slice_box_wrap(mslp_s, sub_lats_t, lons, float(lat), float(lon), 2.5))) / 100.0
                    mu8 = float(np.nanmean(slice_box_wrap(u8, sub_lats_w, lons, float(lat), float(lon), 5.0)))
                    mu2 = float(np.nanmean(slice_box_wrap(u2, sub_lats_w, lons, float(lat), float(lon), 5.0)))
                    mv8 = float(np.nanmean(slice_box_wrap(v8, sub_lats_w, lons, float(lat), float(lon), 5.0)))
                    mv2 = float(np.nanmean(slice_box_wrap(v2, sub_lats_w, lons, float(lat), float(lon), 5.0)))
                    d2 = float(np.nanmean(slice_box_wrap(div2_field, sub_lats_w, lons, float(lat), float(lon), 4.5))) * 1e5
                    z8 = float(np.nanmean(slice_box_wrap(vor8_field, sub_lats_w, lons, float(lat), float(lon), 4.5))) * 1e5

                    t_all = [float(np.nanmean(slice_box_wrap(ts[lvl_map[lv]], sub_lats_t, lons, float(lat), float(lon), 2.5))) for lv in P_T_LVLS]
                    q_all = [float(np.nanmean(slice_box_wrap(qs[lvl_map[lv]], sub_lats_t, lons, float(lat), float(lon), 2.5))) for lv in P_Q_LVLS]
                    rh7 = float(s2.rh_from_q_t(np.array([q_all[idx_700_q]]), np.array([t_all[idx_700_t]]), 700.0)[0])

                    su, sv = mu2 - mu8, mv2 - mv8
                    smag = float(np.hypot(su, sv))
                    sdir = float(np.degrees(np.arctan2(su, sv)) % 360.0)
                    t_mpi = np.array([t_all[j] for j in MPI_T_IDX], dtype=np.float64)
                    r_mpi = np.array([
                        max(1e-6, q_all[MPI_Q_IDX[0]] / (1.0 - q_all[MPI_Q_IDX[0]])),
                        max(1e-6, q_all[MPI_Q_IDX[1]] / (1.0 - q_all[MPI_Q_IDX[1]])),
                        1e-6,
                        1e-6,
                    ], dtype=np.float64)
                    vp, cm, vi, to = s12.compute_thermo_row(sc, p_msl, t_mpi, r_mpi, smag)
                    out.append((int(i_row), sc, sc - lb, smag, rh7, su, sv, sdir, d2, z8, vp, cm, vi, to))
                except Exception:
                    out.append((int(i_row),) + (np.nan,) * 13)
            del sst_slab, mslp_s, us, vs, ts, qs
            return out

        for res in pool.map(_worker, ts_groups):
            for row_t in res:
                ir = row_t[0]
                (sst_c[ir], sst_anom[ir], shear_mag[ir], rh700[ir],
                 shear_u[ir], shear_v[ir], shear_dir[ir], div_200[ir], vor_850[ir],
                 vmpi_arr[ir], chi_arr[ir], vent_arr[ir], tout_arr[ir]) = row_t[1:]
        gc.collect()

        frames.append(pd.DataFrame({
            "SID": valid_df["SID"].values,
            "ISO_TIME": valid_df["ISO_TIME"].values,
            "era5_sst_c": sst_c.astype(np.float32),
            "era5_sst_anom": sst_anom.astype(np.float32),
            "era5_shear_850_200": shear_mag.astype(np.float32),
            "era5_rh_700": rh700.astype(np.float32),
            "era5_shear_u": shear_u.astype(np.float32),
            "era5_shear_v": shear_v.astype(np.float32),
            "era5_shear_dir_deg": shear_dir.astype(np.float32),
            "era5_div_200": div_200.astype(np.float32),
            "era5_vor_850": vor_850.astype(np.float32),
            "era5_vmpi_kt": vmpi_arr,
            "era5_chi_m": chi_arr,
            "era5_vent_index": vent_arr,
            "era5_t_outflow_c": tout_arr,
        }))

    if len(expired_df) > 0:
        cols = [
            "era5_sst_c", "era5_sst_anom", "era5_shear_850_200", "era5_rh_700",
            "era5_shear_u", "era5_shear_v", "era5_shear_dir_deg", "era5_div_200",
            "era5_vor_850", "era5_vmpi_kt", "era5_chi_m", "era5_vent_index", "era5_t_outflow_c",
        ]
        exp_df = pd.DataFrame({"SID": expired_df["SID"].values, "ISO_TIME": expired_df["ISO_TIME"].values})
        for c in cols:
            exp_df[c] = np.nan
        frames.append(exp_df)

    out_df = pd.concat(frames, ignore_index=True)
    tmp = f"{out_pq}.tmp"
    out_df.to_parquet(tmp, index=False)
    os.replace(tmp, out_pq)
    print(f"[{year}] Saved {len(out_df)} {basin} rows in {time.time()-t0:.1f}s (VMPI={out_df['era5_vmpi_kt'].mean():.1f} kt)", flush=True)
    return out_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="NA")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--max-minutes", type=float, default=6.2)
    args = parser.parse_args()

    t_start = time.time()
    s2 = _load_mod("s2", f"{BASE}/scripts/02_fetch_era5.py")
    s9 = _load_mod("s9", f"{BASE}/scripts/09_fetch_ocean_and_tendencies.py")
    s12 = _load_mod("s12", f"{BASE}/scripts/12_fetch_era5_physics_and_shear_rel.py")

    df = pd.read_parquet(f"{BASE}/checkpoints/labeled_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"]).astype("datetime64[ns]")
    ref_lon_360 = {"NA": 300.0, "EP": 240.0, "WP": 140.0}.get(args.basin, float(np.median(df["LON"].values % 360.0)))

    yearly_dir = f"{BASE}/checkpoints/era5_unified_{args.basin}"
    os.makedirs(yearly_dir, exist_ok=True)
    years = sorted(df["SEASON"].astype(int).unique())
    missing = [y for y in years if not os.path.exists(f"{yearly_dir}/era5_uni_{args.basin}_{y}.parquet")]
    stopped_early = False

    if missing:
        clean_ns, valid_t_positions, lats, lons, _, _, _, max_ts, _ = s2.inspect_arco_metadata()
        ds = xr.open_zarr(s2.ARCO_ZARR, chunks=None, storage_options={"token": "anon"})
        levels = np.asarray(ds["level"].values)
        ds.close()
        lvl_map = {int(lv): int(np.where(levels == lv)[0][0]) for lv in (set(P_T_LVLS) | {850, 200})}

        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for yr in missing:
                if args.max_minutes > 0 and (time.time() - t_start) >= args.max_minutes * 60.0:
                    print(f"[TIME BUDGET] Reached {args.max_minutes:.1f}m before year {yr}; stopping cleanly.", flush=True)
                    stopped_early = True
                    break
                sub = df[df["SEASON"].astype(int) == yr].copy()
                if len(sub) > 0:
                    process_era5_year(
                        pool, s2, s12, clean_ns, valid_t_positions, lats, lons,
                        lvl_map, max_ts, yr, sub, args.basin, ref_lon_360,
                    )

    cached = [f"{yearly_dir}/era5_uni_{args.basin}_{y}.parquet" for y in years if os.path.exists(f"{yearly_dir}/era5_uni_{args.basin}_{y}.parquet")]
    if stopped_early or len(cached) < len(years):
        print(f"ERA5 unified {args.basin}: {len(cached)}/{len(years)} years cached.", flush=True)
        return

    all_e = pd.concat([pd.read_parquet(p) for p in cached], ignore_index=True).drop_duplicates(subset=["SID", "ISO_TIME"])
    all_e["ISO_TIME"] = pd.to_datetime(all_e["ISO_TIME"]).astype("datetime64[ns]")
    merged = df.merge(all_e, on=["SID", "ISO_TIME"], how="left")

    # Fetch Global GODAS ocean cache & interpolate
    godas_dir = f"{BASE}/checkpoints/godas_global_yearly"
    os.makedirs(godas_dir, exist_ok=True)
    print(f"Fetching/caching global GODAS ({years[0]}–{years[-1]})...", flush=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_global_godas_year, y, f"{godas_dir}/godas_global_{y}.npz"): y for y in years}
        for fut in cf.as_completed(futs):
            fut.result()

    godas_cache = {}
    for y in years:
        with np.load(f"{godas_dir}/godas_global_{y}.npz") as d:
            for idx_m, m in enumerate(d["months"]):
                godas_cache[(y, int(m))] = (d["lats"], d["lons"], d["tchp"][idx_m], d["z26"][idx_m], d["t100"][idx_m])

    n = len(merged)
    tchp_a, z26_a, t100_a = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    for i, row in merged.iterrows():
        ts = row["ISO_TIME"]
        py, pm = (ts.year - 1, 12) if ts.month == 1 else (ts.year, ts.month - 1)
        if (py, pm) not in godas_cache:
            avail = sorted([k for k in godas_cache.keys() if k <= (ts.year, ts.month)])
            key = avail[-1] if avail else sorted(godas_cache.keys())[0]
        else:
            key = (py, pm)
        glats, glons, ft, fz, ft1 = godas_cache[key]
        qlat, qlon = float(row["LAT"]), float(row["LON"]) % 360.0
        tchp_a[i] = s9.interp_grid_2d(ft, glats, glons, qlat, qlon)
        z26_a[i] = s9.interp_grid_2d(fz, glats, glons, qlat, qlon)
        t100_a[i] = s9.interp_grid_2d(ft1, glats, glons, qlat, qlon)

    merged["godas_tchp_kj"] = tchp_a
    merged["godas_z26_m"] = z26_a
    merged["godas_t100_c"] = t100_a
    merged["godas_sst_diff_c"] = merged["era5_sst_c"] - merged["godas_t100_c"]
    merged["is_finalized_track"] = ~merged["TRACK_TYPE"].astype(str).str.contains("PROVISIONAL", na=False)
    merged["era5_pot_gap_kt"] = (merged["era5_vmpi_kt"] - merged["USA_WIND"]).astype(np.float32)
    spd = np.maximum(1.5, merged["STORM_SPEED"].to_numpy(dtype=np.float64))
    merged["godas_tchp_speed_ratio"] = (merged["godas_tchp_kj"].to_numpy(dtype=np.float64) / spd).astype(np.float32)
    merged["godas_z26_speed_prod"] = (merged["godas_z26_m"].to_numpy(dtype=np.float64) * np.sqrt(np.maximum(0.5, merged["STORM_SPEED"].to_numpy(dtype=np.float64)))).astype(np.float32)

    # Merge GridSat summary + shear-rel IR + TC-PRIMED PMW if available
    sat_sum_pq = f"{BASE}/checkpoints/sat_summary_{args.basin}.parquet"
    if os.path.exists(sat_sum_pq):
        ss = pd.read_parquet(sat_sum_pq)
        ss["ISO_TIME"] = pd.to_datetime(ss["ISO_TIME"]).astype("datetime64[ns]")
        ss_cols = ["SID", "ISO_TIME"] + [c for c in ss.columns if c not in merged.columns]
        merged = merged.merge(ss[ss_cols].drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")
    if os.path.exists(f"{BASE}/checkpoints/gridsat_patches_{args.basin}.npz"):
        merged = s12.compute_shear_relative_gridsat(merged, args.basin)
    pmw_pq = f"{BASE}/checkpoints/tcprimed_pmw_{args.basin}.parquet"
    if os.path.exists(pmw_pq):
        pmw = pd.read_parquet(pmw_pq)
        pmw["ISO_TIME"] = pd.to_datetime(pmw["ISO_TIME"]).astype("datetime64[ns]")
        pmw_cols = ["SID", "ISO_TIME"] + [c for c in pmw.columns if c not in merged.columns]
        merged = merged.merge(pmw[pmw_cols].drop_duplicates(["SID", "ISO_TIME"]), on=["SID", "ISO_TIME"], how="left")

    # Add causal tendencies (safe fallback if sat_cnn_logit absent)
    if "sat_cnn_logit" not in merged.columns:
        merged["sat_cnn_logit"] = np.nan
    merged = s9.add_causal_tendencies(merged)

    out_pq = f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet"
    tmp_out = f"{out_pq}.tmp"
    merged.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, out_pq)
    print(f"SAVED unified {args.basin} dataset {merged.shape} -> {out_pq}", flush=True)


if __name__ == "__main__":
    main()
