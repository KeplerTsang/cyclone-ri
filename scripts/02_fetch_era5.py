import argparse
import concurrent.futures as cf
import gc
import os
import struct
import subprocess
import threading
import time
import numpy as np
import pandas as pd
import requests
import xarray as xr
from numcodecs import blosc

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)
ARCO_ZARR = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_HTTPS = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
_THREAD_LOCAL = threading.local()


def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.sess = sess
    return sess


def slice_box_np(
    arr2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    lat: float,
    lon: float,
    radius: float,
) -> np.ndarray:
    lat_mask = (lats >= lat - radius) & (lats <= lat + radius)
    lon_360 = lon % 360.0
    lon_mask = (lons >= lon_360 - radius) & (lons <= lon_360 + radius)
    return arr2d[np.ix_(lat_mask, lon_mask)]


def rh_from_q_t(q: np.ndarray, t_k: np.ndarray, p_hpa: float = 700.0) -> np.ndarray:
    eps = 0.621981
    e = (q * p_hpa) / (eps + (1.0 - eps) * q)
    es = 6.112 * np.exp((17.67 * (t_k - 273.15)) / (t_k - 29.65))
    return np.clip(100.0 * (e / es), 0.0, 100.0)


def inspect_arco_metadata():
    ds = xr.open_zarr(ARCO_ZARR, chunks=None, storage_options={"token": "anon"})

    raw_ns = np.asarray(ds["time"].values, dtype="datetime64[ns]").view("int64")
    valid_mask = (raw_ns > 0) & (raw_ns < 4_000_000_000_000_000_000)
    valid_t_positions = np.where(valid_mask)[0]
    clean_ns = raw_ns[valid_t_positions]
    order = np.argsort(clean_ns)
    clean_ns = clean_ns[order]
    valid_t_positions = valid_t_positions[order]

    max_time_str = ds.attrs.get("valid_time_stop_era5t") or ds.attrs.get("valid_time_stop")
    max_ts = (
        pd.Timestamp(max_time_str).tz_localize(None)
        if max_time_str
        else pd.Timestamp(int(clean_ns[-1]), unit="ns")
    )

    lats = np.asarray(ds["latitude"].values, dtype=np.float64)
    lons = np.asarray(ds["longitude"].values, dtype=np.float64)
    wp_lat_idx = np.where((lats >= -6.0) & (lats <= 61.0))[0]
    wp_lon_idx = np.where((lons >= 85.0) & (lons <= 200.0))[0]

    levels = np.asarray(ds["level"].values)
    lvl_idx = {
        850: int(np.where(levels == 850)[0][0]),
        700: int(np.where(levels == 700)[0][0]),
        200: int(np.where(levels == 200)[0][0]),
    }
    has_rh = "relative_humidity" in ds.data_vars
    ds.close()
    del ds
    gc.collect()
    return clean_ns, valid_t_positions, lats, lons, wp_lat_idx, wp_lon_idx, lvl_idx, max_ts, has_rh


def _http_get_with_retry(url: str, headers: dict, retries: int = 4) -> requests.Response:
    sess = get_http_session()
    for attempt in range(1, retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=30)
            if resp.status_code == 404:
                return resp
            resp.raise_for_status()
            return resp
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(min(10, 2 ** (attempt - 1)))


def read_blosc_wp_slab(
    var_name: str,
    t_pos: int,
    level_indices: list[int],
    lat_start: int,
    lat_end: int,
    lon_start: int,
    lon_end: int,
    n_global_lat: int = 721,
    n_global_lon: int = 1440,
    is_3d: bool = True,
) -> dict[int, np.ndarray]:
    """Read pre-cropped WNP [lat_start..lat_end, lon_start..lon_end] slab via Blosc HTTP Range requests."""
    chunk_key = f"{t_pos}.0.0.0" if is_3d else f"{t_pos}.0.0"
    url = f"{ARCO_HTTPS}/{var_name}/{chunk_key}"
    n_lat = lat_end - lat_start + 1
    n_lon = lon_end - lon_start + 1
    lvls = level_indices if is_3d else [0]

    r = _http_get_with_retry(url, {"Range": "bytes=0-2047"})
    if r.status_code == 404:
        return {lvl: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for lvl in lvls}

    hdr = r.content
    ver, verlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack("<BBBBIII", hdr[:16])
    nblocks = (nbytes + blocksize - 1) // blocksize
    need_hdr = 16 + 4 * nblocks
    if len(hdr) < need_hdr:
        r = _http_get_with_retry(url, {"Range": f"bytes=0-{need_hdr - 1}"})
        if r.status_code == 404:
            return {lvl: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for lvl in lvls}
        hdr = r.content

    bstarts = list(struct.unpack(f"<{nblocks}i", hdr[16:need_hdr]))
    bstarts.append(cbytes)

    lvl_elems = n_global_lat * n_global_lon
    needed_blocks = set()
    for lvl in lvls:
        sb = (lvl * lvl_elems + lat_start * n_global_lon) * 4
        eb = (lvl * lvl_elems + (lat_end + 1) * n_global_lon) * 4
        for b in range(sb // blocksize, (eb - 1) // blocksize + 1):
            needed_blocks.add(b)

    sorted_b = sorted(needed_blocks)
    ranges = []
    for b in sorted_b:
        s, e = bstarts[b], bstarts[b + 1] - 1
        if ranges and s <= ranges[-1][1] + 1:
            ranges[-1][1] = max(ranges[-1][1], e)
        else:
            ranges.append([s, e])

    blks = {}
    for s, e in ranges:
        if s < need_hdr and e <= len(hdr) - 1:
            data = hdr[s : e + 1]
        else:
            resp = _http_get_with_retry(url, {"Range": f"bytes={s}-{e}"})
            data = resp.content
        for b in sorted_b:
            bs, be = bstarts[b], bstarts[b + 1] - 1
            if s <= bs and be <= e:
                comp = data[bs - s : be - s + 1]
                uncomp_len = blocksize if b < nblocks - 1 else (nbytes - b * blocksize)
                syn_hdr = struct.pack(
                    "<BBBBIIIi", ver, verlz, flags, typesize, uncomp_len, uncomp_len, 20 + len(comp), 20
                )
                blks[b] = np.frombuffer(blosc.decompress(syn_hdr + comp), dtype="<f4")

    out = {}
    for lvl in lvls:
        sb = (lvl * lvl_elems + lat_start * n_global_lon) * 4
        eb = (lvl * lvl_elems + (lat_end + 1) * n_global_lon) * 4
        b0, b1 = sb // blocksize, (eb - 1) // blocksize
        cat = np.concatenate([blks[b] for b in range(b0, b1 + 1)])
        off = (sb - b0 * blocksize) // 4
        out[lvl] = cat[off : off + n_lat * n_global_lon].reshape(n_lat, n_global_lon)[:, lon_start : lon_end + 1].copy()
    return out


def upload_to_drive(local_path: str, folder_id: str) -> None:
    if not folder_id:
        return
    try:
        subprocess.run(
            ["gdrive", "mutate", "upload", local_path, "--parent", folder_id],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print(f"Uploaded {os.path.basename(local_path)} -> Drive folder {folder_id}", flush=True)
    except Exception as e:
        print(f"[WARN] Drive upload failed for {local_path}: {e}", flush=True)


def process_year(
    pool: cf.ThreadPoolExecutor,
    clean_ns: np.ndarray,
    valid_t_positions: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    wp_lat_idx: np.ndarray,
    wp_lon_idx: np.ndarray,
    lvl_idx: dict[int, int],
    max_ts: pd.Timestamp,
    has_rh: bool,
    year: int,
    year_df: pd.DataFrame,
    basin: str,
    smoke: bool,
    drive_yearly_folder_id: str = "",
) -> pd.DataFrame:
    yearly_dir = f"{BASE}/checkpoints/era5_yearly"
    os.makedirs(yearly_dir, exist_ok=True)
    out_parquet = f"{yearly_dir}/era5_{basin}_{year}{'_smoke' if smoke else ''}.parquet"
    if os.path.exists(out_parquet):
        print(f"[{year}] Already cached -> skipping.", flush=True)
        return pd.read_parquet(out_parquet)

    if smoke:
        first_m = sorted(year_df["ISO_TIME"].dt.month.unique())[0]
        year_df = year_df[year_df["ISO_TIME"].dt.month == first_m].copy()

    valid_df = year_df[year_df["ISO_TIME"] <= max_ts].reset_index(drop=True)
    expired_df = year_df[year_df["ISO_TIME"] > max_ts].reset_index(drop=True)

    wp_lon_s, wp_lon_e = int(wp_lon_idx[0]), int(wp_lon_idx[-1])
    wp_lons = lons[wp_lon_s : wp_lon_e + 1]
    wp_lat_min_i, wp_lat_max_i = int(wp_lat_idx[0]), int(wp_lat_idx[-1])

    records = []
    if len(valid_df) > 0:
        t0 = time.time()
        unique_ts = np.sort(valid_df["ISO_TIME"].unique())
        target_ns = unique_ts.astype("datetime64[ns]").view("int64")
        idx = np.clip(np.searchsorted(clean_ns, target_ns), 0, len(clean_ns) - 1)
        prev_idx = np.clip(idx - 1, 0, len(clean_ns) - 1)
        use_prev = np.abs(clean_ns[prev_idx] - target_ns) < np.abs(clean_ns[idx] - target_ns)
        t_positions = valid_t_positions[np.where(use_prev, prev_idx, idx)]
        ts_to_tpos = {pd.Timestamp(ts): int(tp) for ts, tp in zip(unique_ts, t_positions)}

        # Group row indices by timestamp and precompute tight WNP lat bounds per timestamp
        ts_groups = []
        for ts_val, grp in valid_df.groupby("ISO_TIME", sort=True):
            t_pos = ts_to_tpos[pd.Timestamp(ts_val)]
            r_indices = grp.index.to_numpy()
            r_lats = grp["LAT"].to_numpy(dtype=np.float64)
            r_lons = grp["LON"].to_numpy(dtype=np.float64)
            ts_groups.append((t_pos, r_indices, r_lats, r_lons))

        n = len(valid_df)

        def lat_bounds_for(r_lats: np.ndarray, radius: float) -> tuple[int, int, np.ndarray]:
            lmin = max(-6.0, float(r_lats.min()) - radius)
            lmax = min(61.0, float(r_lats.max()) + radius)
            mask = (lats >= lmin) & (lats <= lmax)
            inds = np.where(mask)[0]
            ls = max(wp_lat_min_i, int(inds[0]))
            le = min(wp_lat_max_i, int(inds[-1]))
            return ls, le, lats[ls : le + 1]

        # 1. Sea Surface Temperature (parallel WNP slab read + del/gc)
        sst_c_vals = np.full(n, np.nan, dtype=np.float64)
        sst_anom_vals = np.full(n, np.nan, dtype=np.float64)

        def _sst_task(item):
            t_pos, r_idx, r_lats, r_lons = item
            ls, le, sub_lats = lat_bounds_for(r_lats, 2.0)
            slab = read_blosc_wp_slab("sea_surface_temperature", t_pos, [], ls, le, wp_lon_s, wp_lon_e, is_3d=False)[0]
            out = []
            for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                try:
                    sc = float(np.nanmean(slice_box_np(slab, sub_lats, wp_lons, float(lat), float(lon), 2.0))) - 273.15
                    lb = float(np.nanmean(slice_box_np(slab, sub_lats, wp_lons, float(lat), 140.0, 2.0))) - 273.15
                    out.append((int(i_row), sc, sc - lb))
                except Exception:
                    out.append((int(i_row), np.nan, np.nan))
            del slab
            return out

        for res_list in pool.map(_sst_task, ts_groups):
            for i_row, sc, anom in res_list:
                sst_c_vals[i_row] = sc
                sst_anom_vals[i_row] = anom
        gc.collect()

        # 2. Deep-layer 850-200 hPa Wind Shear (u_component_of_wind then v_component_of_wind)
        def extract_wind_uv(var_name: str):
            m850 = np.full(n, np.nan, dtype=np.float64)
            m200 = np.full(n, np.nan, dtype=np.float64)

            def _wind_task(item):
                t_pos, r_idx, r_lats, r_lons = item
                ls, le, sub_lats = lat_bounds_for(r_lats, 5.0)
                slabs = read_blosc_wp_slab(
                    var_name, t_pos, [lvl_idx[850], lvl_idx[200]], ls, le, wp_lon_s, wp_lon_e, is_3d=True
                )
                s850, s200 = slabs[lvl_idx[850]], slabs[lvl_idx[200]]
                out = []
                for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                    try:
                        v8 = float(np.nanmean(slice_box_np(s850, sub_lats, wp_lons, float(lat), float(lon), 5.0)))
                        v2 = float(np.nanmean(slice_box_np(s200, sub_lats, wp_lons, float(lat), float(lon), 5.0)))
                        out.append((int(i_row), v8, v2))
                    except Exception:
                        out.append((int(i_row), np.nan, np.nan))
                del slabs, s850, s200
                return out

            for res_list in pool.map(_wind_task, ts_groups):
                for i_row, v8, v2 in res_list:
                    m850[i_row] = v8
                    m200[i_row] = v2
            gc.collect()
            return m850, m200

        m_u850, m_u200 = extract_wind_uv("u_component_of_wind")
        m_v850, m_v200 = extract_wind_uv("v_component_of_wind")
        shear_vals = np.sqrt((m_u200 - m_u850) ** 2 + (m_v200 - m_v850) ** 2)
        del m_u850, m_u200, m_v850, m_v200
        gc.collect()

        # 3. 700 hPa Relative Humidity (native or WMO/Bolton from q + T)
        rh700_vals = np.full(n, np.nan, dtype=np.float64)
        if has_rh:
            def _rh_task(item):
                t_pos, r_idx, r_lats, r_lons = item
                ls, le, sub_lats = lat_bounds_for(r_lats, 3.0)
                slab = read_blosc_wp_slab(
                    "relative_humidity", t_pos, [lvl_idx[700]], ls, le, wp_lon_s, wp_lon_e, is_3d=True
                )[lvl_idx[700]]
                out = []
                for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                    try:
                        val = float(np.nanmean(slice_box_np(slab, sub_lats, wp_lons, float(lat), float(lon), 3.0)))
                        out.append((int(i_row), val))
                    except Exception:
                        out.append((int(i_row), np.nan))
                del slab
                return out

            for res_list in pool.map(_rh_task, ts_groups):
                for i_row, val in res_list:
                    rh700_vals[i_row] = val
            gc.collect()
        else:
            q_boxes = [None] * n

            def _q_task(item):
                t_pos, r_idx, r_lats, r_lons = item
                ls, le, sub_lats = lat_bounds_for(r_lats, 3.0)
                slab = read_blosc_wp_slab(
                    "specific_humidity", t_pos, [lvl_idx[700]], ls, le, wp_lon_s, wp_lon_e, is_3d=True
                )[lvl_idx[700]]
                out = []
                for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                    try:
                        qb = slice_box_np(slab, sub_lats, wp_lons, float(lat), float(lon), 3.0).copy()
                        out.append((int(i_row), qb))
                    except Exception:
                        out.append((int(i_row), None))
                del slab
                return out

            for res_list in pool.map(_q_task, ts_groups):
                for i_row, qb in res_list:
                    q_boxes[i_row] = qb
            gc.collect()

            def _t_task(item):
                t_pos, r_idx, r_lats, r_lons = item
                ls, le, sub_lats = lat_bounds_for(r_lats, 3.0)
                slab = read_blosc_wp_slab(
                    "temperature", t_pos, [lvl_idx[700]], ls, le, wp_lon_s, wp_lon_e, is_3d=True
                )[lvl_idx[700]]
                out = []
                for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                    qb = q_boxes[int(i_row)]
                    if qb is None:
                        out.append((int(i_row), np.nan))
                        continue
                    try:
                        tb = slice_box_np(slab, sub_lats, wp_lons, float(lat), float(lon), 3.0)
                        out.append((int(i_row), float(np.nanmean(rh_from_q_t(qb, tb, 700.0)))))
                    except Exception:
                        out.append((int(i_row), np.nan))
                del slab
                return out

            for res_list in pool.map(_t_task, ts_groups):
                for i_row, val in res_list:
                    rh700_vals[i_row] = val
            del q_boxes
            gc.collect()

        for i, row in valid_df.iterrows():
            records.append({
                "SID": row["SID"],
                "ISO_TIME": row["ISO_TIME"],
                "era5_sst_c": sst_c_vals[i],
                "era5_sst_anom": sst_anom_vals[i],
                "era5_shear_850_200": shear_vals[i],
                "era5_rh_700": rh700_vals[i],
            })
        elapsed = time.time() - t0
    else:
        elapsed = 0.0

    for _, row in expired_df.iterrows():
        records.append({
            "SID": row["SID"],
            "ISO_TIME": row["ISO_TIME"],
            "era5_sst_c": np.nan,
            "era5_sst_anom": np.nan,
            "era5_shear_850_200": np.nan,
            "era5_rh_700": np.nan,
        })

    feat_df = pd.DataFrame(
        records,
        columns=["SID", "ISO_TIME", "era5_sst_c", "era5_sst_anom", "era5_shear_850_200", "era5_rh_700"],
    )
    tmp_parquet = f"{out_parquet}.tmp"
    feat_df.to_parquet(tmp_parquet, index=False)
    os.replace(tmp_parquet, out_parquet)
    print(
        f"[{year}] Cached {len(feat_df)} snapshots ({valid_df['ISO_TIME'].nunique()} timestamps, {elapsed:.1f}s) -> {out_parquet}",
        flush=True,
    )
    if not smoke and drive_yearly_folder_id:
        upload_to_drive(out_parquet, drive_yearly_folder_id)
    return feat_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent GCS Zarr reader threads")
    parser.add_argument("--drive-yearly-folder-id", default="", help="Optional Drive folder ID for yearly parquet uploads")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Optional soft time budget in minutes before stopping between years")
    args = parser.parse_args()

    t_run_start = time.time()
    df = pd.read_parquet(f"{BASE}/checkpoints/labeled_{args.basin}.parquet")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    print(f"Opening ARCO-ERA5 Zarr store: {ARCO_ZARR} (workers={args.workers})...", flush=True)
    clean_ns, valid_t_positions, lats, lons, wp_lat_idx, wp_lon_idx, lvl_idx, max_ts, has_rh = inspect_arco_metadata()
    print(f"Connected (valid_times={len(clean_ns)}, latest={max_ts}, native_rh={has_rh})", flush=True)

    years = [2023] if args.smoke_test else sorted(df["SEASON"].astype(int).unique())
    yearly_tables = []
    yearly_dir = f"{BASE}/checkpoints/era5_yearly"
    stopped_early = False
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for yr in years:
            out_parquet = f"{yearly_dir}/era5_{args.basin}_{yr}{'_smoke' if args.smoke_test else ''}.parquet"
            if (
                not args.smoke_test
                and args.max_minutes > 0
                and not os.path.exists(out_parquet)
                and (time.time() - t_run_start) >= args.max_minutes * 60.0
            ):
                print(f"[TIME BUDGET] Reached {args.max_minutes:.1f}m before year {yr}; stopping cleanly.", flush=True)
                stopped_early = True
                break
            sub = df[df["SEASON"].astype(int) == yr].copy()
            if len(sub) > 0:
                yearly_tables.append(
                    process_year(
                        pool,
                        clean_ns,
                        valid_t_positions,
                        lats,
                        lons,
                        wp_lat_idx,
                        wp_lon_idx,
                        lvl_idx,
                        max_ts,
                        has_rh,
                        yr,
                        sub,
                        args.basin,
                        args.smoke_test,
                        args.drive_yearly_folder_id,
                    )
                )

    if stopped_early:
        print("Partial batch complete; re-run to continue remaining years.", flush=True)
        return

    all_era5 = pd.concat(yearly_tables, ignore_index=True)
    merged = df.merge(all_era5, on=["SID", "ISO_TIME"], how="inner" if args.smoke_test else "left")

    out_file = f"{BASE}/checkpoints/enriched_{args.basin}{'_smoke' if args.smoke_test else ''}.parquet"
    tmp_out = f"{out_file}.tmp"
    merged.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, out_file)
    print(f"Done. Enriched dataset shape: {merged.shape} -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
