import argparse
import concurrent.futures as cf
import gc
import io
import os
import threading
import time
import zipfile
import h5py
import numpy as np
import pandas as pd
import requests

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

S3_HTTP_TMPL = "https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data/{yyyy}/GRIDSAT-B1.{yyyy}.{mm}.{dd}.{hh}.v02r01.nc"
NCEI_HTTPS_TMPL = "https://www.ncei.noaa.gov/data/geostationary-ir-channel-brightness-temperature-gridsat-b1/access/{yyyy}/GRIDSAT-B1.{yyyy}.{mm}.{dd}.{hh}.v02r01.nc"

_THREAD_LOCAL = threading.local()


def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.sess = sess
    return sess


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP byte-range file wrapper for reading only needed HDF5 datasets."""

    def __init__(self, url: str, sess: requests.Session, cache_head: int = 262144):
        self.url = url
        self.sess = sess
        self.pos = 0
        self.bytes_read = 0
        r = sess.get(url, headers={"Range": f"bytes=0-{cache_head - 1}"}, timeout=30)
        if r.status_code == 404:
            raise FileNotFoundError(url)
        r.raise_for_status()
        self.head = r.content
        self.bytes_read += len(self.head)
        cr = r.headers.get("Content-Range", "")
        self.size = int(cr.split("/")[-1]) if "/" in cr else len(self.head)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == -1:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size)
        if end <= len(self.head):
            data = self.head[self.pos : end]
        else:
            r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}, timeout=30)
            r.raise_for_status()
            data = r.content
            self.bytes_read += len(data)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        d = self.read(len(b))
        n = len(d)
        b[:n] = d
        return n


import zlib


def _get_chan_meta(hf: h5py.File, name: str):
    if name not in hf:
        return None
    ds = hf[name]
    if len(ds.shape) < 3 or ds.shape[0] == 0:
        return None
    fill = ds.attrs.get("_FillValue", np.array([-31999]))
    fill_val = int(fill[0] if hasattr(fill, "__len__") else fill)
    scale = ds.attrs.get("scale_factor", np.array([0.01]))
    scale_val = float(scale[0] if hasattr(scale, "__len__") else scale)
    offset = ds.attrs.get("add_offset", np.array([200.0]))
    offset_val = float(offset[0] if hasattr(offset, "__len__") else offset)
    ci = ds.id.get_chunk_info(0) if (ds.chunks is not None and ds.compression == "gzip") else None
    return {
        "shape": ds.shape,
        "dtype": ds.dtype,
        "fill": fill_val,
        "scale": scale_val,
        "offset": offset_val,
        "offset_bytes": int(ci.byte_offset) if ci is not None else None,
        "size_bytes": int(ci.size) if ci is not None else None,
    }


def _decode_patches_from_raw(
    raw: np.ndarray,
    meta: dict,
    lats: np.ndarray,
    lons: np.ndarray,
    requests_list: list[tuple[int, str, float, float]],
    half: int = 64,
) -> list[np.ndarray]:
    n_lat, n_lon = raw.shape
    fill_val = meta["fill"]
    scale_val = meta["scale"]
    offset_val = meta["offset"]
    patches = []
    for _, _, lat, lon in requests_list:
        lon_180 = ((lon + 180.0) % 360.0) - 180.0
        c_lat = int(np.argmin(np.abs(lats - lat)))
        c_lon = int(np.argmin(np.abs(lons - lon_180)))
        lat_indices = np.arange(c_lat - half, c_lat + half)
        lon_indices = (np.arange(c_lon - half, c_lon + half)) % n_lon

        patch = np.full((2 * half, 2 * half), np.nan, dtype=np.float32)
        valid_lat_mask = (lat_indices >= 0) & (lat_indices < n_lat)
        if np.any(valid_lat_mask):
            sub_raw = raw[np.ix_(lat_indices[valid_lat_mask], lon_indices)]
            sub_f = sub_raw.astype(np.float32)
            sub_f[sub_raw == fill_val] = np.nan
            patch[valid_lat_mask, :] = sub_f * scale_val + offset_val
        patches.append(patch)
    return patches


def fetch_gridsat_timestamp(ts: pd.Timestamp, requests_list: list[tuple[int, str, float, float]], retries: int = 3):
    yyyy = f"{ts.year:04d}"
    mm = f"{ts.month:02d}"
    dd = f"{ts.day:02d}"
    hh = f"{ts.hour:02d}"
    urls = [
        S3_HTTP_TMPL.format(yyyy=yyyy, mm=mm, dd=dd, hh=hh),
        NCEI_HTTPS_TMPL.format(yyyy=yyyy, mm=mm, dd=dd, hh=hh),
    ]
    sess = get_http_session()

    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                rf = HTTPRangeFile(url, sess)
                with h5py.File(rf, "r") as hf:
                    lats = hf["lat"][:]
                    lons = hf["lon"][:]
                    ir_meta = _get_chan_meta(hf, "irwin_cdr")
                    wv_meta = _get_chan_meta(hf, "irwvp")
                    # Fallback read inside h5py only if chunk isn't gzip-compressed
                    ir_raw_fb = hf["irwin_cdr"][0, :, :] if (ir_meta and ir_meta["offset_bytes"] is None) else None
                    wv_raw_fb = hf["irwvp"][0, :, :] if (wv_meta and wv_meta["offset_bytes"] is None) else None
                n_bytes = rf.bytes_read

                def _fetch_decode(meta, fb_raw):
                    if meta is None:
                        return [np.full((128, 128), np.nan, dtype=np.float32) for _ in requests_list], 0
                    if fb_raw is not None:
                        return _decode_patches_from_raw(fb_raw, meta, lats, lons, requests_list), 0
                    s, sz = meta["offset_bytes"], meta["size_bytes"]
                    resp = sess.get(url, headers={"Range": f"bytes={s}-{s + sz - 1}"}, timeout=30)
                    resp.raise_for_status()
                    raw = np.frombuffer(zlib.decompress(resp.content), dtype=meta["dtype"]).reshape(meta["shape"][1], meta["shape"][2])
                    patches = _decode_patches_from_raw(raw, meta, lats, lons, requests_list)
                    del raw
                    return patches, len(resp.content)

                ir_patches, b_ir = _fetch_decode(ir_meta, ir_raw_fb)
                wv_patches, b_wv = _fetch_decode(wv_meta, wv_raw_fb)
                n_bytes += b_ir + b_wv
                out = [
                    (row_idx, slot, p_ir, p_wv)
                    for (row_idx, slot, _, _), p_ir, p_wv in zip(requests_list, ir_patches, wv_patches)
                ]
                return out, n_bytes, True
            except FileNotFoundError:
                break
            except (requests.RequestException, OSError, zlib.error):
                if attempt < retries:
                    time.sleep(min(8, 2 ** (attempt - 1)))
    return [(row_idx, slot, None, None) for row_idx, slot, _, _ in requests_list], 0, False


def compute_summary_features(irwin_t: np.ndarray, center_lat: float) -> tuple[float, float, float, float]:
    if irwin_t is None or np.all(np.isnan(irwin_t)):
        return np.nan, np.nan, np.nan, np.nan

    dy = (np.arange(128, dtype=np.float32) - 64.0)[:, None]
    dx = (np.arange(128, dtype=np.float32) - 64.0)[None, :]
    cos_lat = max(0.1, float(np.cos(np.radians(center_lat))))
    km_y = dy * 0.07 * 111.195
    km_x = dx * 0.07 * 111.195 * cos_lat
    r_km = np.sqrt(km_y**2 + km_x**2)

    valid = ~np.isnan(irwin_t)
    m100 = (r_km <= 100.0) & valid
    m200 = (r_km <= 200.0) & valid

    ir_min_100 = float(np.min(irwin_t[m100])) if np.any(m100) else np.nan
    ir_mean_100 = float(np.mean(irwin_t[m100])) if np.any(m100) else np.nan
    pct_cold_200 = float(100.0 * np.mean(irwin_t[m200] < 210.0)) if np.any(m200) else np.nan

    m_ring = (r_km > 0.0) & (r_km <= 200.0) & valid
    if np.sum(m_ring) < 16:
        az_sym = np.nan
    else:
        angles = np.arctan2(km_y, km_x)
        sector_bins = np.floor((angles + np.pi) / (2.0 * np.pi / 8.0)).astype(int) % 8
        sec_means = []
        for s in range(8):
            ms = m_ring & (sector_bins == s)
            if np.any(ms):
                sec_means.append(float(np.mean(irwin_t[ms])))
        if len(sec_means) >= 4:
            az_sym = float(1.0 / (1.0 + np.std(sec_means)))
        else:
            az_sym = np.nan

    return ir_min_100, ir_mean_100, pct_cold_200, az_sym


def match_3h_timestamp(ts: pd.Timestamp) -> pd.Timestamp | None:
    rounded = ts.round("3h")
    if abs((ts - rounded).total_seconds()) <= 5400.0:
        return rounded
    return None


def process_year(
    pool: cf.ThreadPoolExecutor,
    year: int,
    year_df: pd.DataFrame,
    basin: str,
    smoke: bool,
    t_run_start: float,
    max_minutes: float,
) -> tuple[str | None, pd.DataFrame | None, bool]:
    yearly_dir = f"{BASE}/checkpoints/gridsat_yearly"
    os.makedirs(yearly_dir, exist_ok=True)
    suffix = "_smoke" if smoke else ""
    out_npz = f"{yearly_dir}/gridsat_{basin}_{year}{suffix}.npz"
    out_sum = f"{yearly_dir}/sat_summary_{basin}_{year}{suffix}.parquet"
    part_npz = f"{yearly_dir}/_part_{basin}_{year}{suffix}.npz"

    if os.path.exists(out_npz) and os.path.exists(out_sum):
        print(f"[{year}] Already cached -> skipping.", flush=True)
        return out_npz, pd.read_parquet(out_sum), False

    t0 = time.time()
    n = len(year_df)
    ts_requests: dict[pd.Timestamp, list[tuple[int, str, float, float]]] = {}

    for i, row in year_df.iterrows():
        iso = pd.Timestamp(row["ISO_TIME"])
        lat, lon = float(row["LAT"]), float(row["LON"])
        t_cur = match_3h_timestamp(iso)
        t_prev = match_3h_timestamp(iso - pd.Timedelta(hours=6))
        if t_cur is not None:
            ts_requests.setdefault(t_cur, []).append((i, "cur", lat, lon))
        if t_prev is not None:
            ts_requests.setdefault(t_prev, []).append((i, "prev", lat, lon))

    all_ts = sorted(ts_requests.keys())
    # Resume partial intra-year progress if present
    if os.path.exists(part_npz):
        with np.load(part_npz) as d:
            cur_ir = d["cur_ir"]
            cur_wv = d["cur_wv"]
            prev_ir = d["prev_ir"]
            prev_wv = d["prev_wv"]
            done_ts_idx = set(d["done_ts_idx"].tolist())
        print(f"[{year}] Resuming partial year: {len(done_ts_idx)}/{len(all_ts)} timestamps done.", flush=True)
    else:
        cur_ir = np.full((n, 128, 128), np.nan, dtype=np.float32)
        cur_wv = np.full((n, 128, 128), np.nan, dtype=np.float32)
        prev_ir = np.full((n, 128, 128), np.nan, dtype=np.float32)
        prev_wv = np.full((n, 128, 128), np.nan, dtype=np.float32)
        done_ts_idx = set()

    pending = [(idx_t, all_ts[idx_t], ts_requests[all_ts[idx_t]]) for idx_t in range(len(all_ts)) if idx_t not in done_ts_idx]
    total_bytes = 0
    ok_files = 0
    stopped_early = False

    # Process in chunks of 100 timestamps so intra-year checkpoints & time-budget exits are lossless
    chunk_sz = 100
    for c_start in range(0, len(pending), chunk_sz):
        if max_minutes > 0 and (time.time() - t_run_start) >= max_minutes * 60.0:
            tmp_part = f"{part_npz}.tmp.npz"
            np.savez(
                tmp_part,
                cur_ir=cur_ir,
                cur_wv=cur_wv,
                prev_ir=prev_ir,
                prev_wv=prev_wv,
                done_ts_idx=np.array(sorted(done_ts_idx), dtype=np.int32),
            )
            os.replace(tmp_part, part_npz)
            print(f"[{year}] Time budget {max_minutes:.1f}m reached ({len(done_ts_idx)}/{len(all_ts)} ts saved to partial checkpoint).", flush=True)
            stopped_early = True
            return None, None, True

        batch = pending[c_start : c_start + chunk_sz]
        fut_to_idx = {pool.submit(fetch_gridsat_timestamp, ts, reqs): idx_t for idx_t, ts, reqs in batch}
        for fut in cf.as_completed(fut_to_idx):
            idx_t = fut_to_idx[fut]
            res_list, n_bytes, ok = fut.result()
            total_bytes += n_bytes
            if ok:
                ok_files += 1
            for row_idx, slot, p_ir, p_wv in res_list:
                if p_ir is not None and p_wv is not None:
                    if slot == "cur":
                        cur_ir[row_idx] = p_ir
                        cur_wv[row_idx] = p_wv
                    else:
                        prev_ir[row_idx] = p_ir
                        prev_wv[row_idx] = p_wv
            done_ts_idx.add(idx_t)

        elapsed_now = time.time() - t0
        rate_mbs = (total_bytes / 1e6) / max(0.1, elapsed_now)
        print(
            f"[{year}] Progress: {len(done_ts_idx)}/{len(all_ts)} 3h files ({total_bytes/1e9:.2f} GB, {rate_mbs:.1f} MB/s)",
            flush=True,
        )

    patches = np.full((n, 4, 128, 128), np.nan, dtype=np.float16)
    valid_mask = np.zeros(n, dtype=bool)
    summary_rows = []

    for i, row in year_df.iterrows():
        c_ir, c_wv = cur_ir[i], cur_wv[i]
        p_ir, p_wv = prev_ir[i], prev_wv[i]
        ir_min, ir_mean, pct_cold, az_sym = compute_summary_features(c_ir, float(row["LAT"]))

        ir_cur_ok = np.mean(~np.isnan(c_ir)) >= 0.5
        ir_prev_ok = np.mean(~np.isnan(p_ir)) >= 0.5
        wv_cur_ok = np.mean(~np.isnan(c_wv)) >= 0.5
        wv_prev_ok = np.mean(~np.isnan(p_wv)) >= 0.5
        is_valid = bool(ir_cur_ok and ir_prev_ok)
        valid_mask[i] = is_valid

        if ir_cur_ok:
            c_ir_clean = np.where(np.isnan(c_ir), np.nanmedian(c_ir), c_ir)
            patches[i, 0] = np.clip(c_ir_clean, 150.0, 340.0).astype(np.float16)
            if ir_prev_ok:
                p_ir_clean = np.where(np.isnan(p_ir), np.nanmedian(p_ir), p_ir)
                patches[i, 2] = np.clip(c_ir_clean - p_ir_clean, -120.0, 120.0).astype(np.float16)
        if wv_cur_ok:
            c_wv_clean = np.where(np.isnan(c_wv), np.nanmedian(c_wv), c_wv)
            patches[i, 1] = np.clip(c_wv_clean, 150.0, 340.0).astype(np.float16)
            if wv_prev_ok:
                p_wv_clean = np.where(np.isnan(p_wv), np.nanmedian(p_wv), p_wv)
                patches[i, 3] = np.clip(c_wv_clean - p_wv_clean, -120.0, 120.0).astype(np.float16)

        summary_rows.append({
            "SID": row["SID"],
            "ISO_TIME": row["ISO_TIME"],
            "SEASON": int(row["SEASON"]),
            "sat_valid_mask": is_valid,
            "irwin_min_100km": ir_min,
            "irwin_mean_100km": ir_mean,
            "irwin_pct_cold_210K_200km": pct_cold,
            "irwin_azimuthal_sym_200km": az_sym,
        })

    del cur_ir, cur_wv, prev_ir, prev_wv
    gc.collect()

    tmp_npz = f"{out_npz}.tmp.npz"
    np.savez(tmp_npz, patches=patches, sat_valid_mask=valid_mask)
    os.replace(tmp_npz, out_npz)

    sum_df = pd.DataFrame(summary_rows)
    tmp_sum = f"{out_sum}.tmp"
    sum_df.to_parquet(tmp_sum, index=False)
    os.replace(tmp_sum, out_sum)

    if os.path.exists(part_npz):
        os.remove(part_npz)

    elapsed = time.time() - t0
    print(
        f"[{year}] Cached {n} patches ({len(all_ts)} files, valid={int(valid_mask.sum())}/{n}, {elapsed:.1f}s) -> {out_npz}",
        flush=True,
    )
    del patches
    gc.collect()
    return out_npz, sum_df, False


def stream_merge_npz(shard_paths: list[str], total_rows: int, out_npz: str) -> None:
    tmp_npz = f"{out_npz}.tmp"
    shape = (total_rows, 4, 128, 128)
    hdr_arr = np.lib.format.header_data_from_array_1_0(np.empty((0, 4, 128, 128), dtype=np.float16))
    hdr_arr["shape"] = shape
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, hdr_arr)
    npy_header = buf.getvalue()

    all_masks = []
    with zipfile.ZipFile(tmp_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        with zf.open("patches.npy", "w", force_zip64=True) as f_out:
            f_out.write(npy_header)
            written = 0
            for sp in shard_paths:
                with np.load(sp) as d:
                    p = d["patches"]
                    m = d["sat_valid_mask"]
                    f_out.write(np.ascontiguousarray(p, dtype=np.float16).tobytes())
                    all_masks.append(m)
                    written += len(p)
            assert written == total_rows, f"Row mismatch: {written} vs {total_rows}"

        mask_arr = np.concatenate(all_masks, axis=0).astype(bool)
        mbuf = io.BytesIO()
        np.save(mbuf, mask_arr, allow_pickle=False)
        zf.writestr("sat_valid_mask.npy", mbuf.getvalue())

    os.replace(tmp_npz, out_npz)
    print(f"Merged {total_rows} patches -> {out_npz} ({os.path.getsize(out_npz) / 1e9:.2f} GB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--season", type=int, default=0, help="Run a single season only (e.g. 2019 smoke test)")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Soft time budget in minutes before checkpoint stop")
    args = parser.parse_args()

    t_start = time.time()
    in_enr = f"{BASE}/checkpoints/enriched_{args.basin}.parquet"
    in_lbl = f"{BASE}/checkpoints/labeled_{args.basin}.parquet"
    df = pd.read_parquet(in_enr if os.path.exists(in_enr) else in_lbl)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    smoke = args.season > 0
    years = [args.season] if smoke else sorted(df["SEASON"].astype(int).unique())
    yearly_dir = f"{BASE}/checkpoints/gridsat_yearly"

    shard_paths = []
    summary_dfs = []
    stopped_early = False

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for yr in years:
            sub = df[df["SEASON"].astype(int) == yr].reset_index(drop=True)
            if len(sub) > 0:
                sp, sdf, early = process_year(pool, yr, sub, args.basin, smoke, t_start, args.max_minutes)
                if early:
                    stopped_early = True
                    break
                shard_paths.append(sp)
                summary_dfs.append(sdf)

    if stopped_early:
        print("Partial GridSat batch complete; re-run to continue.", flush=True)
        return

    suffix = f"_{args.season}_smoke" if smoke else ""
    merged_sum = pd.concat(summary_dfs, ignore_index=True)
    if not smoke:
        key_order = df[["SID", "ISO_TIME"]].copy()
        key_order["_row_order"] = np.arange(len(df))
        merged_sum = (
            key_order.merge(merged_sum, on=["SID", "ISO_TIME"], how="left")
            .sort_values("_row_order")
            .drop(columns=["_row_order"])
            .reset_index(drop=True)
        )

    sum_out = f"{BASE}/checkpoints/sat_summary_{args.basin}{suffix}.parquet"
    tmp_sum = f"{sum_out}.tmp"
    merged_sum.to_parquet(tmp_sum, index=False)
    os.replace(tmp_sum, sum_out)
    print(f"Saved summary features {merged_sum.shape} -> {sum_out}", flush=True)

    if smoke:
        npz_out = f"{BASE}/checkpoints/gridsat_patches_{args.basin}{suffix}.npz"
        stream_merge_npz(shard_paths, len(merged_sum), npz_out)
    else:
        npz_out = f"{BASE}/checkpoints/gridsat_patches_{args.basin}.npz"
        tmp_mm_path = f"{BASE}/checkpoints/_tmp_gridsat_merge.dat"
        mm = np.memmap(tmp_mm_path, dtype=np.float16, mode="w+", shape=(len(df), 4, 128, 128))
        full_mask = np.zeros(len(df), dtype=bool)
        for yr in years:
            yr_idx = np.where(df["SEASON"].astype(int).values == yr)[0]
            sp = f"{yearly_dir}/gridsat_{args.basin}_{yr}.npz"
            with np.load(sp) as d:
                mm[yr_idx] = d["patches"]
                full_mask[yr_idx] = d["sat_valid_mask"]
        mm.flush()

        tmp_npz = f"{npz_out}.tmp"
        hdr_arr = np.lib.format.header_data_from_array_1_0(np.empty((0, 4, 128, 128), dtype=np.float16))
        hdr_arr["shape"] = (len(df), 4, 128, 128)
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, hdr_arr)
        npy_header = buf.getvalue()

        with zipfile.ZipFile(tmp_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            with zf.open("patches.npy", "w", force_zip64=True) as f_out:
                f_out.write(npy_header)
                for start in range(0, len(df), 1024):
                    end = min(start + 1024, len(df))
                    f_out.write(np.asarray(mm[start:end], dtype=np.float16).tobytes())
            mbuf = io.BytesIO()
            np.save(mbuf, full_mask, allow_pickle=False)
            zf.writestr("sat_valid_mask.npy", mbuf.getvalue())

        del mm
        if os.path.exists(tmp_mm_path):
            os.remove(tmp_mm_path)
        os.replace(tmp_npz, npz_out)
        print(f"Merged row-aligned {len(df)} patches -> {npz_out} ({os.path.getsize(npz_out) / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
