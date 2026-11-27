import argparse
import concurrent.futures as cf
import io
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import s3fs

warnings.filterwarnings("ignore")

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

BUCKET = "noaa-nesdis-tcprimed-pds"
S3_HTTPS = f"https://{BUCKET}.s3.amazonaws.com"
CONICAL_SENSORS = ("_AMSR2_", "_GMI_", "_SSMIS_", "_TMI_", "_SSMI_", "_AMSRE_")


def make_session(workers: int) -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=workers * 2, pool_maxsize=workers * 2, max_retries=2)
    sess.mount("https://", adapter)
    return sess


def find_vh_pair(pmw_grp, freq_tokens: tuple[str, ...]):
    """Find (group_name, v_key, h_key) for conical dual-pol V/H channels."""
    for s_name in sorted(pmw_grp.keys()):
        if not s_name.startswith("S"):
            continue
        sg = pmw_grp[s_name]
        keys = [k for k in sg.keys() if k.startswith("TB_")]
        v_cand = None
        h_cand = None
        for k in sorted(keys):
            if any(tok in k for tok in freq_tokens):
                if k.endswith("V") and not k.endswith("QV") and v_cand is None:
                    v_cand = k
                elif k.endswith("H") and not k.endswith("QH") and h_cand is None:
                    h_cand = k
        if v_cand and h_cand:
            return s_name, v_cand, h_cand
    return None


class HttpRangeFile(io.RawIOBase):
    """Buffered HTTP Range reader for HDF5 over S3; gets file size from first GET Content-Range."""

    def __init__(self, url: str, sess: requests.Session, block: int = 262144):
        self.url = url
        self.sess = sess
        self.block = block
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        first = self._fetch_range(0, block - 1)
        self.cache[0] = first[0]
        self.size = first[1]

    def _fetch_range(self, start: int, end: int) -> tuple[bytes, int]:
        for attempt in range(4):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=20)
                if r.status_code in (200, 206):
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", len(r.content)))
                    return r.content, total
            except Exception:
                time.sleep(0.4 * (attempt + 1))
        raise IOError(f"Range fetch failed: {self.url}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = len(b)
        end = min(self.size, self.pos + n)
        out = bytearray()
        cur = self.pos
        while cur < end:
            blk = cur // self.block
            if blk not in self.cache:
                s = blk * self.block
                e = min(self.size - 1, s + self.block - 1)
                data, _ = self._fetch_range(s, e)
                self.cache[blk] = data
            buf = self.cache[blk]
            off = cur % self.block
            take = min(end - cur, len(buf) - off)
            out.extend(buf[off : off + take])
            cur += take
        b[: len(out)] = out
        self.pos += len(out)
        return len(out)


def parse_overpass(sess: requests.Session, s3_path: str) -> dict | None:
    rel_key = s3_path[len(BUCKET) + 1 :] if s3_path.startswith(f"{BUCKET}/") else s3_path
    url = f"{S3_HTTPS}/{rel_key}"
    fname = rel_key.split("/")[-1]
    parts = fname.split("_")
    atcf_id = parts[2] if len(parts) > 2 else ""
    sensor = parts[3] if len(parts) > 3 else ""

    try:
        rf = HttpRangeFile(url, sess, block=262144)
        with h5py.File(rf, "r") as h:
            om = h["overpass_metadata"]
            osm = h["overpass_storm_metadata"]
            t_sec = float(np.asarray(om["time"][:]).ravel()[0])
            slat = float(np.asarray(osm["storm_latitude"][:]).ravel()[0])
            slon = float(np.asarray(osm["storm_longitude"][:]).ravel()[0])
            if not (np.isfinite(t_sec) and np.isfinite(slat) and np.isfinite(slon)):
                return None

            pmw = h["passive_microwave"]
            p89 = find_vh_pair(pmw, ("85.", "89.", "91."))
            p37 = find_vh_pair(pmw, ("36.", "37."))

            pct89_min_100 = np.nan
            pct89_mean_100 = np.nan
            pct89_p10_150 = np.nan
            pct89_sym_150 = np.nan
            pct37_min_100 = np.nan
            tb37v_mean_100 = np.nan

            if p89 is not None:
                sg_name, vk, hk = p89
                sg = pmw[sg_name]
                x = sg["x"][:].astype(np.float32)
                y = sg["y"][:].astype(np.float32)
                tbv = sg[vk][:].astype(np.float32)
                tbh = sg[hk][:].astype(np.float32)
                valid = (
                    np.isfinite(x) & np.isfinite(y)
                    & (tbv >= 30.0) & (tbv <= 340.0)
                    & (tbh >= 30.0) & (tbh <= 340.0)
                )
                r_km = np.hypot(x, y)
                m150 = valid & (r_km <= 150.0)
                if int(m150.sum()) >= 10:
                    pct89 = 1.818 * tbv - 0.818 * tbh
                    m100 = valid & (r_km <= 100.0)
                    if int(m100.sum()) >= 4:
                        pct89_min_100 = float(np.min(pct89[m100]))
                        pct89_mean_100 = float(np.mean(pct89[m100]))
                    pct89_p10_150 = float(np.percentile(pct89[m150], 10))
                    # 8-octant azimuthal symmetry within 150 km
                    ang = np.arctan2(y[m150], x[m150])
                    bins = np.floor((ang + np.pi) / (2.0 * np.pi / 8.0)).astype(int) % 8
                    vals150 = pct89[m150]
                    sec_means = [float(np.mean(vals150[bins == b])) for b in range(8) if np.any(bins == b)]
                    if len(sec_means) >= 4:
                        pct89_sym_150 = float(1.0 / (1.0 + np.std(sec_means)))

            if p37 is not None:
                sg_name, vk, hk = p37
                sg = pmw[sg_name]
                x = sg["x"][:].astype(np.float32)
                y = sg["y"][:].astype(np.float32)
                tbv = sg[vk][:].astype(np.float32)
                tbh = sg[hk][:].astype(np.float32)
                valid = (
                    np.isfinite(x) & np.isfinite(y)
                    & (tbv >= 30.0) & (tbv <= 340.0)
                    & (tbh >= 30.0) & (tbh <= 340.0)
                )
                r_km = np.hypot(x, y)
                m100 = valid & (r_km <= 100.0)
                if int(m100.sum()) >= 4:
                    pct37 = 2.18 * tbv - 1.18 * tbh
                    pct37_min_100 = float(np.min(pct37[m100]))
                    tb37v_mean_100 = float(np.mean(tbv[m100]))

            if np.isnan(pct89_p10_150) and np.isnan(pct37_min_100):
                return None

            return {
                "atcf_id": atcf_id,
                "sensor": sensor,
                "t_epoch": t_sec,
                "storm_lat": slat,
                "storm_lon": slon % 360.0,
                "pct89_min_100km": pct89_min_100,
                "pct89_mean_100km": pct89_mean_100,
                "pct89_p10_150km": pct89_p10_150,
                "pct89_sym_150km": pct89_sym_150,
                "pct37_min_100km": pct37_min_100,
                "tb37v_mean_100km": tb37v_mean_100,
            }
    except Exception:
        return None


def list_year_imagers(fs: s3fs.S3FileSystem, year: int, basin: str = "WP") -> list[str]:
    tc_basin = {"NA": "AL"}.get(basin, basin)
    files_map = {}
    for tier in ("preliminary", "final"):
        prefix = f"{BUCKET}/v01r01/{tier}/{year}/{tc_basin}"
        try:
            all_paths = fs.find(prefix)
        except FileNotFoundError:
            continue
        for fp in all_paths:
            if fp.endswith(".nc") and any(tok in fp for tok in CONICAL_SENSORS):
                parts = fp.split("/")
                storm_num = parts[-2]
                fname = parts[-1]
                files_map[(storm_num, fname.replace("-preliminary_", "-").replace("-final_", "-"))] = fp
    return sorted(files_map.values())


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


_PROC_SESS = None


def _init_worker():
    global _PROC_SESS
    _PROC_SESS = make_session(4)


def _worker_parse(s3_path: str) -> dict | None:
    return parse_overpass(_PROC_SESS, s3_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = f"{BASE}/checkpoints/tcprimed_yearly"
    os.makedirs(out_dir, exist_ok=True)

    v2_in = f"{BASE}/checkpoints/multimodal_v2_{args.basin}.parquet"
    lbl_in = f"{BASE}/checkpoints/labeled_{args.basin}.parquet"
    in_path = v2_in if os.path.exists(v2_in) else lbl_in
    df = pd.read_parquet(in_path)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    fs = s3fs.S3FileSystem(anon=True)
    years = list(range(1987, int(df["ISO_TIME"].dt.year.max()) + 1))

    with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for year in years:
            y_path = f"{out_dir}/pmw_overpasses_{args.basin}_{year}.parquet"
            if os.path.exists(y_path):
                continue
            if args.max_minutes > 0 and (time.time() - t_start) >= args.max_minutes * 60.0:
                print(f"[TIME BUDGET] Stopped cleanly before year {year}; re-run to continue.", flush=True)
                return

            t_y = time.time()
            paths = list_year_imagers(fs, year, args.basin)
            rows = []
            if paths:
                for res in pool.map(_worker_parse, paths, chunksize=8):
                    if res is not None:
                        rows.append(res)
            ydf = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
                "atcf_id", "sensor", "t_epoch", "storm_lat", "storm_lon",
                "pct89_min_100km", "pct89_mean_100km", "pct89_p10_150km",
                "pct89_sym_150km", "pct37_min_100km", "tb37v_mean_100km",
            ])
            tmp_y = f"{y_path}.tmp"
            ydf.to_parquet(tmp_y, index=False)
            os.replace(tmp_y, y_path)
            print(f"[{year}] {len(ydf)}/{len(paths)} valid conical PMW overpasses ({time.time()-t_y:.1f}s)", flush=True)

    # Merge all yearly overpasses and align strictly causally ([t - 12h, t]) to df
    all_ov = []
    for year in years:
        y_path = f"{out_dir}/pmw_overpasses_{args.basin}_{year}.parquet"
        if os.path.exists(y_path):
            part = pd.read_parquet(y_path)
            if len(part) > 0:
                all_ov.append(part)
    ov_df = pd.concat(all_ov, ignore_index=True) if all_ov else pd.DataFrame()
    print(f"Loaded {len(ov_df)} total WP conical PMW overpasses (1987–2026)", flush=True)

    n = len(df)
    pmw_cols = {
        "pmw_pct89_min_100km": np.full(n, np.nan, dtype=np.float32),
        "pmw_pct89_mean_100km": np.full(n, np.nan, dtype=np.float32),
        "pmw_pct89_p10_150km": np.full(n, np.nan, dtype=np.float32),
        "pmw_pct89_sym_150km": np.full(n, np.nan, dtype=np.float32),
        "pmw_pct37_min_100km": np.full(n, np.nan, dtype=np.float32),
        "pmw_tb37v_mean_100km": np.full(n, np.nan, dtype=np.float32),
        "pmw_hours_since_overpass": np.full(n, np.nan, dtype=np.float32),
        "pmw_valid_12h": np.zeros(n, dtype=np.int8),
    }

    if len(ov_df) > 0:
        ov_df = ov_df.sort_values("t_epoch").reset_index(drop=True)
        by_atcf = {k: g for k, g in ov_df.groupby("atcf_id")}
        ov_epochs = ov_df["t_epoch"].values

        row_epochs = df["ISO_TIME"].astype("datetime64[ns]").astype("int64").values / 1e9
        row_atcf = df["USA_ATCF_ID"].fillna("").astype(str).values
        row_lat = df["LAT"].values.astype(np.float64)
        row_lon = (df["LON"].values.astype(np.float64)) % 360.0

        for i in range(n):
            t_now = row_epochs[i]
            aid = row_atcf[i].strip()
            pick = None
            if aid and aid in by_atcf:
                g = by_atcf[aid]
                ge = g["t_epoch"].values
                cand = np.where((ge <= t_now) & (ge >= t_now - 12.0 * 3600.0))[0]
                if len(cand) > 0:
                    pick = g.iloc[int(cand[-1])]
            if pick is None:
                lo = int(np.searchsorted(ov_epochs, t_now - 12.0 * 3600.0, side="left"))
                hi = int(np.searchsorted(ov_epochs, t_now, side="right"))
                if hi > lo:
                    sub = ov_df.iloc[lo:hi]
                    dists = haversine_km(row_lat[i], row_lon[i], sub["storm_lat"].values, sub["storm_lon"].values)
                    near = np.where(dists <= 150.0)[0]
                    if len(near) > 0:
                        pick = sub.iloc[int(near[-1])]

            if pick is not None:
                pmw_cols["pmw_pct89_min_100km"][i] = pick["pct89_min_100km"]
                pmw_cols["pmw_pct89_mean_100km"][i] = pick["pct89_mean_100km"]
                pmw_cols["pmw_pct89_p10_150km"][i] = pick["pct89_p10_150km"]
                pmw_cols["pmw_pct89_sym_150km"][i] = pick["pct89_sym_150km"]
                pmw_cols["pmw_pct37_min_100km"][i] = pick["pct37_min_100km"]
                pmw_cols["pmw_tb37v_mean_100km"][i] = pick["tb37v_mean_100km"]
                pmw_cols["pmw_hours_since_overpass"][i] = float((t_now - float(pick["t_epoch"])) / 3600.0)
                pmw_cols["pmw_valid_12h"][i] = 1

    pmw_out_df = pd.DataFrame({
        "SID": df["SID"].values,
        "ISO_TIME": df["ISO_TIME"].values,
        **pmw_cols,
    })
    pmw_path = f"{BASE}/checkpoints/tcprimed_pmw_{args.basin}.parquet"
    pmw_out_df.to_parquet(pmw_path, index=False)

    for k, v in pmw_cols.items():
        df[k] = v
    v2_path = f"{BASE}/checkpoints/multimodal_v2_{args.basin}.parquet"
    tmp_v2 = f"{v2_path}.tmp"
    df.to_parquet(tmp_v2, index=False)
    os.replace(tmp_v2, v2_path)

    cov_all = float(df["pmw_valid_12h"].mean()) * 100.0
    cov_post98 = float(df.loc[df["SEASON"] >= 1998, "pmw_valid_12h"].mean()) * 100.0
    cov_test = float(df.loc[df["SEASON"] >= 2020, "pmw_valid_12h"].mean()) * 100.0
    print(f"Saved {pmw_path} & updated {v2_path}", flush=True)
    print(f"PMW <=12h coverage: All={cov_all:.1f}% | >=1998={cov_post98:.1f}% | >=2020={cov_test:.1f}%", flush=True)


if __name__ == "__main__":
    main()
