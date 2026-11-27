import argparse
import concurrent.futures as cf
import gc
import importlib.util
import os
import sys
import time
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

# Physical constants for Bister & Emanuel (2002) MPI & Tang-Emanuel (2012) Entropy Deficit
RD = 287.05
RV = 461.51
CPD = 1005.7
CL = 4190.0
EPS = 0.62198
R_E = 6371000.0

P_T_LVLS = [1000, 600, 200, 100]
P_Q_LVLS = [1000, 600]
IDX_B = P_T_LVLS.index(1000)
IDX_600 = P_T_LVLS.index(600)
IDX_200 = P_T_LVLS.index(200)
Q_TO_T_IDX = [P_T_LVLS.index(lv) for lv in P_Q_LVLS]


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def es_hpa(t_k: float) -> float:
    tc = t_k - 273.15
    return float(6.112 * np.exp(17.67 * tc / (tc + 243.5)))


def moist_entropy(t_k: float, p_hpa: float, r_mix: float) -> float:
    lv = 2.501e6 - 2370.0 * (t_k - 273.15)
    e = p_hpa * r_mix / (EPS + r_mix)
    pd_hpa = max(1.0, p_hpa - e)
    rh = float(np.clip(e / es_hpa(t_k), 1e-4, 1.0))
    return float((CPD + r_mix * CL) * np.log(t_k) - RD * np.log(pd_hpa) + lv * r_mix / t_k - RV * r_mix * np.log(rh))


def calc_cape(tp: float, rp: float, pp: float, t_prof: np.ndarray, r_prof: np.ndarray, p_prof: np.ndarray) -> tuple[float, float]:
    """Lift parcel from (tp, rp, pp) through sounding (p_prof descending 1000->100 hPa)."""
    lv = 2.501e6 - 2370.0 * (tp - 273.15)
    e = pp * rp / (EPS + rp)
    rh = float(np.clip(e / es_hpa(tp), 1e-4, 1.0))
    s0 = (CPD + rp * CL) * np.log(tp) - RD * np.log(max(1.0, pp - e)) + lv * rp / tp - RV * rp * np.log(rh)
    cape = 0.0
    t_lnb = tp
    prev_buoy = 0.0
    prev_p = pp
    for t_e, r_e, p_e in zip(t_prof, r_prof, p_prof):
        if p_e > pp:
            continue
        tp_cur = min(tp, float(t_e) + 15.0)
        r_p = rp
        for _ in range(12):
            es = es_hpa(tp_cur)
            if es >= 0.9 * p_e:
                tp_cur -= 1.0
                continue
            rs = EPS * es / (p_e - es)
            lv_p = 2.501e6 - 2370.0 * (tp_cur - 273.15)
            if rs < rp:
                s_try = (CPD + rp * CL) * np.log(tp_cur) - RD * np.log(p_e - es) + lv_p * rs / tp_cur
                ds_dt = (
                    (CPD + rp * CL) / tp_cur
                    + (lv_p * rs / tp_cur) * (lv_p / (RV * tp_cur**2) - 1.0 / tp_cur)
                    + RD * (es * lv_p / (RV * tp_cur**2)) / (p_e - es)
                )
                r_p = rs
            else:
                e_u = p_e * rp / (EPS + rp)
                rh_u = float(np.clip(e_u / es, 1e-4, 1.0))
                s_try = (CPD + rp * CL) * np.log(tp_cur) - RD * np.log(p_e - e_u) + lv_p * rp / tp_cur - RV * rp * np.log(rh_u)
                ds_dt = (CPD + rp * CL) / tp_cur
                r_p = rp
            diff = s0 - s_try
            tp_cur += float(np.clip(diff / max(1e-3, ds_dt), -15.0, 15.0))
            if abs(diff) < 0.05:
                break
        tv_p = tp_cur * (1.0 + r_p / EPS) / (1.0 + rp)
        tv_e = t_e * (1.0 + r_e / EPS) / (1.0 + r_e)
        buoy = RD * (tv_p - tv_e)
        if buoy > 0.0:
            t_lnb = tp_cur
        if p_e < prev_p and (buoy > 0.0 or prev_buoy > 0.0):
            cape += 0.5 * (max(0.0, prev_buoy) + max(0.0, buoy)) * float(np.log(prev_p / p_e))
        prev_buoy, prev_p = buoy, float(p_e)
    return float(cape), float(t_lnb)


def compute_thermo_row(
    sst_c: float,
    mslp_hpa: float,
    t_prof: np.ndarray,
    r_prof: np.ndarray,
    shear_mps: float,
) -> tuple[float, float, float, float]:
    """Return (vmpi_kt, chi_m, vent_index, t_outflow_c)."""
    if not (np.isfinite(sst_c) and np.isfinite(mslp_hpa) and np.all(np.isfinite(t_prof)) and np.all(np.isfinite(r_prof))):
        return np.nan, np.nan, np.nan, np.nan
    sst_k = sst_c + 273.15
    p_arr = np.asarray(P_T_LVLS, dtype=np.float64)

    # Environmental CAPE from lowest available level (1000 hPa)
    cape_env, _ = calc_cape(float(t_prof[IDX_B]), float(r_prof[IDX_B]), float(mslp_hpa), t_prof, r_prof, p_arr)

    # Eyewall saturated CAPE at p_rmw (2 fixed-point iterations)
    p_m = float(mslp_hpa) * 0.94
    vmax_sq = 0.0
    t0_sat = float(t_prof[IDX_200])
    for _ in range(2):
        es_s = es_hpa(sst_k)
        if p_m <= es_s * 1.1:
            break
        r_sat = EPS * es_s / (p_m - es_s)
        cape_sat, t0_sat = calc_cape(sst_k, r_sat, p_m, t_prof, r_prof, p_arr)
        vmax_sq = 0.9 * (sst_k / max(150.0, t0_sat)) * max(0.0, cape_sat - cape_env)
        p_m = float(mslp_hpa) * float(np.exp(-vmax_sq / (2.0 * RD * sst_k))) if vmax_sq > 0.0 else float(mslp_hpa)

    vmpi_mps = 0.8 * np.sqrt(max(0.0, vmax_sq))
    vmpi_kt = float(vmpi_mps * 1.943844)

    # Tang & Emanuel (2010, 2012) 600 hPa entropy deficit chi_m and Ventilation Index
    s_sst_star = moist_entropy(sst_k, float(mslp_hpa), EPS * es_hpa(sst_k) / max(10.0, float(mslp_hpa) - es_hpa(sst_k)))
    s_b = moist_entropy(float(t_prof[IDX_B]), 1000.0, float(r_prof[IDX_B]))
    t600, r600 = float(t_prof[IDX_600]), float(r_prof[IDX_600])
    r600_star = EPS * es_hpa(t600) / max(10.0, 600.0 - es_hpa(t600))
    s_m_star = moist_entropy(t600, 600.0, r600_star)
    s_m = moist_entropy(t600, 600.0, r600)
    denom = max(5.0, s_sst_star - s_b)
    chi_m = float(np.clip((s_m_star - s_m) / denom, 0.0, 10.0))

    sh = float(shear_mps) if np.isfinite(shear_mps) else 8.0
    vent_index = float((sh * chi_m) / max(10.0, vmpi_mps))
    return vmpi_kt, chi_m, vent_index, float(t0_sat - 273.15)


def process_year(
    pool: cf.ThreadPoolExecutor,
    s2,
    clean_ns: np.ndarray,
    valid_t_positions: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    wp_lat_idx: np.ndarray,
    wp_lon_idx: np.ndarray,
    lvl_map: dict[int, int],
    max_ts: pd.Timestamp,
    year: int,
    year_df: pd.DataFrame,
    basin: str,
) -> pd.DataFrame:
    yearly_dir = f"{BASE}/checkpoints/era5_physics_yearly"
    os.makedirs(yearly_dir, exist_ok=True)
    out_parquet = f"{yearly_dir}/era5_phys_{basin}_{year}.parquet"
    if os.path.exists(out_parquet):
        print(f"[{year}] Cached -> skipping.", flush=True)
        return pd.read_parquet(out_parquet)

    t0 = time.time()
    year_df = year_df.reset_index(drop=True)
    valid_df = year_df[year_df["ISO_TIME"] <= max_ts].reset_index(drop=True)
    expired_df = year_df[year_df["ISO_TIME"] > max_ts].reset_index(drop=True)

    wp_lon_s, wp_lon_e = int(wp_lon_idx[0]), int(wp_lon_idx[-1])
    wp_lons = lons[wp_lon_s : wp_lon_e + 1]
    wp_lat_min_i, wp_lat_max_i = int(wp_lat_idx[0]), int(wp_lat_idx[-1])
    dlat_rad = float(np.radians(lats[1] - lats[0]))  # negative (-0.25 deg)
    dlon_rad = float(np.radians(lons[1] - lons[0]))  # positive (+0.25 deg)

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
            t_pos = ts_to_tpos[pd.Timestamp(ts_val)]
            r_indices = grp.index.to_numpy()
            r_lats = grp["LAT"].to_numpy(dtype=np.float64)
            r_lons = grp["LON"].to_numpy(dtype=np.float64)
            ts_groups.append((t_pos, r_indices, r_lats, r_lons))

        def lat_bounds_for(r_lats: np.ndarray, radius: float) -> tuple[int, int, np.ndarray]:
            lmin = max(-6.0, float(r_lats.min()) - radius)
            lmax = min(61.0, float(r_lats.max()) + radius)
            inds = np.where((lats >= lmin) & (lats <= lmax))[0]
            ls = max(wp_lat_min_i, int(inds[0]))
            le = min(wp_lat_max_i, int(inds[-1]))
            return ls, le, lats[ls : le + 1]

        u850_m = np.full(n, np.nan, dtype=np.float64)
        u200_m = np.full(n, np.nan, dtype=np.float64)
        v850_m = np.full(n, np.nan, dtype=np.float64)
        v200_m = np.full(n, np.nan, dtype=np.float64)
        div_u_part = np.full(n, np.nan, dtype=np.float64)
        div_v_part = np.full(n, np.nan, dtype=np.float64)
        vor_u_part = np.full(n, np.nan, dtype=np.float64)
        vor_v_part = np.full(n, np.nan, dtype=np.float64)
        mslp_hpa = np.full(n, np.nan, dtype=np.float64)
        t_prof_arr = np.full((n, len(P_T_LVLS)), np.nan, dtype=np.float64)
        r_prof_arr = np.full((n, len(P_T_LVLS)), 1e-6, dtype=np.float64)

        t_lvl_indices = [lvl_map[lv] for lv in P_T_LVLS]
        q_lvl_indices = [lvl_map[lv] for lv in P_Q_LVLS]

        def _process_ts_group(item):
            t_pos, r_idx, r_lats, r_lons = item
            ls_w, le_w, sub_lats_w = lat_bounds_for(r_lats, 5.25)
            ls_t, le_t, sub_lats_t = lat_bounds_for(r_lats, 2.5)

            us = s2.read_blosc_wp_slab(
                "u_component_of_wind", t_pos, [lvl_map[850], lvl_map[200]], ls_w, le_w, wp_lon_s, wp_lon_e, is_3d=True
            )
            vs = s2.read_blosc_wp_slab(
                "v_component_of_wind", t_pos, [lvl_map[850], lvl_map[200]], ls_w, le_w, wp_lon_s, wp_lon_e, is_3d=True
            )
            mslp_s = s2.read_blosc_wp_slab(
                "mean_sea_level_pressure", t_pos, [], ls_t, le_t, wp_lon_s, wp_lon_e, is_3d=False
            )[0]
            ts = s2.read_blosc_wp_slab(
                "temperature", t_pos, t_lvl_indices, ls_t, le_t, wp_lon_s, wp_lon_e, is_3d=True
            )
            qs = s2.read_blosc_wp_slab(
                "specific_humidity", t_pos, q_lvl_indices, ls_t, le_t, wp_lon_s, wp_lon_e, is_3d=True
            )

            u8, u2 = us[lvl_map[850]], us[lvl_map[200]]
            v8, v2 = vs[lvl_map[850]], vs[lvl_map[200]]
            cos_2d = np.cos(np.radians(sub_lats_w))[:, None]
            tan_2d = np.tan(np.radians(sub_lats_w))[:, None]
            du2_dx = np.gradient(u2, dlon_rad, axis=1) / (R_E * cos_2d)
            minus_du8_dy_ut = -np.gradient(u8, dlat_rad, axis=0) / R_E + (u8 * tan_2d) / R_E
            dv2_dy_vt = np.gradient(v2, dlat_rad, axis=0) / R_E - (v2 * tan_2d) / R_E
            dv8_dx = np.gradient(v8, dlon_rad, axis=1) / (R_E * cos_2d)

            out = []
            for i_row, lat, lon in zip(r_idx, r_lats, r_lons):
                try:
                    mu8 = float(np.nanmean(s2.slice_box_np(u8, sub_lats_w, wp_lons, float(lat), float(lon), 5.0)))
                    mu2 = float(np.nanmean(s2.slice_box_np(u2, sub_lats_w, wp_lons, float(lat), float(lon), 5.0)))
                    mv8 = float(np.nanmean(s2.slice_box_np(v8, sub_lats_w, wp_lons, float(lat), float(lon), 5.0)))
                    mv2 = float(np.nanmean(s2.slice_box_np(v2, sub_lats_w, wp_lons, float(lat), float(lon), 5.0)))
                    d_u = float(np.nanmean(s2.slice_box_np(du2_dx, sub_lats_w, wp_lons, float(lat), float(lon), 4.5)))
                    v_u = float(np.nanmean(s2.slice_box_np(minus_du8_dy_ut, sub_lats_w, wp_lons, float(lat), float(lon), 4.5)))
                    d_v = float(np.nanmean(s2.slice_box_np(dv2_dy_vt, sub_lats_w, wp_lons, float(lat), float(lon), 4.5)))
                    v_v = float(np.nanmean(s2.slice_box_np(dv8_dx, sub_lats_w, wp_lons, float(lat), float(lon), 4.5)))
                    p_msl = float(np.nanmean(s2.slice_box_np(mslp_s, sub_lats_t, wp_lons, float(lat), float(lon), 2.5))) / 100.0
                    tvec = [float(np.nanmean(s2.slice_box_np(ts[lvl_map[lv]], sub_lats_t, wp_lons, float(lat), float(lon), 2.5))) for lv in P_T_LVLS]
                    qvec = [float(np.nanmean(s2.slice_box_np(qs[lvl_map[lv]], sub_lats_t, wp_lons, float(lat), float(lon), 2.5))) for lv in P_Q_LVLS]
                    out.append((int(i_row), mu8, mu2, mv8, mv2, d_u, v_u, d_v, v_v, p_msl, tvec, qvec))
                except Exception:
                    out.append((int(i_row), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, None, None))
            del us, vs, mslp_s, ts, qs, u8, u2, v8, v2, du2_dx, minus_du8_dy_ut, dv2_dy_vt, dv8_dx
            return out

        for res in pool.map(_process_ts_group, ts_groups):
            for i_row, mu8, mu2, mv8, mv2, d_u, v_u, d_v, v_v, p_msl, tvec, qvec in res:
                u850_m[i_row], u200_m[i_row] = mu8, mu2
                v850_m[i_row], v200_m[i_row] = mv8, mv2
                div_u_part[i_row], vor_u_part[i_row] = d_u, v_u
                div_v_part[i_row], vor_v_part[i_row] = d_v, v_v
                mslp_hpa[i_row] = p_msl
                if tvec is not None:
                    t_prof_arr[i_row] = tvec
                if qvec is not None:
                    for j_q, j_t in enumerate(Q_TO_T_IDX):
                        qv = qvec[j_q]
                        r_prof_arr[i_row, j_t] = max(1e-6, qv / (1.0 - qv)) if np.isfinite(qv) else np.nan
                else:
                    r_prof_arr[i_row, :] = np.nan
        gc.collect()

        shear_u = u200_m - u850_m
        shear_v = v200_m - v850_m
        shear_dir_deg = np.degrees(np.arctan2(shear_u, shear_v)) % 360.0
        div_200 = (div_u_part + div_v_part) * 1e5
        vor_850 = (vor_v_part + vor_u_part) * 1e5

        # Compute Emanuel MPI, chi_m, Ventilation Index, Outflow Temp
        sst_vals = valid_df["era5_sst_c"].to_numpy(dtype=np.float64)
        shear_vals = valid_df["era5_shear_850_200"].to_numpy(dtype=np.float64)
        vmpi_arr = np.full(n, np.nan, dtype=np.float32)
        chi_arr = np.full(n, np.nan, dtype=np.float32)
        vent_arr = np.full(n, np.nan, dtype=np.float32)
        tout_arr = np.full(n, np.nan, dtype=np.float32)

        for i in range(n):
            vp, cm, vi, to = compute_thermo_row(sst_vals[i], mslp_hpa[i], t_prof_arr[i], r_prof_arr[i], shear_vals[i])
            vmpi_arr[i] = vp
            chi_arr[i] = cm
            vent_arr[i] = vi
            tout_arr[i] = to

        valid_out = pd.DataFrame({
            "SID": valid_df["SID"].values,
            "ISO_TIME": valid_df["ISO_TIME"].values,
            "era5_shear_u": shear_u.astype(np.float32),
            "era5_shear_v": shear_v.astype(np.float32),
            "era5_shear_dir_deg": shear_dir_deg.astype(np.float32),
            "era5_div_200": div_200.astype(np.float32),
            "era5_vor_850": vor_850.astype(np.float32),
            "era5_vmpi_kt": vmpi_arr,
            "era5_chi_m": chi_arr,
            "era5_vent_index": vent_arr,
            "era5_t_outflow_c": tout_arr,
        })
        frames.append(valid_out)

    if len(expired_df) > 0:
        exp_out = pd.DataFrame({
            "SID": expired_df["SID"].values,
            "ISO_TIME": expired_df["ISO_TIME"].values,
            "era5_shear_u": np.nan,
            "era5_shear_v": np.nan,
            "era5_shear_dir_deg": np.nan,
            "era5_div_200": np.nan,
            "era5_vor_850": np.nan,
            "era5_vmpi_kt": np.nan,
            "era5_chi_m": np.nan,
            "era5_vent_index": np.nan,
            "era5_t_outflow_c": np.nan,
        })
        frames.append(exp_out)

    out_df = pd.concat(frames, ignore_index=True)
    tmp_pq = f"{out_parquet}.tmp"
    out_df.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, out_parquet)
    print(
        f"[{year}] Saved {len(out_df)} rows -> {os.path.basename(out_parquet)} in {time.time()-t0:.1f}s "
        f"(VMPI mean={out_df['era5_vmpi_kt'].mean():.1f} kt, Div200 mean={out_df['era5_div_200'].mean():.2f})",
        flush=True,
    )
    return out_df


def compute_shear_relative_gridsat(df: pd.DataFrame, basin: str) -> pd.DataFrame:
    """Compute shear-relative 11um IR quadrant brightness temperatures using memmapped GridSat patches."""
    s6 = _load_mod("s6", f"{BASE}/scripts/06_train_sat_cnn.py")
    npz_path = f"{BASE}/checkpoints/gridsat_patches_{basin}.npz"
    patches, valid_mask = s6.open_patches_array(npz_path)

    n = len(df)
    assert patches.shape[0] == n, f"Mismatch gridsat {patches.shape[0]} vs df {n}"

    lats = df["LAT"].to_numpy(dtype=np.float64)
    su = df["era5_shear_u"].to_numpy(dtype=np.float64)
    sv = df["era5_shear_v"].to_numpy(dtype=np.float64)

    dy_px = (np.arange(128, dtype=np.float32) - 64.0)[:, None]  # North is +row
    dx_px = (np.arange(128, dtype=np.float32) - 64.0)[None, :]  # East is +col
    km_y = dy_px * np.float32(0.07 * 111.195)

    dl = np.full(n, np.nan, dtype=np.float32)
    ul = np.full(n, np.nan, dtype=np.float32)
    ur = np.full(n, np.nan, dtype=np.float32)
    dr = np.full(n, np.nan, dtype=np.float32)
    up_dn = np.full(n, np.nan, dtype=np.float32)

    for i in range(n):
        if not valid_mask[i] or not (np.isfinite(su[i]) and np.isfinite(sv[i])):
            continue
        mag = float(np.hypot(su[i], sv[i]))
        if mag < 1e-3:
            continue
        ux, uy = su[i] / mag, sv[i] / mag  # Downshear unit vector (East, North)
        ir = patches[i, 0]  # 11um brightness temp (K)
        cos_lat = max(0.1, float(np.cos(np.radians(lats[i]))))
        km_x = dx_px * np.float32(0.07 * 111.195 * cos_lat)
        r_km = np.hypot(km_x, km_y)
        ok = (r_km <= 200.0) & np.isfinite(ir)
        if np.sum(ok) < 16:
            continue

        s_along = km_x * np.float32(ux) + km_y * np.float32(uy)     # >0 downshear, <0 upshear
        s_left = km_x * np.float32(-uy) + km_y * np.float32(ux)     # >0 left of shear, <0 right

        m_dl = ok & (s_along >= 0) & (s_left >= 0)
        m_ul = ok & (s_along < 0) & (s_left >= 0)
        m_ur = ok & (s_along < 0) & (s_left < 0)
        m_dr = ok & (s_along >= 0) & (s_left < 0)

        v_dl = float(np.mean(ir[m_dl])) if np.any(m_dl) else np.nan
        v_ul = float(np.mean(ir[m_ul])) if np.any(m_ul) else np.nan
        v_ur = float(np.mean(ir[m_ur])) if np.any(m_ur) else np.nan
        v_dr = float(np.mean(ir[m_dr])) if np.any(m_dr) else np.nan

        dl[i], ul[i], ur[i], dr[i] = v_dl, v_ul, v_ur, v_dr
        m_up = ok & (s_along < 0)
        m_dn = ok & (s_along >= 0)
        if np.any(m_up) and np.any(m_dn):
            up_dn[i] = float(np.mean(ir[m_up]) - np.mean(ir[m_dn]))

    df["irwin_dl_200km"] = dl
    df["irwin_ul_200km"] = ul
    df["irwin_ur_200km"] = ur
    df["irwin_dr_200km"] = dr
    df["irwin_up_minus_down_200km"] = up_dn
    return df


def add_sat_v2_and_coupling(df: pd.DataFrame, basin: str) -> pd.DataFrame:
    # 1. Merge GPU TemporalResNet18 OOF predictions + PCs
    v2_path = f"{BASE}/checkpoints/sat_oof_v2_{basin}.parquet"
    sat_v2 = pd.read_parquet(v2_path)
    sat_v2["ISO_TIME"] = pd.to_datetime(sat_v2["ISO_TIME"])
    keep_cols = ["SID", "ISO_TIME", "sat_v2_cnn_logit", "sat_v2_cnn_prob"] + [f"sat_v2_pc{k}" for k in range(1, 17)]
    df = df.merge(sat_v2[keep_cols], on=["SID", "ISO_TIME"], how="left")

    # 2. Causal -6h / -12h tendencies on sat_v2_cnn_logit
    df = df.copy()
    df["_orig_idx"] = np.arange(len(df))
    base = df[["SID", "ISO_TIME", "sat_v2_cnn_logit"]].copy()

    def _lag(hours: int) -> pd.DataFrame:
        shifted = base.copy()
        shifted["ISO_TIME"] = shifted["ISO_TIME"] + pd.Timedelta(hours=hours)
        return shifted.rename(columns={"sat_v2_cnn_logit": f"sat_v2_lag{hours}h"})

    df_sorted = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    lag6 = df_sorted[["SID", "ISO_TIME"]].merge(_lag(6), on=["SID", "ISO_TIME"], how="left")
    lag12 = df_sorted[["SID", "ISO_TIME"]].merge(_lag(12), on=["SID", "ISO_TIME"], how="left")

    cur = df_sorted["sat_v2_cnn_logit"].to_numpy(dtype=np.float64)
    l6 = lag6["sat_v2_lag6h"].to_numpy(dtype=np.float64)
    l12 = lag12["sat_v2_lag12h"].to_numpy(dtype=np.float64)

    df_sorted["sat_v2_cnn_logit_tend_6h"] = (cur - l6).astype(np.float32)
    df_sorted["sat_v2_cnn_logit_mean_12h"] = np.nanmean(np.vstack([cur, l6, l12]), axis=0).astype(np.float32)

    df = df_sorted.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

    # 3. Potential Intensity Deficit & Ocean-Translation Coupling
    df["era5_pot_gap_kt"] = (df["era5_vmpi_kt"] - df["USA_WIND"]).astype(np.float32)
    spd = np.maximum(1.5, df["STORM_SPEED"].to_numpy(dtype=np.float64))
    df["godas_tchp_speed_ratio"] = (df["godas_tchp_kj"].to_numpy(dtype=np.float64) / spd).astype(np.float32)
    df["godas_z26_speed_prod"] = (df["godas_z26_m"].to_numpy(dtype=np.float64) * np.sqrt(np.maximum(0.5, df["STORM_SPEED"].to_numpy(dtype=np.float64)))).astype(np.float32)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--max-minutes", type=float, default=6.5)
    parser.add_argument("--year-start", type=int, default=0)
    parser.add_argument("--year-end", type=int, default=9999)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    s2 = _load_mod("s2", f"{BASE}/scripts/02_fetch_era5.py")

    v2_pq = f"{BASE}/checkpoints/multimodal_v2_{args.basin}.parquet"
    df = pd.read_parquet(v2_pq)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])
    print(f"Loaded {v2_pq}: {df.shape}", flush=True)

    all_years = sorted(df["SEASON"].astype(int).unique())
    years = [y for y in all_years if args.year_start <= y <= args.year_end]
    yearly_dir = f"{BASE}/checkpoints/era5_physics_yearly"
    os.makedirs(yearly_dir, exist_ok=True)
    stopped_early = False

    if not args.merge_only:
        missing = [y for y in years if not os.path.exists(f"{yearly_dir}/era5_phys_{args.basin}_{y}.parquet")]
        if missing:
            clean_ns, valid_t_positions, lats, lons, wp_lat_idx, wp_lon_idx, _, max_ts, _ = s2.inspect_arco_metadata()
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
                        process_year(
                            pool, s2, clean_ns, valid_t_positions, lats, lons,
                            wp_lat_idx, wp_lon_idx, lvl_map, max_ts, yr, sub, args.basin,
                        )

    cached_files = [f"{yearly_dir}/era5_phys_{args.basin}_{y}.parquet" for y in all_years if os.path.exists(f"{yearly_dir}/era5_phys_{args.basin}_{y}.parquet")]
    if stopped_early or len(cached_files) < len(all_years):
        print(f"Shard progress: {len(cached_files)}/{len(all_years)} total years cached. Waiting for remaining years before merge.", flush=True)
        return

    yearly_frames = [pd.read_parquet(p) for p in cached_files]
    all_phys = pd.concat(yearly_frames, ignore_index=True).drop_duplicates(subset=["SID", "ISO_TIME"])
    print(f"Merging {len(all_phys)} ERA5 physics rows...", flush=True)
    merged = df.merge(all_phys, on=["SID", "ISO_TIME"], how="left")

    print("Computing shear-relative GridSat IR quadrants...", flush=True)
    merged = compute_shear_relative_gridsat(merged, args.basin)

    print("Merging GPU TemporalResNet18 v2 OOF features & ocean-speed coupling...", flush=True)
    merged = add_sat_v2_and_coupling(merged, args.basin)

    out_file = f"{BASE}/checkpoints/multimodal_v3_{args.basin}.parquet"
    tmp_out = f"{out_file}.tmp"
    merged.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, out_file)

    print(f"DONE! Saved {merged.shape} -> {out_file} in {time.time() - t_start:.1f}s", flush=True)
    for col in [
        "era5_vmpi_kt", "era5_pot_gap_kt", "era5_chi_m", "era5_vent_index", "era5_t_outflow_c",
        "era5_div_200", "era5_vor_850", "era5_shear_dir_deg",
        "irwin_dl_200km", "irwin_ul_200km", "irwin_up_minus_down_200km",
        "godas_tchp_speed_ratio", "sat_v2_cnn_logit", "sat_v2_cnn_logit_tend_6h",
    ]:
        nn = int(merged[col].notna().sum())
        print(f"  {col:26s}: valid={nn}/{len(merged)} ({100*nn/len(merged):.1f}%), mean={merged[col].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
