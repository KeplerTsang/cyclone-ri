import os
import time
import numpy as np
import pandas as pd

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)

FILES = {
    "WP": f"{BASE}/data/ships/lsdiagw_1990_2021_5day.txt",
    "NA": f"{BASE}/data/ships/lsdiaga_1982_2025_sat_ts_7day.txt",
    "EP": f"{BASE}/data/ships/lsdiage_1982_2025_sat_ts_7day.txt",
}

T0_VARS = [
    "VMAX", "MSLP", "LAT", "LON", "CSST", "RSST", "CD20", "CD26", "COHC",
    "PHCN", "RD26", "RHCN", "DTL", "VMPI", "SHRD", "SHDC", "RHLO", "RHMD",
    "RHHI", "D200", "Z850", "EPOS",
]


def _parse_slot(line: str, start: int) -> float:
    if len(line) < start + 5:
        return np.nan
    s = line[start:start + 5].strip()
    if not s:
        return np.nan
    try:
        v = float(s)
        return np.nan if abs(v - 9999.0) < 0.5 or abs(v + 9999.0) < 0.5 else v
    except ValueError:
        return np.nan


def parse_ships_file(path: str, basin: str) -> pd.DataFrame:
    t0 = time.time()
    rows = []
    cur = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if len(line) < 20:
                continue
            toks = line.split()
            if not toks:
                continue
            tag = toks[-1]
            # Some lines like RSST have a trailing integer code after the var name
            if tag == "HEAD":
                if cur is not None:
                    rows.append(cur)
                # Format: NAME YYMMDD HH VMAX LAT LON MSLP ATCF_ID ... HEAD
                yymmdd = toks[1]
                hh = toks[2]
                atcf = toks[-2]
                yy = int(yymmdd[:2])
                yyyy = 1900 + yy if yy >= 70 else 2000 + yy
                iso = pd.Timestamp(f"{yyyy:04d}-{yymmdd[2:4]}-{yymmdd[4:6]} {int(hh):02d}:00:00")
                cur = {"USA_ATCF_ID": atcf, "ISO_TIME": iso}
                continue
            if cur is None:
                continue
            if tag == "LAST":
                rows.append(cur)
                cur = None
                continue

            var_name = tag
            if tag.lstrip("-").isdigit() and len(toks) >= 2:
                var_name = toks[-2]

            if var_name == "VMAX":
                v_m12 = _parse_slot(line, 0)
                v_m6 = _parse_slot(line, 5)
                v_0 = _parse_slot(line, 10)
                cur["ships_VMAX"] = v_0
                cur["ships_DELV_m12"] = (v_0 - v_m12) if (np.isfinite(v_0) and np.isfinite(v_m12)) else np.nan
                cur["ships_DELV_m6"] = (v_0 - v_m6) if (np.isfinite(v_0) and np.isfinite(v_m6)) else np.nan
            elif var_name in T0_VARS:
                cur[f"ships_{var_name}"] = _parse_slot(line, 10)
            elif var_name == "IR00":
                cur["ships_IR00_tb_mean"] = _parse_slot(line, 15)
                cur["ships_IR00_tb_std"] = _parse_slot(line, 20)
                cur["ships_IR00_tb_mean_outer"] = _parse_slot(line, 25)
                cur["ships_IR00_pct_m20"] = _parse_slot(line, 40)
                cur["ships_IR00_pct_m30"] = _parse_slot(line, 45)
                cur["ships_IR00_pct_m40"] = _parse_slot(line, 50)
                cur["ships_IR00_pct_m50"] = _parse_slot(line, 55)
                cur["ships_IR00_pct_m60"] = _parse_slot(line, 60)
                cur["ships_IR00_tb_min"] = _parse_slot(line, 70)

    if cur is not None:
        rows.append(cur)
    df = pd.DataFrame(rows)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"]).astype("datetime64[ns]")
    # Compute causal VMPI - VMAX disequilibrium
    if "ships_VMPI" in df.columns and "ships_VMAX" in df.columns:
        df["ships_POT_GAP"] = df["ships_VMPI"] - df["ships_VMAX"]
    df = df.drop_duplicates(subset=["USA_ATCF_ID", "ISO_TIME"]).reset_index(drop=True)
    out_pq = f"{BASE}/checkpoints/ships_clean_{basin}.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"[{basin}] Parsed {len(df):,} rows ({df['ISO_TIME'].dt.year.min()}–{df['ISO_TIME'].dt.year.max()}, {df.shape[1]} cols) in {time.time()-t0:.1f}s -> {out_pq}", flush=True)
    return df


def main():
    for b, fp in FILES.items():
        if os.path.exists(fp):
            parse_ships_file(fp, b)


if __name__ == "__main__":
    main()
