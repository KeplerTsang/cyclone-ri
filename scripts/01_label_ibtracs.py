import argparse
import os
import numpy as np
import pandas as pd

BASE = os.environ.get("CYCLONE_RI_BASE") or (
    "/content/drive/MyDrive/cyclone-ri"
    if os.path.exists("/content/drive/MyDrive/cyclone-ri")
    else os.path.expanduser("~/cyclone-ri")
)
IBTRACS_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-"
    "stewardship-ibtracs/v04r01/access/csv/ibtracs.since1980.list.v04r01.csv"
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basin", default="WP", help="Ocean basin: WP, NA, EP, NI, SI, SP")
    parser.add_argument("--smoke-test", action="store_true", help="Run on 20 storms only")
    args = parser.parse_args()

    os.makedirs(f"{BASE}/data", exist_ok=True)
    os.makedirs(f"{BASE}/checkpoints", exist_ok=True)

    raw_csv = f"{BASE}/data/ibtracs.since1980.list.v04r01.csv"
    read_csv_kwargs = dict(low_memory=False, keep_default_na=False, na_values=["", " "])
    if not os.path.exists(raw_csv):
        print("Downloading IBTrACS since1980 CSV...")
        df = pd.read_csv(IBTRACS_URL, skiprows=[1], **read_csv_kwargs)
        tmp_csv = f"{raw_csv}.tmp"
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, raw_csv)
    else:
        print(f"Loading cached {raw_csv}...")
        df = pd.read_csv(raw_csv, **read_csv_kwargs)

    df = df[df["BASIN"] == args.basin].copy()
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df = df[(df["ISO_TIME"].dt.minute == 0) & (df["ISO_TIME"].dt.hour % 6 == 0)]

    for col in ["SEASON", "LAT", "LON", "USA_WIND", "USA_PRES", "STORM_SPEED", "STORM_DIR", "DIST2LAND"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["SID", "SEASON", "ISO_TIME", "LAT", "LON", "USA_WIND"])
    df["SEASON"] = df["SEASON"].astype(int)
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    g = df.groupby("SID")
    df["wind_plus_24h"] = g["USA_WIND"].shift(-4)
    df["time_plus_24h"] = g["ISO_TIME"].shift(-4)
    df["dv_past_6h"] = g["USA_WIND"].diff(1).fillna(0.0)
    df["dv_past_12h"] = g["USA_WIND"].diff(2).fillna(0.0)
    df = df[(df["time_plus_24h"] - df["ISO_TIME"]) == pd.Timedelta(hours=24)].copy()

    df["dv_24h"] = df["wind_plus_24h"] - df["USA_WIND"]
    df["ri_24h"] = (df["dv_24h"] >= 30.0).astype(int)
    df["month"] = df["ISO_TIME"].dt.month
    df["abs_lat"] = df["LAT"].abs()

    if args.smoke_test:
        seasons = sorted(df["SEASON"].unique())[-5:]
        sample_sids = []
        for s in seasons:
            sids = df.loc[df["SEASON"] == s, "SID"].unique()
            k = min(4, len(sids))
            idx = np.linspace(0, len(sids) - 1, k, dtype=int)
            sample_sids.extend(sids[idx])
        df = df[df["SID"].isin(sample_sids)].copy()

    out_path = f"{BASE}/checkpoints/labeled_{args.basin}{'_smoke' if args.smoke_test else ''}.parquet"
    df.to_parquet(out_path, index=False)

    ri_rate = df["ri_24h"].mean() * 100
    print(f"Saved {len(df)} rows across {df['SID'].nunique()} storms -> {out_path}")
    print(f"Seasons: {df['SEASON'].min()}-{df['SEASON'].max()} ({df['SEASON'].nunique()} unique)")
    print(f"RI positive rate: {ri_rate:.2f}% ({df['ri_24h'].sum()} positive events)")

if __name__ == "__main__":
    main()
