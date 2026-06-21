"""
ParkPulse AI — Data Preprocessing Module
==========================================
Cleans and feature-engineers the raw police parking-violation export so that
every downstream module (severity scoring, hotspot analysis, predictive
modelling, dashboard) consumes one consistent, typed dataframe.

Input  : raw enforcement CSV exported from the police violation system
Output : violations_clean.parquet  (+ a few aggregate CSVs in /outputs)

Run:
    python src/data_preprocessing.py --input <path_to_csv> --outdir ../outputs
"""

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Domain reference tables
# --------------------------------------------------------------------------

# Typical vehicle widths (metres) — IRC:106 / MoRTH vehicle dimension norms,
# used later by the severity-scoring module to estimate effective road-width
# loss when we don't have a CCTV-measured footprint for a specific vehicle.
VEHICLE_WIDTH_M = {
    "CAR": 1.75, "VAN": 1.85, "JEEP": 1.80, "TANKER": 2.50, "LGV": 2.20,
    "HGV": 2.50, "LORRY/GOODS VEHICLE": 2.50, "MINI LORRY": 2.20,
    "GOODS AUTO": 1.50, "PASSENGER AUTO": 1.40, "MAXI-CAB": 1.90,
    "TEMPO": 1.80, "TRACTOR": 2.00, "BUS (BMTC/KSRTC)": 2.60,
    "PRIVATE BUS": 2.60, "TOURIST BUS": 2.60, "FACTORY BUS": 2.60,
    "SCHOOL VEHICLE": 2.60, "SCOOTER": 0.70, "MOTOR CYCLE": 0.70,
    "MOPED": 0.65, "OTHERS": 1.80,
}
DEFAULT_LANE_WIDTH_M = 3.0          # typical urban Indian carriageway lane
PEAK_HOURS = set(range(8, 11)) | set(range(17, 21))   # 08-11h & 17-21h IST

VIOLATION_SEVERITY_WEIGHT = {
    # relative mobility impact of each violation tag (engineering judgement,
    # 1 = minor, 3 = severe flow blocker) — used as a multiplier, not a guess
    # at ground truth speed; documented assumption, easy to recalibrate.
    "DOUBLE PARKING": 3, "PARKING IN A MAIN ROAD": 3,
    "PARKING NEAR ROAD CROSSING": 3, "PARKING OPPOSITE TO ANOTHER PARKED VEHICLE": 3,
    "PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC": 2, "WRONG PARKING": 2,
    "NO PARKING": 1, "DEFECTIVE NUMBER PLATE": 1,
}


def _safe_list(raw):
    """violation_type / offence_code columns are stringified JSON-ish lists."""
    if pd.isna(raw):
        return []
    try:
        return json.loads(raw)
    except Exception:
        try:
            return ast.literal_eval(raw)
        except Exception:
            return [s.strip(' "[]') for s in str(raw).split(",") if s.strip(' "[]')]


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # ---- parse multi-label fields -------------------------------------
    df["violation_tags"] = df["violation_type"].apply(_safe_list)
    df["offence_codes"] = df["offence_code"].apply(_safe_list)
    df["n_violation_tags"] = df["violation_tags"].apply(len)

    # ---- timestamps: stored UTC -> convert to IST for behavioural analysis
    df["created_datetime"] = pd.to_datetime(df["created_datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["created_datetime", "latitude", "longitude"])
    df["created_ist"] = df["created_datetime"].dt.tz_convert("Asia/Kolkata")
    df["date"] = df["created_ist"].dt.date
    df["hour"] = df["created_ist"].dt.hour
    df["weekday"] = df["created_ist"].dt.day_name()
    df["weekday_num"] = df["created_ist"].dt.dayofweek
    df["month"] = df["created_ist"].dt.month_name()
    df["is_weekend"] = df["weekday_num"].isin([5, 6])
    df["is_peak_hour"] = df["hour"].isin(PEAK_HOURS)

    # ---- spatial grid: ~500m cells for hotspot aggregation, independent
    # of the (sometimes sparsely populated) junction_name field
    df["grid_lat"] = (df["latitude"] / 0.0045).round() * 0.0045
    df["grid_lon"] = (df["longitude"] / 0.0045).round() * 0.0045
    df["grid_id"] = (
        df["grid_lat"].round(4).astype(str) + "_" + df["grid_lon"].round(4).astype(str)
    )

    # ---- vehicle footprint width (m) for road-occupancy estimation
    df["vehicle_width_m"] = df["vehicle_type"].map(VEHICLE_WIDTH_M).fillna(1.8)
    df["road_occupancy_ratio"] = (df["vehicle_width_m"] / DEFAULT_LANE_WIDTH_M).clip(upper=1.0)

    # ---- violation severity weight (max tag weight per record)
    def tag_weight(tags):
        if not tags:
            return 1
        return max(VIOLATION_SEVERITY_WEIGHT.get(t, 1) for t in tags)

    df["violation_weight"] = df["violation_tags"].apply(tag_weight)

    # ---- tidy categorical text
    df["police_station"] = df["police_station"].fillna("Unknown")
    df["junction_name"] = df["junction_name"].fillna("No Junction")
    df["has_named_junction"] = df["junction_name"] != "No Junction"

    keep_cols = [
        "id", "latitude", "longitude", "location", "vehicle_type",
        "violation_tags", "n_violation_tags", "violation_weight",
        "offence_codes", "police_station", "junction_name", "has_named_junction",
        "created_ist", "date", "hour", "weekday", "weekday_num", "month",
        "is_weekend", "is_peak_hour", "grid_id", "grid_lat", "grid_lon",
        "vehicle_width_m", "road_occupancy_ratio", "validation_status",
    ]
    return df[keep_cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.input} ...")
    df = load_and_clean(args.input)
    print(f"Clean shape: {df.shape}")

    df.to_parquet(outdir / "violations_clean.parquet")
    print(f"Saved {outdir / 'violations_clean.parquet'}")

    # quick top-line aggregates useful to multiple downstream modules
    by_station = (
        df.groupby("police_station")
        .agg(violations=("id", "count"), peak_share=("is_peak_hour", "mean"))
        .sort_values("violations", ascending=False)
    )
    by_station.to_csv(outdir / "violations_by_station.csv")
    print(by_station.head(10))


if __name__ == "__main__":
    main()
