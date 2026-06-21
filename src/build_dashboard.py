"""
ParkPulse AI — Standalone Dashboard Builder
==============================================
Aggregates the analytics artifacts produced by data_preprocessing.py,
severity_scoring.py and predictive_model.py into dashboard/dashboard_data.json,
then injects that JSON into dashboard/dashboard_template.html to produce the
final, self-contained dashboard/ParkPulse_Dashboard.html (no server needed —
open it directly in a browser).

Run after the three pipeline scripts:
    python src/build_dashboard.py --outdir ../outputs --dashdir ../dashboard
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def build_data(outdir: Path) -> dict:
    df = pd.read_parquet(outdir / "violations_clean.parquet")

    daily = df.groupby("date").size().reset_index(name="count")
    daily["date"] = daily["date"].astype(str)

    hourly = df.groupby("hour").size().reindex(range(24), fill_value=0).reset_index()
    hourly.columns = ["hour", "count"]

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = df.groupby("weekday").size().reindex(order, fill_value=0).reset_index()
    weekday.columns = ["weekday", "count"]

    vt = df["vehicle_type"].value_counts().head(10).reset_index()
    vt.columns = ["vehicle_type", "count"]

    tags = df["violation_tags"].explode().value_counts().reset_index()
    tags.columns = ["violation_tag", "count"]

    hp = df.groupby(["grid_lat", "grid_lon"]).size().reset_index(name="weight")
    hp = hp[hp["weight"] >= 3]

    sev_station = pd.read_csv(outdir / "severity_by_station.csv")
    sev_junction = pd.read_csv(outdir / "severity_by_junction.csv")
    forecast = pd.read_csv(outdir / "next_day_forecast.csv")
    metrics = json.load(open(outdir / "model_metrics.json"))

    priority_counts = (
        sev_junction["priority"].value_counts()
        .reindex(["Critical", "High", "Medium", "Low"], fill_value=0)
        .to_dict()
    )

    return {
        "summary": {
            "total_violations": int(len(df)),
            "date_min": str(df["date"].min()),
            "date_max": str(df["date"].max()),
            "n_stations": int(df["police_station"].nunique()),
            "n_junctions": int(df[df["junction_name"] != "No Junction"]["junction_name"].nunique()),
            "peak_share_overall": round(float(df["is_peak_hour"].mean()) * 100, 1),
        },
        "daily": daily.to_dict(orient="records"),
        "hourly": hourly.to_dict(orient="records"),
        "weekday": weekday.to_dict(orient="records"),
        "vehicle_type": vt.to_dict(orient="records"),
        "violation_tags": tags.to_dict(orient="records"),
        "heatpoints": hp.round(5).values.tolist(),
        "severity_station": sev_station.head(20).to_dict(orient="records"),
        "severity_junction": sev_junction.head(20).to_dict(orient="records"),
        "priority_counts": priority_counts,
        "forecast": forecast.head(15).to_dict(orient="records"),
        "model_metrics": metrics,
        "map_center": [float(df["latitude"].mean()), float(df["longitude"].mean())],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--dashdir", default="dashboard")
    args = ap.parse_args()

    outdir, dashdir = Path(args.outdir), Path(args.dashdir)
    data = build_data(outdir)

    with open(dashdir / "dashboard_data.json", "w") as f:
        json.dump(data, f)

    template = (dashdir / "dashboard_template.html").read_text(encoding="utf-8")
    html = template.replace("__DATA_JSON__", json.dumps(data))
    (dashdir / "ParkPulse_Dashboard.html").write_text(html, encoding="utf-8")

    print(f"Wrote {dashdir / 'dashboard_data.json'} and {dashdir / 'ParkPulse_Dashboard.html'}")


if __name__ == "__main__":
    main()
