"""
ParkPulse AI — FastAPI Backend
=================================
Thin REST layer over the precomputed analytics artifacts, so the GIS
dashboard (or any other client — a mobile app for patrol officers, a
city-ops integration, etc.) can pull live JSON instead of static CSVs.

Run:
    uvicorn api.app:app --reload --port 8000

Endpoints:
    GET /health
    GET /hotspots/junctions?limit=20&priority=Critical
    GET /hotspots/stations?limit=20
    GET /forecast/next-day?limit=15
    GET /summary
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Query

OUT = Path(__file__).resolve().parent.parent / "outputs"

app = FastAPI(
    title="ParkPulse AI API",
    description="AI-driven parking-violation hotspot intelligence for targeted enforcement",
    version="1.0.0",
)


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/summary")
def summary():
    df = pd.read_parquet(OUT / "violations_clean.parquet")
    return {
        "total_violations": int(len(df)),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "stations": int(df["police_station"].nunique()),
        "junctions": int(df[df["junction_name"] != "No Junction"]["junction_name"].nunique()),
        "peak_hour_share_pct": round(float(df["is_peak_hour"].mean()) * 100, 1),
    }


@app.get("/hotspots/junctions")
def hotspot_junctions(limit: int = Query(20, ge=1, le=200), priority: Optional[str] = None):
    df = _load("severity_by_junction.csv")
    if priority:
        df = df[df["priority"].str.lower() == priority.lower()]
    return df.head(limit).to_dict(orient="records")


@app.get("/hotspots/stations")
def hotspot_stations(limit: int = Query(20, ge=1, le=200)):
    df = _load("severity_by_station.csv")
    return df.head(limit).to_dict(orient="records")


@app.get("/forecast/next-day")
def forecast_next_day(limit: int = Query(15, ge=1, le=100)):
    df = _load("next_day_forecast.csv")
    return df.head(limit).to_dict(orient="records")
