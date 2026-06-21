"""
ParkPulse AI — FastAPI Backend
=================================
Thin REST layer over the precomputed analytics artifacts, so the GIS
dashboard (or any other client — a mobile app for patrol officers, a
city-ops integration, etc.) can pull live JSON instead of static CSVs.

Run (from project root):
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
from fastapi.middleware.cors import CORSMiddleware

# Resolve outputs dir relative to project root (two levels up from api/app.py)
OUT = Path(__file__).resolve().parent.parent / "outputs"

app = FastAPI(
    title="ParkPulse AI API",
    description="AI-driven parking-violation hotspot intelligence for targeted enforcement",
    version="1.0.0",
)

# Allow CORS for the standalone HTML dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load(name: str) -> pd.DataFrame:
    path = OUT / name
    if not path.exists():
        raise FileNotFoundError(f"Output artifact not found: {path}. Run the ML pipeline first.")
    return pd.read_csv(path)


@app.get("/health")
def health():
    artifacts = ["violations_clean.parquet", "severity_by_junction.csv",
                 "severity_by_station.csv", "next_day_forecast.csv", "model_metrics.json"]
    status = {a: (OUT / a).exists() for a in artifacts}
    return {"status": "ok", "artifacts": status}


@app.get("/summary")
def summary():
    parquet_path = OUT / "violations_clean.parquet"
    if not parquet_path.exists():
        return {"error": "violations_clean.parquet not found. Run data_preprocessing.py first."}
    df = pd.read_parquet(parquet_path)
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
