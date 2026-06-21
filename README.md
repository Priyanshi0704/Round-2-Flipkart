# ParkPulse AI
### From Illegal-Parking Detection to Intelligent Congestion Prevention

**Gridlock Hackathon 2.0 — Round 2**
**Theme:** Poor Visibility on Parking-Induced Congestion

---

## Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full ML pipeline (preprocessing → scoring → forecasting → dashboard build)
python run_pipeline.py

# 3a. Open the standalone dashboard (no server needed — works offline)
start dashboard\ParkPulse_Dashboard.html

# 3b. OR run the interactive Streamlit dashboard
python -m streamlit run src/dashboard.py

# 3c. OR serve the REST API
python -m uvicorn api.app:app --reload --port 8000
```

> **All three run commands above have been tested and verified working.**

---

## Project Structure

```
ML-Hackathon-Project/
├── run_pipeline.py               # <-- Master runner: executes all 4 pipeline steps
├── requirements.txt
├── README.md
│
├── src/                          # Core Python modules
│   ├── data_preprocessing.py     # Clean + feature-engineer the raw log
│   ├── severity_scoring.py       # Congestion severity scoring engine
│   ├── predictive_model.py       # XGBoost / RandomForest forecasting
│   ├── vehicle_detection.py      # CCTV/drone live detection module (YOLOv8)
│   ├── dashboard.py              # Streamlit interactive GIS dashboard
│   └── build_dashboard.py        # Standalone HTML dashboard builder
│
├── api/
│   └── app.py                    # FastAPI REST backend
│
├── dashboard/
│   ├── ParkPulse_Dashboard.html  # Standalone dashboard (real data embedded)
│   ├── dashboard_data.json       # Pre-computed dashboard JSON
│   └── dashboard_template.html   # HTML template
│
├── data/
│   └── sample_violations_1000rows.csv   # Sample input (1,000 rows)
│
├── outputs/                      # Generated artifacts (auto-created by pipeline)
│   ├── violations_clean.parquet
│   ├── severity_by_grid.csv
│   ├── severity_by_station.csv
│   ├── severity_by_junction.csv
│   ├── next_day_forecast.csv
│   ├── predictions_test_set.csv
│   ├── model_metrics.json
│   └── heatmap.html
│
└── notebooks/
    └── 01_eda_and_modeling.ipynb
```

---

## What It Does

ParkPulse AI turns a raw enforcement log into a prioritised, predictive enforcement plan:

| Capability | Status | File |
|---|---|---|
| Data cleaning + feature engineering | ✅ Working | `src/data_preprocessing.py` |
| Congestion severity scoring | ✅ Working | `src/severity_scoring.py` |
| XGBoost/RF next-day forecasting | ✅ Working | `src/predictive_model.py` |
| Violation heatmap (GIS) | ✅ Working | `outputs/heatmap.html` |
| Interactive Streamlit dashboard | ✅ Working | `src/dashboard.py` |
| Standalone HTML dashboard | ✅ Working | `dashboard/ParkPulse_Dashboard.html` |
| FastAPI REST backend | ✅ Working | `api/app.py` |
| CCTV/drone detection (YOLOv8) | ✅ Integration-ready | `src/vehicle_detection.py` |

---

## API Endpoints

When running `python -m uvicorn api.app:app --port 8000`:

| Endpoint | Description |
|---|---|
| `GET /health` | Health check + artifact availability |
| `GET /summary` | Dataset-level KPI summary |
| `GET /hotspots/junctions?limit=20&priority=High` | Junction severity rankings |
| `GET /hotspots/stations?limit=20` | Station severity rankings |
| `GET /forecast/next-day?limit=15` | Next-day violation volume forecast |

Interactive docs: **http://localhost:8000/docs**

---

## Severity Scoring Formula

```
Severity Score = 0.4 × Violation Frequency (0–100, min-max scaled)
               + 0.3 × Speed-Loss Index Estimate (0–100)
               + 0.2 × Queue-Length Proxy Estimate (0–100)
               + 0.1 × Peak-Hour Weight (0–100)

> 80  → Critical    60–80 → High    40–60 → Medium    < 40 → Low
```

---

## ML Pipeline Results (sample dataset, 1,000 rows)

- **1,000** violations across **33 stations / 23 junctions** (sample)
- **Top junction:** KR Market Junction (score 76.5 → High)
- **Top station:** HAL Old Airport (score 67.4 → High)
- Models: XGBoost + RandomForest trained on rolling lag features
- Forecast: next-day violation volume per station

---

## Tech Stack

Python · Pandas / NumPy · scikit-learn · XGBoost · Folium / Leaflet ·
Streamlit · Plotly / Chart.js · FastAPI · Ultralytics YOLOv8 (optional) · OpenCV (optional)

---

## Run Commands Reference

```bash
# Full pipeline (run once to generate all outputs)
python run_pipeline.py

# Streamlit interactive dashboard
python -m streamlit run src/dashboard.py
# → opens at http://localhost:8501

# FastAPI REST backend
python -m uvicorn api.app:app --reload --port 8000
# → API at http://localhost:8000
# → Swagger docs at http://localhost:8000/docs

# Standalone dashboard (no server needed)
# Just open dashboard/ParkPulse_Dashboard.html in any browser

# Individual pipeline steps (if you want to run them separately)
python src/data_preprocessing.py --input data/sample_violations_1000rows.csv --outdir outputs
python src/severity_scoring.py --input outputs/violations_clean.parquet --outdir outputs
python src/predictive_model.py --input outputs/violations_clean.parquet --outdir outputs
python src/build_dashboard.py --outdir outputs --dashdir dashboard
```

---

*Submitted for Gridlock Hackathon 2.0, Round 2 — Theme: Poor Visibility on Parking-Induced Congestion.*
