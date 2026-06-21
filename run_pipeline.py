"""
ParkPulse AI — Master Pipeline Runner
=======================================
Run this from the project root to execute the full ML pipeline:

    python run_pipeline.py

This will:
1. Clean + feature-engineer the sample CSV into violations_clean.parquet
2. Score every junction / station / grid cell for enforcement priority
3. Train & evaluate XGBoost / RandomForest forecasting models
4. Rebuild the standalone HTML dashboard with fresh data

All outputs are written to ./outputs/
The final dashboard is at ./dashboard/ParkPulse_Dashboard.html
"""

import sys
import json
import time
from pathlib import Path

# Ensure src/ is on the path regardless of CWD
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))

OUTDIR = ROOT / "outputs"
OUTDIR.mkdir(parents=True, exist_ok=True)
DASHDIR = ROOT / "dashboard"
DASHDIR.mkdir(parents=True, exist_ok=True)
DATA_CSV = ROOT / "data" / "sample_violations_1000rows.csv"


def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def run_preprocessing():
    step("STEP 1 — Data Preprocessing")
    from data_preprocessing import load_and_clean
    import pandas as pd

    print(f"Loading {DATA_CSV} ...")
    df = load_and_clean(str(DATA_CSV))
    print(f"Clean shape: {df.shape}")

    out_path = OUTDIR / "violations_clean.parquet"
    df.to_parquet(out_path)
    print(f"Saved → {out_path}")

    # quick station aggregates
    by_station = (
        df.groupby("police_station")
        .agg(violations=("id", "count"), peak_share=("is_peak_hour", "mean"))
        .sort_values("violations", ascending=False)
    )
    by_station.to_csv(OUTDIR / "violations_by_station.csv")
    print(f"Top 5 stations:\n{by_station.head().to_string()}")
    return df


def run_severity_scoring(df):
    step("STEP 2 — Severity Scoring")
    from severity_scoring import score_locations

    for group_col, fname, min_v, exclude in [
        ("grid_id", "severity_by_grid.csv", 2, None),
        ("police_station", "severity_by_station.csv", 5, None),
        ("junction_name", "severity_by_junction.csv", 5, "No Junction"),
    ]:
        scope = df if exclude is None else df[df[group_col] != exclude]
        scored = score_locations(scope, group_col, min_v)
        scored.to_csv(OUTDIR / fname, index=False)
        print(f"\n=== {fname} (top 10) ===")
        cols = [group_col, "violations", "severity_score", "priority"]
        print(scored[cols].head(10).to_string(index=False))


def run_predictive_model():
    step("STEP 3 — Predictive Modelling (XGBoost + RandomForest)")
    import pandas as pd
    from predictive_model import build_daily_panel, add_features, add_external_features, train_and_evaluate

    df = pd.read_parquet(OUTDIR / "violations_clean.parquet")
    panel = build_daily_panel(df)
    panel = add_features(panel)
    panel = add_external_features(panel)
    metrics, forecast = train_and_evaluate(panel, OUTDIR)
    return metrics


def run_build_dashboard():
    step("STEP 4 — Building Standalone HTML Dashboard")
    import pandas as pd
    from build_dashboard import build_data

    data = build_data(OUTDIR)

    json_path = DASHDIR / "dashboard_data.json"
    with open(json_path, "w") as f:
        json.dump(data, f, default=str)
    print(f"Wrote → {json_path}")

    template_path = DASHDIR / "dashboard_template.html"
    if not template_path.exists():
        # fallback: copy from root if it was not placed in dashboard/
        root_template = ROOT / "dashboard_template.html"
        if root_template.exists():
            import shutil
            shutil.copy(root_template, template_path)

    if template_path.exists():
        template = template_path.read_text(encoding="utf-8")
        html = template.replace("__DATA_JSON__", json.dumps(data, default=str))
        out_html = DASHDIR / "ParkPulse_Dashboard.html"
        out_html.write_text(html, encoding="utf-8")
        print(f"Wrote → {out_html}")
    else:
        print("WARNING: dashboard_template.html not found — skipping HTML rebuild")


def main():
    t0 = time.time()
    print("\nParkPulse AI -- Full Pipeline")
    print(f"   Root : {ROOT}")
    print(f"   Data : {DATA_CSV}")
    print(f"   Out  : {OUTDIR}")

    if not DATA_CSV.exists():
        # Also check root directory
        root_csv = ROOT / "sample_violations_1000rows.csv"
        if root_csv.exists():
            import shutil
            shutil.copy(root_csv, DATA_CSV)
            print(f"Copied CSV to data/ folder")
        else:
            print(f"ERROR: Could not find input CSV at {DATA_CSV}")
            sys.exit(1)

    df = run_preprocessing()
    run_severity_scoring(df)
    run_predictive_model()
    run_build_dashboard()

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  [DONE] Pipeline complete in {elapsed:.1f}s")
    print(f"{'='*60}")
    print(f"\nOutputs:")
    for f in sorted(OUTDIR.iterdir()):
        size = f.stat().st_size
        print(f"  {f.name:45s} {size:>10,} bytes")
    print(f"\nDashboard:")
    dash_html = DASHDIR / "ParkPulse_Dashboard.html"
    if dash_html.exists():
        print(f"  [OK] Open in browser: {dash_html}")
    print(f"\nRun commands:")
    print(f"  Dashboard   : python -m streamlit run src/dashboard.py")
    print(f"  API backend : uvicorn api.app:app --reload --port 8000")
    print(f"  Standalone  : open dashboard/ParkPulse_Dashboard.html in browser")


if __name__ == "__main__":
    main()
