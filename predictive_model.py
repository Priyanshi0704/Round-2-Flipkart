"""
ParkPulse AI — Predictive Analytics Module
=============================================
Forecasts next-day illegal-parking violation volume for each police-station
zone using historical patterns (day-of-week, recency, rolling trend).

This is trained and evaluated on REAL historical violation counts derived
from the enforcement dataset (no synthetic labels). Weather / event-calendar
features described in the brief are left as documented extension points
(`add_external_features()`) since no such feed was supplied with the
dataset — wiring in a weather API or a festival/event calendar is a drop-in
addition to the feature matrix built here, not a redesign.

Run:
    python src/predictive_model.py --input ../outputs/violations_clean.parquet --outdir ../outputs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb


def build_daily_panel(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (police_station, date) with the count of violations that day."""
    panel = (
        df.groupby(["police_station", "date"])
        .size()
        .rename("violation_count")
        .reset_index()
    )
    panel["date"] = pd.to_datetime(panel["date"])

    # fill in zero-violation days so lag/rolling features aren't biased
    full = []
    for station, g in panel.groupby("police_station"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        s = g.set_index("date")["violation_count"].reindex(idx, fill_value=0)
        out = pd.DataFrame({"date": idx, "violation_count": s.values})
        out["police_station"] = station
        full.append(out)
    panel = pd.concat(full, ignore_index=True)
    return panel


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["police_station", "date"]).copy()
    panel["dow"] = panel["date"].dt.dayofweek
    panel["is_weekend"] = panel["dow"].isin([5, 6]).astype(int)
    panel["day_of_month"] = panel["date"].dt.day
    panel["month"] = panel["date"].dt.month

    g = panel.groupby("police_station")["violation_count"]
    panel["lag_1"] = g.shift(1)
    panel["lag_7"] = g.shift(7)
    panel["roll_mean_7"] = g.shift(1).rolling(7).mean().reset_index(drop=True)
    panel["roll_mean_14"] = g.shift(1).rolling(14).mean().reset_index(drop=True)
    panel["station_avg"] = panel.groupby("police_station")["violation_count"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    panel["station_id"] = panel["police_station"].astype("category").cat.codes
    return panel.dropna()


def add_external_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Extension point. Plug in real feeds when available, e.g.:

        weather = fetch_weather_api(panel['date'])
        panel = panel.merge(weather[['date','rain_mm','temp_c']], on='date')

        events = load_event_calendar()   # festivals, big matches, road closures
        panel['is_event_day'] = panel['date'].isin(events).astype(int)

    Left as a no-op here because no such feed ships with the provided
    dataset — the modelling pipeline already accepts extra numeric columns
    with zero changes to train_and_evaluate().
    """
    return panel


FEATURES = [
    "dow", "is_weekend", "day_of_month", "month",
    "lag_1", "lag_7", "roll_mean_7", "roll_mean_14", "station_avg", "station_id",
]
TARGET = "violation_count"


def train_and_evaluate(panel: pd.DataFrame, outdir: Path):
    panel = panel.sort_values("date")
    split_date = panel["date"].quantile(0.8, interpolation="nearest")
    train = panel[panel["date"] <= split_date]
    test = panel[panel["date"] > split_date]

    print(f"Train rows: {len(train)} | Test rows: {len(test)} | split @ {split_date.date()}")

    results = {}
    models = {
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42
        ),
    }

    preds_for_export = test[["police_station", "date", TARGET]].copy()

    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])
        pred = np.clip(pred, 0, None)
        mae = mean_absolute_error(test[TARGET], pred)
        rmse = mean_squared_error(test[TARGET], pred) ** 0.5
        r2 = r2_score(test[TARGET], pred)
        results[name] = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 3)}
        preds_for_export[f"pred_{name}"] = pred.round(1)
        print(f"{name:>12}: MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.3f}")

        if name == "XGBoost":
            importance = dict(zip(FEATURES, model.feature_importances_.round(3).tolist()))

    preds_for_export.to_csv(outdir / "predictions_test_set.csv", index=False)

    # next-day forecast per station using the most recent feature row available
    latest = panel.sort_values("date").groupby("police_station").tail(1)
    best_model = models["XGBoost"]
    next_day_pred = best_model.predict(latest[FEATURES])
    forecast = latest[["police_station", "date"]].copy()
    forecast["forecast_date"] = forecast["date"] + pd.Timedelta(days=1)
    forecast["predicted_violations_next_day"] = np.clip(next_day_pred, 0, None).round(1)
    forecast = forecast.sort_values("predicted_violations_next_day", ascending=False)
    forecast.drop(columns="date").to_csv(outdir / "next_day_forecast.csv", index=False)

    metrics = {"metrics": results, "feature_importance_xgboost": importance,
               "train_days": int(train["date"].nunique()), "test_days": int(test["date"].nunique())}
    with open(outdir / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nTop 10 predicted enforcement priority (next day):")
    print(forecast.drop(columns="date").head(10).to_string(index=False))
    return metrics, forecast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../outputs/violations_clean.parquet")
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    df = pd.read_parquet(args.input)

    panel = build_daily_panel(df)
    panel = add_features(panel)
    panel = add_external_features(panel)

    train_and_evaluate(panel, outdir)


if __name__ == "__main__":
    main()
