"""
ParkPulse AI — Congestion Severity Scoring Engine
===================================================
Turns raw violation point-data into a per-location Congestion Severity Score,
matching the formula in the problem brief:

    Severity Score = 0.4 * Violation Frequency
                    + 0.3 * Speed-Loss Index
                    + 0.2 * Queue-Length Proxy
                    + 0.1 * Peak-Hour Weight

IMPORTANT — methodology & honesty note
---------------------------------------
The source dataset is a police *enforcement log* (where/when a violation was
booked). It does NOT contain measured road speeds, lane geometry or live
queue lengths. Building those three terms therefore requires a transparent,
documented proxy rather than inventing numbers that look like real sensor
output:

  * Violation Frequency  -> directly measured (real): count of violations
                            per location, min-max scaled 0-100.
  * Speed-Loss Index     -> ESTIMATED. We model it as a function of how much
                            carriageway width the offending vehicles
                            physically occupy (vehicle-class width / lane
                            width, i.e. Road Occupancy Ratio) weighted by how
                            disruptive the violation type is (e.g. double
                            parking > simple no-parking). This follows the
                            standard traffic-engineering intuition that
                            speed degrades with effective lane-width loss
                            (Greenshields-style simplification), but it is a
                            *model*, not a sensor reading.
  * Queue-Length Proxy   -> ESTIMATED. We use the highest number of vehicles
                            booked *concurrently* (same location, same hour)
                            as a stand-in for queue build-up risk.
  * Peak-Hour Weight     -> directly measured (real): share of a location's
                            violations that fall in the 08-11h / 17-21h
                            commute windows.

Both estimated terms are clearly marked in the output columns
(`speed_loss_index_est`, `queue_proxy_est`) and the architecture doc explains
exactly where a live traffic-speed feed (e.g. TomTom/HERE/Google Roads API)
or a CV vehicle-tracking pipeline would slot in to replace the proxy with
measured data in a production deployment — see vehicle_detection.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def minmax_scale(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi - lo == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo) * 100


def score_locations(df: pd.DataFrame, group_col: str, min_violations: int = 5) -> pd.DataFrame:
    g = df.groupby(group_col)

    base = g.agg(
        violations=("id", "count"),
        avg_occupancy_ratio=("road_occupancy_ratio", "mean"),
        avg_violation_weight=("violation_weight", "mean"),
        peak_hour_share=("is_peak_hour", "mean"),
        distinct_days=("date", "nunique"),
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
    ).reset_index()

    base = base[base["violations"] >= min_violations].copy()

    # queue-length proxy: max concurrent violations booked in the same
    # (location, date, hour) bucket -> worst observed simultaneous obstruction
    concurrent = (
        df.groupby([group_col, "date", "hour"]).size().reset_index(name="concurrent")
    )
    max_concurrent = concurrent.groupby(group_col)["concurrent"].max().rename("max_concurrent")
    base = base.merge(max_concurrent, on=group_col, how="left")

    # persistence: how many of the observed days this location showed up at all
    total_days = df["date"].nunique()
    base["persistence_pct"] = (base["distinct_days"] / total_days * 100).round(1)

    # ---- the four formula terms, 0-100 scaled -------------------------
    base["violation_frequency_score"] = minmax_scale(base["violations"])
    base["speed_loss_index_est"] = minmax_scale(
        base["avg_occupancy_ratio"] * base["avg_violation_weight"]
    )
    base["queue_proxy_est"] = minmax_scale(base["max_concurrent"])
    base["peak_hour_weight_score"] = base["peak_hour_share"] * 100

    base["severity_score"] = (
        0.4 * base["violation_frequency_score"]
        + 0.3 * base["speed_loss_index_est"]
        + 0.2 * base["queue_proxy_est"]
        + 0.1 * base["peak_hour_weight_score"]
    ).round(1)

    def priority(score):
        if score > 80:
            return "Critical"
        elif score > 60:
            return "High"
        elif score > 40:
            return "Medium"
        return "Low"

    base["priority"] = base["severity_score"].apply(priority)
    return base.sort_values("severity_score", ascending=False).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../outputs/violations_clean.parquet")
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    outdir = Path(args.outdir)

    for group_col, fname, min_v, exclude in [
        ("grid_id", "severity_by_grid.csv", 5, None),
        ("police_station", "severity_by_station.csv", 20, None),
        ("junction_name", "severity_by_junction.csv", 10, "No Junction"),
    ]:
        scope = df if exclude is None else df[df[group_col] != exclude]
        scored = score_locations(scope, group_col, min_v)
        scored.to_csv(outdir / fname, index=False)
        print(f"\n=== {fname} (top 10) ===")
        cols = [group_col, "violations", "severity_score", "priority"]
        print(scored[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
