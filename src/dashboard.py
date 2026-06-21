"""
ParkPulse AI — Streamlit GIS Dashboard
=========================================
Interactive operational dashboard for traffic-enforcement teams: violation
heatmap, severity-ranked hotspots, trends, and the next-day enforcement
forecast. Reads the artifacts produced by data_preprocessing.py,
severity_scoring.py and predictive_model.py — run those first.

Run (from project root):
    python -m streamlit run src/dashboard.py
"""

from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

# Resolve outputs dir correctly whether run as src/dashboard.py or from root
_HERE = Path(__file__).resolve()
# If file is in src/, go up two levels to project root; else one level
if _HERE.parent.name == "src":
    ROOT = _HERE.parent.parent
else:
    ROOT = _HERE.parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="ParkPulse AI", layout="wide", page_icon="🚗")


@st.cache_data
def load_data():
    df = pd.read_parquet(OUT / "violations_clean.parquet")
    sev_station = pd.read_csv(OUT / "severity_by_station.csv")
    sev_junction = pd.read_csv(OUT / "severity_by_junction.csv")
    forecast = pd.read_csv(OUT / "next_day_forecast.csv")
    return df, sev_station, sev_junction, forecast


# Check if pipeline has been run
if not (OUT / "violations_clean.parquet").exists():
    st.error(
        f"Pipeline artifacts not found in {OUT}. "
        "Run `python run_pipeline.py` first, then restart this dashboard."
    )
    st.stop()

df, sev_station, sev_junction, forecast = load_data()

st.title("ParkPulse AI — Parking-Induced Congestion Intelligence")
st.caption("From illegal-parking detection to intelligent congestion prevention | Gridlock Hackathon 2.0")

# ---- sidebar filters --------------------------------------------------
st.sidebar.header("Filters")
stations = st.sidebar.multiselect("Police Station", sorted(df["police_station"].unique()))
peak_only = st.sidebar.checkbox("Peak hours only (08-11h, 17-21h)")
date_range = st.sidebar.date_input(
    "Date range", value=(df["date"].min(), df["date"].max())
)

f = df.copy()
if stations:
    f = f[f["police_station"].isin(stations)]
if peak_only:
    f = f[f["is_peak_hour"]]
if isinstance(date_range, tuple) and len(date_range) == 2:
    f = f[(f["date"] >= date_range[0]) & (f["date"] <= date_range[1])]

# ---- KPI row -----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Violations (filtered)", f"{len(f):,}")
c2.metric("Peak-hour share", f"{f['is_peak_hour'].mean()*100:.1f}%")
crit_high = sev_junction[sev_junction["priority"].isin(["Critical", "High"])].shape[0]
c3.metric("Critical/High zones", crit_high)
c4.metric("Stations covered", f["police_station"].nunique())

# ---- map + hotspot table ----------------------------------------------
left, right = st.columns([2, 1])
with left:
    st.subheader("Violation Density Heatmap")
    center_lat = float(f["latitude"].mean()) if len(f) > 0 else 12.9716
    center_lon = float(f["longitude"].mean()) if len(f) > 0 else 77.5946
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12, tiles="CartoDB dark_matter",
    )
    if len(f) > 0:
        sample = f[["latitude", "longitude"]].sample(min(15000, len(f)), random_state=1)
        HeatMap(sample.values.tolist(), radius=9, blur=12).add_to(m)
    color_map = {"Critical": "red", "High": "orange", "Medium": "yellow", "Low": "blue"}
    for _, row in sev_junction.head(20).iterrows():
        folium.CircleMarker(
            [row["lat"], row["lon"]], radius=7,
            color=color_map.get(row["priority"], "gray"), fill=True, fill_opacity=0.85,
            popup=f"{row['junction_name']} — {row['severity_score']} ({row['priority']})",
        ).add_to(m)
    st_folium(m, height=480, use_container_width=True)

with right:
    st.subheader("Top Priority Junctions")
    st.dataframe(
        sev_junction[["junction_name", "violations", "severity_score", "priority"]].head(15),
        hide_index=True, use_container_width=True,
    )

# ---- trends -------------------------------------------------------------
st.subheader("Trends")
t1, t2 = st.columns(2)
with t1:
    daily = f.groupby("date").size().reset_index(name="count")
    st.plotly_chart(px.line(daily, x="date", y="count", title="Daily violations"),
                     use_container_width=True)
with t2:
    hourly = f.groupby("hour").size().reset_index(name="count")
    st.plotly_chart(px.bar(hourly, x="hour", y="count", title="By hour of day"),
                     use_container_width=True)

# ---- Station severity table -------------------------------------------
st.subheader("Station Enforcement Priority")
st.dataframe(
    sev_station[["police_station", "violations", "severity_score", "priority"]].head(20),
    hide_index=True, use_container_width=True,
)

# ---- forecast -----------------------------------------------------------
st.subheader("Predicted Enforcement Priority — Next Day")
st.dataframe(forecast, hide_index=True, use_container_width=True)
st.plotly_chart(
    px.bar(forecast.head(15), x="police_station", y="predicted_violations_next_day",
           title="Forecast violation volume by station (next day)"),
    use_container_width=True,
)

st.divider()
st.caption(
    "Severity scoring blends measured violation frequency & peak-hour share with a "
    "modelled speed-loss / queue-length proxy (see severity_scoring.py for the documented "
    "methodology). Replace the proxy with a live traffic-speed feed for production use."
)
