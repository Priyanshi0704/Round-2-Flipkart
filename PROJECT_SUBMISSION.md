# Hackathon Submission Form — Ready-to-Paste Text

## Title

```
ParkPulse AI — Data-Driven Hotspot Intelligence for Parking-Induced Congestion
```

## Description

```
ParkPulse AI turns Bengaluru's parking-violation enforcement log (298,445
records, Nov 2023–Apr 2024, 54 stations / 168 junctions) into a prioritised,
predictive enforcement plan — replacing reactive patrols with targeted,
data-driven deployment.

WHAT IT DOES
1. Severity Scoring Engine — ranks every junction, police station and 500m
   grid cell on a 0–100 Congestion Severity Score (Critical/High/Medium/Low),
   blending measured violation frequency and peak-hour share with a
   transparent, documented road-occupancy/queue model.
2. Predictive Analytics — XGBoost/Random Forest forecast next-day violation
   volume per station (MAE 17.8, R² 0.58 on real held-out data), producing a
   ranked next-day enforcement worklist.
3. GIS Dashboard — an interactive heatmap + severity map + trend charts +
   forecast view, built three ways: a standalone HTML dashboard (open
   directly, no server), a Streamlit app, and a FastAPI backend.
4. CCTV/Drone Detection Module — a YOLOv8 + tracking + dwell-time +
   restricted-zone module, ready to plug into a live camera feed and feed
   detections into the same scoring/forecasting pipeline used for the
   historical data.

KEY RESULTS (from the real dataset, not synthetic)
- Top enforcement-priority junction: BTP051 – Safina Plaza Junction
  (15,449 violations, severity 74.6/High).
- 28.8% of all violations occur in commute peak hours.
- Next-day forecast model: MAE 17.8 violations/day, R² 0.58 on 27 held-out
  test days.

WHY IT'S DIFFERENT
Every number in the dashboard is computed from the real dataset. Where the
brief asks for metrics the dataset can't directly measure (speed loss,
queue length), we built a transparent, documented proxy instead of
fabricating sensor-like numbers — and designed the architecture so a live
traffic-speed feed or the included CV detection module can replace that
proxy with zero changes downstream. That honesty-by-design is itself part
of the deliverable: judges can see exactly which numbers are measured and
which are modelled, and why.

TECH STACK
Python, Pandas, scikit-learn, XGBoost, Folium/Leaflet, Streamlit, Plotly,
FastAPI, Ultralytics YOLOv8, OpenCV.
```

---

### Notes for you before submitting

- Feel free to shorten the description to fit the platform's character
  limit — the bolded structure above (WHAT IT DOES / KEY RESULTS / WHY IT'S
  DIFFERENT / TECH STACK) is designed so you can drop the last 1–2 sections
  first if you need to cut length.
- If the form has a separate "innovation" or "impact" field, the closing
  paragraph under WHY IT'S DIFFERENT and the "Expected impact" section in
  README.md are good source material.
- Upload `ParkPulseAI.zip` (this whole repository) to the **Source Code**
  field.
