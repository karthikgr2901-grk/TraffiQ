# TraffiQ — Review 3 Live System Demonstration Guide

## 1. Startup Command (Windows PowerShell)
```powershell
cd "D:\TraffiQ 1"
python run.py
```
Open `http://127.0.0.1:5000` in your browser (all 5 simplified public tabs run cleanly on OpenStreetMap + Leaflet + FOSSGIS routing + 16-day Open-Meteo weather, with optional Google Maps JS + Routes v2 via `.env`).

---

## 2. Step-by-Step Live Walkthrough Across All 5 Simplified Tabs

1. **Tab 1 — Control Map (`/`)**:
   - Observe the refined Liquid Glass interface with 5 top tabs (`Control Map`, `Peak Hours & Calendar`, `Journey Planner`, `Alerts & Feeds`, `About TraffiQ`) and Gauge-Q SVG branding.
   - Select **Koramangala**, set time to **12:00 AM - 1:00 AM** (`hour=0`), click **Run Prediction**: confirms midnight predicts `~32–45% LOW` (fixing the old `93.5% HIGH` ceiling bias) and recommends nearby early-morning hours cleanly via `around_selected`.
   - Switch to **9:00 AM - 10:00 AM** or **Electronic City** / **Use My Location** to observe the 5 concise decision cards (`Congestion Verdict + 80% Range`, `Best Time + Warning`, `Upcoming Weather`, `Why Traffic Is Expected`, `Active Advisories & Route Link`), interactive 24-hour chart, and `Expand Map`.

2. **Tab 2 — Peak Hours & Calendar (`/peak-hours`, `/calendar`)**:
   - **Upcoming Peak Hours (`/peak-hours`)**: Toggle across **Today**, **Tomorrow**, **Next 7 Days**, and **Next 14 Days** + time filters to see grouped rush-hour schedules (`Morning commute`, `Evening commute`, `Daytime heavy traffic`), weather rain pills, and direct **View on Map** / **Plan Journey** links.
   - **Traffic Calendar (`/calendar`)**: Navigate months across **2026 / 2027**, switch modes (`At selected travel time`, `Morning`, `Evening`, `Daily baseline`), verify weather badges appear inside the 16-day Open-Meteo horizon (and `"Unavailable"` beyond), and click any festival/event date to open the animated glass detail drawer.

3. **Tab 3 — Smart Journey Planner (`/journey`)**:
   - Type `Heb` in **Origin** and `Yesh` in **Destination** (or click **Find Alternative Route** from Control Map / Calendar) and compare **Car**, **Walking**, **Cycling**, **Namma Metro (BMRCL)**, and **BMTC Bus**.
   - Show distinct mode-specific geometries, congestion-adjusted Car duration range (`"min–max"`), real curved OSM Namma Metro alignment with **A\*** optimality matching **Dijkstra**, and `"Unsupported"` handling for `Motorcycle`.

4. **Tab 4 — Alerts & Feeds (`/news`, `/feed`)**:
   - Click any incident image to open `#nwLightbox` with full-aspect zoom/pan and review the 5 deduplicated official Bengaluru agencies (`BTP`, `BCP`, `BMRCL`, `BMTC`, `BDA`).

5. **Tab 5 — About TraffiQ & Admin Portal (`/about`, `/admin/login`)**:
   - Show transparent dataset coverage (`2022–2024`, `43.48%` ceiling censoring), Open-Meteo 16-day weather bounds, AI methodology, and Privacy & Terms.

---

## 3. Automated Testing Proof
Run `python -m unittest discover -s tests -v` (**`60 / 60 OK`**) alongside `docs/review/charts/` (`v2_cv_and_holdout_comparison.png`, `v2_calibration_and_subgroups.png`, `v2_confusion_matrix_and_clustering.png`).
