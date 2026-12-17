# TraffiQ — Review 3 Live System Demonstration Guide

## 1. Startup Command (Windows PowerShell)
```powershell
cd "D:\TraffiQ 1"
python run.py
```
Open `http://127.0.0.1:5000` in your browser (all 5 simplified tabs run on OpenStreetMap + Leaflet + FOSSGIS routing + 16-day Open-Meteo weather + verified Bengaluru transit datasets).

---

## 2. Live Walkthrough Across All 5 Simplified Tabs

1. **Tab 1 — Control Map (`/`)**:
   - Observe the 5-tab top navigation (`Control Map`, `Traffic Insights & Calendar`, `Journey Planner`, `Alerts & Feeds`, `About TraffiQ`) and Gauge-Q SVG branding.
   - Select **Koramangala**, `12:00 AM - 1:00 AM`, and click **Run Prediction** to show `LOW` congestion (`~37%`), contrasting with morning/evening peak rush (`~90–96% HIGH`).

2. **Tab 2 — Traffic Insights & Calendar (`/peak-hours`, `/calendar`)**:
   - **Traffic Insights (`/peak-hours`)**: Shows grouped multi-day insight cards (`Whitefield`, `Koramangala`, `Electronic City`), distinct contributing factors (BTP junction peaks, weekday/holiday regime, Open-Meteo rain advisories, direct corridor alerts vs nearby notices), and **Find Alternative Route** / **Explore Metro** actions.
   - **Traffic Calendar (`/calendar`)**: Defaults to **`Daily Travel Outlook`** (with explicit **`Morning`**, **`Afternoon`**, **`Evening`**, and **`At Selected Travel Time`** modes + **`Eve Mod` / `Peak HIGH`** warnings), interactive 3D glass tiles, clickable **`Upcoming Events, Holidays & Advisories`** panel, and Morning/Afternoon/Evening breakdown tiles.

3. **Tab 3 — Smart Journey Planner & Transport Network Map (`/journey`)**:
   - Open the top-right floating **`Transport Network Layers`** glass panel to toggle:
     - **Operational Metro** (Purple `#7E3F98`, Green `#00A651`, Yellow `#D4A017`, Pink Elevated `#D81B60` solid tracks & interchange pins)
     - **Upcoming Metro** (Pink Underground, Blue Phase 2A/2B, Phase 3 Orange — dashed/dotted, strictly marked `"Not available for current journeys"`)
     - **Railways (SWR)** (`SBC`, `YPR`, `SMVB`, `BNC`, `KJM`, `YNK` + connecting corridors)
     - **Suburban Rail (K-RIDE BSRP)** (`Sampige`, `Mallige`, `Parijaata`, `Kanaka` — `"0 km operational"`)
     - **Major Bus Stations (`[BUS]`) & Railway Stations (`[CODE]`)**
   - Expand **`Explore Bengaluru Transport Hubs`** to search hubs, fly on the map, or set Origin / Destination directly, then plan `Indiranagar -> Electronic City` (`Compare All Supported`) to verify Car, Walking, Cycling, Namma Metro (`A* == Dijkstra`), and BMTC Bus guidance.

4. **Tab 4 — Alerts & Feeds (`/news`, `/feed`)**: Full-aspect news viewer `#nwLightbox` + 5 verified Bengaluru authorities.

5. **Tab 5 — About TraffiQ & Admin (`/about`, `/admin/login`)**: Dataset limitations, Model Card `v2.1.0`, AI architecture, and legal attributions.
