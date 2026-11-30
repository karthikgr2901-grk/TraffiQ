# TraffiQ — An AI-Powered Bengaluru Traffic Prediction, Travel Guidance and Congestion Management System

**Tagline:** *Smart Traffic. Smarter Decisions.*  
**Meaning:** Traffic + Intelligence Quotient.

TraffiQ is a map-centric urban mobility intelligence platform for **Bengaluru, Karnataka** built with Python, Flask, Scikit-learn, SQLite, Leaflet.js, and Chart.js. It combines **Historical Machine Learning Intelligence**, **Karnataka Calendar & Holiday Intelligence**, **Multimodal Route Planning**, and **Administrator-Verified Incident & Official Feed Intelligence** behind a streamlined Liquid Glass interface.

---

## Key Features

- **5-Tab Streamlined Public Navigation + Upper-Right Admin Access**:
  1. **Control Map (`/`)**: 3-panel Liquid Glass workspace featuring interactive Bengaluru map layers (area predictions, BTP congestion hotspots, verified alerts, optional licensed satellite layer), Travel Period Best Time selection, hourly forecast chart, and commuter-friendly guidance.
  2. **Forecast & Calendar (`/prediction`, `/peak-hours`, `/calendar`)**: Bengaluru area & road predictions (`LOW`, `NEUTRAL`, `HIGH`), period-aware Best Time optimization (`All Day`, `Morning`, `Afternoon`, `Evening`, `Custom`) with IST elapsed-hour exclusion, Karnataka DPAR 2026 holiday detection, and long-weekend forecasting.
  3. **Journey Planner (`/journey`)**: Configurable Nominatim + Bengaluru dataset geocoding, mode-specific FOSSGIS OSRM road routing (`car`, `walking`, `cycling`), BMRCL Namma Metro graph search (`A*`/`Dijkstra`/`BFS`), BMTC bus route lookup, explicit `unsupported` reporting for motorcycle without car-route relabelling, and incident warnings.
  4. **Alerts & Feeds (`/news`, `/feed`)**: Administrator-verified Bengaluru traffic alerts with images, external source links, automatic expiry/cleanup, and official Bengaluru Police / BMRCL / BMTC feeds.
  5. **About TraffiQ (`/about`)**: Project purpose, how TraffiQ works, Bengaluru dataset acknowledgements, documented limitations, Privacy Policy (`/privacy`), and Terms of Use (`/terms`).
- **Backend AI & ML Pipeline (`ml/`, `app/ai/`)**: Chronological & spatial group-aware splitting (`v1.0.0` + `v1.1.0` with `ExtraTreesRegressor`, `HistGradientBoostingRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, `Ridge`, `RoadMeanBaseline`, holiday-feature ablation, K-Means hotspot clustering, Knowledge Base + Forward/Backward Chaining + BFS/Dijkstra/A*).
- **Secure Single-Administrator Portal (`/admin`, `/admin/login`)**: Protected by a single administrator account, `scrypt` password hashes, CSRF tokens, sliding-window login rate limiting, SSRF URL validation, XSS sanitization, and audit logs. Cities are automatically scoped to Bengaluru.

---

## Technology Stack

- **Backend:** Python 3.14, Flask 3.1.3, SQLite (`sqlite3` with foreign keys, indexes, and parameterized SQL), Werkzeug Security
- **Machine Learning & Data Analytics:** Scikit-learn 1.9.1, Pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1, Joblib 1.6.0, Matplotlib 3.11.2, Seaborn 0.13.2
- **Calendar & Holidays:** `holidays 0.109` (`IN` subdivisions `KA`, `TN`, `DL`, `TS`, `MH`), `datetime`, `zoneinfo` (`Asia/Kolkata`)
- **Frontend:** HTML5, modular CSS3 (`IBM Plex Sans`), vanilla ES6+ JavaScript, Leaflet.js 1.9.4, Chart.js 4.4.4, custom SVG iconography

---

## Windows PowerShell Setup & Commands

Because the workspace folder name contains a space (`TraffiQ 1`), always quote paths when referencing the directory.

### 1. Environment Configuration
Copy `.env.example` to `.env` and configure your server-side secrets and optional provider keys:
```powershell
cd "D:\TraffiQ 1"
Copy-Item .env.example .env
```
If `SECRET_KEY` is omitted from `.env`, TraffiQ generates a high-entropy server-side session key inside `instance/flask_secret.key` (gitignored and never exposed to client JavaScript).

Key environment variables:
- `SECRET_KEY` — Flask session signing key
- `APP_TIMEZONE` — Default `Asia/Kolkata`
- `MAP_TILE_URL` / `MAP_TILE_ATTRIBUTION` — OpenStreetMap tile template
- `SATELLITE_TILE_URL` / `SATELLITE_TILE_ATTRIBUTION` — Optional licensed satellite tile provider (disabled if blank)
- `GEOCODING_API_URL` / `GEOCODING_USER_AGENT` — Nominatim endpoint
- `ROAD_ROUTING_API_URL` / `ROAD_ROUTING_PROVIDER` — OSRM endpoint (default `https://router.project-osrm.org`)
- `TRANSIT_ROUTING_API_URL` / `TRANSIT_GTFS_DIR` — Optional OpenTripPlanner endpoint or local GTFS directory (`Data/transit/<city_id>/`)
- `X_BEARER_TOKEN` / `SOCIAL_FEED_API_KEY` — Optional official social API credentials

### 2. Install Dependencies (if using a fresh environment)
```powershell
python -m pip install -r requirements.txt
```

### 3. Run Dataset Inspection, Preprocessing, Clustering & ML Training
```powershell
cd "D:\TraffiQ 1"
python -m ml.inspect_dataset
python -m ml.preprocessing
python -m ml.hotspot_clustering
python -m ml.train
python -m ml.evaluate
```

### 4. Start the Application
```powershell
cd "D:\TraffiQ 1"
python run.py
```
Then open `http://127.0.0.1:5000` in your browser.

### 5. First-Time Single Administrator Setup
1. Navigate to `http://127.0.0.1:5000/admin/login`.
2. When no administrator account exists yet, complete **Create Single Administrator Account** (username, email, password of 8+ characters).
3. You are signed directly into `/admin`; subsequent visits show only the username + password sign-in form for that single administrator.

### 6. Run Automated Tests
```powershell
cd "D:\TraffiQ 1"
python -m unittest discover -s tests -v
```

---

## Data Attribution & Documented Limitations

- **Bengaluru Daily Dataset (`Data/Banglore_traffic_Dataset.csv`)**: 8,936 daily rows (`2022-01-01` to `2024-08-09`) across 8 areas and 16 roads. Contains daily granularity only (no hour column), `Congestion Level` is capped at `100.0` in 43.46% of rows, and `Environmental Impact` is linearly derived from `Traffic Volume`.
- **Bengaluru Traffic Police Hotspots (`Data/bengaluru_hotspots.geojson`)**: 558 measured junctions with 168-hour-of-week `jam_share_pct_by_hour_of_week` profiles (recurring weekly profile, no calendar dates).
- **Chennai, Delhi, Hyderabad, Mumbai, Pune Speed Profiles (`Data/*_speeds.geojson`)**: Aggregated 24-hour bus-corridor segment speeds (`typical_kmph_by_hour`). These files lack multi-year calendar dates and holiday observations, so holiday calendars are displayed as informational context rather than claimed as trained holiday effects.
- **Public Transport & Motorcycle Routing**: Bus/metro routing is marked unavailable unless valid GTFS or OpenTripPlanner data is configured; motorcycle routing is marked unsupported under OSRM rather than relabelling car routes.
