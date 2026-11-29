# TraffiQ — An AI-Powered Multi-City Traffic Prediction, Intelligent Travel Guidance and Congestion Management System

**Tagline:** *Smart Traffic. Smarter Decisions.*  
**Meaning:** Traffic + Intelligence Quotient.

TraffiQ is a map-centric urban mobility intelligence platform built with Python, Flask, Scikit-learn, SQLite, Leaflet.js, and Chart.js. It combines **Historical Machine Learning Intelligence**, **Regional Calendar & Holiday Intelligence**, and **Administrator-Verified Incident & Official Feed Intelligence** across multiple Indian cities.

---

## Key Features

- **Map-First Operational Control Centre (`/`)**: 3-panel layout featuring city selector, global location search, interactive map layers (area predictions, BTP congestion hotspots, verified incidents, optional licensed satellite layer), hourly curves, and AI recommendations.
- **Multi-City Architecture**: Initially supports **Bengaluru** (daily Kaggle dataset + 558 Bengaluru Traffic Police 168-hour junction profiles) alongside **Chennai, Delhi, Hyderabad, Mumbai, and Pune** (hourly corridor segment speed profiles), plus an administrator workflow to register and validate additional cities.
- **Evaluated Machine Learning Pipeline (`ml/`)**: Chronological and spatial group-aware splitting, baseline benchmarking, hyperparameter tuning (`RandomizedSearchCV` with `TimeSeriesSplit`), model selection by validation error, K-Means hotspot clustering (Silhouette-evaluated), and versioned model artifacts with rollback.
- **Multimodal Smart Journey Planner (`/journey`)**: Configurable Nominatim + dataset geocoding, OSRM road routing (`car`, `walking`, `cycling`), explicit rejection of unsupported profiles (`motorcycle` is never relabelled from car routing), honest GTFS/OpenTripPlanner availability checks for `bus`/`metro`, incident proximity warnings, and documented scoring.
- **Peak Hours & Intelligent Traffic Calendar (`/peak-hours`, `/calendar`)**: Area-specific 24-hour profiles, best departure window identification, verified Indian state public holidays (`python-holidays`), and long-weekend detection.
- **Official Traffic Feed & Verified News (`/feed`, `/news`)**: Official municipal police & transit portal registry, RSS/Atom support with SSRF guards, curated official posts, feed-to-incident conversion, and full incident lifecycle management.
- **Explainable AI Traffic Advisor (`/advisor`)**: Grounded 12-rule decision engine + natural-language Q&A backed directly by trained models, analytics, calendar flags, and verified incidents.
- **Traffic Department Management Dashboard (`/management`) & Data/Models Transparency (`/models`)**: Hotspot cluster summaries, model comparison tables, data quality reports, and CSV export.
- **Secure Administrator Portal (`/admin`, `/admin/login`)**: Protected by individual administrator accounts, `scrypt` password hashes, private server-side `ADMIN_ENROLLMENT_SECRET`, CSRF tokens, sliding-window login rate limiting, SSRF URL validation, XSS sanitization, and audit logs.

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
If `SECRET_KEY` or `ADMIN_ENROLLMENT_SECRET` are omitted from `.env`, TraffiQ generates high-entropy server-side keys inside `instance/flask_secret.key` and `instance/admin_enrollment.key` (both gitignored and never exposed to client JavaScript).

Key environment variables:
- `SECRET_KEY` — Flask session signing key
- `ADMIN_ENROLLMENT_SECRET` — Private administrator access key required for `/admin/login` and administrator account enrolment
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

### 5. First-Time Administrator Enrolment
1. Retrieve your server-side `ADMIN_ENROLLMENT_SECRET` from `.env` or `instance\admin_enrollment.key`.
2. Navigate to `http://127.0.0.1:5000/admin/login`.
3. Use the **Enroll New Administrator Account** form with your chosen username, email, password (min 8 chars), and the private access key.
4. Sign in with those credentials to access `/admin`.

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
