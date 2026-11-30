# Google Maps Platform Integration & Security Setup Guide

TraffiQ separates **Map Rendering / Live Traffic Layer** (`GOOGLE_MAPS_BROWSER_KEY`) from **Server-Side Routes & Geocoding** (`GOOGLE_MAPS_SERVER_KEY`), and automatically falls back to OpenStreetMap road tiles (`leaflet_osm`) and FOSSGIS OSRM (`osrm_multimode`) when keys are absent, invalid, or over quota.

## 1. Current Repository Status
- **Credentials in Workspace**: `.env` is intentionally not pre-populated with any paid API keys; `GOOGLE_MAPS_BROWSER_KEY` and `GOOGLE_MAPS_SERVER_KEY` are empty by default in `.env.example`.
- **Fallback Active**: Until you insert restricted keys into `D:\TraffiQ 1\.env`, TraffiQ runs cleanly using OpenStreetMap road map tiles (`Leaflet.js`), FOSSGIS OSRM dedicated profiles (`car`, `walking`, `cycling`), BMRCL Namma Metro graph search (`BFS`/`Dijkstra`/`A*`), and BMTC route lookup.
- **Satellite Disabled**: Satellite imagery is permanently removed from map controls, config endpoints, and JavaScript adapters. Only road-map view is rendered.

## 2. Google Cloud Project & API Activation Steps
1. Open Google Cloud Console (`https://console.cloud.google.com/`) and create/select a project.
2. Enable billing (required by Google Maps Platform; configure a monthly **Budget Alert** and daily quota caps before generating keys).
3. Enable ONLY the required APIs:
   - **Maps JavaScript API** (browser road map + official `google.maps.TrafficLayer`)
   - **Places API (New)** / **Geocoding API**
   - **Routes API** (`routes.googleapis.com/directions/v2:computeRoutes`)

## 3. Credential Generation & Key Restrictions
Create **two separate API keys**:
1. **`GOOGLE_MAPS_BROWSER_KEY`** (Frontend Maps JS API):
   - Application restriction: **HTTP referrers (websites)** — allow only `http://127.0.0.1:5000/*`, `http://localhost:5000/*`, and your production domain.
   - API restriction: restrict strictly to **Maps JavaScript API** (and Places API if browser autocomplete is enabled).
2. **`GOOGLE_MAPS_SERVER_KEY`** (Backend Flask Routes & Geocoding):
   - Application restriction: **IP addresses** (your server IP).
   - API restriction: restrict strictly to **Routes API** and **Geocoding API**.
   - **Security Guarantee**: `app/config.py` and `/api/map/config` NEVER expose `GOOGLE_MAPS_SERVER_KEY` to browser templates or JSON responses.

## 4. Activating Google Maps in `.env`
Copy `.env.example` to `.env` inside `D:\TraffiQ 1` and configure:
```env
MAP_PROVIDER=google
GOOGLE_MAPS_BROWSER_KEY=your-referrer-restricted-browser-key
GOOGLE_MAPS_SERVER_KEY=your-ip-restricted-server-key
```
Restart `python run.py`. `/api/map/config` will switch `"provider"` from `"leaflet_osm"` to `"google"`, enabling Google Road Map + the **Current Traffic** layer toggle, while Routes API (`TRAFFIC_AWARE` + `BEST_GUESS` on `DRIVE` only) and Geocoding API activate automatically with clean OSRM fallback on errors/quotas.

## 5. Data Policy Compliance
- Google `TrafficLayer` displays live conditions visually ONLY for present-day awareness and is automatically disabled when selecting a future forecast date.
- TraffiQ never scrapes map tiles, captures congestion colours from screenshots, stores Google traffic data into training CSVs, or trains ML models on proprietary Google outputs.
