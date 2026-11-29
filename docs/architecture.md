# TraffiQ System Architecture & Methodology

## 1. Three-Pillar Intelligence Design
1. **Historical ML Intelligence (`ml/`)**:
   - `inspect_dataset.py` validates CSV and GeoJSON files and emits `Data/metadata/dataset_inspection_report.json`.
   - `preprocessing.py` standardizes dates/coordinates, preserves genuine congestion peaks, and outputs canonical tables under `Data/processed/<city>/`.
   - `train.py` trains city-specific models using chronological splits (`70/15/15` for Bengaluru daily CSV) and spatial `GroupShuffleSplit` by junction/segment ID for hourly GeoJSON datasets, selecting the winning model strictly by validation MAE/RMSE against simple group-mean baselines.
   - `hotspot_clustering.py` evaluates K-Means (`k=2..7`) with Silhouette Score over BTP junction metrics.
2. **Calendar & Holiday Intelligence (`app/providers/holidays_provider.py`)**:
   - Uses `python-holidays` (`IN` subdivisions `KA`, `TN`, `DL`, `TS`, `MH`) plus DB-managed holidays and contiguous weekend/holiday block detection for official long weekends.
3. **Incident & Official Feed Intelligence (`app/services/incident_service.py`, `app/services/feed_service.py`)**:
   - Tracks structured administrator-verified incidents (`draft`, `scheduled`, `active`, `resolved`, `expired`, `cancelled`, `archived`) and official agency portals/RSS feeds with SSRF and XSS protections.

## 2. Database Schema (`app/db.py`)
SQLite database (`instance/traffiq.db`) with foreign keys and indexes across:
`cities`, `datasets`, `traffic_locations`, `model_metadata`, `traffic_incidents`, `holidays`, `public_events`, `feed_sources`, `feed_items`, `admin_users`, and `admin_audit_log`.
