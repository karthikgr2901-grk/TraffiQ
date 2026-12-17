# TraffiQ Backup & Rollback Guide

**Updated**: 2026-12-17 (Asia/Kolkata IST)  
**Latest Pre-Upgrade Baseline Commit**: `13dfc04` (`Weather-aware prediction pipeline, daytime-anchored diurnal curve, 5-tab Liquid Glass UI, and verified browser QA`)

---

## 1. Git Backups (Verified & Recoverable)
- **Active Development Branch**: `feature/traffic-intelligence-transport-map` (branched from `13dfc04`)
- **Latest Pre-Upgrade Backup Branch**: `backup/before-traffic-calendar-transport-upgrade` (`13dfc04`)
- **Latest Pre-Upgrade Git Tag**: `traffiq-pre-transport-map-upgrade-20261217` (`13dfc04`)
- **Earlier Preserved Backups (Untouched)**:
  - `backup/before-weather-liquid-glass-update` / tag `traffiq-pre-weather-ui-update` (`3cf2a1f`)
  - `backup/before-controlmap-revert` / tag `v-backup-before-controlmap-revert`

---

## 2. Offline File & Database Snapshots
### Latest Snapshot (`20261217_0130_pre_transport_upgrade`)
- **Snapshot Location**: `D:\TraffiQ_backups\20261217_0130_pre_transport_upgrade` (local, gitignored/outside repo; zero secrets committed)
- **Total Backed-Up Files**: `208` files covering:
  - Source code, templates, CSS & JavaScript (`app/`, `ml/`, `tests/`, `docs/`, `run.py`, `requirements.txt`, `README.md`, `.env.example`, `.gitignore`)
  - Uploaded traffic news images (`app/static/uploads/news/`)
  - Datasets & transit files (`Data/` including `Banglore_traffic_Dataset.csv`, `bengaluru_hotspots.geojson`, `Data/processed/`, `Data/events/`, `Data/transit/`, `Data/metadata/`)
  - Trained model artifacts & registry (`ml/artifacts/bengaluru/` versions `v1.0.0`, `v1.1.0`, `v1.2.0`, `v2.0.0`, `v2.1.0` + companion speed models)
  - SQLite Database (`instance/traffiq.db`, `544,768` bytes via online `sqlite3.Connection.backup()`, `PRAGMA integrity_check = ok`) + `instance/schema.sql` + local `instance/flask_secret.key`.
- **Previous Snapshot (Preserved)**: `D:\TraffiQ_backups\20261217_pre_weather_ui` (`201` files).

---

## 3. Safe Restoration Procedure (Non-Destructive First)
### Option A — Preview Without Modifying Current Branch
```powershell
cd "D:\TraffiQ 1"
git worktree add "D:\TraffiQ_backup_preview" traffiq-pre-transport-map-upgrade-20261217
cd "D:\TraffiQ_backup_preview"
python run.py
```

### Option B — Full Restoration to Pre-Upgrade Baseline (`13dfc04`)
1. Stop any running Flask server (`python run.py`).
2. Restore the Git branch to the exact pre-upgrade tag:
   ```powershell
   cd "D:\TraffiQ 1"
   git checkout feature/weather-aware-liquid-glass
   git reset --hard traffiq-pre-transport-map-upgrade-20261217
   ```
3. Restore database & uploads if needed:
   ```powershell
   Copy-Item "D:\TraffiQ_backups\20261217_0130_pre_transport_upgrade\instance\traffiq.db" "D:\TraffiQ 1\instance\traffiq.db" -Force
   Copy-Item "D:\TraffiQ_backups\20261217_0130_pre_transport_upgrade\app\static\uploads\*" "D:\TraffiQ 1\app\static\uploads\" -Recurse -Force
   ```
4. Re-verify:
   ```powershell
   python -m unittest discover -s tests -v
   ```
