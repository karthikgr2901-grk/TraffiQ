# TraffiQ Backup & Rollback Guide

**Created**: 2026-12-17 (Asia/Kolkata IST)  
**Pre-Update Baseline Commit**: `3cf2a1f` (`Pre-weather UI update baseline: 58/58 tests verified, Review 3 charts and UI fixes`)

---

## 1. Git Backups (Verified & Recoverable)
- **Active Development Branch**: `feature/weather-aware-liquid-glass` (branched cleanly from `3cf2a1f`)
- **Pre-Update Backup Branch**: `backup/before-weather-liquid-glass-update` (`3cf2a1f`)
- **Pre-Update Git Tag**: `traffiq-pre-weather-ui-update` (`3cf2a1f`)
- **Prior Preserved Backups (Untouched)**:
  - Branch: `backup/before-controlmap-revert`
  - Tag: `v-backup-before-controlmap-revert`

---

## 2. Offline File & Database Snapshot
- **Snapshot Location**: `D:\TraffiQ_backups\20261217_pre_weather_ui` (stored outside the Git working tree; secrets remain local and never committed to Git)
- **Total Backed-Up Files**: `201` files covering:
  - Source code & templates (`app/`, `ml/`, `tests/`, `docs/`, `run.py`, `requirements.txt`, `README.md`, `DEVELOPMENT_PROGRESS.md`, `.env.example`, `.gitignore`)
  - Uploaded traffic news images (`app/static/uploads/news/`)
  - Historical & processed datasets (`Data/` including `Banglore_traffic_Dataset.csv`, `bengaluru_hotspots.geojson`, `Data/processed/`, `Data/events/`, `Data/transit/`, `Data/metadata/`)
  - Trained model artifacts & registries (`ml/artifacts/bengaluru/` versions `v1.0.0`, `v1.1.0`, `v1.2.0`, `v2.0.0` + city speed artifacts)
  - SQLite Database (`instance/traffiq.db`, `544,768` bytes via `sqlite3.Connection.backup()`, verified `PRAGMA integrity_check = ok`)
  - SQLite DDL Schema Dump (`instance/schema.sql`) and local `instance/flask_secret.key` (gitignored).

---

## 3. Safe Restoration Procedure (Non-Destructive First)
If you ever need to roll back to the exact state prior to the weather-aware + Liquid Glass update:

### Option A — Preview the Backup Without Modifying the Main Workspace
```powershell
cd "D:\TraffiQ 1"
git worktree add "D:\TraffiQ_backup_preview" traffiq-pre-weather-ui-update
cd "D:\TraffiQ_backup_preview"
python run.py
```

### Option B — Full Restoration to Pre-Update State
1. Stop any running Flask server (`python run.py`).
2. Switch back to the stable backup commit/branch:
   ```powershell
   cd "D:\TraffiQ 1"
   git checkout master
   git reset --hard traffiq-pre-weather-ui-update
   ```
3. If database records or uploaded images also need restoring from the pre-update snapshot:
   ```powershell
   Copy-Item "D:\TraffiQ_backups\20261217_pre_weather_ui\instance\traffiq.db" "D:\TraffiQ 1\instance\traffiq.db" -Force
   Copy-Item "D:\TraffiQ_backups\20261217_pre_weather_ui\app\static\uploads\*" "D:\TraffiQ 1\app\static\uploads\" -Recurse -Force
   ```
4. Verify restoration:
   ```powershell
   python -m unittest discover -s tests -v
   ```
