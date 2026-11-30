# TraffiQ Development Progress

Project: **TraffiQ** — An AI-Powered Bengaluru Traffic Prediction, Travel Guidance and Congestion Management System  
Tagline: *Smart Traffic. Smarter Decisions.*

Status Legend: `Not Started` | `In Progress` | `Implemented` | `Tested` | `Blocked`

| Phase / Module | Status | Notes / Evidence |
|---|---|---|
| 01. Root-Cause Analysis & Bug Report | Tested | Diagnosed `AbortError`, OSRM single-profile bug, empty news, admin overflow, repetitive `06:00 - 08:00` Best Time, and missing KB/search in `docs/BUG_REPORT.md`. |
| 02. Prediction Request Abort & UI State Fix | Tested | Added `AbortError` suppression, `forecastSeq` race guard, stale badge clearing, and Retry button in `traffiq-core.js` & `overview.html`. |
| 03. Dataset Validation, v1.1.0 Retraining & Holiday Ablation | Tested | Trained `v1.1.0` with `ExtraTreesRegressor`, `ExtraTreesClassifier`, `HistGradientBoostingRegressor` (spatial `dist_cbd_km`/`angle_cbd`), holiday ablation, and updated charts in `docs/review/charts/`. |
| 04. Explicit Knowledge Base & Chaining Engine | Tested | Implemented `app/ai/facts.py`, `knowledge_base.py`, `rules.py` (`R01`–`R13`), `inference_engine.py` (Forward + Backward chaining); internal trace preserved while public UI shows natural commuter text. |
| 05. Best Time Fix & Unified Classification | Tested | Added `k=5` IDW junction inference, unified hour-aware score & `LOW`/`NEUTRAL`/`HIGH` categories across map/panel/chart/calendar, period selection, IST elapsed-hour exclusion, incident weighting, and cache invalidation. |
| 06. AI Graph Search & Mode-Specific Routing | Tested | Implemented `app/ai/search_algorithms.py` (BFS/Dijkstra/A*), 88-station BMRCL graph, FOSSGIS `routed-car`/`routed-foot`/`routed-bike`, and 8,428 BMTC routes (`bmtc_compact.json`). |
| 07. Karnataka DPAR 2026 Holidays & Calendar | Tested | Seeded 20 official DPAR 2026 holidays (`app/providers/holidays_provider.py`) with long-weekend detection. |
| 08. Traffic News Image Upload & Auto-Expiry | Tested | Pillow JPEG/PNG/WebP upload (5 MB), `Asia/Kolkata` expiry validation, request-time filtering, and orphaned image cleanup. |
| 09. Bengaluru-Only 5-Tab Liquid Glass UI & Admin Simplification | Tested | Simplified public UI to 5 tabs (`Control Map`, `Forecast & Calendar`, `Journey Planner`, `Alerts & Feeds`, `About TraffiQ`), removed public `AI & Analytics`/`Models & Info` & city selector, redesigned CSS in Liquid Glass (`#142B38`, `#287B96`, `#F0F7FA`, `#DCE9EE`), and simplified `/admin` to 3 tabs. |
| 10. Major AI Prediction Correction (`v1.2.0`), Calendar Batch & Geolocation | Tested | Fixed Electronic City flat `LOW` via `_resolve_area_probe_points` + per-area 65th-pct BTP normalization, added 26-feature seasonal/festival engineering + `v1.2.0` retraining, fixed DPAR 2026 upsert overwrite, added `predict_bengaluru_calendar_month_batch` (`mode=hour\|daily`), added Haversine `/api/location/nearest`, and aligned `road_name=None` map markers. |
| 11. Google Maps Platform Architecture, Satellite Removal & Lightbox UI | Tested | Removed Satellite layer completely; added separated `GOOGLE_MAPS_BROWSER_KEY` (Maps JS + TrafficLayer) and `GOOGLE_MAPS_SERVER_KEY` (Routes v2 + Geocoding) with automatic OSM/Leaflet + FOSSGIS fallback; added `object-fit: contain` + full-screen lightbox (`#nwLightbox`), SVG `Q`+road logo suite, deduplicated 5 official Bengaluru feeds, and high-DPI charts (`#247A97`). |
| 12. Automated Verification Suite & Live HTTP Verification | Tested | Expanded suite to **38/38 passing `unittest` tests** (`v1.2.0`, geolocation, calendar batch, Google fallback, lightbox, feed dedup) + live `http://127.0.0.1:5000` endpoint verification. |
| 13. Live Browser Chrome DevTools QA | Blocked | Host Chrome remote debugging (`DevToolsActivePort`) not enabled on host; live HTTP + FOSSGIS OSRM + Photon probes executed cleanly directly in Python. |
| 14. Smart Journey Planner v2 Overhaul & Global Gauge-Q Logo | Tested | Removed "Multimodal" user-facing copy & subtitle; replaced dropdowns/legacy GPS inputs with WAI-ARIA Photon+Gazetteer autocomplete & default high-accuracy device Origin; redesigned `logo-mark.svg`, `logo-full.svg`, `favicon.svg`; verified FOSSGIS OSRM endpoints + `A/B` fitBounds + Priority Preferences; rebuilt `bmrcl_metro_network.json` with verified OSM curved alignments, BMRCL hours/headways, A*==Dijkstra cost parity, `<=2km` OSRM walk legs; audited congestion pipeline (`Zone+DayType` honest baseline); **44/44 unit tests pass**. |
