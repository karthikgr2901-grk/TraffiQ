# TraffiQ Software Testing Report

## 1. Automated Backend, ML, Security & Template Verification
Command executed:
```powershell
python -m unittest discover -s tests -v
```
Result: **33 passed, 0 failed** (`9.632s`).

### Test Coverage Breakdown
- `tests/test_datasets_ml.py` (6 tests):
  - Dataset inspection metadata coverage across all 7 preserved source files
  - Model registry presence for `bengaluru` (`v1.0.0` and `v1.1.0`) and preserved datasets
  - Bengaluru daily + holiday prediction & invalid location rejection
  - Target-leakage prevention check on `feature_schema`
  - Model version activation/rollback roundtrip (`v1.0.0` <-> `v1.1.0`, verifying `ExtraTreesRegressor` & `holiday_ablation`)
  - Hotspot clustering report integrity (558 junctions, Silhouette `0.4711`)
- `tests/test_api_core.py` (5 tests):
  - HTTP 200 verification for all active public routes (`/`, `/map`, `/prediction`, `/journey`, `/peak-hours`, `/calendar`, `/feed`, `/news`, `/about`, `/admin/login`, `/privacy`, `/terms`), HTTP 302 auth redirect on `/admin`, HTTP 302 clean redirects on removed routes (`/analytics`, `/advisor`, `/management`, `/models`), and 5-tab Bengaluru-only navigation assertion
  - Static asset HTTP 200 checks (`traffiq.css`, `traffiq-core.js`, `traffiq-map.js`, `traffiq-charts.js`, `favicon.svg`) and rendered DOM ID integrity across all active public pages + login
  - Bengaluru-only `/api/cities` (`len == 1`) and area predictions
  - Internal analytics summary & CSV export (`text/csv`)
  - Unknown city error handling (404 / 400)
- `tests/test_best_time_and_refinement.py` (5 tests):
  - Best Time differentiation across Bengaluru areas (`Whitefield` `13:00 - 15:00` vs `M.G. Road` `08:00 - 10:00`) and Travel Period bounds (`all_day`, `afternoon`, `evening`)
  - Today's elapsed hours exclusion (`Asia/Kolkata`) and tomorrow fallback when a period has elapsed
  - Unified `LOW` / `NEUTRAL` / `HIGH` classification consistency across map markers, prediction output, and hourly chart slots
  - Active incident penalty & automatic cache invalidation (`invalidate_prediction_cache()`)
  - Unsupported area 400 error & absence of raw AI rule jargon (`Backward Chaining`, `Rule R`) in public responses while preserving internal `reasoning_trace`
- `tests/test_ai_knowledge_search.py` (5 tests):
  - Explicit KB Forward Chaining (`R12` override), Backward Chaining goal proofs, toy + 88-station BMRCL Metro graph search (`BFS`/`Dijkstra`/`A*`), and BMTC route lookup (`8,428` routes)
- `tests/test_calendar_advisor.py` (3 tests):
  - Verified Karnataka DPAR 2026 holidays, leap-year calendar (`2024-02` -> 29 days), and grounded advisor Q&A
- `tests/test_routing_feed_incidents.py` (6 tests):
  - Geocoding, identical origin/dest rejection, OSRM walking-speed sanity guard rejecting mocked car speed (`46.5 km/h`), BMRCL Metro isolation, `motorcycle` `unsupported` guard, and SSRF/XSS blocking
- `tests/test_admin_security.py` (3 tests):
  - Single-admin creation & duplicate enrollment blocking (`403`), CSRF/auth protection, Pillow image upload + `Asia/Kolkata` expiry/cleanup, and audit log integrity

## 2. Live HTTP Server & Browser QA Status
- **Live Server Check**: Verified directly against running `http://127.0.0.1:5000` (`GET /`, `/prediction`, `/peak-hours`, `/calendar`, `/journey`, `/news`, `/feed`, `/about`, `/admin/login` all `200`, `Bengaluru, Karnataka` badge present on all public pages, `/api/cities` returns 1 city `bengaluru`, `/api/predict/best-time` returns varied windows per area/period, `/api/journey/plan` returns distinct FOSSGIS OSRM `car`/`cycling`/`walking` + `bus` + `metro` options).
- **Automated Chrome DevTools Status**: Blocked by environment (`chrome_devtools` reported `Could not find DevToolsActivePort` at `C:\Users\Karthik G R\AppData\Local\Google\Chrome\User Data\DevToolsActivePort` because host Chrome remote debugging was not active).
