# TraffiQ Software Testing Report

## 1. Automated Backend, ML, Security & Template Verification
Command executed (`2026-12-17`):
```powershell
python -m unittest discover -s tests -v
```
Result: **63 passed, 0 failed** (`24.818s`, zero errors across 14 test suites + `node --check` 6/6 JS scripts clean). See [docs/review/TESTING_REPORT.md](review/TESTING_REPORT.md) for full details.

### Test Coverage Breakdown
- `tests/test_journey_planner_v2.py` (6 test methods / >= 8 Namma Metro scenarios):
  - Text cleanup (`Smart Journey Planner`, no subtitle, zero `"Multimodal"` in UI templates/About) and new vector SVG logo suite (`logo-mark.svg`, `logo-full.svg`, `favicon.svg`)
  - Local gazetteer + Photon Komoot autocomplete (`Heb`, `Yesh`), prefix > word-prefix > substring ranking, Bengaluru bbox filtering, `150 m` dedup, and reverse geocode `Dropped pin` fallback
  - Pre-routing validation (`>= 100 m` distance & Bengaluru bbox bounds returning HTTP `400`)
  - FOSSGIS OSRM profile URL construction (`routed-car`/`routed-foot`/`routed-bike`), `"1 h 12 min"` formatting >60 min, and all 5 `Priority Preference` modes shifting rankings
  - Verified BMRCL Namma Metro real-station graph checks (same station, adjacent stations, same line, 1 interchange, 2 interchanges, opposite directions, `>2 km` walking unsupported + alternative mode, `02:15` out-of-hours + first train notice), **A* optimal cost strictly equal to Dijkstra cost**, real curved OSM alignment length, and BMTC `"Guidance only"` / `"Not available"` honesty
  - Journey Zone Congestion calibration (`Hebbal 18:00` clamped `< 95%`, 1 decimal), `12 km` cutoff low confidence, and chronological audit MAE/RMSE/MAPE vs `Zone + DayType` baseline
- `tests/test_datasets_ml.py` (6 tests):
  - Dataset inspection metadata coverage across all 7 preserved source files
  - Model registry presence for `bengaluru` (`v1.0.0`, `v1.1.0`, `v1.2.0`) and preserved datasets
  - Bengaluru daily + holiday prediction & invalid location rejection
  - Target-leakage prevention check on `feature_schema`
  - Model version activation/rollback roundtrip (`v1.0.0` <-> `v1.1.0` <-> `v1.2.0`)
  - Hotspot clustering report integrity (558 junctions, Silhouette `0.4711`)
- `tests/test_api_core.py` (5 tests):
  - HTTP 200 verification for all active public routes (`/`, `/map`, `/prediction`, `/journey`, `/peak-hours`, `/calendar`, `/feed`, `/news`, `/about`, `/admin/login`, `/privacy`, `/terms`), HTTP 302 auth redirect on `/admin`, HTTP 302 clean redirects on removed routes (`/analytics`, `/advisor`, `/management`, `/models`), and 5-tab Bengaluru-only navigation assertion
  - Static asset HTTP 200 checks (`traffiq.css`, `traffiq-core.js`, `traffiq-map.js`, `traffiq-charts.js`, `favicon.svg`, `traffiq-logo-light.svg`, `traffiq-logo-dark.svg`, `traffiq-mark.svg`) and rendered DOM ID integrity across all active public pages + login
  - Bengaluru-only `/api/cities` (`len == 1`) and area predictions
  - Internal analytics summary & CSV export (`text/csv`)
  - Unknown city error handling (404 / 400)
- `tests/test_best_time_and_refinement.py` (10 tests):
  - Area & period-aware Best Time differentiation across Bengaluru areas (`daytime`, `afternoon`, `evening`)
  - Full Day (`00:00-24:00`) & Night (`22:00-05:00`) periods + in-bounds backup window behavior
  - Electronic City hourly temporal differentiation (`03:00` `LOW` vs `09:00`/`19:00` `NEUTRAL` — eliminating flat `LOW`)
  - Today's elapsed hours exclusion (`Asia/Kolkata`) and next-day fallback when a period has elapsed
  - Unified `LOW` / `NEUTRAL` / `HIGH` classification consistency across map markers, prediction output, and hourly chart slots
  - Calendar festival, pre-festival (`1-3d`), post-festival (`1-3d`), long-weekend, and `mode=hour|daily` batch verification
  - Active incident penalty & automatic cache invalidation (`invalidate_prediction_cache()`)
  - Geolocation `/api/location/nearest` Haversine inside-Bengaluru matching vs outside-Bengaluru boundary notice
  - `/api/map/config` zero-satellite, zero-server-key exposure, and automatic OpenStreetMap/Leaflet + FOSSGIS fallback
  - Unsupported area 400 error & clean public commuter guidance
- `tests/test_ai_knowledge_search.py` (5 tests):
  - Explicit KB Forward Chaining (`R12` override), Backward Chaining goal proofs, toy + 88-station BMRCL Metro graph search (`BFS`/`Dijkstra`/`A*`), and BMTC route lookup (`8,428` routes)
- `tests/test_calendar_advisor.py` (3 tests):
  - Verified Karnataka DPAR 2026 holidays, leap-year calendar (`2024-02` -> 29 days), and grounded advisor Q&A
- `tests/test_routing_feed_incidents.py` (6 tests):
  - Geocoding, identical origin/dest rejection, OSRM walking-speed sanity guard rejecting mocked car speed (`46.5 km/h`), BMRCL Metro isolation, `motorcycle` `unsupported` guard, and SSRF/XSS blocking
- `tests/test_admin_security.py` (3 tests):
  - Single-admin creation & duplicate enrollment blocking (`403`), CSRF/auth protection, Pillow JPEG/PNG/WebP image upload + `Asia/Kolkata` expiry/cleanup, and audit log integrity

## 2. Live HTTP Server & Browser QA Status
- **Live Server Check**: Verified live against `http://127.0.0.1:5000`:
  - All 12 active HTML routes & 4 SVG brand assets returned HTTP `200`, with zero `Satellite Layer` labels
  - `/api/map/config` returned `provider=leaflet_osm`, zero satellite keys, zero leaked server secret, and `default_date=2026-11-30` / `default_hour=17` (`Asia/Kolkata`)
  - `/api/location/nearest` matched `(12.8452, 77.6602)` -> `Electronic City` (`0.0 km`, `within_bengaluru=True`) and rejected `(13.0827, 80.2707)` (`within_bengaluru=False`, `290.17 km`)
  - `/api/predict` (`2026-12-08`, `Electronic City`): `h=03` `38.57% LOW`, `h=09` `55.56% NEUTRAL`, `h=14` `54.32% NEUTRAL`, `h=19` `61.23% NEUTRAL`, `h=23` `51.04% NEUTRAL`, matching `/api/map/locations` identically (`60.86% NEUTRAL` at `h=18`)
  - `/api/calendar/month` (`Dec 2026`, `Electronic City`): `h=09` produced `22 NEUTRAL, 9 LOW` (`45.7–56.2`), Christmas (`2026-12-25`) `46.6% LOW` vs `2026-12-23` `55.3% NEUTRAL`
  - `/api/journey/plan` (`Indiranagar -> Whitefield`, `car`): HTTP `200` returning live FOSSGIS OSRM routes (`15.58 km / 15.4 min`, `14.58 km / 15.9 min`)
  - `/api/news`: `1` preserved active admin incident, `5` deduplicated canonical Bengaluru official authorities, and `4` curated advisory feed items
- **Automated Chrome DevTools Status**: Blocked by environment (`chrome_devtools` reported `Could not find DevToolsActivePort` at `C:\Users\Karthik G R\AppData\Local\Google\Chrome\User Data\DevToolsActivePort` because host Chrome remote debugging was not enabled).
