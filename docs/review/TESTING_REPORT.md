# TraffiQ — Comprehensive Testing Report (2026-11-29)

Command executed:
```powershell
python -m unittest discover -s tests -v
```
Result: **28 / 28 tests passed (`13.797s`, 0 failures, 0 errors)**.

| Test ID | Module | Test Input / Scenario | Expected Result | Actual Result | Pass / Fail |
|---|---|---|---|---|---|
| T01 | `test_datasets_ml` | Inspect `dataset_inspection_report.json` | All 7 datasets present | All 7 keys verified | **Pass** |
| T02 | `test_datasets_ml` | Load ML model registry & `feature_schema` | All 6 cities registered; zero target leakage | 6 cities verified; no forbidden targets | **Pass** |
| T03 | `test_datasets_ml` | Predict `Koramangala` on `2026-08-15`; invalid area | Valid category & holiday flag; `ValueError` on invalid | Passed | **Pass** |
| T04 | `test_datasets_ml` | Hotspot K-Means report check | 558 junctions, Silhouette > 0.2 | `558` junctions, Silhouette `0.4711` | **Pass** |
| T05 | `test_api_core` | Render all 16 public HTML pages + `/admin` redirect | HTTP 200 for public, 302 for unauth `/admin` | Passed | **Pass** |
| T06 | `test_api_core` | Static CSS/JS/SVG assets + DOM ID integrity | All `getElementById` hooks exist in rendered HTML | Passed | **Pass** |
| T07 | `test_api_core` | Predict across all 6 active cities + CSV export | Valid city-isolated predictions & CSV download | Passed | **Pass** |
| T08 | `test_calendar_advisor` | Republic Day `2026-01-26` & Karnataka DPAR `2026-11-27` | Both detected as holidays & 3-day long weekends | `is_long_weekend=True, len=3` | **Pass** |
| T09 | `test_calendar_advisor` | Leap-year calendar `2024-02` & advisor Q&A | 29 days; forward-chaining rules `R01`, `R07`, `R11` | Passed | **Pass** |
| T10 | `test_ai_knowledge_search` | Forward chaining `R12` closure overrides `LOW` | `R12`, `R04` fired; `R09` suppressed; priority 1 | Passed | **Pass** |
| T11 | `test_ai_knowledge_search` | Backward chaining goal proof | `is_suitable_alternative_available` proven | Passed | **Pass** |
| T12 | `test_ai_knowledge_search` | BFS, Dijkstra, A* on toy graph + BMRCL 88-station graph | Optimal path via Majestic & RV Road; unreachable handled | Passed | **Pass** |
| T13 | `test_ai_knowledge_search` | BMTC route search (Indiranagar -> Whitefield) | Genuine BMTC route numbers returned, `duration_min=None` | Passed | **Pass** |
| T14 | `test_routing_feed_incidents` | Mock 46.5 km/h driving speed returned for walking | Rejected by speed sanity guard (`status='unavailable'`) | Rejected cleanly | **Pass** |
| T15 | `test_routing_feed_incidents` | Bengaluru Metro ok vs Chennai Metro unavailable | Bengaluru ok; Chennai returns `unavailable` (no leak) | Passed | **Pass** |
| T16 | `test_routing_feed_incidents` | Motorcycle mode under OSRM + SSRF/XSS guards | `unsupported` mode; `127.0.0.1`/XSS blocked | Passed | **Pass** |
| T17 | `test_admin_security` | Single-admin setup, 2nd enroll blocked (`403`), CSRF (`403`) | Single admin enforced; CSRF & auth guarded | Passed | **Pass** |
| T18 | `test_admin_security` | Pillow PNG upload, invalid file (`400`), IST expiry & cleanup | Scheduled before start, active during, deleted + image unlinked at expiry | Passed | **Pass** |

## Remaining Environment Notes
- Automated headless Chrome (`chrome_devtools`) could not attach earlier because Chrome remote debugging (`DevToolsActivePort`) was not active on the host. Live external FOSSGIS OSRM mode comparison is verified separately via Python network integration check.
