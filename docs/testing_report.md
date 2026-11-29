# TraffiQ Software Testing Report

## 1. Automated Backend, ML, Security & Template Verification
Command executed:
```powershell
python -m unittest discover -s tests -v
```
Result: **21 passed, 0 failed** (14.217s).

### Test Coverage Breakdown
- `tests/test_datasets_ml.py` (6 tests):
  - Dataset inspection metadata coverage across all 7 source files
  - Model registry presence for all 6 cities (`bengaluru`, `chennai`, `delhi`, `hyderabad`, `mumbai`, `pune`)
  - Bengaluru daily + holiday prediction & invalid location rejection
  - Target-leakage prevention check on `feature_schema`
  - Model version activation/rollback roundtrip (`v1.0.0`)
  - Hotspot clustering report integrity (558 junctions, Silhouette > 0.2)
- `tests/test_api_core.py` (5 tests):
  - HTTP 200 verification for all 16 public page routes + HTTP 302 auth redirect on `/admin`
  - Static asset HTTP 200 checks (`/static/css/traffiq.css`, `traffiq-core.js`, `traffiq-map.js`, `traffiq-charts.js`, `favicon.svg`) and rendered DOM ID integrity check across all templates
  - Multi-city prediction isolation across all 6 active cities
  - Historical analytics summary & CSV export (`text/csv`)
  - Unknown city error handling (404 / 400)
- `tests/test_calendar_advisor.py` (3 tests):
  - Verified Indian state holiday detection (`2026-01-26` Republic Day -> 3-day official long weekend) and non-holiday workday check
  - Monthly calendar API leap-year verification (`2024-02` -> 29 days)
  - Explainable AI advisor rule triggers (`RULE_1_HIGH_TRAFFIC`, `RULE_9_LONG_WEEKEND_CONTEXT`, `RULE_11_UNSUPPORTED`) and natural-language Q&A
- `tests/test_routing_feed_incidents.py` (5 tests):
  - Dataset-backed geocoding (`Indiranagar`)
  - Rejection of identical origin/destination (HTTP 400)
  - Honest `unsupported` status for `motorcycle` under OSRM and `unavailable` status for `metro` without GTFS/OTP
  - Official feed source registry verification with zero fabricated posts
  - SSRF blocking (`127.0.0.1`, `169.254.169.254`, `file://`) and XSS escaping
- `tests/test_admin_security.py` (2 tests):
  - CSRF rejection (403) and unauthenticated `/api/admin/overview` rejection (401)
  - End-to-end single-admin workflow: first-time single admin creation without secret key, second-admin rejection (403), wrong-password rejection (401), valid login, incident creation/publication, AI advisor `RULE_5_CLOSURE_WARNING`, incident resolution, new city registration (`mysuru`), CSV dataset validation upload, audit log recording, and logout

## 2. Live Browser QA Status
- **Status**: Blocked by environment (`chrome_devtools` reported `Could not find DevToolsActivePort` because Google Chrome remote debugging was not active on the host).
- **Mitigation**: Rendered HTML across all 16 public pages and `/admin/login`, static asset serving, and every JS-referenced `getElementById(...)` hook were verified programmatically in `test_static_assets_and_template_dom_ids`.
