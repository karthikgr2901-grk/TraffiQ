# TraffiQ Phase 0 Audit Findings & Implementation Plan

**Audit Date**: 2026-11-30 (IST)  
**Scope**: Control Map (`/`), Forecast & Calendar (`/prediction`, `/peak-hours`, `/calendar`), Shared Prediction Service (`/api/forecast`), and Corridor Routing integration. Global Logo, Top Header, and `/journey` UI remain untouched/unregressed.

---

## 1. Reproduced Problems in Current Build

| # | Observed Problem | Verified Evidence (Observed `2026-11-30`) | Root Cause |
|---|---|---|---|
| 1 | `±23.35` fixed confidence interval spans LOW to HIGH | `uncertainty_p80 = 23.35` on Electronic City (`54.1%`), Hebbal (`99.06%`), Koramangala | Single homoscedastic validation P80 quantile applied identically to all zones/hours instead of conditional quantile calibration |
| 2 | Heavily right-censored target (`100.0`) biases regressors | `43.46%` (`3,884 / 8,936`) of Kaggle daily rows equal `100.0`; median `92.39%` | Training plain mean regressors on capped `[0, 100]` scores pulls saturation regimes inward without modeling `P(saturated)` |
| 3 | Cross-tab mismatch & unclear scope | Control Map Electronic City = `54.1%` (hist `54.45%`); Forecast Hosur Rd = `52.15%` (hist `55.2%`); Snapshot = `80.82%` (citywide) | Control Map (`road_name=None`), Forecast (`road_name='Hosur Road'`), Calendar, Peak Hours, and Journey Planner read divergent code paths |
| 4 | Missing staleness warning beyond Aug 2024 | Training CSV ends `2024-08-09`; predicting `2026-11-30` is `+843 days` (~27.7 months) out of sample | No `data_confidence` horizon penalty or "Model trained on data through Aug 2024" banner |
| 5 | `"Peaks Today"` static label & flat `38.57%` (`01:00–05:00`) | `(1..5, 38.57%, jam 2.39%)` flat plateau; `overview.html` hardcodes `Peaks Today` | `_compute_unified_hour_score` hits floor `0.56 + 0.52*(1.5/anchor)**0.58`; UI template omits selected date |
| 6 | Unvalidated daily + BTP 168h composite | Kaggle has daily dates only; BTP GeoJSON has 168h jam share without dates; hourly mean ≠ daily prediction | Heuristic multiplicative `hour_factor` (`0.56..1.236x`) without logit normalization or mean constraint |
| 7 | Mis-calibrated `LOW<50 / NEUTRAL 50–79 / HIGH>=80` | Kaggle quartiles: `Q25=64.29`, `Q50=92.39`, `Q75=100.0` (~63% HIGH, ~14% LOW) | Static thresholds ignore empirical Bengaluru distribution |
| 8 | UI defects across Control Map & Forecast | Duplicate `ovUseLocInlineBtn` + `ovLocateBtn`; mixed 24h (`ovHourSelect`) vs 12h; truncated alert card / oval `MEDIUM` badge; nested scrolls; `"Current Traffic"` dead button | Missing `min-width: 0` / `flex-shrink: 0` on alert rows, duplicated GPS button, unmerged scroll containers |

---

## 2. Phase Execution Plan & Files

- **Phase 1 (Backend Foundation & ML Audit — Tasks 2–3)**:
  - Files: `ml/config.py`, `ml/train.py` (new chronological walk-forward censored-aware pipeline `v2.0.0`), `ml/inference.py`, `app/services/prediction_service.py` (`/api/forecast` unified contract & schema validation), `app/routes/api_public.py`, `tests/test_phase1_contract_and_model.py`.
  - Checkpoints: Contract equality across consumers + walk-forward/holdout metrics JSON + paired-bootstrap ship decision.
- **Phase 2 (Verified Calendar, Events, Weather, Reasons, IST Timing — Tasks 4–6)**:
  - Files: `Data/events/bengaluru_events.json` (DPAR 2026/2027, verified BTP/BDA Ballari Road work, BMRCL ORR Phase 2A, BIEC expos, Bengaluru marathons), `app/providers/events_provider.py`, `app/providers/weather_provider.py` (Open-Meteo API + climatology fallback), `app/utils/time_ist.py`, `app/providers/holidays_provider.py`, `app/services/calendar_service.py`, `app/services/prediction_service.py`.
  - Checkpoints: Reasons exact reconciliation test, time-boundary & cross-timezone tests, event radius/time overlap tests.
- **Phase 3 (Corridor Routing & Alternate Departure Times — Task 7)**:
  - Files: `Data/transit/bengaluru_corridors_osm.json` (verified corridor geometries), `ml/tti_calibration.py`, `app/services/corridor_routing_service.py`, `app/providers/routing.py`.
  - Checkpoints: Overlap/detour filtering (`<=1.4x`), `max(3 min, 10%)` saving gate, zero Google key operation, Google Terms compliance lock.
- **Phase 4 (Remove Current Traffic & Liquid Glass UI — Tasks 1, 8, 9, 10)**:
  - Files: `app/static/css/traffiq.css`, `app/static/js/traffiq-core.js`, `app/static/js/traffiq-map.js`, `app/static/js/traffiq-charts.js`, `app/templates/overview.html`, `app/templates/map.html`, `app/templates/prediction.html`, `app/templates/peak_hours.html`, `app/templates/calendar.html`.
  - Checkpoints: Zero "Current Traffic" references, 12h AM/PM everywhere, responsive layout (360/768/1280/1920 px), zero console errors.
- **Phase 5 (Full Verification, Accessibility & Final Report — Task 11)**:
  - Files: Complete test suite + failure simulation tests + accessibility checks + `docs/` reports.
