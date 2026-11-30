# TraffiQ Final Engineering Verification Report

**Date**: 2026-11-30 (Asia/Kolkata IST)  
**Scope**: Control Map (`/` & `/map`), Forecast & Calendar (`/prediction`, `/peak-hours`, `/calendar`), Single Shared Prediction Service (`/api/forecast`), Corridor Routing (`/api/routes/alternatives`), and Liquid Glass UI/UX.

---

## 1. Root Causes Fixed & Architecture Upgrades

1. **Single Shared Prediction Service & Typed Schema (`/api/forecast`)**:
   - Unified `Control Map`, `Traffic Forecast`, `Peak Hours`, `Traffic Calendar`, and `Journey Planner` onto `app/services/prediction_service.py` -> `ml/inference.py`.
   - Zero cross-tab divergence verified (`Electronic City` & `Whitefield` markers match `/api/forecast`, `/api/predict`, `/api/predict/hourly`, and `predict_zone_congestion_for_journey`).
2. **Empirically Calibrated Thresholds (`ml/config.py`)**:
   - Replaced arbitrary `<50 / 50–79 / >=80` (which placed 62.2% of Kaggle Bengaluru rows in HIGH) with quantile-anchored thresholds on `N=8,936`: **`LOW < 60.0`** (21.8th pct), **`MODERATE (NEUTRAL) 60.0–84.9`** (21.0%), **`HIGH >= 85.0`** (57.2% heavy bottleneck regime).
3. **Chronological Walk-Forward Validation & Split-Conformal Uncertainty (`ml/train_v2.py` -> `v2.0.0`)**:
   - 4 expanding chronological CV folds + untouched ~4-month holdout (`2024-04-01` to `2024-08-09`, 1,225 rows).
   - Split-conformalized `(0.15, 0.85)` quantile bands (`conformal_pad = 0.0`, empirical holdout coverage **`84.65%`**, mean interval width **`38.01` pts**, zone-specific instead of constant `±23.35`).
   - Isotonic-calibrated `P(HIGH >= 85.0)` classifier (holdout Brier score **`0.1857`**).
   - **Paired-Bootstrap Ship Gate (`B=1,000`)**: `HistGradientBoosting_Median` lowered MAE (`14.278` vs baseline `15.950`) solely by pinning ceiling-saturated corridors to `100.0`, degrading RMSE by `+1.138` (`21.849` vs `20.711`); expected-value ML candidates (`Ridge`, `HGBR_Mean`, `TwoPartCensored_HGB`) did not significantly beat `AreaRoadWeekdayMonthBaseline` (`HierarchicalGroupBaseline`). Therefore **`AreaRoadWeekdayMonthBaseline`** was honestly shipped.
4. **Mean-Constrained Logit 24-Hour Curve (`ml/inference.py`)**:
   - Replaced flat overnight floor (`38.57%`) and unbounded multiplier (`99.06%`) with circular-smoothed log-odds curves constrained by bisection so `mean(hourly[0..23]) == daily_baseline`.
5. **Verified Data, Reconcilable Additive Reasons & IST 12h Timing**:
   - Seeded **`KARNATAKA_DPAR_2027`** (`DPAR 12 HHL 2026`) alongside `DPAR 16 HHL 2025` across 12+ months (`Data/events/bengaluru_events.json` w/ BIEC expos, Kanteerava ISL, marathons, Ballari Rd & BMRCL Phase 2A ORR roadworks; unquantified events labelled `"Context (impact not quantified)"`).
   - Added **Open-Meteo `Auto` weather** (next 16 days w/ `Weather data by Open-Meteo.com` attribution) + IMD monthly climatology fallback + curated `Auto` roadwork detection + `<= 4` additive reason rows reconciling strictly to `expected_value`.
   - Standardized IST 12-hour AM/PM labels (`"9:00 PM - 10:00 PM"`, `"11:00 PM - 12:00 AM"`), defaulting to next full IST hour.
6. **Corridor Alternatives, TTI Calibration & Google ToS Lock**:
   - Calibrated monotone isotonic `TTI(congestion)` curve on 8,936 Kaggle rows (`ml/tti_calibration.py`).
   - Filtered parallel OSRM/via-waypoint corridors (`<= 1.4x` detour, `< 80%` overlap), `-40 min` departure shifts, and Namma Metro via `max(3 min, 10%)` saving gate (`likely` / `possible`) or `"Your main route is already the best option at this time."`.
   - Enforced Google Routes API disablement unless Google basemap + keys are active.
7. **Liquid Glass UI & Accessibility (`overview.html`, `map.html`, `prediction.html`, `peak_hours.html`, `calendar.html`, `traffiq.css`)**:
   - Completely removed `"Current Traffic"` toggle, duplicate inline GPS button, hardcoded `"Peaks Today"`, nested scrollbars traps, squished alert badges, and nested `backdrop-filter`.
   - Added light desaturated OSM filter (`saturate(0.45)`), WCAG AA scrims, `@supports not` & `@media (prefers-reduced-transparency: reduce)` fallbacks, 80% CQR shaded charts + accessible `<details>` data tables, leaving `/journey` and global SVG logos untouched.

---

## 2. Unsupported / Unverified Items Logged Honestly

- **Future Event Traffic Multipliers**: Stadium matches (`Sree Kanteerava ISL`), `BIEC` expos, and marathons carry no verified official hourly traffic multiplier dataset; surfaced as **`"Context (impact not quantified)"`** without synthetic uplift.
- **Beyond Aug 2024 Dataset Horizon**: Training CSV ends `2024-08-09`; all forecasts for Nov 2026–Dec 2027 prominently display `data_confidence: Low` and **`"Model trained on data through Aug 2024"`**.
- **Google Live Traffic Layer & Google Routes on OSM**: Intentionally omitted/locked under OSM/Leaflet default configuration (`GOOGLE_MAPS_*` unset and Google ToS prohibits Google Routes over non-Google tiles).
- **16-Day Weather Horizon**: Open-Meteo covers 16 days ahead; further dates cleanly state IMD monthly climatology fallback.
