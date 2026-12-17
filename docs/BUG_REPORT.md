# TraffiQ — Root-Cause Bug & Gap Analysis Report

Date: 2026-11-29  
Scope: Inspection of existing `D:\TraffiQ 1` backend, ML pipelines, provider integrations, and frontend screenshots prior to college AI review (2026-11-30).

---

## BUG-01: Prediction Request `"signal is aborted without reason"` & Stuck AI Skeleton Loader
- **Affected Page**: Operational Overview (`/`, `app/templates/overview.html`, `app/static/js/traffiq-core.js`)
- **Steps to Reproduce**:
  1. Open `/` and trigger overlapping prediction/area/city updates or click **Run Prediction** while initial forecast loads.
- **Expected Behaviour**: Obsolete requests are superseded silently without error, loading skeletons always terminate, stale badges are cleared on failure, and genuine errors offer a working Retry action.
- **Actual Behaviour**:
  1. `traffiq-core.js` called `controllers.get(abortKey).abort()` without a reason, causing Chromium to reject `fetch()` with `AbortError: signal is aborted without reason`.
  2. `overview.html` caught the `AbortError` inside `runForecast()` and printed `"signal is aborted without reason"` inside `#ovPredictionDetails`.
  3. `#ovAdvisoryBox` and `#ovHourlyChart` were never cleared in `catch(err)`, leaving `#ovAdvisoryBox` stuck in skeleton loading forever and retaining the previous `#ovPredCategoryWrap` badge (`HIGH`).
- **Root Cause**: Unfiltered `AbortError` handling in `apiFetch` / `runForecast`, lack of monotonic request sequence tracking, and incomplete error cleanup in `catch`.
- **Proposed Fix**:
  - Use explicit abort reason + `err.isAborted` tagging in `traffiq-core.js`.
  - Maintain a monotonic `forecastSeq` counter in `overview.html` (and independent `AbortController` keys per request channel).
  - Ignore `isAborted` errors when superseded; on genuine failures, clear stale category badges (`UNAVAILABLE`), terminate all skeletons, display actionable error text, and provide a **Retry** button.
- **Status**: Resolved & Verified (`33/33` unittest suite passes; live FOSSGIS routing + admin expiry tested).

---

## BUG-08: Repetitive `06:00 - 08:00` Best Time & Cross-Page Category Inconsistency
- **Affected Files**: `app/services/prediction_service.py`, `ml/inference.py`, `app/templates/overview.html`, `app/templates/peak_hours.html`
- **Expected Behaviour**: Best Time varies cleanly across Bengaluru areas, supports Travel Period preferences (`All Day`, `Morning`, `Afternoon`, `Evening`, `Custom`), excludes elapsed hours on today's date in `Asia/Kolkata`, incorporates verified incidents, and uses one consistent `LOW`/`NEUTRAL`/`HIGH` classification across map, panel, chart, and calendar.
- **Root Cause**:
  1. `get_hourly_profile_and_best_time()` searched a fixed `06:00 - 22:00` band where BTP early-morning `06:00-07:00` jam shares (`< 2%`) always beat daytime hours, without travel period filtering or IST current-hour exclusion.
  2. `predict_bengaluru_area()` sampled a single nearest BTP junction (`idxmin`) and kept two unaligned categories (`daily_category` vs `hourly_category`).
- **Fix Applied**:
  1. Switched area hourly inference to `k=5` inverse-distance weighting (`ml/inference.py`) and introduced a unified hour-aware Effective Congestion Index + single authoritative `category` (`<50` LOW, `50-79` NEUTRAL, `>=80` HIGH) across map, chart, advisor, and calendar.
  2. Implemented period-aware Best Time optimization (`all_day` `08:00-21:00`, `morning` `06:00-11:00`, `afternoon` `12:00-16:00`, `evening` `17:00-22:00`, `custom`), IST elapsed-hour exclusion, incident weighting + cache invalidation (`invalidate_prediction_cache()`), and alternative departure windows.
- **Status**: Resolved & Verified in `tests/test_best_time_and_refinement.py` and live `http://127.0.0.1:5000` API checks (`Whitefield -> 13:00 - 15:00`, `M.G. Road -> 08:00 - 10:00`).

---

## BUG-02: Journey Planner Returning Identical Distance & Duration Across Car, Walking, and Cycling
- **Affected Page**: Journey Planner (`/journey`, `app/providers/routing.py`)
- **Steps to Reproduce**: Plan a route in Bengaluru with `Compare Supported Modes` (`car`, `walking`, `cycling`).
- **Expected Behaviour**: Walking (~4.5 km/h) and cycling (~14–16 km/h) follow pedestrian/cycle networks with mode-appropriate durations and distances distinct from car driving routes.
- **Actual Behaviour**: `car`, `walking`, and `cycling` all returned `8.36 km / 10.3 min` (or `6.44 km / 8.3 min` in screenshot).
- **Root Cause**: `app/providers/routing.py` sent `/route/v1/foot/...` and `/route/v1/bicycle/...` to `https://router.project-osrm.org`, whose public demo server runs only the `driving` profile and ignores `/foot/` and `/bicycle/` profile paths (confirmed directly: both `router.project-osrm.org/route/v1/driving` and `/foot` returned `8.36 km, 10.3 min`).
- **Proposed Fix**:
  - Use profile-dedicated FOSSGIS OSRM endpoints (`routing.openstreetmap.de/routed-car`, `/routed-foot`, `/routed-bike`) which verifiedly return distinct mode routes (`8.36 km / 10.3 min` car, `6.38 km / 85.1 min` walk, `6.00 km / 25.3 min` cycle).
  - Add server-side average-speed sanity checks (reject walking `> 9 km/h` or cycling `> 30 km/h`) so driving responses can never be mislabelled as walking or cycling.
- **Status**: Diagnosed -> Implementing in Phase 3.

---

## BUG-03: Missing Verified Namma Metro Graph Search & BMTC Route Network Integration
- **Affected Pages**: Journey Planner (`/journey`), AI Reasoning
- **Expected Behaviour**: Genuine station-to-station BMRCL Namma Metro graph search (Purple, Green, Yellow, Pink Phase 1 lines with official line colours, interchanges, BFS/Dijkstra/A* traces) and verified BMTC route support when dataset available.
- **Actual Behaviour**: Metro/bus always returned `unavailable` because no verified Namma Metro station graph or BMTC GTFS data was seeded.
- **Root Cause**: Missing structured metro graph knowledge base and missing local AI search algorithms (BFS, Dijkstra, A*).
- **Proposed Fix**: Build verified BMRCL Namma Metro graph (`app/ai/metro_graph.py`) with OSM-verified station coordinates and official line colours + implement BFS, Dijkstra, and A* search; integrate verified BMTC GTFS if available or transparent official BMTC linkage.
- **Status**: Diagnosed -> Implementing in Phase 3.

---

## BUG-04: Empty Traffic News, Missing News Image Upload, Source URL, Alternative Route & Auto-Expiry
- **Affected Pages**: Traffic News (`/news`), Admin Portal (`/admin`)
- **Expected Behaviour**: Public Traffic News displays Latest Traffic News, Verified Traffic Alerts, and Official Traffic Feed; administrators can upload validated JPEG/PNG/WebP images, attach Original Source URLs, enter Recommended Alternative Routes, and set start/expiry timestamps (`Asia/Kolkata`) with automatic request-time expiry filtering and DB/image cleanup.
- **Actual Behaviour**: `/news` was empty, image upload did not exist, and expired incidents were marked `expired` rather than cleaned up under a retention policy.
- **Root Cause**: Missing image upload validation/storage, missing UI sections on `/news`, and incomplete expiry cleanup scheduler/hook.
- **Proposed Fix**: Migrate DB safely (`image_path` column), add validated Pillow-checked JPEG/PNG/WebP uploads (5 MB cap), add three clear sections on `/news` + verified Bengaluru BTP/BMRCL/BMTC official social directory, and implement request-time expiry filtering + automatic cleanup of expired temporary news and orphaned images.
- **Status**: Diagnosed -> Implementing in Phase 4.

---

## BUG-05: Admin Portal Clutter & Date Input Overflow
- **Affected Page**: Administrator Portal (`/admin`, `app/templates/admin/dashboard.html`)
- **Expected Behaviour**: Simple, clean publishing form without start/end datetime overflow, and removal of unnecessary technical tabs (`Incident Lifecycle Management`, `Models`, `Audit Log` UI tabs) and global search bar above admin pages.
- **Actual Behaviour**: Start/End `datetime-local` inputs overflowed narrow grid columns; visible UI included Incident Lifecycle table, Models tab, Audit Log tab, and top global search bar.
- **Root Cause**: Grid lacked `min-width: 0` / responsive stacking, and technical admin UI tabs were exposed directly in the admin layout.
- **Proposed Fix**: Simplify `/admin` UI to **Publish Traffic News**, compact **Published News**, **Cities & Datasets**, **Feed Sources**, **Holidays**, and **Sign Out** (preserving internal audit logging and public `/models` evaluation page), and fix `min-width: 0` + responsive form grid.
- **Status**: Diagnosed -> Implementing in Phase 5.

---

## BUG-06: Missing Explicit AI Knowledge Representation & Forward-Chaining Inference Trace
- **Affected Pages**: AI Advisor (`/advisor`), AI & Analytics
- **Expected Behaviour**: Explicit structured Knowledge Base (`City`, `Area`, `Road`, `Prediction`, `Incident`, `Holiday`, `MetroStation`, `MetroLine`), Rule Base (`R01`–`R13`), Forward-Chaining Inference Engine with priority conflict resolution and full inference trace, plus interactive "AI Reasoning and Search" visualization.
- **Actual Behaviour**: `advisor_service.py` used imperative `if/elif` checks rather than an explicit fact-base + forward-chaining engine with traceable rule firings and intermediate conclusions.
- **Root Cause**: Declarative knowledge base and inference engine module (`app/ai/`) had not yet been separated from service code.
- **Proposed Fix**: Implement `app/ai/facts.py`, `app/ai/knowledge_base.py`, `app/ai/rules.py`, `app/ai/inference_engine.py`, `app/ai/search_algorithms.py`, expose `/api/ai/reason` and `/api/ai/search`, and add the interactive **AI Reasoning and Search** demonstration view.
- **Status**: Resolved & Verified (`33/33` unittest suite passes; live FOSSGIS routing + admin expiry tested).

---

## BUG-07: Karnataka 2026 Government Holiday Accuracy
- **Affected Pages**: Traffic Calendar (`/calendar`), Predictor & Advisor
- **Expected Behaviour**: Reflects official Karnataka Government DPAR 2026 Notification (`No. DPAR 16 HHL 2025`), including `Basava Jayanti` (2026-04-20), `Kanakadasa Jayanti` (2026-11-27), `Makar Sankranti` (2026-01-15), and `Deepavali / Bali Padyami` (2026-11-10).
- **Actual Behaviour**: `python-holidays` alone omitted `Basava Jayanti` and `Kanakadasa Jayanti` and had 1–2 day calendar discrepancies on lunar festivals.
- **Root Cause**: Upstream `holidays` library approximation for Indian state lunar holidays.
- **Proposed Fix**: Seed verified Karnataka DPAR 2026 official holidays into `holidays` DB table with source attribution and prioritize verified DB records in `holidays_provider.py` and `feature_engineering.py`.
- **Status**: Resolved & Verified (`38/38` unittest suite passes).

---

## BUG-08: Repetitive `06:00 - 08:00` Best Time & Cross-Page Category Inconsistency
- **Affected Files**: `app/services/prediction_service.py`, `ml/inference.py`, `app/templates/overview.html`, `app/templates/peak_hours.html`
- **Expected Behaviour**: Best Time varies cleanly across Bengaluru areas, supports Travel Period preferences (`Daytime`, `Full Day`, `Morning`, `Afternoon`, `Evening`, `Night`, `Custom`), excludes elapsed hours on today's date in `Asia/Kolkata`, incorporates verified incidents, and uses one consistent `LOW`/`NEUTRAL`/`HIGH` classification across map, panel, chart, and calendar.
- **Root Cause**:
  1. `get_hourly_profile_and_best_time()` searched a fixed `06:00 - 22:00` band where BTP early-morning `06:00-07:00` jam shares (`< 2%`) always beat daytime hours, without travel period filtering or IST current-hour exclusion.
  2. `predict_bengaluru_area()` sampled a single nearest BTP junction (`idxmin`) and kept two unaligned categories (`daily_category` vs `hourly_category`).
- **Fix Applied**:
  1. Switched area hourly inference to multi-point spatial probing + per-area normalized unified hour score and single authoritative `category` (`<50` LOW, `50-79` NEUTRAL, `>=80` HIGH) across map, chart, advisor, and calendar.
  2. Implemented period-aware Best Time optimization (`daytime` `08:00-21:00`, `full_day` `00:00-23:00`, `morning` `06:00-11:00`, `afternoon` `12:00-16:00`, `evening` `17:00-22:00`, `night` `22:00-05:00`, `custom`), IST elapsed-hour exclusion, incident weighting + cache invalidation (`invalidate_prediction_cache()`), and alternative departure windows.
- **Status**: Resolved & Verified in `tests/test_best_time_and_refinement.py` and live `http://127.0.0.1:5000` API checks.

---

## BUG-09: Electronic City Flat `LOW` Across 24 Hours and 31 Calendar Days
- **Affected Files**: `ml/inference.py`, `ml/preprocessing.py`, `app/services/calendar_service.py`, `app/routes/api_public.py`
- **Expected Behaviour**: Electronic City hourly predictions differentiate quiet early-morning windows (`01:00-05:00`, `LOW`) from peak commuter windows (`09:00` morning & `18:00-19:00` evening, `NEUTRAL`/`HIGH`), and `/calendar` shows realistic variation across weekdays, weekends, and holidays matching the single-date prediction page.
- **Root Cause**:
  1. `ml/inference.py` previously normalized BTP `jam_share_pct` by a fixed citywide `20.0` constant, suppressing outer-ring corridors below `50%` `LOW` at all hours.
  2. `BENGALURU_AREA_COORDS["Electronic City"]` omitted key corridor points (`BENGALURU_ROAD_COORDS`, e.g., `Silk Board Junction`).
  3. `/api/map/locations` passed default `road_name` rather than area-wide (`road_name=None`), causing map marker scores to diverge from panel/chart/calendar predictions.
- **Fix Applied**: Added `_resolve_area_probe_points()` across area + corridor coordinates, per-area `65th`-percentile daytime anchor normalization in `_compute_unified_hour_score()`, vectorized `predict_bengaluru_calendar_month_batch()` (`mode=hour|daily`), and `road_name=None` alignment in `/api/map/locations`.
- **Status**: Resolved & Verified (`Electronic City`: `38.6%` LOW at `03:00` -> `55.3%` NEUTRAL at `09:00` -> `61.5%` NEUTRAL at `19:00`; Dec 2026 calendar: `23 NEUTRAL, 8 LOW`).

---

## BUG-10: Karnataka DPAR 2026 Holiday Source Shadowing
- **Affected Files**: `app/seed.py`, `app/providers/holidays_provider.py`
- **Expected Behaviour**: Official `KARNATAKA_DPAR_2026` rows (such as Republic Day `2026-01-26` and Christmas Day `2026-12-25`) carry verified `Karnataka DPAR Notification` provenance even when overlapping federal dates from `python-holidays`.
- **Actual Behaviour**: Seeding used `INSERT OR IGNORE`, leaving earlier federal rows intact and skipping DPAR updates.
- **Root Cause**: `UNIQUE(region, holiday_date, holiday_name)` conflict handling skipped updating `source` and `is_official` metadata on duplicate dates.
- **Fix Applied**: Changed `seed_database()` holiday upsert to `ON CONFLICT(region, holiday_date, holiday_name) DO UPDATE` so all 20 official `KARNATAKA_DPAR_2026` notifications remain authoritative.
- **Status**: Resolved & Verified.

---

## BUG-11: Cropped Traffic News Images & Missing Full-Screen Lightbox
- **Affected Files**: `app/templates/news.html`, `app/static/css/traffiq.css`, `app/services/incident_service.py`
- **Expected Behaviour**: Traffic advisory images uploaded by admins (e.g., BTP diversion maps/banners) render uncropped without cutting off text or route details, remain sharp on upload, and open in a crisp full-screen viewer with zoom/pan controls.
- **Actual Behaviour**: Cards enforced `object-fit: cover; max-height: 220px`, cropping top/bottom advisory text, with no lightbox zoom modal.
- **Root Cause**: Fixed-height `cover` thumbnail styling + conservative JPEG recompression.
- **Fix Applied**: Switched `.tq-news-img` to `object-fit: contain; max-height: 460px`, upgraded Pillow upload preservation (`quality=95, subsampling=0` JPEG / lossless PNG / high-quality WebP), and added the accessible full-screen `#nwLightbox` modal (`+`, `-`, `0`, `Esc`, Open Original, `onerror` fallback).
- **Status**: Resolved & Verified.

---

## BUG-12: Duplicate Authority Cards in Official Feeds
- **Affected Files**: `app/seed.py`, `app/templates/feed.html`
- **Expected Behaviour**: Each Bengaluru traffic agency appears once as a unified authoritative card combining its official website and verified X handle.
- **Actual Behaviour**: Separate rows for BTP/BMRCL/BMTC websites and X accounts rendered redundant agency cards.
- **Fix Applied**: Deduplicated `feed_sources` to 5 canonical Bengaluru organizations (`Bengaluru Traffic Police (BTP)`, `Bengaluru City Police (BCP)`, `BMRCL (Namma Metro)`, `BMTC (Bengaluru Metropolitan Transport Corp)`, `Bangalore Development Authority (BDA)`) with grouped Website + X links and seeded 4 curated advisory items in `feed_items`.
- **Status**: Resolved & Verified.


---

## BUG-13: Koramangala Midnight (`12:00 AM - 1:00 AM`) `93.5% HIGH`, Paradoxical `8:00 AM - 10:00 AM` Best Time & Hardcoded Context Deltas
- **Affected Files**: `ml/inference.py`, `app/providers/weather_provider.py`, `app/services/prediction_service.py`, `app/services/calendar_service.py`
- **Steps to Reproduce**:
  1. Select `Koramangala`, date `2026-12-18`, time `12:00 AM - 1:00 AM` (`hour=0`) via `/api/forecast`.
  2. Observe previous behaviour returning `~93.5% HIGH` at midnight while recommending `8:00 AM - 10:00 AM` (`~98.5%`) as Best Time.
- **Root Cause**:
  1. In Kaggle daily data, `75.95%` of `Koramangala` rows hit `100.0` saturation (`daily mean = 93.99%`), whereas BTP `558`-junction `168-hour` hourly telemetry measures only `0.79%–0.87%` jam share from `00:00–05:00` vs `9.76%–25.36%` during peak daytime rush. `_build_smoothed_logit_24h_curve()` forced `mean(hourly[0..23]) == daily_baseline`, mathematically pinning midnight to `~93.5%`.
  2. `/api/forecast` defaulted `period="daytime"` (`08:00–21:00`) even when the user requested `00:00 AM`, causing daytime morning slots (`~98.5%`) to be surfaced as "best" for a midnight trip.
  3. `_operational_context_deltas()` applied hardcoded numeric boosts (`+3.0` Rain, `+2.0` Fog, `+3.5` Roadwork) unsupported by historical data (`Rain -0.751 pp`), and `weather_provider.py` returned monthly climatology beyond 16 days without marking forecast unavailable.
- **Implemented Correction**:
  1. Anchored `_build_smoothed_logit_24h_curve()` bisection mean over **active daytime hours (`08:00–21:00`)** with calibrated steepness (`beta=1.25, eps=0.25`) and removed arbitrary `dow==6`/holiday multipliers. Koramangala `00:00` now predicts **`~32.4–44.8% LOW`** while retaining `09:00` (`~93.0% HIGH`) and `18:00` (`~97.0% HIGH`).
  2. Added practical `"around_selected"` Best Time window (`[hour-3 .. hour+5]`) as `/api/forecast` default (`midnight 00:00` suggests `3:00 AM - 5:00 AM`) plus explicit `all_high` warning when every slot in a period is saturated `HIGH`.
  3. Zeroed unfounded numeric context boosts (`+0.0` weather/unmeasured roadwork) and integrated verified 16-day Open-Meteo area forecasts with explicit `Weather forecast unavailable` beyond horizon.
- **Actual Test Result**: Verified in `tests/test_best_time_and_refinement.py::test_koramangala_midnight_low_and_all_high_honest_best_time`, `test_temporal_hours_electronic_city_varies_not_flat_low`, and live API assertions (`60 / 60` unit tests passing).


---

## BUG-14: Repetitive `8:00 AM - 10:00 PM` Peak Hours Cards, Identical `6:00 AM - 8:00 AM` Suggestions & ORR Construction Over-Matching
- **Affected Files**: `app/services/prediction_service.py`, `app/providers/events_provider.py`, `app/templates/peak_hours.html`, `app/templates/base.html`
- **Steps to Reproduce**:
  1. Open `/peak-hours` for `Koramangala` or other high-baseline areas across `Next 7 Days`.
  2. Observe identical daily cards (`Daytime heavy traffic`, `8:00 AM - 10:00 PM`, `6:00 AM - 8:00 AM`, and `BMRCL Phase 2A ORR Corridor Works` attached regardless of inner corridor separation).
- **Root Cause**:
  1. On high-volume areas, `hourly_bands[hr]` remained `HIGH` continuously across `08:00..21:00`, merging into a single `8:00 AM - 10:00 PM` block every day while `non_peak_hrs` always settled on `6:00 AM - 8:00 AM`.
  2. `find_matching_events()` used a `6.5 km` radius on `bmrcl_orr_blue_line_works` without separating `corridor` matches (`<= 2.5 km`) from distant `nearby` notices.
  3. No consecutive-day grouping existed for days sharing identical conditions.
- **Implemented Correction**:
  1. Redesigned `/peak-hours` as **Traffic Insights** (`Traffic Insights & Calendar`), removed repetitive top departure KPI boxes, added sub-period Morning/Midday/Evening BTP telemetry analysis, structured `contributing_factors`, grouped consecutive identical days (`"Today – Tomorrow (2 days)"`), separated direct restrictions from `nearby` (`~4.7 km away`) advisories in `events_provider.py`, and wired direct `Find Alternative Route` / `Explore Metro` / `View on Map` links.
- **Actual Test Result**: Verified in `tests/test_insights_calendar_transport.py::test_traffic_insights_grouping_reasons_and_corridor_specificity` (`63 / 63` passing) and live `/api/peak-hours/upcoming` output (`Koramangala` grouped to 4 cards across 7d, `alerts=[]`, `Electronic City` `NEUTRAL`).

---

## BUG-15: Misleading All-LOW Calendar Appearance at Midnight Default (`2:00 AM`)
- **Affected Files**: `app/services/calendar_service.py`, `app/routes/api_public.py`, `app/templates/calendar.html`
- **Steps to Reproduce**:
  1. Open `/calendar` during late-night IST (`e.g. 2:00 AM`) on `Electronic City`.
  2. Observe default `mode="hour"` showing `LOW` on every single day of the month.
- **Root Cause**: `/api/calendar/month` defaulted to `mode="hour"` evaluating the current late-night IST hour across the entire calendar month instead of summarizing daytime travel conditions.
- **Implemented Correction**:
  1. Set **Daily Travel Outlook (`daily_outlook`)** as default (`0.35 * Morning + 0.25 * Afternoon + 0.40 * Evening`) alongside 4 explicit modes (`morning`, `afternoon`, `evening`, `hour`).
  2. Surfaced `peak_warning` (`Evening MODERATE peak` / `Morning & Evening HIGH rush`) so off-peak daily weights never conceal peak commuter rush windows, and labelled `mode=hour` explicitly (`"Traffic expected at 2:00 AM IST — point-in-time estimate"`).
- **Actual Test Result**: Verified in `tests/test_insights_calendar_transport.py::test_calendar_default_daily_outlook_and_five_modes` (`63 / 63` passing).
