# TraffiQ Holiday-Aware Calendar, Hourly Profiling & Best Time Methodology

## 1. Historical Dataset Granularity Verification (`Daily + BTP 168h`)
Inspection of the raw datasets confirms two complementary signals:
1. **`Data/Banglore_traffic_Dataset.csv`**: `8,936` daily records (`2022-01-01` to `2024-08-09`) across `8` Bengaluru areas (`Electronic City`, `Hebbal`, `Indiranagar`, `Jayanagar`, `Koramangala`, `M.G. Road`, `Whitefield`, `Yeshwanthpur`) and `16` roads. It has **daily resolution only** (no `hour` column). Empirical mean congestion is `80.82%` and mean speed is `39.45 km/h` (`43.46%` of rows hit the `100.0` congestion cap).
2. **`Data/bengaluru_hotspots.geojson`**: `558` Bengaluru Traffic Police (BTP) measured junctions, each carrying `168` recurring hour-of-week `jam_share_pct` values (`93,744` hourly observations, Mon 00:00–Sun 23:00), without calendar dates.

### Hourly Modelling Approach (Approach B)
- TraffiQ does **not** fabricate synthetic hourly labels from daily rows.
- `bengaluru_daily` predicts daily road/area baseline congestion from `Banglore_traffic_Dataset.csv`.
- `bengaluru_hourly_junctions` predicts spatial 168-hr junction jam-share patterns from `bengaluru_hotspots.geojson`.
- At inference time (`ml/inference.py`), each area's corridor coordinates (`BENGALURU_ROAD_COORDS`, e.g., both Hosur Road and Silk Board Junction for Electronic City) evaluate `k=5` inverse-distance weighted junctions across 24 hours, normalizing the hour factor relative to **that area's own daytime anchor (`65th percentile` of 08:00–20:00)** so outer-ring corridors (such as Electronic City and Whitefield) retain genuine midnight (`LOW`) vs peak (`NEUTRAL`/`HIGH`) diurnal curves instead of collapsing to a flat `LOW`.
- Every hourly output is explicitly labelled as a **Historical-Profile Estimate (Daily Kaggle ML Baseline + BTP 168-hr Junction Profile)**.

## 2. Karnataka Holidays, Pre/Post-Festival & Long Weekends
- Verified Karnataka public holidays come from Government of Karnataka Notification `No. DPAR 16 HHL 2025` (20 official 2026 holidays including `Makara Sankranti`, `Republic Day`, `Ugadi`, `Basava Jayanti`, `Ganesha Chaturthi`, `Mahanavami`, `Vijayadashami`, `Deepavali / Bali Padyami`, `Kanakadasa Jayanti`, and `Christmas`) merged with `python-holidays` (`IN/KA`) in `app/providers/holidays_provider.py`.
- Features engineered in `ml/feature_engineering.py`:
  - `is_holiday`, `festival_category`, `is_working_day`, `season`, `week_of_year`
  - `is_pre_holiday` (`1d` before), `is_pre_festival_window` (`1–3d` before)
  - `is_post_holiday` (`1d` after), `is_post_festival_window` (`1–3d` after)
  - `is_long_weekend`, `consecutive_off_days`, `is_first_working_day_after_holiday`
- Empirical dataset check (`2022–2024`, `n=8,936`): Holiday days average `79.84%` (`n=524`), Pre-Festival `1–3d` average `81.10%` (`n=1,532`), Post-Festival `1–3d` average `80.98%` (`n=1,538`), Ordinary days average `80.79%` (`n=5,630`). Because day-to-day within-road variance (`std ≈ 15–24`) outweighs subtle calendar shifts, qualitative pre/post-festival travel advisories are surfaced alongside numerical outputs without inventing arbitrary holiday percentages.

## 3. Vectorized Calendar Batch Prediction & Modes
- `app/services/calendar_service.py` calls `predict_bengaluru_calendar_month_batch(...)`, running two vectorized model evaluations for the entire month (one batch daily matrix + one IDW lookup per unique day of week).
- Two modes are exposed in `/calendar`:
  - **Forecast at Selected Hour (`mode=hour`)**
  - **Daily Overview (`mode=daily`)**
- Unified classification thresholds (`ml/preprocessing.py`): **`LOW < 50%`**, **`NEUTRAL 50%–79.9%`**, **`HIGH >= 80%`**, enforced identically across Control Map, Hourly Chart, Best Time, and Calendar.

## 4. Dynamic Best Time Optimization
- Travel Periods (`app/services/prediction_service.py`): `Daytime (08:00 - 21:00)`, `Full Day (00:00 - 24:00)`, `Morning (06:00 - 11:00)`, `Afternoon (12:00 - 16:00)`, `Evening (17:00 - 22:00)`, `Night (22:00 - 05:00)`, and `Custom Time Range`.
- **Window Length**: 2 consecutive hours (`h` to `h+1`).
- **Cost Function**: Mean unified hourly congestion index `(score[h] + score[h+1]) / 2` including verified active/scheduled incident penalties (`CRITICAL +14`, `HIGH +10`, `MEDIUM +6`, `LOW +3`).
- **Current-Day IST Rule**: Elapsed hours in `Asia/Kolkata` are excluded (`now_ist.hour + (1 if now_ist.minute >= 15 else 0)`); if the selected period has completely elapsed today, tomorrow's optimal window inside that same period is recommended cleanly.
- **Backup Window Constraint**: Alternative departure windows are selected strictly within the user's chosen travel period (`>= 3h` separation from the primary window).
- **Cache Invalidation**: Cache keys include city, area, road, date, period, bounds, active model version, incident signature, and IST hour bucket, invalidated automatically via `invalidate_prediction_cache()`.
