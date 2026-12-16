# TraffiQ Holiday-Aware Calendar, Hourly Profiling & Best Time Methodology

## 1. Historical Dataset Granularity Verification (`Daily + BTP 168h`)
Inspection of the raw datasets confirms two complementary signals:
1. **`Data/Banglore_traffic_Dataset.csv`**: `8,936` daily records (`2022-01-01` to `2024-08-09`) across `8` Bengaluru areas (`Electronic City`, `Hebbal`, `Indiranagar`, `Jayanagar`, `Koramangala`, `M.G. Road`, `Whitefield`, `Yeshwanthpur`) and `16` roads (`43.48%` rows saturated at `100.0`, daily mean `80.82%`, mean speed `39.45 km/h`).
2. **`Data/bengaluru_hotspots.geojson`**: `558` Bengaluru Traffic Police (BTP) measured junctions carrying `168` recurring hour-of-week `jam_share_pct` observations (`93,744` hourly values, Mon 00:00–Sun 23:00).

### Daytime-Anchored Hourly Profile Fusion (`ml/inference.py`)
- TraffiQ never fabricates synthetic hourly labels from daily rows.
- Rather than forcing `mean(hourly[0..23]) == daily_baseline` (which previously pinned `Koramangala` at `12:00 AM` to `93.5% HIGH`), `_build_smoothed_logit_24h_curve()` now anchors the bisection offset across **active daytime travel hours (`08:00–21:00`)** with calibrated steepness (`beta=1.25, eps=0.25`).
- Verified across all 8 areas (`[00:00, 03:00, 09:00, 18:00]`):
  - `Koramangala`: `32.4% LOW`, `23.2% LOW`, `93.0% HIGH`, `97.0% HIGH`
  - `Indiranagar`: `19.7% LOW`, `13.3% LOW`, `80.1% NEUTRAL`, `92.8% HIGH`
  - `M.G. Road`: `40.4% LOW`, `14.9% LOW`, `89.0% HIGH`, `97.0% HIGH`
  - `Hebbal`: `11.4% LOW`, `7.6% LOW`, `84.8% NEUTRAL`, `93.4% HIGH`
  - `Electronic City`: `7.6% LOW`, `4.9% LOW`, `52.0% LOW`, `74.3% NEUTRAL`

---

## 2. Verified Karnataka Holidays, Events & Open-Meteo 16d Weather
- **Holidays**: Merged official `KARNATAKA_DPAR_2026` (`No. DPAR 16 HHL 2025`), `KARNATAKA_DPAR_2027` (`No. DPAR 12 HHL 2026`), and `python-holidays` (`IN/KA`).
- **Curated Events (`Data/events/bengaluru_events.json`)**: Verified fixtures (`Sree Kanteerava ISL`, marathons, `BIEC` expos) and civic works surfaced transparently (`Context (impact not quantified)` without invented percentages).
- **16-Day Weather Horizon (`app/providers/weather_provider.py`)**: Real Open-Meteo weather icons, precipitation probabilities, and commuter advisories populate inside `0–15` days ahead (`mode="forecast"`); dates beyond 16 days display `Weather forecast unavailable` cleanly.

---

## 3. Consistent Multi-Mode Calendar & Upcoming Peak Hours
- **Traffic Calendar (`/calendar`, `app/services/calendar_service.py`)**:
  - Modes: `At selected travel time (hour)`, `Morning`, `Evening`, `Daily baseline`.
  - Click any date to open an animated Liquid Glass detail drawer (`alerts`, `events`, upcoming `weather`, holiday badges, and `Open Map` / `Plan Route` deep links).
- **Upcoming Peak Hours (`/peak-hours`, `/api/peak-hours/upcoming`)**:
  - Groups contiguous rush blocks into upcoming `Today`, `Tomorrow`, `Next 7 Days`, or `Next 14 Days` schedules with time-of-day filters, weather indicators, active alerts, and verified calendar flags.

---

## 4. Practical Best Time Optimization (`around_selected` & Honest Warnings)
- **`around_selected` default on `/api/forecast`**: Evaluates `[selected_hour - 3 .. selected_hour + 5]` around the commuter's requested departure time (preventing `12:00 AM` queries from recommending `8:00 AM - 10:00 AM` higher daytime peaks).
- **`all_high` Honest Notice**: If every eligible window inside a chosen period remains `HIGH (>= 85.0%)`, TraffiQ flags `"Heavy traffic is expected throughout your selected travel period. The suggested time has relatively lower predicted congestion."` rather than pretending the suggested slot is clear.
- **IST Current-Day Rule**: Elapsed hours in `Asia/Kolkata` are excluded (`now_ist.hour + (1 if now_ist.minute >= 15 else 0)`), falling back cleanly to tomorrow's matching window when the period has elapsed today.
