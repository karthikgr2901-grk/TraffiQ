# TraffiQ Holiday-Aware Calendar, Traffic Insights & Best Time Methodology

## 1. Historical Dataset Granularity Verification (`Daily + BTP 168h`)
- **`Data/Banglore_traffic_Dataset.csv`**: `8,936` daily records (`2022-01-01` to `2024-08-09`) across `8` Bengaluru areas (`Electronic City`, `Hebbal`, `Indiranagar`, `Jayanagar`, `Koramangala`, `M.G. Road`, `Whitefield`, `Yeshwanthpur`) and `16` corridors (`43.48%` saturated at `100.0`, daily mean `80.82%`, mean speed `39.45 km/h`).
- **`Data/bengaluru_hotspots.geojson`**: `558` BTP junctions (`93,744` hour-of-week `jam_share_pct` observations).
- Daytime-anchored logit 24-hour fusion (`ml/inference.py`, anchored across `08:00–21:00`) keeps overnight `12:00 AM–5:00 AM` estimates realistically `LOW` (`Koramangala 00:00 = 37.0% LOW`) while preserving morning/evening peaks (`90.7%–96.6% HIGH`).

---

## 2. 5-Mode Daily Travel Outlook Calendar (`/calendar`, `app/services/calendar_service.py`)
1. **`Daily Travel Outlook` (`daily_outlook`, DEFAULT)**: Weighted daytime commute aggregation (`0.35 * Morning (9 AM) + 0.25 * Afternoon (2 PM) + 0.40 * Evening (6 PM)`) + explicit `peak_warning` badges (`Evening MODERATE peak`, `Morning & Evening HIGH rush`) so severe rush windows are never masked by an average.
2. **`Morning Traffic` (`morning`)**: `7:00 AM – 11:00 AM IST` rush period.
3. **`Afternoon Traffic` (`afternoon`)**: `12:00 PM – 4:00 PM IST` midday window.
4. **`Evening Traffic` (`evening`)**: `5:00 PM – 9:00 PM IST` return rush.
5. **`At Selected Travel Time` (`hour`)**: Point-in-time estimate explicitly banner-labelled (e.g., `"Traffic expected at 2:00 AM IST — point-in-time estimate, not full-day outlook"`).

### Interactive 3D Date Tiles, Weather Horizon & Events Panel (`calendar.html`)
- Translucent Liquid Glass tiles (`LOW` green, `MOD` amber, `HIGH` red) with subtle desktop CSS `perspective(960px)` hover depth, press feedback, `@media (prefers-reduced-motion: reduce)` respect, and stacked mobile layout.
- Open-Meteo `16-day` forecast horizon (`0..15d` shows clear/cloud/rain badges; dates `>16d` explicitly show weather unavailable).
- Clickable **`Upcoming Events, Holidays & Advisories`** sidebar jumps directly to holidays, long weekends, pre-festival eves, curated BIEC/stadium/marathon events, and verified corridor restrictions.

---

## 3. Non-Repetitive Traffic Insights (`/peak-hours`, `/api/peak-hours/upcoming`)
- Consecutive days sharing identical traffic band, dominant rush window, calendar flags, rain outlook, and direct alerts are consolidated cleanly (`"Today – Tomorrow (2 days)"`).
- Evidence factors distinguish historical BTP peak telemetry, weekday/weekend/holiday context, Open-Meteo weather advisories, verified direct corridor alerts, and muted `nearby` corridor notices (`relevance_scope="nearby"`).
- Primary actions link directly to **Find Alternative Route** (`/journey`), **Explore Metro**, and **View on Map** (`/`).
