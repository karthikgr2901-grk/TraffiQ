# TraffiQ Weather Integration Specification (Open-Meteo 16-Day Horizon)

**Module**: `app/providers/weather_provider.py`  
**Provider**: Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`)  
**Attribution**: `Weather data by Open-Meteo.com`  
**Time Zone**: `Asia/Kolkata` (`IST`)

---

## 1. API Query & Supported Parameters
TraffiQ queries hourly meteorological variables for each Bengaluru area's representative centroid `(lat, lon)` using:
- `hourly=temperature_2m,precipitation,precipitation_probability,rain,relative_humidity_2m,visibility,weather_code,wind_speed_10m`
- `timezone=Asia%2FKolkata`
- `forecast_days=16`
- `GET` timeout `5s` with in-memory TTL cache (`_WEATHER_TTL_SEC = 1800`, 30 minutes) and `clear_weather_cache()` test hook.

Two entry points expose this data:
1. `resolve_weather(target_date, target_hour, lat, lon, manual_weather=None)`: resolves the single requested `(date, hour)` IST slot for Control Map & `/api/forecast`.
2. `get_weather_range_map(lat, lon)`: returns all `0..15` upcoming hourly/daytime slots keyed by `"YYYY-MM-DDTHH"` for batch rendering inside **Upcoming Peak Hours (`/peak-hours`)** and **Traffic Calendar (`/calendar`)**.

---

## 2. Forecast Horizon & Lead-Time Honesty Policy
| Lead Time (`days_ahead = target_date - today_ist`) | `mode` | `available` | UI & API Behaviour |
|---|---|---|---|
| `0 <= days_ahead <= 6` | `forecast` (`short_range`) | `True` | Live hourly Open-Meteo temperature (`°C`), precipitation (`mm`, `%`), wind (`km/h`), visibility (`km`), WMO condition badge, and practical commuter advisory. |
| `7 <= days_ahead <= 15` | `forecast` (`extended_outlook`) | `True` | Live extended Open-Meteo daily/hourly outlook with explicit extended-lead confidence note. |
| `days_ahead < 0` or `days_ahead > 15` | `unavailable` | `False` | Explicitly sets `condition = "Weather forecast unavailable"` and `summary = "Weather forecast is unavailable beyond the 16-day forecast horizon; traffic prediction continues using historical patterns."` — **never** substitutes synthetic numbers or masquerades historical monthly climatology as a daily weather forecast. |
| Network / Timeout Error | `unavailable` | `False` | Degrades cleanly without exceptions or crashing predictions; marks weather unavailable. |

---

## 3. Why Weather Does Not Inflate Traffic Numerically (`+0.0 pts`)
Empirical within-corridor residual audit on `Data/Banglore_traffic_Dataset.csv` (`N=8,936`, 2022–2024) established:
- `Rain` (`n=827`): `-0.751` pp vs corridor mean (`std = 20.677`)
- `Fog` (`n=959`): `+0.762` pp (`std = 19.990`)
- `Overcast` (`n=1,296`): `-0.387` pp
- `Windy` (`n=428`): `+0.960` pp
- Experiment C (`ml/train_v2.py` `v2.1.0`): adding historical `weather_conditions` + `has_roadwork` degraded or failed to improve out-of-sample holdout MAE across `HistGradientBoosting` (`16.1950 -> 16.2061`), `RandomForest` (`16.0228 -> 16.0439`), and `ExtraTrees` (`15.9951 -> 16.0540`).

Accordingly, `_operational_context_deltas()` in `ml/inference.py` applies **`0.0` numeric points** for weather/unmeasured roadwork rather than arbitrary `+3.0`/`+2.0` multipliers. When Open-Meteo forecasts rain, low visibility, thunderstorms, or heavy wind, TraffiQ presents **qualitative commuter travel advisories** (e.g., extra travel buffer for rain / low visibility) alongside real numerical meteorological metrics.
