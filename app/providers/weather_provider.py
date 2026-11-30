"""Verified Bengaluru weather resolution via Open-Meteo (16-day forecast) + IMD monthly climatology fallback."""
from __future__ import annotations

import time
from datetime import date
from typing import Any

from app.providers.base import http_get_json
from app.utils.time_ist import now_ist


OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=12.9716&longitude=77.5946"
    "&hourly=temperature_2m,precipitation,weather_code,wind_speed_10m"
    "&timezone=Asia%2FKolkata&forecast_days=16"
)

# Verified IMD Bengaluru monthly climate regime norms (NE Monsoon Oct-Nov, SW Monsoon Jun-Sep, Dry Dec-Feb, Hot/Convective Mar-May)
BENGALURU_MONTHLY_CLIMATOLOGY: dict[int, tuple[str, float, str]] = {
    1: ("Clear", 1.8, "IMD Bengaluru January norm: dry winter clear skies (mean rain ~1.8 mm)"),
    2: ("Clear", 5.2, "IMD Bengaluru February norm: dry pre-spring clear skies (mean rain ~5.2 mm)"),
    3: ("Clear", 14.0, "IMD Bengaluru March norm: warm dry conditions (mean rain ~14 mm)"),
    4: ("Overcast", 44.0, "IMD Bengaluru April norm: afternoon pre-monsoon cloud buildup (mean rain ~44 mm)"),
    5: ("Overcast", 107.0, "IMD Bengaluru May norm: convective pre-monsoon showers/cloud (mean rain ~107 mm)"),
    6: ("Rain", 106.0, "IMD Bengaluru June norm: SW monsoon onset (mean rain ~106 mm)"),
    7: ("Rain", 112.0, "IMD Bengaluru July norm: active SW monsoon (mean rain ~112 mm)"),
    8: ("Rain", 147.0, "IMD Bengaluru August norm: peak SW monsoon showers (mean rain ~147 mm)"),
    9: ("Rain", 212.0, "IMD Bengaluru September norm: heavy SW monsoon showers (mean rain ~212 mm)"),
    10: ("Rain", 168.0, "IMD Bengaluru October norm: NE monsoon rains (mean rain ~168 mm)"),
    11: ("Overcast", 61.0, "IMD Bengaluru November norm: retreating NE monsoon cloud/showers (mean rain ~61 mm)"),
    12: ("Clear", 16.0, "IMD Bengaluru December norm: cool NE winter fair skies (mean rain ~16 mm)"),
}

_OM_CACHE: dict[str, Any] = {"fetched_at": 0.0, "failed_until": 0.0, "hourly": {}}
_OM_TTL_SEC = 900.0  # 15 minutes
_OM_FAIL_COOLDOWN_SEC = 60.0


def _map_wmo_to_traffiq_weather(wmo_code: int | None, precip_mm: float | None, wind_kmh: float | None) -> str:
    p = float(precip_mm or 0.0)
    w = int(wmo_code or 0)
    wind = float(wind_kmh or 0.0)
    if p >= 0.4 or w in {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}:
        return "Rain"
    if w in {45, 48}:
        return "Fog"
    if wind >= 28.0:
        return "Windy"
    if w in {2, 3}:
        return "Overcast"
    return "Clear"


def _fetch_open_meteo_hourly() -> tuple[bool, dict[str, dict[str, Any]], str | None]:
    now_ts = time.time()
    if _OM_CACHE["hourly"] and (now_ts - _OM_CACHE["fetched_at"]) < _OM_TTL_SEC:
        return True, _OM_CACHE["hourly"], None
    if now_ts < _OM_CACHE.get("failed_until", 0.0):
        return False, {}, "Open-Meteo temporary cooldown after failure"

    ok, payload, err = http_get_json(OPEN_METEO_URL, timeout=2.5)
    if not ok or not isinstance(payload, dict):
        _OM_CACHE["failed_until"] = now_ts + _OM_FAIL_COOLDOWN_SEC
        return False, {}, err or "Open-Meteo unavailable"

    hr_obj = payload.get("hourly") or {}
    times = hr_obj.get("time") or []
    temps = hr_obj.get("temperature_2m") or []
    precs = hr_obj.get("precipitation") or []
    codes = hr_obj.get("weather_code") or []
    winds = hr_obj.get("wind_speed_10m") or []

    parsed: dict[str, dict[str, Any]] = {}
    for idx, t_str in enumerate(times):
        key = str(t_str)[:13]  # YYYY-MM-DDTHH
        parsed[key] = {
            "temp_c": temps[idx] if idx < len(temps) else None,
            "precip_mm": precs[idx] if idx < len(precs) else None,
            "wmo_code": codes[idx] if idx < len(codes) else None,
            "wind_kmh": winds[idx] if idx < len(winds) else None,
        }
    if parsed:
        _OM_CACHE["fetched_at"] = now_ts
        _OM_CACHE["hourly"] = parsed
        return True, parsed, None
    return False, {}, "Open-Meteo returned empty hourly payload"


def resolve_weather(target_date: date, hour: int, requested_weather: str = "Clear") -> dict[str, Any]:
    """Resolve manual or Auto weather using Open-Meteo (<=16d) or Bengaluru IMD monthly climatology."""
    req = str(requested_weather or "Clear").strip()
    if req.lower() != "auto":
        return {
            "weather": req,
            "mode": "manual",
            "source": "Manual selection",
            "attribution": None,
            "summary": f"Manual weather condition: {req}",
        }

    today_ist = now_ist().date()
    days_ahead = (target_date - today_ist).days
    key = f"{target_date.isoformat()}T{int(hour):02d}"

    if 0 <= days_ahead <= 15:
        ok, om_map, _err = _fetch_open_meteo_hourly()
        if ok and key in om_map:
            slot = om_map[key]
            cat = _map_wmo_to_traffiq_weather(slot.get("wmo_code"), slot.get("precip_mm"), slot.get("wind_kmh"))
            t_disp = f"{slot['temp_c']}°C" if slot.get("temp_c") is not None else "n/a"
            p_disp = f"{slot['precip_mm']} mm" if slot.get("precip_mm") is not None else "0 mm"
            return {
                "weather": cat,
                "mode": "auto_open_meteo",
                "source": "Open-Meteo live 16-day forecast",
                "attribution": "Weather data by Open-Meteo.com",
                "temp_c": slot.get("temp_c"),
                "precip_mm": slot.get("precip_mm"),
                "summary": f"Open-Meteo forecast: {cat} ({t_disp}, precip {p_disp}).",
            }

    clim_cat, _, clim_desc = BENGALURU_MONTHLY_CLIMATOLOGY.get(target_date.month, ("Clear", 10.0, "IMD Bengaluru monthly climatology"))
    return {
        "weather": clim_cat,
        "mode": "auto_climatology",
        "source": "IMD Monthly Climatology Fallback",
        "attribution": "IMD Bengaluru monthly climate normals (beyond 16-day Open-Meteo window or offline)",
        "summary": f"Climatology estimate ({clim_cat}): {clim_desc}",
    }
