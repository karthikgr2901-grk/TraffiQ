"""Verified Bengaluru weather resolution via Open-Meteo (<=16-day forecast) with honest horizon bounds."""
from __future__ import annotations

import time
from datetime import date, datetime
from typing import Any

from app.providers.base import http_get_json
from app.utils.time_ist import IST_TZ, now_ist


OPEN_METEO_BASE = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat:.4f}&longitude={lon:.4f}"
    "&hourly=temperature_2m,precipitation,precipitation_probability,rain,relative_humidity_2m,visibility,weather_code,wind_speed_10m"
    "&timezone=Asia%2FKolkata&forecast_days=16"
)

# Legacy module cache preserved for test patching + per-coordinate cache
_OM_CACHE: dict[str, Any] = {"fetched_at": 0.0, "failed_until": 0.0, "hourly": {}, "retrieved_at_ist": None}
_OM_COORD_CACHE: dict[tuple[float, float], dict[str, Any]] = {}
_OM_TTL_SEC = 900.0  # 15 minutes
_OM_FAIL_COOLDOWN_SEC = 60.0


def _map_wmo_to_traffiq_weather(
    wmo_code: int | None,
    precip_mm: float | None,
    wind_kmh: float | None,
    precip_prob: float | None = None,
    visibility_m: float | None = None,
) -> tuple[str, str]:
    """Map WMO code + physical measurements to (canonical_weather, friendly_label)."""
    p = float(precip_mm or 0.0)
    pp = float(precip_prob or 0.0)
    w = int(wmo_code or 0)
    wind = float(wind_kmh or 0.0)
    vis = float(visibility_m) if visibility_m is not None else None

    if w in {95, 96, 99}:
        return "Rain", "Thunderstorm possible"
    if p >= 2.5 or w in {63, 65, 81, 82}:
        return "Rain", "Moderate to heavy rain expected"
    if p >= 0.4 or w in {51, 53, 55, 56, 57, 61, 66, 67, 80} or pp >= 60.0:
        return "Rain", "Light rain expected"
    if w in {45, 48} or (vis is not None and vis < 1500.0):
        return "Fog", "Mist or low visibility"
    if wind >= 28.0:
        return "Windy", "Breezy / windy conditions"
    if w in {2, 3}:
        return "Overcast", "Cloudy / overcast"
    if w == 1:
        return "Clear", "Mostly clear"
    return "Clear", "Clear skies"


def _build_weather_advisory(
    cat: str,
    friendly: str,
    precip_mm: float | None,
    precip_prob: float | None,
    visibility_m: float | None,
    wmo_code: int | None,
) -> str | None:
    w = int(wmo_code or 0)
    p = float(precip_mm or 0.0)
    pp = float(precip_prob or 0.0)
    if w in {95, 96, 99}:
        return "Thunderstorms possible during your selected travel period. Allow additional travel time and watch for waterlogging."
    if cat == "Rain" or p >= 0.4 or pp >= 55.0:
        return "Rain expected during your selected travel period. Allow additional travel time."
    if cat == "Fog" or (visibility_m is not None and visibility_m < 1500.0):
        return "Reduced visibility expected during this window. Allow extra braking distance."
    if cat == "Windy":
        return f"{friendly}; minor caution advised on open flyovers."
    return None


def _parse_open_meteo_payload(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    hr_obj = payload.get("hourly") or {}
    times = hr_obj.get("time") or []
    temps = hr_obj.get("temperature_2m") or []
    precs = hr_obj.get("precipitation") or []
    pprobs = hr_obj.get("precipitation_probability") or []
    rains = hr_obj.get("rain") or []
    hums = hr_obj.get("relative_humidity_2m") or []
    viss = hr_obj.get("visibility") or []
    codes = hr_obj.get("weather_code") or []
    winds = hr_obj.get("wind_speed_10m") or []

    parsed: dict[str, dict[str, Any]] = {}
    for idx, t_str in enumerate(times):
        key = str(t_str)[:13]  # YYYY-MM-DDTHH
        parsed[key] = {
            "temp_c": temps[idx] if idx < len(temps) else None,
            "precip_mm": precs[idx] if idx < len(precs) else None,
            "precip_prob": pprobs[idx] if idx < len(pprobs) else None,
            "rain_mm": rains[idx] if idx < len(rains) else None,
            "humidity_pct": hums[idx] if idx < len(hums) else None,
            "visibility_m": viss[idx] if idx < len(viss) else None,
            "wmo_code": codes[idx] if idx < len(codes) else None,
            "wind_kmh": winds[idx] if idx < len(winds) else None,
        }
    return parsed


def _fetch_open_meteo_hourly(lat: float = 12.9716, lon: float = 77.5946) -> tuple[bool, dict[str, dict[str, Any]], str | None, str | None]:
    now_ts = time.time()
    coord_key = (round(float(lat), 2), round(float(lon), 2))
    is_default = coord_key == (12.97, 77.59)

    if is_default and _OM_CACHE["hourly"] and (now_ts - _OM_CACHE["fetched_at"]) < _OM_TTL_SEC:
        return True, _OM_CACHE["hourly"], _OM_CACHE.get("retrieved_at_ist"), None
    if is_default and now_ts < _OM_CACHE.get("failed_until", 0.0):
        return False, {}, None, "Open-Meteo temporary cooldown after failure"

    entry = _OM_COORD_CACHE.get(coord_key)
    if entry:
        if entry["hourly"] and (now_ts - entry["fetched_at"]) < _OM_TTL_SEC:
            return True, entry["hourly"], entry.get("retrieved_at_ist"), None
        if now_ts < entry.get("failed_until", 0.0):
            return False, {}, None, "Open-Meteo temporary cooldown after failure"

    url = OPEN_METEO_BASE.format(lat=float(lat), lon=float(lon))
    ok, payload, err = http_get_json(url, timeout=2.5)
    if not ok or not isinstance(payload, dict):
        if is_default:
            _OM_CACHE["failed_until"] = now_ts + _OM_FAIL_COOLDOWN_SEC
        _OM_COORD_CACHE[coord_key] = {"fetched_at": 0.0, "failed_until": now_ts + _OM_FAIL_COOLDOWN_SEC, "hourly": {}}
        return False, {}, None, err or "Open-Meteo unavailable"

    parsed = _parse_open_meteo_payload(payload)
    if parsed:
        ret_ist = datetime.now(IST_TZ).strftime("%Y-%m-%d %I:%M %p IST")
        _OM_COORD_CACHE[coord_key] = {"fetched_at": now_ts, "failed_until": 0.0, "hourly": parsed, "retrieved_at_ist": ret_ist}
        if is_default or not _OM_CACHE["hourly"]:
            _OM_CACHE["fetched_at"] = now_ts
            _OM_CACHE["hourly"] = parsed
            _OM_CACHE["retrieved_at_ist"] = ret_ist
        return True, parsed, ret_ist, None
    return False, {}, None, "Open-Meteo returned empty hourly payload"


def clear_weather_cache() -> None:
    _OM_CACHE.update({"fetched_at": 0.0, "failed_until": 0.0, "hourly": {}, "retrieved_at_ist": None})
    _OM_COORD_CACHE.clear()


def _format_slot_weather(slot: dict[str, Any], days_ahead: int, retrieved_at_ist: str | None) -> dict[str, Any]:
    cat, friendly = _map_wmo_to_traffiq_weather(
        slot.get("wmo_code"),
        slot.get("precip_mm"),
        slot.get("wind_kmh"),
        slot.get("precip_prob"),
        slot.get("visibility_m"),
    )
    advisory = _build_weather_advisory(
        cat,
        friendly,
        slot.get("precip_mm"),
        slot.get("precip_prob"),
        slot.get("visibility_m"),
        slot.get("wmo_code"),
    )
    is_extended = days_ahead >= 7
    vis_m = slot.get("visibility_m")
    vis_km = round(float(vis_m) / 1000.0, 1) if vis_m is not None else None
    t_disp = f"{round(float(slot['temp_c']))}°C" if slot.get("temp_c") is not None else None
    p_disp = f"{slot['precip_mm']} mm" if slot.get("precip_mm") is not None else None
    prob_disp = f"{int(round(float(slot['precip_prob'])))}%" if slot.get("precip_prob") is not None else None

    lead_note = "Extended 7–16d outlook (lower certainty)" if is_extended else "Short-range forecast"
    detail_bits = [friendly]
    if t_disp:
        detail_bits.append(t_disp)
    if prob_disp and cat == "Rain":
        detail_bits.append(f"{prob_disp} rain chance")
    elif p_disp and float(slot.get("precip_mm") or 0.0) > 0:
        detail_bits.append(p_disp)

    return {
        "weather": cat,
        "available": True,
        "forecast_available": True,
        "display_condition": friendly,
        "mode": "auto_open_meteo",
        "lead_time_tier": "extended_outlook" if is_extended else "short_range",
        "lead_time_note": lead_note,
        "source": "Open-Meteo 16-day Forecast API",
        "attribution": "Weather data by Open-Meteo.com",
        "retrieved_at_ist": retrieved_at_ist,
        "temp_c": slot.get("temp_c"),
        "precip_mm": slot.get("precip_mm"),
        "precip_prob": slot.get("precip_prob"),
        "rain_mm": slot.get("rain_mm"),
        "humidity_pct": slot.get("humidity_pct"),
        "visibility_km": vis_km,
        "wind_kmh": slot.get("wind_kmh"),
        "wmo_code": slot.get("wmo_code"),
        "rain_expected": bool(cat == "Rain" or float(slot.get("precip_mm") or 0.0) >= 0.4),
        "advisory": advisory,
        "summary": f"{' · '.join(detail_bits)} ({lead_note}).",
    }


def get_weather_range_map(lat: float = 12.9716, lon: float = 77.5946) -> dict[str, dict[str, Any]]:
    """Return cached Open-Meteo hourly map keyed by YYYY-MM-DDTHH for batch Peak Hours / Calendar."""
    ok, om_map, ret_ist, _err = _fetch_open_meteo_hourly(lat=lat, lon=lon)
    if not ok or not om_map:
        return {}
    today_ist = now_ist().date()
    out: dict[str, dict[str, Any]] = {}
    for key, slot in om_map.items():
        try:
            d = date.fromisoformat(key[:10])
        except ValueError:
            continue
        days_ahead = (d - today_ist).days
        if 0 <= days_ahead <= 15:
            out[key] = _format_slot_weather(slot, days_ahead, ret_ist)
    return out


def resolve_weather(
    target_date: date,
    hour: int,
    requested_weather: str = "Clear",
    lat: float = 12.9716,
    lon: float = 77.5946,
) -> dict[str, Any]:
    """Resolve manual or Auto weather via Open-Meteo (<=16d), returning explicit unavailable outside horizon."""
    req = str(requested_weather or "Clear").strip()
    if req.lower() != "auto":
        advisory = (
            "Rain condition selected. Allow extra travel time if roads are wet."
            if req.lower() == "rain"
            else ("Low visibility selected. Exercise extra caution." if req.lower() == "fog" else None)
        )
        return {
            "weather": req,
            "available": True,
            "forecast_available": False,
            "display_condition": req,
            "mode": "manual",
            "lead_time_tier": "manual",
            "lead_time_note": "Manual condition override",
            "source": "Manual selection",
            "attribution": None,
            "advisory": advisory,
            "rain_expected": req.lower() == "rain",
            "summary": f"Manual weather selection: {req}",
        }

    today_ist = now_ist().date()
    days_ahead = (target_date - today_ist).days
    key = f"{target_date.isoformat()}T{int(hour):02d}"

    if 0 <= days_ahead <= 15:
        ok, om_map, ret_ist, _err = _fetch_open_meteo_hourly(lat=lat, lon=lon)
        if ok and key in om_map:
            return _format_slot_weather(om_map[key], days_ahead, ret_ist)
        return {
            "weather": "Clear",
            "available": False,
            "forecast_available": False,
            "display_condition": "Weather forecast unavailable",
            "mode": "unavailable",
            "lead_time_tier": "offline",
            "lead_time_note": "Weather provider unreachable",
            "source": "Open-Meteo unavailable",
            "attribution": None,
            "advisory": None,
            "rain_expected": False,
            "summary": "Weather forecast unavailable right now; traffic estimate uses historical patterns.",
        }

    reason_msg = (
        "Weather forecast is unavailable for past dates; showing historical traffic patterns."
        if days_ahead < 0
        else "Weather forecast is unavailable beyond the 16-day forecast horizon; traffic prediction continues using historical patterns."
    )
    return {
        "weather": "Clear",
        "available": False,
        "forecast_available": False,
        "display_condition": "Weather forecast unavailable",
        "mode": "unavailable",
        "lead_time_tier": "beyond_horizon",
        "lead_time_note": "Outside 16-day weather forecast horizon",
        "source": "Unavailable beyond Open-Meteo 16-day horizon",
        "attribution": None,
        "advisory": None,
        "rain_expected": False,
        "summary": reason_msg,
    }
