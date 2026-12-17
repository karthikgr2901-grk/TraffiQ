"""Traffic prediction and peak-hour analysis service backed by trained ML artifacts."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.config import DATA_DIR
from app.db import get_db
from app.providers.events_provider import find_matching_events
from app.providers.holidays_provider import get_authoritative_holiday_map
from app.providers.weather_provider import get_weather_range_map, resolve_weather
from app.utils.time_ist import (
    IST_TZ,
    default_ist_date_and_hour,
    format_hour_12h,
    format_hour_bucket_12h,
    format_short_ist_day,
    format_window_12h,
    now_ist as resolve_now_ist,
)
from ml.config import (
    ALLOWED_BENGALURU_AREA_ROADS,
    BENGALURU_DATASET_COVERAGE,
    ROADWORK_OPTIONS,
    WEATHER_OPTIONS,
    assess_data_confidence,
    congestion_band_label,
)
from ml.inference import load_model_bundle, predict_bengaluru_area, predict_bengaluru_area_24h, predict_segment_city_area
from ml.preprocessing import BENGALURU_AREA_COORDS, classify_congestion_from_score


_BEST_TIME_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_CALENDAR_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PERIOD_BOUNDS: dict[str, tuple[int, int]] = {
    "daytime": (8, 21),
    "full_day": (0, 23),
    "morning": (6, 11),
    "afternoon": (12, 16),
    "evening": (17, 21),
    "night": (22, 5),
}
_PERIOD_LABELS: dict[str, str] = {
    "daytime": "Daytime (8:00 AM - 9:00 PM)",
    "full_day": "Full Day (24 Hours)",
    "morning": "Morning (6:00 AM - 12:00 PM)",
    "afternoon": "Afternoon (12:00 PM - 5:00 PM)",
    "evening": "Evening (5:00 PM - 10:00 PM)",
    "night": "Late Night (10:00 PM - 6:00 AM)",
}
_INCIDENT_PENALTY = {"CRITICAL": 14.0, "HIGH": 10.0, "MEDIUM": 6.0, "LOW": 3.0}


def invalidate_prediction_cache() -> None:
    """Clear cached best-time, calendar, and hourly prediction profiles (e.g., on model rollback or incident changes)."""
    _BEST_TIME_CACHE.clear()
    _CALENDAR_CACHE.clear()


def get_db_holiday_map(region: str = "KA") -> dict[date, str]:
    """Load authoritative holiday map (Karnataka DPAR 2026 + python-holidays)."""
    try:
        return get_authoritative_holiday_map(region)
    except Exception:
        return {}


@lru_cache(maxsize=8)
def _load_junctions_df() -> pd.DataFrame:
    p = DATA_DIR / "processed" / "bengaluru" / "bengaluru_junctions.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@lru_cache(maxsize=8)
def _load_segments_df(city_id: str) -> pd.DataFrame:
    p = DATA_DIR / "processed" / city_id / f"{city_id}_segments.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _parse_date(date_str: str | None, override_now: datetime | None = None) -> date:
    if not date_str:
        return resolve_now_ist(override_now).date()
    return date.fromisoformat(str(date_str).strip()[:10])


def validate_forecast_inputs(
    city_id: str | None = "bengaluru",
    area_name: str | None = None,
    road_name: str | None = None,
    date_str: str | None = None,
    hour: Any = None,
    weather: str | None = "Clear",
    roadwork: str | None = "No",
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Strictly normalize and validate forecast inputs against Bengaluru dataset domain and IST bounds."""
    ist_dt = resolve_now_ist(now_ist)
    cid = str(city_id or "bengaluru").strip().lower()
    if not cid:
        raise ValueError("city_id is required.")

    area = str(area_name or "").strip()
    if not area:
        raise ValueError("area is required.")
    if cid == "bengaluru" and area not in ALLOWED_BENGALURU_AREA_ROADS:
        raise ValueError(f"Unsupported Bengaluru area '{area}'.")

    clean_road = str(road_name).strip() if road_name not in (None, "", "None") else None
    if cid == "bengaluru" and clean_road is not None:
        allowed_roads = ALLOWED_BENGALURU_AREA_ROADS[area]
        if clean_road not in allowed_roads:
            raise ValueError(f"Road '{clean_road}' does not belong to Bengaluru area '{area}'.")

    def_date, def_hr = default_ist_date_and_hour(ist_dt)
    if date_str in (None, ""):
        target_date = def_date
    else:
        raw_d = str(date_str).strip()
        if len(raw_d) != 10:
            raise ValueError(f"Invalid date '{raw_d}'; expected YYYY-MM-DD.")
        try:
            target_date = date.fromisoformat(raw_d)
        except ValueError as exc:
            raise ValueError(f"Invalid date '{raw_d}'; expected YYYY-MM-DD.") from exc

    if hour in (None, ""):
        chosen_hour = def_hr if target_date == def_date else 9
    else:
        try:
            chosen_hour = int(hour)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid hour '{hour}'; expected integer 0..23.") from exc
        if not (0 <= chosen_hour <= 23):
            raise ValueError(f"Invalid hour '{chosen_hour}'; expected integer 0..23.")

    coords_area = BENGALURU_AREA_COORDS.get(area, {}) if cid == "bengaluru" else {}
    w_lat = float(coords_area.get("lat") or 12.9716)
    w_lon = float(coords_area.get("lon") or 77.5946)
    raw_w = str(weather or "Auto").strip()
    if raw_w.lower() == "auto":
        w_info = resolve_weather(target_date, chosen_hour, "Auto", lat=w_lat, lon=w_lon)
        resolved_w = w_info["weather"]
        w_mode = w_info["mode"]
    else:
        w_lookup = {w.lower(): w for w in WEATHER_OPTIONS}
        if raw_w.lower() not in w_lookup:
            raise ValueError(f"Unsupported weather '{raw_w}'. Allowed: Auto, {', '.join(WEATHER_OPTIONS)}.")
        resolved_w = w_lookup[raw_w.lower()]
        w_info = resolve_weather(target_date, chosen_hour, resolved_w, lat=w_lat, lon=w_lon)
        w_mode = "manual"

    matched_events = find_matching_events(area, target_date, hour=chosen_hour, road_name=clean_road) if cid == "bengaluru" else []
    raw_rw = str(roadwork or "Auto").strip()
    if raw_rw.lower() == "auto":
        has_auto_rw = any(ev.get("is_roadwork") for ev in matched_events)
        resolved_rw = "Yes" if has_auto_rw else "No"
        rw_mode = "auto_curated_events" if has_auto_rw else "auto_none_detected"
    else:
        rw_lookup = {r.lower(): r for r in ROADWORK_OPTIONS}
        if raw_rw.lower() not in rw_lookup:
            raise ValueError(f"Unsupported roadwork '{raw_rw}'. Allowed: Auto, {', '.join(ROADWORK_OPTIONS)}.")
        resolved_rw = rw_lookup[raw_rw.lower()]
        rw_mode = "manual"

    return {
        "city_id": cid,
        "area_name": area,
        "road_name": clean_road,
        "date": target_date,
        "hour": chosen_hour,
        "weather": resolved_w,
        "weather_mode": w_mode,
        "weather_info": w_info,
        "roadwork": resolved_rw,
        "roadwork_mode": rw_mode,
        "matched_events": matched_events,
        "ist_now": ist_dt,
    }


def _collect_relevant_incidents(city_id: str, area_name: str, target_date: date) -> tuple[list[dict[str, Any]], int]:
    db = get_db()
    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, status, start_datetime, end_datetime, diversion_details, source_name, source_url
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        ORDER BY CASE severity WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END
        """,
        (city_id,),
    ).fetchall()
    d_iso = target_date.isoformat()
    relevant: list[dict[str, Any]] = []
    for r in inc_rows:
        rd = dict(r)
        sd = str(rd.get("start_datetime") or "")[:10]
        ed = str(rd.get("end_datetime") or "")[:10]
        if (not sd or sd <= d_iso) and (not ed or ed >= d_iso):
            aff = (rd.get("affected_area") or "").lower()
            if (not area_name) or (area_name.lower() in aff) or (aff in area_name.lower()):
                relevant.append(rd)
    return relevant, len(inc_rows)


def _plain_time_context_text(hour: int, band: str, cal: dict[str, Any], area_name: str, has_inc: bool) -> str:
    """Ordinary commuter-friendly explanation without technical ML jargon."""
    if has_inc:
        return f"An official active road restriction affects {area_name} during this window."
    if cal.get("is_holiday") and cal.get("holiday_name"):
        if band == "LOW":
            return f"Public holiday ({cal['holiday_name']}) typically reduces office commuting load here."
        return f"{cal['holiday_name']} holiday travel or local commercial activity keeps corridors active."
    if band == "LOW":
        if 0 <= hour <= 5:
            return "Overnight and early-morning hours typically see light traffic across this area."
        return f"Historical patterns show relatively smooth traffic in {area_name} during this window."
    if band == "HIGH":
        if 7 <= hour <= 11:
            return f"Morning commuting typically brings heavy traffic to {area_name}."
        if 16 <= hour <= 21:
            return f"Evening return commuting typically pushes {area_name} into heavy congestion."
        return f"Dense corridor demand typically keeps {area_name} busy during this time."
    if 7 <= hour <= 11:
        return "Steady morning commuter activity is typical for this corridor."
    if 16 <= hour <= 21:
        return "Moderate evening return traffic is expected around this window."
    return "Moderate midday traffic flow expected based on historical patterns."


def get_unified_forecast(
    city_id: str = "bengaluru",
    area_name: str | None = None,
    road_name: str | None = None,
    date_str: str | None = None,
    hour: Any = None,
    weather: str | None = "Auto",
    roadwork: str | None = "Auto",
    period: str | None = "around_selected",
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Single canonical forecast builder consumed by /api/forecast, map, forecast cards, calendar, and routing."""
    v = validate_forecast_inputs(
        city_id=city_id,
        area_name=area_name,
        road_name=road_name,
        date_str=date_str,
        hour=hour,
        weather=weather,
        roadwork=roadwork,
        now_ist=now_ist,
    )
    ist_dt = v["ist_now"]
    target_date = v["date"]
    chosen_hour = v["hour"]
    d_iso = target_date.isoformat()

    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (v["city_id"],)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{v['city_id']}'.")
    if city["availability_status"] != "active":
        raise ValueError(f"City '{city['name']}' is not currently prediction-enabled.")

    coords_info = BENGALURU_AREA_COORDS.get(v["area_name"])
    coords = (coords_info["lat"], coords_info["lon"]) if coords_info else None
    jdf = _load_junctions_df()
    hol_map = get_db_holiday_map("KA")

    pred = predict_bengaluru_area(
        area_name=v["area_name"],
        road_name=v["road_name"],
        target_date=target_date,
        hour=chosen_hour,
        weather=v["weather"],
        roadwork=v["roadwork"],
        junctions_df=jdf,
        area_coords=coords,
        custom_holidays=hol_map,
    )

    relevant_incidents, _ = _collect_relevant_incidents(v["city_id"], v["area_name"], target_date)

    # Apply incident penalties uniformly across both selected hour AND full 24h series
    hourly_items: list[dict[str, Any]] = []
    for pt in pred["hourly_24"]:
        hr = int(pt["hour"])
        pen = _incident_hour_penalty(relevant_incidents, target_date, hr)
        val = round(min(100.0, float(pt["expected_value"]) + pen), 1)
        lo = round(min(100.0, float(pt["interval_low"]) + pen * 0.7), 1)
        hi = round(min(100.0, float(pt["interval_high"]) + pen), 1)
        band = classify_congestion_from_score(val)
        hourly_items.append({
            "hour": hr,
            "label": format_hour_12h(hr),
            "label_24h": f"{hr:02d}:00",
            "bucket_label": format_hour_bucket_12h(hr),
            "expected_value": val,
            "interval_low": lo,
            "interval_high": max(val, hi),
            "band": band,
            "band_label": congestion_band_label(band),
            "hourly_jam_share_pct": pt.get("hourly_jam_share_pct"),
            "incident_adjusted": pen > 0,
            "profile_source": "profile-based estimate",
        })

    sel_pt = hourly_items[chosen_hour]
    sel_pen = _incident_hour_penalty(relevant_incidents, target_date, chosen_hour)
    typical_val = float(pred["typical_for_this_time"])
    delta_typ = round(sel_pt["expected_value"] - typical_val, 1)

    # Peak / Best / Avoid windows in strict IST 12h AM/PM notation
    morning_pts = [p for p in hourly_items if 6 <= p["hour"] <= 11]
    evening_pts = [p for p in hourly_items if 16 <= p["hour"] <= 21]
    m_peak = max(morning_pts, key=lambda p: p["expected_value"])
    e_peak = max(evening_pts, key=lambda p: p["expected_value"])

    resolved_period, s_hr, e_hr, allowed_hours = _resolve_period(period, None, None, selected_hour=chosen_hour)
    period_label = _period_human_label(resolved_period, s_hr, e_hr, chosen_hour)
    pts_by_hr = {p["hour"]: p for p in hourly_items}
    in_period = [pts_by_hr[h] for h in allowed_hours if h in pts_by_hr]
    is_today = target_date == ist_dt.date()
    min_future = (ist_dt.hour + 1) if is_today else 0
    # When wrapping across midnight in around_selected late-night mode (e.g. 22, 23, 0..5), only skip strictly earlier hours on today's side if period isn't already midnight
    if is_today and resolved_period not in {"around_selected", "night"}:
        cand_pts = [p for p in in_period if p["hour"] >= min_future]
    elif is_today:
        # Keep selected hour + remaining practical future slots
        cand_pts = [p for p in in_period if (p["hour"] >= min_future or p["hour"] == chosen_hour)]
    else:
        cand_pts = list(in_period)

    best_window_obj: dict[str, Any]
    pool_for_eval = cand_pts or in_period or hourly_items
    all_high_in_period = bool(pool_for_eval) and all(p["band"] == "HIGH" for p in pool_for_eval)
    if cand_pts and len(cand_pts) >= 2:
        pairs = [
            (cand_pts[i], cand_pts[i + 1], (cand_pts[i]["expected_value"] + cand_pts[i + 1]["expected_value"]) / 2.0)
            for i in range(len(cand_pts) - 1)
            if ((cand_pts[i + 1]["hour"] - cand_pts[i]["hour"]) % 24) == 1
        ]
        if pairs:
            bp = min(pairs, key=lambda x: x[2])
            end_ex = (bp[1]["hour"] + 1) % 24
            b_mean = round(bp[2], 1)
            b_band = classify_congestion_from_score(b_mean)
            best_window_obj = {
                "start_hour": bp[0]["hour"],
                "end_hour_exclusive": end_ex,
                "label": format_window_12h(bp[0]["hour"], end_ex),
                "mean_score": b_mean,
                "band": b_band,
                "band_label": congestion_band_label(b_band),
                "period": resolved_period,
                "period_label": period_label,
                "all_high": all_high_in_period,
                "notice": (
                    "Heavy traffic is expected throughout your selected travel period. The suggested time has relatively lower predicted congestion."
                    if all_high_in_period
                    else None
                ),
                "no_remaining_today": False,
            }
        else:
            b0 = min(cand_pts, key=lambda x: x["expected_value"])
            best_window_obj = {
                "start_hour": b0["hour"],
                "end_hour_exclusive": (b0["hour"] + 1) % 24,
                "label": format_hour_bucket_12h(b0["hour"]),
                "mean_score": b0["expected_value"],
                "band": b0["band"],
                "band_label": b0["band_label"],
                "period": resolved_period,
                "period_label": period_label,
                "all_high": all_high_in_period,
                "notice": (
                    "Heavy traffic is expected throughout your selected travel period. The suggested time has relatively lower predicted congestion."
                    if all_high_in_period
                    else None
                ),
                "no_remaining_today": False,
            }
    elif cand_pts:
        b0 = cand_pts[0]
        best_window_obj = {
            "start_hour": b0["hour"],
            "end_hour_exclusive": (b0["hour"] + 1) % 24,
            "label": format_hour_bucket_12h(b0["hour"]),
            "mean_score": b0["expected_value"],
            "band": b0["band"],
            "band_label": b0["band_label"],
            "period": resolved_period,
            "period_label": period_label,
            "all_high": all_high_in_period,
            "notice": (
                "Heavy traffic is expected throughout your selected travel period. The suggested time has relatively lower predicted congestion."
                if all_high_in_period
                else None
            ),
            "no_remaining_today": False,
        }
    else:
        b0 = min(in_period or hourly_items, key=lambda x: x["expected_value"])
        best_window_obj = {
            "start_hour": b0["hour"],
            "end_hour_exclusive": (b0["hour"] + 1) % 24,
            "label": f"Tomorrow {format_hour_bucket_12h(b0['hour'])}",
            "mean_score": b0["expected_value"],
            "band": b0["band"],
            "band_label": b0["band_label"],
            "period": resolved_period,
            "period_label": period_label,
            "all_high": all_high_in_period,
            "notice": "No future departure slots remain inside this period today; showing tomorrow's lightest slot in the same window.",
            "no_remaining_today": True,
        }

    # For Avoid window, keep full-day peaks obvious when evening/morning sits outside a late-night selected window
    avoid_pool = in_period or hourly_items
    avoid_pairs = [
        (avoid_pool[i], avoid_pool[i + 1], (avoid_pool[i]["expected_value"] + avoid_pool[i + 1]["expected_value"]) / 2.0)
        for i in range(len(avoid_pool) - 1)
        if ((avoid_pool[i + 1]["hour"] - avoid_pool[i]["hour"]) % 24) == 1
    ]
    if avoid_pairs:
        ap = max(avoid_pairs, key=lambda x: x[2])
        a_end = (ap[1]["hour"] + 1) % 24
        av_score = round(ap[2], 1)
        avoid_window_obj = {
            "start_hour": ap[0]["hour"],
            "end_hour_exclusive": a_end,
            "label": format_window_12h(ap[0]["hour"], a_end),
            "mean_score": av_score,
            "band": classify_congestion_from_score(av_score),
        }
    else:
        a0 = max(avoid_pool, key=lambda x: x["expected_value"])
        avoid_window_obj = {
            "start_hour": a0["hour"],
            "end_hour_exclusive": (a0["hour"] + 1) % 24,
            "label": format_hour_bucket_12h(a0["hour"]),
            "mean_score": a0["expected_value"],
            "band": a0["band"],
        }

    # Numeric additive model decomposition (<= 4 plain-language reasons reconciling to expected_value)
    cal = pred["calendar"]
    corr_base = float(pred["corridor_baseline"])
    corr_n = int(pred["corridor_sample_n"])
    daily_raw = float(pred["daily_raw_baseline"])
    raw_hr = float(pred["hourly_24"][chosen_hour]["raw_expected_value"])
    final_expected = float(sel_pt["expected_value"])

    short_scope = v["road_name"] if v["road_name"] else f"{v['area_name']} area"
    day_short = cal.get("day_name", "")[:3]
    month_short = target_date.strftime("%b")

    r_base = round(corr_base, 1)
    d_day = round(daily_raw - r_base, 1)
    has_ctx = abs(final_expected - raw_hr) >= 0.05

    reasons: list[dict[str, Any]] = []
    if corr_n >= 20:
        reasons.append({
            "factor": f"Corridor baseline ({short_scope})",
            "delta_pts": r_base,
            "is_baseline": True,
            "sample_n": corr_n,
            "low_sample_warning": False,
            "note": f"Observed 2022–2024 mean across {corr_n} days",
        })
    elif corr_n > 0:
        reasons.append({
            "factor": f"Corridor baseline ({short_scope})",
            "delta_pts": r_base,
            "is_baseline": True,
            "sample_n": corr_n,
            "low_sample_warning": True,
            "note": f"Limited historical sample (n={corr_n} days)",
        })

    base_running = reasons[0]["delta_pts"] if reasons else 0.0
    if not has_ctx:
        d_hour = round(final_expected - (base_running + d_day), 1)
        if abs(d_day) >= 0.05 or cal.get("is_holiday"):
            reasons.append({
                "factor": f"Karnataka holiday ({cal['holiday_name']})" if cal.get("is_holiday") and cal.get("holiday_name") else f"Day & month pattern ({day_short}, {month_short})",
                "delta_pts": d_day,
                "is_baseline": False,
                "note": "Verified state calendar effect" if cal.get("is_holiday") else "Weekday/month historical shift",
            })
        else:
            d_hour = round(final_expected - base_running, 1)
        reasons.append({
            "factor": f"Time of day ({sel_pt['bucket_label']})",
            "delta_pts": d_hour,
            "is_baseline": False,
            "note": "Smoothed BTP 168-hour junction curve",
        })
    else:
        d_hour = round(raw_hr - daily_raw, 1)
        if abs(d_day) >= 0.05 or cal.get("is_holiday"):
            reasons.append({
                "factor": f"Karnataka holiday ({cal['holiday_name']})" if cal.get("is_holiday") and cal.get("holiday_name") else f"Day & month pattern ({day_short}, {month_short})",
                "delta_pts": d_day,
                "is_baseline": False,
                "note": "Verified state calendar effect" if cal.get("is_holiday") else "Weekday/month historical shift",
            })
            reasons.append({
                "factor": f"Time of day ({sel_pt['bucket_label']})",
                "delta_pts": d_hour,
                "is_baseline": False,
                "note": "Smoothed BTP 168-hour junction curve",
            })
            used = base_running + d_day + d_hour
        else:
            d_hour = round(raw_hr - base_running, 1)
            reasons.append({
                "factor": f"Time of day ({sel_pt['bucket_label']})",
                "delta_pts": d_hour,
                "is_baseline": False,
                "note": "Smoothed BTP 168-hour junction curve",
            })
            used = base_running + d_hour
        d_ctx = round(final_expected - used, 1)
        ctx_parts = []
        if float(pred["weather_adj"]) > 0:
            ctx_parts.append(f"Weather: {v['weather']}")
        if float(pred["roadwork_adj"]) > 0:
            ctx_parts.append("Verified roadwork")
        if sel_pen > 0:
            ctx_parts.append(f"{len(relevant_incidents)} active incident(s)")
        reasons.append({
            "factor": " & ".join(ctx_parts) if ctx_parts else "Active operational context",
            "delta_pts": d_ctx,
            "is_baseline": False,
            "note": v["weather_info"]["summary"] if float(pred["weather_adj"]) > 0 else "Operational traffic adjustment",
        })
    reasons = reasons[:4]

    events_out: list[dict[str, Any]] = []
    for inc in relevant_incidents:
        events_out.append({
            "title": inc["title"],
            "category": inc["category"],
            "severity": inc["severity"],
            "source_name": inc.get("source_name"),
            "source_url": inc.get("source_url"),
            "quantified_impact": True,
            "badge": f"Active alert ({inc['severity']})",
            "label": f"Active alert ({inc['severity']})",
        })
    for ev in v["matched_events"]:
        events_out.append({
            "title": ev["title"],
            "category": ev["category"],
            "venue": ev.get("venue"),
            "distance_km": ev.get("distance_km"),
            "confidence": ev.get("confidence"),
            "source_name": ev.get("source_name"),
            "source_url": ev.get("source_url"),
            "retrieved_date": ev.get("retrieved_date"),
            "quantified_impact": ev["quantified_impact"],
            "badge": ev["badge"],
            "label": ev["badge"],
        })

    if best_window_obj.get("no_remaining_today"):
        best_window_obj["edge_hint"] = "No future slots left in this period today — try Full Day or tomorrow."

    w_info = v["weather_info"]
    plain_headline = _plain_time_context_text(chosen_hour, sel_pt["band"], cal, v["area_name"], sel_pen > 0)
    plain_suggestion = (
        best_window_obj["notice"]
        if best_window_obj.get("all_high") and best_window_obj.get("notice")
        else (
            f"For lighter traffic ({period_label}), consider leaving around {best_window_obj['label']}."
            if sel_pt["band"] != "LOW"
            else f"{sel_pt['bucket_label']} is already among the lighter windows in {v['area_name']}."
        )
    )
    if w_info.get("advisory"):
        plain_suggestion = f"{plain_suggestion} {w_info['advisory']}"

    return {
        "inputs": {
            "city_id": v["city_id"],
            "area": v["area_name"],
            "road": v["road_name"],
            "date": d_iso,
            "date_label": format_short_ist_day(target_date),
            "hour": chosen_hour,
            "hour_label": sel_pt["bucket_label"],
            "hour_12h": sel_pt["label"],
            "weather": v["weather"],
            "weather_mode": v["weather_mode"],
            "weather_summary": w_info["summary"],
            "weather_attribution": w_info["attribution"],
            "roadwork": v["roadwork"],
            "roadwork_mode": v["roadwork_mode"],
            "timezone": "Asia/Kolkata",
        },
        "weather": {
            "available": bool(w_info.get("available")),
            "forecast_available": bool(w_info.get("forecast_available")),
            "condition": w_info.get("display_condition") or v["weather"],
            "canonical": v["weather"],
            "mode": w_info.get("mode"),
            "lead_time_tier": w_info.get("lead_time_tier"),
            "lead_time_note": w_info.get("lead_time_note"),
            "temp_c": w_info.get("temp_c"),
            "precip_mm": w_info.get("precip_mm"),
            "precip_prob": w_info.get("precip_prob"),
            "visibility_km": w_info.get("visibility_km"),
            "wind_kmh": w_info.get("wind_kmh"),
            "humidity_pct": w_info.get("humidity_pct"),
            "rain_expected": bool(w_info.get("rain_expected")),
            "advisory": w_info.get("advisory"),
            "summary": w_info.get("summary"),
            "attribution": w_info.get("attribution"),
            "retrieved_at_ist": w_info.get("retrieved_at_ist"),
        },
        "plain_summary": {
            "headline": plain_headline,
            "recommendation": plain_suggestion,
            "limitation_notice": "Estimate based on historical Bengaluru patterns. Live conditions may vary.",
        },
        "scope_label": pred["scope_label"],
        "prediction": {
            "expected_value": sel_pt["expected_value"],
            "band": sel_pt["band"],
            "band_label": sel_pt["band_label"],
            "interval": {
                "low": sel_pt["interval_low"],
                "high": sel_pt["interval_high"],
                "nominal_level": pred["nominal_interval_level"],
            },
            "probability_high": pred["probability_high"],
        },
        "typical_for_this_time": typical_val,
        "delta_vs_typical": delta_typ,
        "hourly": hourly_items,
        "peak_windows": [
            {
                "period": "morning",
                "hour": m_peak["hour"],
                "label": m_peak["label"],
                "bucket_label": m_peak["bucket_label"],
                "expected_value": m_peak["expected_value"],
                "band": m_peak["band"],
            },
            {
                "period": "evening",
                "hour": e_peak["hour"],
                "label": e_peak["label"],
                "bucket_label": e_peak["bucket_label"],
                "expected_value": e_peak["expected_value"],
                "band": e_peak["band"],
            },
        ],
        "best_window": best_window_obj,
        "avoid_window": avoid_window_obj,
        "reasons": reasons,
        "events": events_out,
        "calendar": cal,
        "data_confidence": pred["data_confidence"],
        "model": {
            "name": pred.get("model_name"),
            "version": pred.get("model_version"),
            "trained_through": BENGALURU_DATASET_COVERAGE["end_date"],
            "hourly_model_name": pred.get("hourly_model_name"),
            "hourly_model_version": pred.get("hourly_model_version"),
            "hourly_granularity_note": "Profile-based estimate: daily Kaggle road prediction shaped by circular-smoothed BTP 168-hr junction curve.",
        },
        # Supporting fields preserved cleanly for legacy callers
        "daily_baseline_congestion": pred["daily_baseline_congestion"],
        "predicted_traffic_volume": pred["predicted_traffic_volume"],
        "relevant_incidents": relevant_incidents,
        "relevant_incidents_count": len(relevant_incidents),
    }


def predict_for_city_location(
    city_id: str,
    area_name: str,
    road_name: str | None = None,
    date_str: str | None = None,
    hour: int | None = None,
    weather: str | None = "Auto",
    roadwork: str | None = "Auto",
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Generate validated ML prediction, CQR interval, historical context, and incidents via shared service."""
    ist_now = resolve_now_ist(now_ist)
    target_date = _parse_date(date_str, ist_now)
    if hour is None:
        _, def_hr = default_ist_date_and_hour(ist_now)
        chosen_hour = def_hr if target_date == ist_now.date() else 9
    else:
        chosen_hour = max(0, min(23, int(hour)))
    is_historical_analysis = (target_date < ist_now.date()) or (
        target_date == ist_now.date() and chosen_hour < ist_now.hour
    )

    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")
    if city["availability_status"] != "active":
        raise ValueError(f"City '{city['name']}' is not currently prediction-enabled.")

    if city_id == "bengaluru":
        fc = get_unified_forecast(
            city_id=city_id,
            area_name=area_name,
            road_name=road_name,
            date_str=target_date.isoformat(),
            hour=chosen_hour,
            weather=weather,
            roadwork=roadwork,
            now_ist=ist_now,
        )
        p_obj = fc["prediction"]
        pred = {
            "city_id": "bengaluru",
            "area_name": area_name,
            "road_name": fc["inputs"]["road"] or ", ".join(ALLOWED_BENGALURU_AREA_ROADS.get(area_name, ())),
            "scope_label": fc["scope_label"],
            "date": fc["inputs"]["date"],
            "hour": chosen_hour,
            "hour_label": fc["inputs"]["hour_label"],
            "predicted_congestion_level": p_obj["expected_value"],
            "daily_baseline_congestion": fc["daily_baseline_congestion"],
            "predicted_traffic_volume": fc["predicted_traffic_volume"],
            "category": p_obj["band"],
            "band_label": p_obj["band_label"],
            "daily_category": classify_congestion_from_score(fc["daily_baseline_congestion"]),
            "interval_low": p_obj["interval"]["low"],
            "interval_high": p_obj["interval"]["high"],
            "nominal_interval_level": p_obj["interval"]["nominal_level"],
            "probability_high": p_obj["probability_high"],
            "typical_for_this_time": fc["typical_for_this_time"],
            "delta_vs_typical": fc["delta_vs_typical"],
            "hourly_junction_jam_share_pct": fc["hourly"][chosen_hour].get("hourly_jam_share_pct"),
            "hourly_category": p_obj["band"],
            "uncertainty_p80": round((p_obj["interval"]["high"] - p_obj["interval"]["low"]) / 2.0, 2),
            "calendar": fc["calendar"],
            "data_confidence": fc["data_confidence"],
            "model_name": fc["model"]["name"],
            "model_version": fc["model"]["version"],
            "hourly_model_name": fc["model"]["hourly_model_name"],
            "hourly_model_version": fc["model"]["hourly_model_version"],
            "granularity_label": fc["model"]["hourly_granularity_note"],
            "incident_adjusted": fc["hourly"][chosen_hour]["incident_adjusted"],
            "relevant_incidents": fc["relevant_incidents"],
            "forecast": fc,
        }
        b_csv = DATA_DIR / "processed" / "bengaluru" / "bengaluru_daily_clean.csv"
        if b_csv.exists():
            bdf = pd.read_csv(b_csv)
            sub = bdf[bdf["area_name"] == area_name]
            if road_name and (sub["road_name"] == road_name).any():
                sub = sub[sub["road_name"] == road_name]
            if not sub.empty:
                pred["historical_summary"] = {
                    "sample_count": int(len(sub)),
                    "mean_congestion": round(float(sub["congestion_level"].mean()), 2),
                    "mean_volume": int(round(float(sub["traffic_volume"].mean()))),
                    "mean_speed_kmph": round(float(sub["avg_speed_kmph"].mean()), 2),
                    "high_congestion_share_pct": round(float((sub["congestion_level"] >= 85.0).mean() * 100), 1),
                }
        pred["data_status"] = "Profile-Based Estimate (Daily Kaggle Model + Smoothed BTP 168-hr Curve)"
        pred["is_historical_analysis"] = is_historical_analysis
        _, total_inc = _collect_relevant_incidents(city_id, area_name, target_date)
        pred["city_active_incidents_count"] = total_inc
        return pred
    else:
        sdf = _load_segments_df(city_id)
        if sdf.empty:
            raise ValueError(f"No validated segment data available for {city_id}.")
        match = sdf[(sdf["segment_name"] == area_name) | (sdf["segment_id"] == area_name) | (sdf["from_stop"] == area_name)]
        if match.empty:
            match = sdf[sdf["segment_name"].str.contains(str(area_name), case=False, na=False)]
        if match.empty:
            raise ValueError(f"Location '{area_name}' was not found in {city['name']} validated corridors.")
        seg_row = match.iloc[0].to_dict()
        pred = predict_segment_city_area(
            city_id=city_id,
            segment_row=seg_row,
            target_date=target_date,
            hour=chosen_hour,
            subdiv=city["holiday_region"],
        )
        pred["historical_summary"] = {
            "segment_length_m": float(seg_row["length_m"]),
            "free_flow_kmph": float(seg_row["free_flow_kmph"]),
            "typical_speed_kmph": float(seg_row["typical_speed_kmph"]),
            "typical_congestion_pct": round(float(seg_row["congestion_ratio"]) * 100, 1),
        }
        pred["data_status"] = "ML Model Forecast (Corridor Segment Speed Profile)"
        pred["is_historical_analysis"] = is_historical_analysis

    # Attach active verified incidents affecting this city / area
    d_iso = target_date.isoformat()
    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, status, start_datetime, end_datetime, diversion_details, source_name, source_url
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        ORDER BY CASE severity WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END
        """,
        (city_id,),
    ).fetchall()
    relevant_incidents = []
    max_inc_penalty = 0.0
    for r in inc_rows:
        rd = dict(r)
        sd = str(rd.get("start_datetime") or "")[:10]
        ed = str(rd.get("end_datetime") or "")[:10]
        date_matches = (not sd or sd <= d_iso) and (not ed or ed >= d_iso)
        if not date_matches:
            continue
        aff = (rd.get("affected_area") or "").lower()
        area_match = (not area_name) or (area_name.lower() in aff) or (aff in area_name.lower())
        if area_match:
            relevant_incidents.append(rd)
            max_inc_penalty = max(max_inc_penalty, _INCIDENT_PENALTY.get(str(rd.get("severity") or "").upper(), 3.0))

    if max_inc_penalty > 0 and pred.get("predicted_congestion_level") is not None:
        adjusted = min(100.0, float(pred["predicted_congestion_level"]) + max_inc_penalty)
        pred["predicted_congestion_level"] = round(adjusted, 2)
        unified_cat = classify_congestion_from_score(adjusted)
        pred["category"] = unified_cat
        pred["hourly_category"] = unified_cat
        pred["incident_adjusted"] = True
    else:
        pred["incident_adjusted"] = False

    pred["relevant_incidents"] = relevant_incidents
    pred["city_active_incidents_count"] = len(inc_rows)
    return pred


def _period_human_label(period_key: str, s_hr: int, e_hr: int, selected_hour: int | None = None) -> str:
    if period_key == "around_selected" and selected_hour is not None:
        return f"Around {format_hour_12h(selected_hour)} ({format_window_12h(s_hr, (e_hr + 1) % 24)})"
    return _PERIOD_LABELS.get(period_key, format_window_12h(s_hr, (e_hr + 1) % 24))


def _resolve_period(
    period: str | None,
    start_hour: int | None,
    end_hour: int | None,
    selected_hour: int | None = None,
) -> tuple[str, int, int, list[int]]:
    p_key = (period or "daytime").strip().lower()
    if p_key == "around_selected":
        hr = int(9 if selected_hour is None else selected_hour) % 24
        if 0 <= hr <= 5:
            return ("around_selected", 22, 5, [22, 23, 0, 1, 2, 3, 4, 5])
        if 6 <= hr <= 11:
            return ("around_selected", 6, 12, [6, 7, 8, 9, 10, 11, 12])
        if 12 <= hr <= 16:
            return ("around_selected", 11, 17, [11, 12, 13, 14, 15, 16, 17])
        if 17 <= hr <= 21:
            return ("around_selected", 15, 22, [15, 16, 17, 18, 19, 20, 21, 22])
        return ("around_selected", 20, 2, [20, 21, 22, 23, 0, 1, 2])
    if p_key == "all_day":
        p_key = "daytime"
    if p_key in _PERIOD_BOUNDS and p_key != "custom":
        if p_key == "daytime" and start_hour is not None and end_hour is not None and (start_hour, end_hour) not in {(6, 22), (8, 21)}:
            s = max(0, min(23, int(start_hour)))
            e = max(0, min(23, int(end_hour)))
            lo, hi = min(s, e), max(s, e)
            return ("custom", lo, hi, list(range(lo, hi + 1)))
        s, e = _PERIOD_BOUNDS[p_key]
        if p_key == "night":
            return ("night", 22, 5, [22, 23, 0, 1, 2, 3, 4, 5])
        return (p_key, s, e, list(range(s, e + 1)))
    s = max(0, min(23, int(8 if start_hour is None else start_hour)))
    e = max(0, min(23, int(21 if end_hour is None else end_hour)))
    lo, hi = min(s, e), max(s, e)
    return ("custom", lo, hi, list(range(lo, hi + 1)))


def _incident_hour_penalty(incidents: list[dict[str, Any]], target_date: date, hr: int) -> float:
    slot_dt = f"{target_date.isoformat()}T{hr:02d}:30"
    penalty = 0.0
    for inc in incidents:
        sd = str(inc.get("start_datetime") or "").replace(" ", "T")[:16]
        ed = str(inc.get("end_datetime") or "").replace(" ", "T")[:16]
        if (not sd or sd <= slot_dt) and (not ed or ed >= slot_dt):
            penalty = max(penalty, _INCIDENT_PENALTY.get(str(inc.get("severity") or "").upper(), 3.0))
    return penalty


def get_hourly_profile_and_best_time(
    city_id: str,
    area_name: str,
    date_str: str | None = None,
    road_name: str | None = None,
    start_hour: int | None = None,
    end_hour: int | None = None,
    period: str | None = "daytime",
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Compute hour-by-hour unified predictions (0..23) and period/elapsed-aware best departure window."""
    target_date = _parse_date(date_str)
    ist_now = now_ist or datetime.now(IST_TZ)
    is_today = target_date == ist_now.date()
    is_past_date = target_date < ist_now.date()
    min_future_hour = (ist_now.hour + (1 if ist_now.minute >= 15 else 0)) if is_today else 0
    resolved_period, s_hr, e_hr, allowed_hours = _resolve_period(period, start_hour, end_hour)

    db = get_db()
    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, status, start_datetime, end_datetime, diversion_details
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        """,
        (city_id,),
    ).fetchall()
    d_iso = target_date.isoformat()
    relevant_incidents = []
    for r in inc_rows:
        rd = dict(r)
        sd = str(rd.get("start_datetime") or "")[:10]
        ed = str(rd.get("end_datetime") or "")[:10]
        if (not sd or sd <= d_iso) and (not ed or ed >= d_iso):
            aff = (rd.get("affected_area") or "").lower()
            if (not area_name) or (area_name.lower() in aff) or (aff in area_name.lower()):
                relevant_incidents.append(rd)

    # Keyed cache lookup (skipped cleanly when tests pass deterministic custom now_ist)
    cache_key = None
    if now_ist is None:
        try:
            _, meta_d = load_model_bundle("bengaluru", "bengaluru_daily") if city_id == "bengaluru" else ({}, {"version": "v1"})
            ver_tag = meta_d.get("version", "v1")
        except Exception:
            ver_tag = "v1"
        inc_sig = tuple((i["id"], i["severity"], i["start_datetime"], i.get("end_datetime")) for i in relevant_incidents)
        cache_key = (
            city_id, area_name, road_name or "", d_iso, resolved_period,
            s_hr, e_hr, ver_tag, inc_sig, min_future_hour if is_today else -1,
        )
        if cache_key in _BEST_TIME_CACHE:
            return dict(_BEST_TIME_CACHE[cache_key])

    hourly_points: list[dict[str, Any]] = []
    cal_ctx: dict[str, Any] = {}
    hol_map = get_db_holiday_map("KA") if city_id == "bengaluru" else {}
    if city_id == "bengaluru":
        v_auto = validate_forecast_inputs(
            city_id=city_id,
            area_name=area_name,
            road_name=road_name,
            date_str=d_iso,
            hour=12,
            weather="Auto",
            roadwork="Auto",
            now_ist=ist_now,
        )
        coords_info = BENGALURU_AREA_COORDS.get(area_name)
        coords = (coords_info["lat"], coords_info["lon"]) if coords_info else None
        jdf = _load_junctions_df()
        raw_24 = predict_bengaluru_area_24h(
            area_name=area_name,
            road_name=v_auto["road_name"],
            target_date=target_date,
            weather=v_auto["weather"],
            roadwork=v_auto["roadwork"],
            junctions_df=jdf,
            area_coords=coords,
            custom_holidays=hol_map,
        )
        metric_label = "Expected Congestion Index (%)"
        for pt in raw_24:
            hr = pt["hour"]
            cal_ctx = pt.get("calendar") or cal_ctx
            pen = _incident_hour_penalty(relevant_incidents, target_date, hr)
            eff = round(min(100.0, float(pt["score"]) + pen), 1)
            lo_h = round(min(100.0, float(pt.get("interval_low", max(0.0, eff - 15.0))) + pen * 0.7), 1)
            hi_h = round(min(100.0, float(pt.get("interval_high", min(100.0, eff + 15.0))) + pen), 1)
            cat = classify_congestion_from_score(eff)
            hourly_points.append({
                "hour": hr,
                "label": f"{hr:02d}:00",
                "label_12h": format_hour_12h(hr),
                "bucket_label": format_hour_bucket_12h(hr),
                "score": eff,
                "interval_low": lo_h,
                "interval_high": max(eff, hi_h),
                "category": cat,
                "band_label": congestion_band_label(cat),
                "hourly_jam_share_pct": pt.get("hourly_junction_jam_share_pct"),
                "daily_congestion_level": pt.get("daily_baseline_congestion"),
                "incident_adjusted": pen > 0,
                "profile_source": "profile-based estimate",
            })
    else:
        metric_label = "Congestion Index (%)"
        for hr in range(24):
            res = predict_for_city_location(
                city_id=city_id, area_name=area_name, road_name=road_name, date_str=d_iso, hour=hr, now_ist=ist_now
            )
            cal_ctx = res.get("calendar") or cal_ctx
            eff = min(100.0, float(res["predicted_congestion_level"]))
            hourly_points.append({
                "hour": hr,
                "label": f"{hr:02d}:00",
                "score": round(eff, 2),
                "category": classify_congestion_from_score(eff),
                "predicted_speed_kmph": res.get("predicted_speed_kmph"),
                "daily_congestion_level": eff,
                "incident_adjusted": res.get("incident_adjusted", False),
            })

    morning = [p for p in hourly_points if 6 <= p["hour"] <= 11]
    evening = [p for p in hourly_points if 16 <= p["hour"] <= 21]
    morning_peak = max(morning, key=lambda p: (p["score"], p.get("hourly_jam_share_pct") or 0.0))
    evening_peak = max(evening, key=lambda p: (p["score"], p.get("hourly_jam_share_pct") or 0.0))
    highest_slot = max(hourly_points, key=lambda p: p["score"])

    pts_by_hr = {p["hour"]: p for p in hourly_points}
    in_period = [pts_by_hr[h] for h in allowed_hours if h in pts_by_hr]
    candidates = [p for p in in_period if p["hour"] >= min_future_hour] if is_today else list(in_period)

    no_remaining_today = False
    alternative_window = None
    best_window_12h = ""
    alternative_window_12h = None
    best_pair_score = None
    edge_hint = None

    if not candidates:
        no_remaining_today = True
        lowest_slot = min(in_period or hourly_points, key=lambda p: p["score"])
        tmrw = get_hourly_profile_and_best_time(
            city_id=city_id,
            area_name=area_name,
            date_str=(target_date + timedelta(days=1)).isoformat(),
            road_name=road_name,
            start_hour=s_hr,
            end_hour=e_hr,
            period=resolved_period,
            now_ist=ist_now,
        )
        best_window = f"Tomorrow {tmrw['recommended_departure_window']}"
        best_window_12h = f"Tomorrow {tmrw['recommended_departure_window_12h']}"
        alternative_window = f"Tomorrow {tmrw['alternative_departure_window']}" if tmrw.get("alternative_departure_window") else None
        alternative_window_12h = (
            f"Tomorrow {tmrw['alternative_departure_window_12h']}" if tmrw.get("alternative_departure_window_12h") else None
        )
        edge_hint = "No future slots left in this period today — try Full Day or tomorrow."
        reason = (
            f"All departure slots in the selected {resolved_period.replace('_', ' ')} window "
            f"for today have elapsed in IST. Tomorrow {tmrw['recommended_departure_window_12h']} offers the lowest expected congestion. "
            "Tip: try Full Day for remaining late-evening slots today."
        )
    else:
        lowest_slot = min(candidates, key=lambda p: (p["score"], p.get("hourly_jam_share_pct") or 0.0, p["hour"]))
        if len(candidates) >= 2:
            pairs = [
                (
                    candidates[i],
                    candidates[i + 1],
                    (candidates[i]["score"] + candidates[i + 1]["score"]) / 2.0,
                    ((candidates[i].get("hourly_jam_share_pct") or 0.0) + (candidates[i + 1].get("hourly_jam_share_pct") or 0.0)) / 2.0,
                )
                for i in range(len(candidates) - 1)
                if ((candidates[i + 1]["hour"] - candidates[i]["hour"]) % 24) == 1
            ]
            if not pairs:
                best_pair = (lowest_slot, lowest_slot, lowest_slot["score"], lowest_slot.get("hourly_jam_share_pct") or 0.0)
                best_window = f"{lowest_slot['label']} - {(lowest_slot['hour'] + 1) % 24:02d}:00"
                best_window_12h = format_hour_bucket_12h(lowest_slot["hour"])
            else:
                best_pair = min(pairs, key=lambda x: (x[2], x[3], allowed_hours.index(x[0]["hour"]) if x[0]["hour"] in allowed_hours else x[0]["hour"]))
                end_disp = (best_pair[1]["hour"] + 1) % 24
                best_window = f"{best_pair[0]['label']} - {'24:00' if best_pair[1]['hour'] == 23 and resolved_period == 'full_day' else f'{end_disp:02d}:00'}"
                best_window_12h = format_window_12h(best_pair[0]["hour"], end_disp)
                alt_pairs = [p for p in pairs if abs(p[0]["hour"] - best_pair[0]["hour"]) >= 3]
                if alt_pairs:
                    alt = min(alt_pairs, key=lambda x: (x[2], x[3], x[0]["hour"]))
                    alt_end = (alt[1]["hour"] + 1) % 24
                    alternative_window = f"{alt[0]['label']} - {'24:00' if alt[1]['hour'] == 23 and resolved_period == 'full_day' else f'{alt_end:02d}:00'}"
                    alternative_window_12h = format_window_12h(alt[0]["hour"], alt_end)
            best_pair_score = round(best_pair[2], 1)
        else:
            best_window = f"{lowest_slot['label']} - {(lowest_slot['hour'] + 1) % 24:02d}:00"
            best_window_12h = format_hour_bucket_12h(lowest_slot["hour"])
            best_pair_score = round(lowest_slot["score"], 1)

        day_desc = (
            f"holiday ({cal_ctx['holiday_name']})"
            if cal_ctx.get("is_holiday") and cal_ctx.get("holiday_name")
            else ("weekend" if cal_ctx.get("is_weekend") else "weekday")
        )
        inc_note = (
            f" Active alert near {area_name}: allow extra buffer."
            if relevant_incidents
            else ""
        )
        alt_note = f" Backup option inside period: {alternative_window_12h}." if alternative_window_12h else ""
        hist_note = " (Historical date analysis.)" if is_past_date else ""
        m_lbl_12 = morning_peak.get("label_12h") or format_hour_12h(morning_peak["hour"])
        e_lbl_12 = evening_peak.get("label_12h") or format_hour_12h(evening_peak["hour"])
        reason = (
            f"For {area_name} on a {day_desc} ({resolved_period.replace('_', ' ')} period), "
            f"{best_window_12h} has the lowest estimated congestion (~{best_pair_score}%), clearer than "
            f"morning peak ({m_lbl_12}, {morning_peak['score']}%) and evening peak ({e_lbl_12}, {evening_peak['score']}%)."
            f"{alt_note}{inc_note}{hist_note}"
        )

    # Avoid window strictly bounded inside selected travel period
    avoid_pool = in_period or hourly_points
    avoid_pairs = [
        (avoid_pool[i], avoid_pool[i + 1], (avoid_pool[i]["score"] + avoid_pool[i + 1]["score"]) / 2.0)
        for i in range(len(avoid_pool) - 1)
        if ((avoid_pool[i + 1]["hour"] - avoid_pool[i]["hour"]) % 24) == 1
    ]
    if avoid_pairs:
        ap = max(avoid_pairs, key=lambda x: x[2])
        a_end = (ap[1]["hour"] + 1) % 24
        avoid_window_obj = {"label": format_window_12h(ap[0]["hour"], a_end), "mean_score": round(ap[2], 1)}
    else:
        a0 = max(avoid_pool, key=lambda x: x["score"])
        avoid_window_obj = {"label": format_hour_bucket_12h(a0["hour"]), "mean_score": round(a0["score"], 1)}

    result = {
        "city_id": city_id,
        "area_name": area_name,
        "road_name": road_name,
        "date": d_iso,
        "date_label": format_short_ist_day(target_date),
        "period": resolved_period,
        "is_historical_analysis": is_past_date,
        "window_bounds": {"start_hour": s_hr, "end_hour": e_hr},
        "no_remaining_today": no_remaining_today,
        "edge_hint": edge_hint,
        "metric_label": metric_label,
        "granularity_note": (
            "Profile-based estimate combining Daily Kaggle baseline with smoothed BTP 168-hr curve and verified calendar/event context."
            if city_id == "bengaluru"
            else "Hourly pattern uses the city's corridor segment speed model across 12:00 AM–11:00 PM."
        ),
        "methodology": {
            "window_length_hours": 2,
            "cost_function": "Mean unified hourly congestion index (%) over consecutive 2-hour slots including verified incident penalties",
            "tie_breaker": "Lower area BTP junction jam-share (%), then earliest chronological slot in selected period",
        },
        "hourly": hourly_points,
        "morning_peak": morning_peak,
        "evening_peak": evening_peak,
        "highest_period": highest_slot,
        "lowest_period": lowest_slot,
        "recommended_departure_window": best_window,
        "recommended_departure_window_12h": best_window_12h,
        "alternative_departure_window": alternative_window,
        "alternative_departure_window_12h": alternative_window_12h,
        "avoid_window": avoid_window_obj,
        "recommendation_reason": reason,
        "relevant_incidents_count": len(relevant_incidents),
    }

    if cache_key is not None:
        if len(_BEST_TIME_CACHE) > 256:
            _BEST_TIME_CACHE.clear()
        _BEST_TIME_CACHE[cache_key] = dict(result)
    return result


def get_upcoming_peak_hours(
    area_name: str,
    days: int = 7,
    start_offset: int = 0,
    time_filter: str = "all",
    band_filter: str = "all",
    event_filter: str = "all",
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Build grouped, non-repetitive upcoming Traffic Insights with real evidence factors and travel alternatives."""
    area = str(area_name or "").strip()
    if area not in ALLOWED_BENGALURU_AREA_ROADS:
        raise ValueError(f"Unsupported Bengaluru area '{area}'.")

    days_n = max(1, min(14, int(days)))
    offset_n = max(0, min(13, int(start_offset)))
    tfilter = str(time_filter or "all").strip().lower()
    if tfilter not in {"all", "morning", "afternoon", "evening"}:
        tfilter = "all"
    bfilter = str(band_filter or "all").strip().upper()
    if bfilter not in {"ALL", "HIGH", "MODERATE", "NEUTRAL", "LOW"}:
        bfilter = "ALL"
    if bfilter == "MODERATE":
        bfilter = "NEUTRAL"
    efilter = str(event_filter or "all").strip().lower()
    if efilter not in {"all", "holiday_event", "weather_alert", "restriction"}:
        efilter = "all"

    ist_now = resolve_now_ist(now_ist)
    base_d = ist_now.date() + timedelta(days=offset_n)
    target_dates = [base_d + timedelta(days=i) for i in range(days_n)]

    coords = BENGALURU_AREA_COORDS.get(area, {})
    w_map = get_weather_range_map(float(coords.get("lat") or 12.9716), float(coords.get("lon") or 77.5946))
    hol_map = get_db_holiday_map("KA")
    jdf = _load_junctions_df()

    db = get_db()
    inc_rows = [dict(r) for r in db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, status, start_datetime, end_datetime, diversion_details
        FROM traffic_incidents
        WHERE city_id = 'bengaluru' AND status IN ('active', 'scheduled')
        """
    ).fetchall()]

    from ml.inference import _build_smoothed_logit_24h_curve, _evaluate_hourly_idw, _resolve_area_probe_points, compute_calendar_flags, load_model_bundle, _build_daily_feature_dict
    bundle, _ = load_model_bundle("bengaluru", "bengaluru_daily")
    roads_for_area = bundle["supported_roads"].get(area, []) or [""]
    cals = [compute_calendar_flags(d, subdiv="KA", override_holidays=hol_map) for d in target_dates]
    rows_b = [_build_daily_feature_dict(area, rd, cal, weather="Clear", roadwork="No") for cal in cals for rd in roads_for_area]
    df_b = pd.DataFrame(rows_b)
    raw_daily = np.clip(bundle["congestion_model"].predict(df_b[bundle["feature_cols"]]), 0.0, 100.0)
    k_r = len(roads_for_area)
    daily_scores = [float(np.mean(raw_daily[i * k_r : (i + 1) * k_r])) for i in range(len(target_dates))]

    dow_jam: dict[int, dict[int, float]] = {}
    probe_pts = _resolve_area_probe_points(area, None, (float(coords.get("lat") or 12.9716), float(coords.get("lon") or 77.5946)))
    if probe_pts:
        try:
            hb, _ = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
            for dow in sorted({c["day_of_week"] for c in cals}):
                dow_jam[dow] = _evaluate_hourly_idw(hb, jdf, probe_pts, dow, list(range(24)), is_weekend=(dow >= 5))
        except FileNotFoundError:
            pass

    filter_ranges = {
        "all": list(range(7, 22)),
        "morning": list(range(7, 12)),
        "afternoon": list(range(12, 17)),
        "evening": list(range(17, 22)),
    }
    eval_hours = filter_ranges[tfilter]

    day_cards: list[dict[str, Any]] = []
    upcoming_blocks: list[dict[str, Any]] = []
    day_summaries: list[dict[str, Any]] = []

    for td, cal, d_score in zip(target_dates, cals, daily_scores):
        d_iso = td.isoformat()
        day_incs = [
            inc for inc in inc_rows
            if (str(inc.get("start_datetime") or "")[:10] <= d_iso)
            and (not inc.get("end_datetime") or str(inc.get("end_datetime") or "")[:10] >= d_iso)
            and (area.lower() in str(inc.get("affected_area") or "").lower() or str(inc.get("affected_area") or "").lower() in area.lower())
        ]
        jm = dow_jam.get(cal["day_of_week"], {})
        curve = _build_smoothed_logit_24h_curve(d_score, jm, cal)

        hourly_scores: dict[int, float] = {}
        hourly_bands: dict[int, str] = {}
        for hr in range(24):
            pen = _incident_hour_penalty(day_incs, td, hr)
            val = round(min(100.0, float(curve[hr]) + pen), 1)
            hourly_scores[hr] = val
            hourly_bands[hr] = classify_congestion_from_score(val)

        # Sub-period peak analysis grounded in area BTP junction telemetry
        m_hrs = list(range(7, 12))
        a_hrs = list(range(12, 17))
        e_hrs = list(range(17, 22))
        m_peak_h = max(m_hrs, key=lambda h: hourly_scores[h])
        a_peak_h = max(a_hrs, key=lambda h: hourly_scores[h])
        e_peak_h = max(e_hrs, key=lambda h: hourly_scores[h])

        m_mean = round(sum(hourly_scores[h] for h in m_hrs) / len(m_hrs), 1)
        a_mean = round(sum(hourly_scores[h] for h in a_hrs) / len(a_hrs), 1)
        e_mean = round(sum(hourly_scores[h] for h in e_hrs) / len(e_hrs), 1)

        if tfilter == "morning":
            dom_hrs, dom_label = m_hrs, "Morning Commute Window (7 AM – 11 AM)"
        elif tfilter == "afternoon":
            dom_hrs, dom_label = a_hrs, "Afternoon Travel Window (12 PM – 5 PM)"
        elif tfilter == "evening":
            dom_hrs, dom_label = e_hrs, "Evening Return Rush (5 PM – 9 PM)"
        else:
            if e_mean >= m_mean and e_mean >= a_mean:
                dom_hrs = [h for h in e_hrs if hourly_bands[h] == hourly_bands[e_peak_h]] or [e_peak_h - 1, e_peak_h]
                dom_label = "Evening Commute Rush"
            elif m_mean > e_mean:
                dom_hrs = [h for h in m_hrs if hourly_bands[h] == hourly_bands[m_peak_h]] or [m_peak_h, m_peak_h + 1]
                dom_label = "Morning Commute Rush"
            else:
                dom_hrs = [a_peak_h, (a_peak_h + 1) % 24]
                dom_label = "Midday Travel Peak"

        peak_h = max(eval_hours, key=lambda h: hourly_scores[h])
        peak_val = round(hourly_scores[peak_h], 1)
        peak_band = classify_congestion_from_score(peak_val)
        dom_s, dom_e = min(dom_hrs), (max(dom_hrs) + 1) % 24
        dom_win_12h = format_window_12h(dom_s, dom_e)

        # Weather check bounded strictly to <=16d Open-Meteo horizon
        rain_hrs = [h for h in eval_hours if w_map.get(f"{d_iso}T{h:02d}", {}).get("rain_expected")]
        day_w_sample = next((w_map[f"{d_iso}T{h:02d}"] for h in [9, 14, 18] if f"{d_iso}T{h:02d}" in w_map), None)
        weather_text = (
            "Rain expected during travel hours — allow wet-road buffer."
            if rain_hrs
            else (day_w_sample["display_condition"] if day_w_sample else "Weather forecast unavailable")
        )

        # Separate direct corridor matches from nearby advisories cleanly
        evs = find_matching_events(area, td, hour=None)
        direct_evs = [e for e in evs if e.get("relevance_scope") == "corridor"]
        nearby_evs = [e for e in evs if e.get("relevance_scope") == "nearby"]

        # Real evidence-backed contributing factors (no fake causation, no repetitive placeholder text)
        factors: list[dict[str, str]] = []
        jam_at_peak = jm.get(peak_h)
        if jam_at_peak is not None:
            factors.append({
                "kind": "historical",
                "text": f"BTP junction telemetry near {area} historically peaks around {format_hour_12h(peak_h)} ({jam_at_peak:.1f}% jam share; daily corridor mean {d_score:.1f}%).",
            })
        else:
            factors.append({
                "kind": "historical",
                "text": f"Historical corridor baseline averages {d_score:.1f}% across {area} monitoring roads.",
            })

        if cal.get("is_holiday") and cal.get("holiday_name"):
            factors.append({"kind": "calendar", "text": f"Karnataka public holiday ({cal['holiday_name']}): office commuting softens while retail/terminal corridors vary."})
        elif cal.get("is_long_weekend"):
            factors.append({"kind": "calendar", "text": f"{cal.get('long_weekend_length', 3)}-day long weekend pattern: higher intercity exit & return-corridor volume."})
        elif cal.get("is_pre_festival_window") and cal.get("next_holiday_name"):
            factors.append({"kind": "calendar", "text": f"Pre-festival window before {cal['next_holiday_name']}: evening market & terminal departures increase."})
        elif cal.get("is_post_festival_window") and cal.get("prev_holiday_name"):
            factors.append({"kind": "calendar", "text": f"Post-holiday return window after {cal['prev_holiday_name']}: highway entry demand can remain elevated."})
        elif cal.get("is_weekend"):
            factors.append({"kind": "calendar", "text": f"{cal['day_name']} weekend demand: midday & evening shopping hubs stay active."})
        else:
            factors.append({"kind": "model_feature", "text": f"{cal['day_name']} weekday office & college commuting across morning ({m_mean:.0f}%) and evening ({e_mean:.0f}%) windows."})

        if rain_hrs:
            factors.append({"kind": "weather", "text": f"Rain forecast near {format_hour_12h(rain_hrs[0])} (Open-Meteo) — slippery roads slow intersections."})

        if day_incs:
            factors.append({"kind": "restriction", "text": f"Verified active restriction in {area}: {day_incs[0]['title']}."})
        elif direct_evs:
            factors.append({"kind": "restriction", "text": f"Direct corridor event/work: {direct_evs[0]['title']} ({direct_evs[0].get('venue') or area})."})
        elif nearby_evs:
            factors.append({"kind": "nearby", "text": f"Nearby Bengaluru notice ({nearby_evs[0].get('distance_km', '?')} km away): {nearby_evs[0]['title']}."})

        # Keep alternative timing strictly secondary
        non_peak_hrs = [h for h in range(6, 22) if hourly_bands[h] != "HIGH"]
        best_Pool = non_peak_hrs or eval_hours
        best_h = min(best_Pool, key=lambda h: (hourly_scores[h], h))
        best_alt_label = format_window_12h(best_h, (best_h + 2) % 24) if best_h < 22 else format_hour_bucket_12h(best_h)
        best_alt_band = hourly_bands[best_h]

        ctx_notes = [f["text"] for f in factors[1:3]]
        date_friendly = (
            "Today" if td == ist_now.date() else ("Tomorrow" if td == ist_now.date() + timedelta(days=1) else td.strftime("%a, %d %b"))
        )

        # Compatibility block entry (distinct period rather than 8 AM–10 PM monolith)
        blk = {
            "date": d_iso,
            "date_label": format_short_ist_day(td),
            "date_friendly": date_friendly,
            "area": area,
            "period_title": dom_label,
            "time_window": dom_win_12h,
            "start_hour": dom_s,
            "band": peak_band,
            "band_label": congestion_band_label(peak_band),
            "score": peak_val,
            "summary": factors[0]["text"],
            "contributing_factors": factors,
            "morning_peak": {"window": format_hour_bucket_12h(m_peak_h), "band": classify_congestion_from_score(m_mean)},
            "evening_peak": {"window": format_hour_bucket_12h(e_peak_h), "band": classify_congestion_from_score(e_mean)},
            "suggested_departure": best_alt_label,
            "suggested_band": congestion_band_label(best_alt_band),
            "weather_note": weather_text,
            "weather_available": bool(day_w_sample),
            "rain_expected": bool(rain_hrs),
            "alerts": [{"title": i["title"], "severity": i["severity"]} for i in day_incs[:2]],
            "direct_events": [e["title"] for e in direct_evs[:2]],
            "nearby_events": [{"title": e["title"], "distance_km": e.get("distance_km")} for e in nearby_evs[:2]],
            "calendar_note": "; ".join(ctx_notes) if ctx_notes else None,
            "events": [e["title"] for e in direct_evs[:2]],
        }
        upcoming_blocks.append(blk)

        # Group signature key: group consecutive days ONLY if band, regime, weather rain, holidays & active restrictions match!
        sig = (
            peak_band,
            dom_label,
            "weekend" if cal.get("is_weekend") else "weekday",
            cal.get("holiday_name") or "",
            bool(cal.get("is_pre_festival_window")),
            bool(cal.get("is_post_festival_window")),
            bool(cal.get("is_long_weekend")),
            bool(rain_hrs),
            tuple(i["title"] for i in day_incs[:2]),
            tuple(e["title"] for e in direct_evs[:2]),
        )
        day_summaries.append({"td": td, "blk": blk, "sig": sig, "cal": cal})

        day_cards.append({
            "date": d_iso,
            "date_label": format_short_ist_day(td),
            "date_friendly": date_friendly,
            "blocks": [blk],
            "best_departure": best_alt_label,
            "best_band": best_alt_band,
            "weather_note": weather_text,
            "weather_available": bool(day_w_sample),
        })

    # Consolidate identical consecutive days into clean Insight Cards
    insight_cards: list[dict[str, Any]] = []
    for item in day_summaries:
        blk = item["blk"]
        # Optional UI filtering
        if bfilter != "ALL" and blk["band"] != bfilter:
            continue
        if efilter == "holiday_event" and not (item["cal"].get("is_holiday") or item["cal"].get("is_long_weekend") or item["cal"].get("is_pre_festival_window") or blk["direct_events"]):
            continue
        if efilter == "weather_alert" and not (blk["rain_expected"] or blk["alerts"]):
            continue
        if efilter == "restriction" and not (blk["alerts"] or blk["direct_events"]):
            continue

        if insight_cards and insight_cards[-1]["_sig"] == item["sig"] and (item["td"] - insight_cards[-1]["_last_td"]).days == 1:
            g = insight_cards[-1]
            g["_last_td"] = item["td"]
            g["day_count"] += 1
            g["end_date"] = blk["date"]
            g["date_span_label"] = f"{g['start_friendly']} – {blk['date_friendly']} ({g['day_count']} days)"
        else:
            insight_cards.append({
                "_sig": item["sig"],
                "_last_td": item["td"],
                "day_count": 1,
                "start_date": blk["date"],
                "end_date": blk["date"],
                "start_friendly": blk["date_friendly"],
                "date_span_label": blk["date_friendly"],
                "area": area,
                "band": blk["band"],
                "band_label": blk["band_label"],
                "score": blk["score"],
                "period_title": blk["period_title"],
                "time_window": blk["time_window"],
                "start_hour": blk["start_hour"],
                "morning_peak": blk["morning_peak"],
                "evening_peak": blk["evening_peak"],
                "contributing_factors": blk["contributing_factors"],
                "weather_note": blk["weather_note"],
                "weather_available": blk["weather_available"],
                "rain_expected": blk["rain_expected"],
                "alerts": blk["alerts"],
                "direct_events": blk["direct_events"],
                "nearby_events": blk["nearby_events"],
                "suggested_departure": blk["suggested_departure"],
                "suggested_band": blk["suggested_band"],
            })

    for ic in insight_cards:
        ic.pop("_sig", None)
        ic.pop("_last_td", None)

    return {
        "area": area,
        "days_requested": days_n,
        "time_filter": tfilter,
        "band_filter": bfilter,
        "event_filter": efilter,
        "insight_cards": insight_cards,
        "upcoming_blocks": upcoming_blocks,
        "days": day_cards,
        "weather_attribution": "Weather data by Open-Meteo.com" if w_map else None,
        "limitation_notice": "Based on Bengaluru historical corridor data & BTP 168h profiles (evidence-based associations, not live traffic counts).",
    }
