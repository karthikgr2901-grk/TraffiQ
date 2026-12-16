"""Holiday-aware monthly Traffic Calendar service with batch ML inference, caching, and Open-Meteo horizon integration."""
from __future__ import annotations

import calendar
from datetime import date
from typing import Any

from app.db import get_db
from app.providers.events_provider import find_matching_events
from app.providers.holidays_provider import get_date_calendar_context, get_verified_holidays_for_year
from app.providers.weather_provider import get_weather_range_map
from app.services.prediction_service import (
    _CALENDAR_CACHE,
    _INCIDENT_PENALTY,
    _load_junctions_df,
    get_db_holiday_map,
    predict_for_city_location,
)
from app.utils.time_ist import format_hour_bucket_12h, now_ist
from ml.config import assess_data_confidence
from ml.inference import load_model_bundle, predict_bengaluru_calendar_month_batch
from ml.preprocessing import BENGALURU_AREA_COORDS, classify_congestion_from_score


def get_monthly_traffic_calendar(
    city_id: str,
    area_name: str,
    year: int,
    month: int,
    hour: int = 9,
    mode: str = "hour",
) -> dict[str, Any]:
    """Build a monthly calendar grid with consistent per-cell prediction mode, weather horizon, and keyed caching."""
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")

    if not (1 <= month <= 12) or not (2000 <= year <= 2035):
        raise ValueError("Invalid year or month.")

    req_mode = str(mode or "hour").strip().lower()
    if req_mode in {"at_hour", "selected_time", "hour"}:
        cal_mode = "hour"
        eval_hour = max(0, min(23, int(hour)))
    elif req_mode == "morning":
        cal_mode = "morning"
        eval_hour = 9
    elif req_mode == "evening":
        cal_mode = "evening"
        eval_hour = 18
    elif req_mode == "daily":
        cal_mode = "daily"
        eval_hour = max(0, min(23, int(hour)))
    else:
        cal_mode = "hour"
        eval_hour = max(0, min(23, int(hour)))

    num_days = calendar.monthrange(year, month)[1]
    region = city["holiday_region"]
    month_prefix = f"{year:04d}-{month:02d}"

    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, start_datetime, end_datetime, source_name, source_url, status
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        """,
        (city_id,),
    ).fetchall()
    incidents = [dict(r) for r in inc_rows]

    ev_rows = db.execute(
        "SELECT * FROM public_events WHERE city_id = ? AND start_datetime LIKE ?",
        (city_id, f"{month_prefix}%"),
    ).fetchall()
    events = [dict(r) for r in ev_rows]

    try:
        _, meta_b = load_model_bundle("bengaluru", "bengaluru_daily") if city_id == "bengaluru" else ({}, {"version": "v1"})
        model_ver = str(meta_b.get("version") or "v2")
    except Exception:
        model_ver = "v2"

    coords = BENGALURU_AREA_COORDS.get(area_name, {}) if city_id == "bengaluru" else {}
    w_map = get_weather_range_map(float(coords.get("lat") or 12.9716), float(coords.get("lon") or 77.5946)) if city_id == "bengaluru" else {}
    today_ist = now_ist().date()

    inc_sig = tuple((i["id"], i["severity"], i["start_datetime"], i.get("end_datetime")) for i in incidents)
    weather_tag = f"{today_ist.isoformat()}:{len(w_map)}"
    cache_key = (city_id, area_name, year, month, eval_hour, cal_mode, model_ver, inc_sig, weather_tag)
    if cache_key in _CALENDAR_CACHE:
        return dict(_CALENDAR_CACHE[cache_key])

    month_dates = [date(year, month, d) for d in range(1, num_days + 1)]
    batch_results: dict[str, dict[str, Any]] = {}
    batch_morn: dict[str, dict[str, Any]] = {}
    batch_eve: dict[str, dict[str, Any]] = {}
    if city_id == "bengaluru":
        try:
            hol_map = get_db_holiday_map("KA")
            jdf = _load_junctions_df()
            preds = predict_bengaluru_calendar_month_batch(
                area_name=area_name,
                dates=month_dates,
                hour=eval_hour,
                mode="daily" if cal_mode == "daily" else "hour",
                junctions_df=jdf,
                custom_holidays=hol_map,
            )
            batch_results = {p["date"]: p for p in preds}
            preds_m = predict_bengaluru_calendar_month_batch(
                area_name=area_name, dates=month_dates, hour=9, mode="hour", junctions_df=jdf, custom_holidays=hol_map
            )
            preds_e = predict_bengaluru_calendar_month_batch(
                area_name=area_name, dates=month_dates, hour=18, mode="hour", junctions_df=jdf, custom_holidays=hol_map
            )
            batch_morn = {p["date"]: p for p in preds_m}
            batch_eve = {p["date"]: p for p in preds_e}
        except ValueError:
            batch_results = {}

    days_list = []
    for d in month_dates:
        d_iso = d.isoformat()
        day_incidents = [
            inc for inc in incidents
            if (inc["start_datetime"][:10] <= d_iso) and (not inc["end_datetime"] or inc["end_datetime"][:10] >= d_iso)
        ]
        area_incidents = [
            inc for inc in day_incidents
            if (not area_name) or (area_name.lower() in (inc.get("affected_area") or "").lower())
            or ((inc.get("affected_area") or "").lower() in area_name.lower())
        ]
        inc_pen = max((_INCIDENT_PENALTY.get(str(i["severity"]).upper(), 3.0) for i in area_incidents), default=0.0)

        if d_iso in batch_results:
            b = batch_results[d_iso]
            cal_ctx = b["calendar"]
            score = min(100.0, float(b["predicted_score"]) + inc_pen)
            category = classify_congestion_from_score(score)
        else:
            cal_ctx = get_date_calendar_context(d, region)
            try:
                pred = predict_for_city_location(city_id=city_id, area_name=area_name, date_str=d_iso, hour=eval_hour)
                category = pred["category"]
                score = pred.get("predicted_congestion_level")
            except Exception:
                category = "UNAVAILABLE"
                score = None

        curated_evs = find_matching_events(area_name, d, hour=None) if city_id == "bengaluru" else []
        day_events = [ev for ev in events if ev["start_datetime"][:10] <= d_iso <= ev["end_datetime"][:10]]
        seen_ev_titles = {str(e.get("title") or "") for e in day_events}
        for ce in curated_evs:
            if ce["title"] not in seen_ev_titles:
                day_events.append(ce)

        qual_note = None
        if cal_ctx.get("is_pre_festival_window") and cal_ctx.get("next_holiday_name"):
            qual_note = (
                f"Pre-festival window ({cal_ctx['days_until_next_holiday']}d before {cal_ctx['next_holiday_name']}): "
                "intercity exits, terminals, and shopping corridors may see higher evening demand."
            )
        elif cal_ctx.get("is_post_festival_window") and cal_ctx.get("prev_holiday_name"):
            qual_note = (
                f"Post-festival return window ({cal_ctx['days_since_prev_holiday']}d after {cal_ctx['prev_holiday_name']}): "
                "return commuting and city-entry highways can run heavier."
            )

        # Upcoming Open-Meteo weather summary ONLY inside supported <=16-day forecast horizon
        days_ahead = (d - today_ist).days
        weather_cell = None
        if 0 <= days_ahead <= 15 and w_map:
            target_w_key = f"{d_iso}T{eval_hour:02d}"
            w_slot = w_map.get(target_w_key) or next((w_map[f"{d_iso}T{h:02d}"] for h in [9, 14, 18] if f"{d_iso}T{h:02d}" in w_map), None)
            if w_slot:
                weather_cell = {
                    "available": True,
                    "canonical": w_slot["weather"],
                    "condition": w_slot["display_condition"],
                    "rain_expected": w_slot["rain_expected"],
                    "temp_c": w_slot.get("temp_c"),
                    "advisory": w_slot.get("advisory"),
                }

        m_cat = classify_congestion_from_score(min(100.0, float(batch_morn[d_iso]["predicted_score"]) + inc_pen)) if d_iso in batch_morn else None
        e_cat = classify_congestion_from_score(min(100.0, float(batch_eve[d_iso]["predicted_score"]) + inc_pen)) if d_iso in batch_eve else None

        days_list.append({
            "date": d_iso,
            "day": d.day,
            "day_of_week": cal_ctx["day_of_week"],
            "day_name": cal_ctx["day_name"],
            "is_weekend": cal_ctx["is_weekend"],
            "is_holiday": cal_ctx["is_holiday"],
            "holiday_name": cal_ctx["holiday_name"],
            "festival_category": cal_ctx.get("festival_category", "None"),
            "is_pre_festival_window": cal_ctx.get("is_pre_festival_window", False),
            "is_post_festival_window": cal_ctx.get("is_post_festival_window", False),
            "is_long_weekend": cal_ctx["is_long_weekend"],
            "long_weekend_length": cal_ctx.get("long_weekend_length", 0),
            "is_possible_extended_weekend": cal_ctx["is_possible_extended_weekend"],
            "category": category,
            "predicted_score": round(float(score), 1) if score is not None else None,
            "morning_category": m_cat,
            "evening_category": e_cat,
            "incidents_count": len(area_incidents),
            "incidents": [
                {
                    "title": i["title"],
                    "category": i["category"],
                    "severity": i["severity"],
                    "affected_area": i["affected_area"],
                    "affected_road": i.get("affected_road"),
                    "source_name": i.get("source_name"),
                    "source_url": i.get("source_url"),
                }
                for i in area_incidents[:3]
            ],
            "events_count": len(day_events),
            "events": day_events[:4],
            "weather": weather_cell,
            "qualitative_festival_advisory": qual_note,
        })

    hr_bucket = format_hour_bucket_12h(eval_hour)
    data_conf = assess_data_confidence(date(year, month, 1)) if city_id == "bengaluru" else None
    result = {
        "city_id": city_id,
        "city_name": city["name"],
        "area_name": area_name,
        "year": year,
        "month": month,
        "month_name": calendar.month_name[month],
        "selected_hour": eval_hour,
        "selected_hour_label": hr_bucket,
        "mode": cal_mode,
        "data_confidence": data_conf,
        "weather_attribution": "Weather data by Open-Meteo.com" if w_map else None,
        "cell_definition": (
            "Daily historical overview per date across Bengaluru corridors."
            if cal_mode == "daily" and city_id == "bengaluru"
            else (
                "Morning travel estimate (9:00 AM - 10:00 AM IST)."
                if cal_mode == "morning"
                else (
                    "Evening travel estimate (6:00 PM - 7:00 PM IST)."
                    if cal_mode == "evening"
                    else f"Traffic estimate for {hr_bucket} IST combining corridor pattern and hourly profile."
                )
            )
        ),
        "first_weekday": calendar.monthrange(year, month)[0],  # 0=Mon..6=Sun
        "days": days_list,
        "month_holidays": [
            h for h in get_verified_holidays_for_year(region, year)
            if h["holiday_date"].startswith(month_prefix)
        ],
    }
    if len(_CALENDAR_CACHE) > 64:
        _CALENDAR_CACHE.clear()
    _CALENDAR_CACHE[cache_key] = dict(result)
    return result
