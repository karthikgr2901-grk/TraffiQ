"""Holiday-aware 5-mode Traffic Calendar service with Daily Travel Outlook, weather horizon, and Upcoming Events feed."""
from __future__ import annotations

import calendar
from datetime import date
from typing import Any

from app.db import get_db
from app.providers.events_provider import find_matching_events, load_month_verified_events
from app.providers.holidays_provider import get_date_calendar_context, get_verified_holidays_for_year
from app.providers.weather_provider import get_weather_range_map
from app.services.prediction_service import (
    _CALENDAR_CACHE,
    _INCIDENT_PENALTY,
    _load_junctions_df,
    get_db_holiday_map,
    predict_for_city_location,
)
from app.utils.time_ist import format_hour_12h, format_hour_bucket_12h, now_ist
from ml.config import assess_data_confidence
from ml.inference import load_model_bundle, predict_bengaluru_calendar_month_batch
from ml.preprocessing import BENGALURU_AREA_COORDS, classify_congestion_from_score


def get_monthly_traffic_calendar(
    city_id: str,
    area_name: str,
    year: int,
    month: int,
    hour: int = 9,
    mode: str = "daily_outlook",
) -> dict[str, Any]:
    """Build a monthly calendar supporting Daily Travel Outlook (default), Morning, Afternoon, Evening, and Selected Hour."""
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")

    if not (1 <= month <= 12) or not (2000 <= year <= 2035):
        raise ValueError("Invalid year or month.")

    req_mode = str(mode or "daily_outlook").strip().lower()
    if req_mode in {"at_hour", "selected_time", "hour"}:
        cal_mode = "hour"
        eval_hour = max(0, min(23, int(hour)))
    elif req_mode == "morning":
        cal_mode = "morning"
        eval_hour = 9
    elif req_mode == "afternoon":
        cal_mode = "afternoon"
        eval_hour = 14
    elif req_mode == "evening":
        cal_mode = "evening"
        eval_hour = 18
    elif req_mode == "daily":
        cal_mode = "daily"
        eval_hour = 9
    else:
        cal_mode = "daily_outlook"
        eval_hour = 9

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
        _, meta_b = load_model_bundle("bengaluru", "bengaluru_daily") if city_id == "bengaluru" else ({}, {"version": "v2.1"})
        model_ver = str(meta_b.get("version") or "v2.1")
    except Exception:
        model_ver = "v2.1"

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
    batch_aft: dict[str, dict[str, Any]] = {}
    batch_eve: dict[str, dict[str, Any]] = {}
    if city_id == "bengaluru":
        try:
            hol_map = get_db_holiday_map("KA")
            jdf = _load_junctions_df()
            batch_mode = "daily" if cal_mode == "daily" else "hour"
            preds = predict_bengaluru_calendar_month_batch(
                area_name=area_name,
                dates=month_dates,
                hour=eval_hour,
                mode=batch_mode,
                junctions_df=jdf,
                custom_holidays=hol_map,
            )
            batch_results = {p["date"]: p for p in preds}
            preds_m = predict_bengaluru_calendar_month_batch(
                area_name=area_name, dates=month_dates, hour=9, mode="hour", junctions_df=jdf, custom_holidays=hol_map
            )
            preds_a = predict_bengaluru_calendar_month_batch(
                area_name=area_name, dates=month_dates, hour=14, mode="hour", junctions_df=jdf, custom_holidays=hol_map
            )
            preds_e = predict_bengaluru_calendar_month_batch(
                area_name=area_name, dates=month_dates, hour=18, mode="hour", junctions_df=jdf, custom_holidays=hol_map
            )
            batch_morn = {p["date"]: p for p in preds_m}
            batch_aft = {p["date"]: p for p in preds_a}
            batch_eve = {p["date"]: p for p in preds_e}
        except ValueError:
            batch_results = {}

    days_list = []
    upcoming_feed: list[dict[str, Any]] = []
    seen_feed_keys: set[tuple[str, str]] = set()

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

        m_score = min(100.0, float(batch_morn[d_iso]["predicted_score"]) + inc_pen) if d_iso in batch_morn else None
        a_score = min(100.0, float(batch_aft[d_iso]["predicted_score"]) + inc_pen) if d_iso in batch_aft else None
        e_score = min(100.0, float(batch_eve[d_iso]["predicted_score"]) + inc_pen) if d_iso in batch_eve else None
        m_cat = classify_congestion_from_score(m_score) if m_score is not None else None
        a_cat = classify_congestion_from_score(a_score) if a_score is not None else None
        e_cat = classify_congestion_from_score(e_score) if e_score is not None else None

        if cal_mode == "daily_outlook" and m_score is not None and a_score is not None and e_score is not None:
            cal_ctx = batch_morn[d_iso]["calendar"]
            # Weighted daytime commute outlook (35% Morning + 25% Afternoon + 40% Evening)
            score = min(100.0, round(0.35 * m_score + 0.25 * a_score + 0.40 * e_score, 1))
            category = classify_congestion_from_score(score)
        elif d_iso in batch_results:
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

        # Peak warning ensures severe Morning/Evening rush spikes are never concealed by daily aggregation
        peak_warning = None
        high_periods = []
        mod_periods = []
        if m_cat == "HIGH":
            high_periods.append("Morning")
        elif m_cat == "NEUTRAL":
            mod_periods.append("Morning")
        if a_cat == "HIGH":
            high_periods.append("Afternoon")
        elif a_cat == "NEUTRAL":
            mod_periods.append("Afternoon")
        if e_cat == "HIGH":
            high_periods.append("Evening")
        elif e_cat == "NEUTRAL":
            mod_periods.append("Evening")
        if high_periods and category != "HIGH":
            peak_warning = f"{' & '.join(high_periods)} HIGH rush"
        elif high_periods:
            peak_warning = f"Peak HIGH ({', '.join(high_periods)})"
        elif mod_periods and category == "LOW":
            peak_warning = f"{' & '.join(mod_periods)} MODERATE peak"

        curated_evs = find_matching_events(area_name, d, hour=None) if city_id == "bengaluru" else []
        direct_evs = [ce for ce in curated_evs if ce.get("relevance_scope") == "corridor" or not ce.get("is_roadwork")]
        day_events = [ev for ev in events if ev["start_datetime"][:10] <= d_iso <= ev["end_datetime"][:10]]
        seen_ev_titles = {str(e.get("title") or "") for e in day_events}
        for ce in direct_evs:
            if ce["title"] not in seen_ev_titles:
                day_events.append(ce)

        qual_note = None
        if cal_ctx.get("is_holiday") and cal_ctx.get("holiday_name"):
            qual_note = f"{cal_ctx['holiday_name']}: public holiday may lighten regular weekday office commutes while commercial corridors stay active."
        elif cal_ctx.get("is_long_weekend"):
            qual_note = f"{cal_ctx.get('long_weekend_length', 3)}-day long weekend: expect heavier highway exit / terminal demand."
        elif cal_ctx.get("is_pre_festival_window") and cal_ctx.get("next_holiday_name"):
            qual_note = f"Pre-festival travel ({cal_ctx['days_until_next_holiday']}d before {cal_ctx['next_holiday_name']}): evening terminal and market travel often rises."
        elif cal_ctx.get("is_post_festival_window") and cal_ctx.get("prev_holiday_name"):
            qual_note = f"Post-festival return ({cal_ctx['days_since_prev_holiday']}d after {cal_ctx['prev_holiday_name']}): city-entry corridors may run heavier."
        elif cal_ctx.get("is_weekend"):
            qual_note = "Weekend commercial & leisure activity across core junctions."

        # Weather horizon strictly bounded to Open-Meteo 0..15d
        days_ahead = (d - today_ist).days
        if 0 <= days_ahead <= 15:
            horizon_tier = "weather_supported"
            horizon_label = "Historical pattern + Open-Meteo weather forecast"
        elif days_ahead < 0:
            horizon_tier = "historical_past"
            horizon_label = "Historical dataset pattern (past date)"
        elif days_ahead <= 120:
            horizon_tier = "calendar_outlook"
            horizon_label = "Historical pattern + verified calendar outlook (weather unavailable)"
        else:
            horizon_tier = "long_range"
            horizon_label = "Long-range historical pattern (lower certainty; weather unavailable)"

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

        influences: list[str] = []
        if cal_ctx.get("is_holiday") and cal_ctx.get("holiday_name"):
            influences.append(f"Holiday: {cal_ctx['holiday_name']}")
        elif cal_ctx.get("is_weekend"):
            influences.append(f"{cal_ctx['day_name']} weekend pattern")
        else:
            influences.append(f"{cal_ctx['day_name']} weekday commuting")
        if m_cat == "HIGH" or e_cat == "HIGH":
            influences.append("Recurring peak rush hours (" + " & ".join(high_periods or ["Daytime"]) + ")")
        if weather_cell and weather_cell.get("rain_expected"):
            influences.append(f"Rain advisory ({weather_cell['condition']})")
        if area_incidents:
            influences.append(f"Active restriction: {area_incidents[0]['title']}")

        # Populate Upcoming Events / Advisories sidebar feed cleanly
        if cal_ctx.get("is_holiday") and cal_ctx.get("holiday_name") and (d_iso, "hol") not in seen_feed_keys:
            seen_feed_keys.add((d_iso, "hol"))
            upcoming_feed.append({
                "date": d_iso,
                "date_label": d.strftime("%d %b (%a)"),
                "type": "long_weekend" if cal_ctx.get("is_long_weekend") else "holiday",
                "title": cal_ctx["holiday_name"],
                "detail": f"{cal_ctx.get('long_weekend_length', 3)}-Day Long Weekend" if cal_ctx.get("is_long_weekend") else "Karnataka Gazetted Holiday",
                "source": "Karnataka DPAR Notification",
            })
        elif cal_ctx.get("is_pre_festival_window") and cal_ctx.get("next_holiday_name") and (d_iso, "pre") not in seen_feed_keys and cal_ctx.get("days_until_next_holiday") == 1:
            seen_feed_keys.add((d_iso, "pre"))
            upcoming_feed.append({
                "date": d_iso,
                "date_label": d.strftime("%d %b (%a)"),
                "type": "festival_window",
                "title": f"Pre-festival eve ({cal_ctx['next_holiday_name']})",
                "detail": "Possible evening highway & market surge",
                "source": "Calendar Surge Context",
            })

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
            "afternoon_category": a_cat,
            "evening_category": e_cat,
            "peak_warning": peak_warning,
            "horizon_tier": horizon_tier,
            "horizon_label": horizon_label,
            "dominant_influences": influences[:4],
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

    # Add curated verified events in month + active area incidents to feed
    if city_id == "bengaluru":
        for mv in load_month_verified_events(area_name, year, month):
            if (mv["start_date"], mv["title"]) not in seen_feed_keys:
                seen_feed_keys.add((mv["start_date"], mv["title"]))
                upcoming_feed.append({
                    "date": mv["start_date"],
                    "date_label": mv["start_date"] if mv["start_date"] == mv["end_date"] else f"{mv['start_date']} to {mv['end_date']}",
                    "type": "event",
                    "title": mv["title"],
                    "detail": f"{mv['category']} · {mv['venue'] or ''}",
                    "source": mv.get("source_name") or "Verified Event",
                })
        for inc in incidents:
            if area_name.lower() in str(inc.get("affected_area") or "").lower() or str(inc.get("affected_area") or "").lower() in area_name.lower():
                inc_d = max(f"{year:04d}-{month:02d}-01", str(inc.get("start_datetime") or today_ist.isoformat())[:10])
                if inc_d.startswith(month_prefix) and (inc_d, inc["title"]) not in seen_feed_keys:
                    seen_feed_keys.add((inc_d, inc["title"]))
                    upcoming_feed.append({
                        "date": inc_d,
                        "date_label": "Active corridor advisory",
                        "type": "alert",
                        "title": inc["title"],
                        "detail": f"{inc['severity']} · {inc['affected_area']}",
                        "source": inc.get("source_name") or "Verified Restriction",
                    })
    upcoming_feed.sort(key=lambda x: str(x["date"]))

    hr_12 = format_hour_12h(eval_hour)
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
        "selected_hour_12h": hr_12,
        "selected_hour_label": hr_bucket,
        "mode": cal_mode,
        "data_confidence": data_conf,
        "weather_attribution": "Weather data by Open-Meteo.com" if w_map else None,
        "cell_definition": (
            "Daily Travel Outlook (35% Morning + 25% Afternoon + 40% Evening daytime synthesis with peak-rush alerts)."
            if cal_mode == "daily_outlook"
            else (
                "Daily historical baseline average across corridors."
                if cal_mode == "daily" and city_id == "bengaluru"
                else (
                    "Morning Travel Estimate (7:00 AM – 11:00 AM IST rush window)."
                    if cal_mode == "morning"
                    else (
                        "Afternoon Travel Estimate (12:00 PM – 4:00 PM IST window)."
                        if cal_mode == "afternoon"
                        else (
                            "Evening Travel Estimate (5:00 PM – 9:00 PM IST rush window)."
                            if cal_mode == "evening"
                            else f"Traffic expected at {hr_12} ({hr_bucket} IST) — point-in-time estimate, not full-day outlook."
                        )
                    )
                )
            )
        ),
        "first_weekday": calendar.monthrange(year, month)[0],  # 0=Mon..6=Sun
        "days": days_list,
        "month_holidays": [
            h for h in get_verified_holidays_for_year(region, year)
            if h["holiday_date"].startswith(month_prefix)
        ],
        "upcoming_events_feed": upcoming_feed[:16],
    }
    if len(_CALENDAR_CACHE) > 64:
        _CALENDAR_CACHE.clear()
    _CALENDAR_CACHE[cache_key] = dict(result)
    return result
