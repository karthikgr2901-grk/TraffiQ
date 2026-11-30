"""Holiday-aware monthly Traffic Calendar service with batch ML inference and qualitative festival context."""
from __future__ import annotations

import calendar
from datetime import date
from typing import Any

from app.db import get_db
from app.providers.events_provider import find_matching_events
from app.providers.holidays_provider import get_date_calendar_context, get_verified_holidays_for_year
from app.services.prediction_service import (
    _INCIDENT_PENALTY,
    _load_junctions_df,
    get_db_holiday_map,
    predict_for_city_location,
)
from app.utils.time_ist import format_hour_bucket_12h
from ml.config import assess_data_confidence
from ml.inference import predict_bengaluru_calendar_month_batch
from ml.preprocessing import classify_congestion_from_score


def get_monthly_traffic_calendar(
    city_id: str,
    area_name: str,
    year: int,
    month: int,
    hour: int = 9,
    mode: str = "hour",
) -> dict[str, Any]:
    """Build a monthly calendar grid using batch ML predictions, verified Karnataka holidays, and scheduled restrictions."""
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")

    if not (1 <= month <= 12) or not (2000 <= year <= 2035):
        raise ValueError("Invalid year or month.")

    num_days = calendar.monthrange(year, month)[1]
    region = city["holiday_region"]
    cal_mode = "daily" if str(mode).lower() == "daily" else "hour"

    # Pre-fetch scheduled/active incidents overlapping this month
    month_prefix = f"{year:04d}-{month:02d}"
    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, start_datetime, end_datetime, status
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        """,
        (city_id,),
    ).fetchall()
    incidents = [dict(r) for r in inc_rows]

    # Public events for this month
    ev_rows = db.execute(
        "SELECT * FROM public_events WHERE city_id = ? AND start_datetime LIKE ?",
        (city_id, f"{month_prefix}%"),
    ).fetchall()
    events = [dict(r) for r in ev_rows]

    month_dates = [date(year, month, d) for d in range(1, num_days + 1)]
    batch_results: dict[str, dict[str, Any]] = {}
    if city_id == "bengaluru":
        try:
            hol_map = get_db_holiday_map("KA")
            jdf = _load_junctions_df()
            preds = predict_bengaluru_calendar_month_batch(
                area_name=area_name,
                dates=month_dates,
                hour=hour,
                mode=cal_mode,
                junctions_df=jdf,
                custom_holidays=hol_map,
            )
            batch_results = {p["date"]: p for p in preds}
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
                pred = predict_for_city_location(city_id=city_id, area_name=area_name, date_str=d_iso, hour=hour)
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
                "intercity exits, terminals, and shopping corridors may see higher evening activity; historical dataset sample size is modest."
            )
        elif cal_ctx.get("is_post_festival_window") and cal_ctx.get("prev_holiday_name"):
            qual_note = (
                f"Post-festival return window ({cal_ctx['days_since_prev_holiday']}d after {cal_ctx['prev_holiday_name']}): "
                "return commuting and city-entry highways can run heavier."
            )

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
            "incidents_count": len(day_incidents),
            "events_count": len(day_events),
            "events": day_events[:4],
            "qualitative_festival_advisory": qual_note,
        })

    hr_bucket = format_hour_bucket_12h(hour)
    data_conf = assess_data_confidence(date(year, month, 1)) if city_id == "bengaluru" else None
    return {
        "city_id": city_id,
        "city_name": city["name"],
        "area_name": area_name,
        "year": year,
        "month": month,
        "month_name": calendar.month_name[month],
        "selected_hour": hour,
        "selected_hour_label": hr_bucket,
        "mode": cal_mode,
        "data_confidence": data_conf,
        "cell_definition": (
            "Daily Bengaluru congestion baseline per calendar date (2022–2024 historical pattern + Karnataka DPAR 2026/2027 holidays)"
            if cal_mode == "daily" and city_id == "bengaluru"
            else f"Profile-based estimate for {hr_bucket} IST combining daily baseline with smoothed BTP junction hourly curve"
            if city_id == "bengaluru"
            else f"Corridor predicted congestion category for {hr_bucket} IST"
        ),
        "first_weekday": calendar.monthrange(year, month)[0],  # 0=Mon..6=Sun
        "days": days_list,
        "month_holidays": [
            h for h in get_verified_holidays_for_year(region, year)
            if h["holiday_date"].startswith(month_prefix)
        ],
    }
