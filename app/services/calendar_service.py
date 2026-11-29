"""Holiday-aware monthly Traffic Calendar service."""
from __future__ import annotations

import calendar
from datetime import date
from typing import Any

from app.db import get_db
from app.providers.holidays_provider import get_date_calendar_context, get_verified_holidays_for_year
from app.services.prediction_service import predict_for_city_location


def get_monthly_traffic_calendar(
    city_id: str,
    area_name: str,
    year: int,
    month: int,
    hour: int = 9,
) -> dict[str, Any]:
    """Build a monthly calendar grid combining verified holidays, long weekends, incidents, and predictions."""
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")

    if not (1 <= month <= 12) or not (2000 <= year <= 2035):
        raise ValueError("Invalid year or month.")

    num_days = calendar.monthrange(year, month)[1]
    region = city["holiday_region"]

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

    days_list = []
    for day_num in range(1, num_days + 1):
        d = date(year, month, day_num)
        d_iso = d.isoformat()
        cal_ctx = get_date_calendar_context(d, region)
        try:
            pred = predict_for_city_location(city_id=city_id, area_name=area_name, date_str=d_iso, hour=hour)
            category = pred["category"]
            score = pred.get("predicted_congestion_level")
        except Exception:
            category = "UNAVAILABLE"
            score = None

        day_incidents = [
            inc for inc in incidents
            if (inc["start_datetime"][:10] <= d_iso) and (not inc["end_datetime"] or inc["end_datetime"][:10] >= d_iso)
        ]
        day_events = [ev for ev in events if ev["start_datetime"][:10] <= d_iso <= ev["end_datetime"][:10]]

        days_list.append({
            "date": d_iso,
            "day": day_num,
            "day_of_week": cal_ctx["day_of_week"],
            "day_name": cal_ctx["day_name"],
            "is_weekend": cal_ctx["is_weekend"],
            "is_holiday": cal_ctx["is_holiday"],
            "holiday_name": cal_ctx["holiday_name"],
            "is_long_weekend": cal_ctx["is_long_weekend"],
            "is_possible_extended_weekend": cal_ctx["is_possible_extended_weekend"],
            "category": category,
            "predicted_score": score,
            "incidents_count": len(day_incidents),
            "events_count": len(day_events),
        })

    return {
        "city_id": city_id,
        "city_name": city["name"],
        "area_name": area_name,
        "year": year,
        "month": month,
        "month_name": calendar.month_name[month],
        "selected_hour": hour,
        "cell_definition": (
            f"Daily ML predicted congestion category at {hour:02d}:00 context"
            if city_id == "bengaluru"
            else f"Corridor ML predicted congestion category for typical {hour:02d}:00 speed (holiday context shown separately)"
        ),
        "first_weekday": calendar.monthrange(year, month)[0],  # 0=Mon..6=Sun
        "days": days_list,
        "month_holidays": [
            h for h in get_verified_holidays_for_year(region, year)
            if h["holiday_date"].startswith(month_prefix)
        ],
    }
