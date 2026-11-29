"""Regional holiday and calendar provider integrating python-holidays and DB custom records."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.db import get_db
from ml.feature_engineering import compute_calendar_flags, get_india_subdiv_holidays


def get_verified_holidays_for_year(region: str, year: int) -> list[dict[str, Any]]:
    """Combine verified python-holidays (IN subdivision) and DB-managed verified holidays."""
    base_map = get_india_subdiv_holidays(region, (year,))
    combined: dict[str, dict[str, Any]] = {}
    for d, name in base_map.items():
        combined[f"{d.isoformat()}::{name}"] = {
            "holiday_date": d.isoformat(),
            "holiday_name": name,
            "region": region,
            "category": "Gazetted / Regional Public Holiday",
            "source": "python-holidays (India / State Calendar)",
            "verification_status": "verified",
        }

    db = get_db()
    rows = db.execute(
        """
        SELECT holiday_date, holiday_name, region, category, source, verification_status
        FROM holidays
        WHERE region = ? AND holiday_date LIKE ?
        ORDER BY holiday_date ASC
        """,
        (region, f"{year:04d}-%"),
    ).fetchall()
    for r in rows:
        key = f"{r['holiday_date']}::{r['holiday_name']}"
        combined[key] = dict(r)

    return sorted(combined.values(), key=lambda x: x["holiday_date"])


def get_date_calendar_context(target_date: date, region: str) -> dict[str, Any]:
    """Return full holiday, weekend, and long-weekend context including admin-added DB holidays."""
    db = get_db()
    rows = db.execute(
        "SELECT holiday_date, holiday_name FROM holidays WHERE region = ? AND verification_status = 'verified'",
        (region,),
    ).fetchall()
    custom_map = {}
    for r in rows:
        try:
            custom_map[date.fromisoformat(r["holiday_date"])] = r["holiday_name"]
        except ValueError:
            continue
    return compute_calendar_flags(target_date, subdiv=region, custom_holidays=custom_map)
