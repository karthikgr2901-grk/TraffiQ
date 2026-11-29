"""Regional holiday and calendar provider integrating Karnataka DPAR 2026 & python-holidays."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.db import get_db
from ml.feature_engineering import compute_calendar_flags, get_india_subdiv_holidays


# Authoritative Government of Karnataka 2026 General Holidays (DPAR Notification No. DPAR 16 HHL 2025)
KARNATAKA_DPAR_2026 = [
    ("2026-01-15", "Makara Sankranti"),
    ("2026-01-26", "Republic Day"),
    ("2026-03-19", "Ugadi Festival"),
    ("2026-03-21", "Eid-ul-Fitr (Ramzan)"),
    ("2026-03-31", "Mahavir Jayanti"),
    ("2026-04-03", "Good Friday"),
    ("2026-04-14", "Dr. B. R. Ambedkar Jayanti"),
    ("2026-04-20", "Basava Jayanti"),
    ("2026-05-01", "May Day (Labour Day)"),
    ("2026-05-28", "Eid-ul-Zuha (Bakrid)"),
    ("2026-06-26", "Muharram"),
    ("2026-08-15", "Independence Day"),
    ("2026-08-26", "Eid-e-Milad"),
    ("2026-09-14", "Ganesha Chaturthi"),
    ("2026-10-02", "Mahatma Gandhi Jayanti"),
    ("2026-10-20", "Mahanavami / Ayudha Pooja"),
    ("2026-10-21", "Vijayadashami"),
    ("2026-11-10", "Deepavali / Bali Padyami"),
    ("2026-11-27", "Kanakadasa Jayanti"),
    ("2026-12-25", "Christmas"),
]


def get_verified_holidays_for_year(region: str, year: int) -> list[dict[str, Any]]:
    """Combine verified DB holidays (authoritative DPAR 2026 for KA) and python-holidays."""
    db = get_db()
    db_rows = db.execute(
        """
        SELECT holiday_date, holiday_name, region, category, source, verification_status
        FROM holidays
        WHERE region = ? AND holiday_date LIKE ?
        ORDER BY holiday_date ASC
        """,
        (region, f"{year:04d}-%"),
    ).fetchall()

    # For KA 2026, authoritative DPAR rows in DB supersede approximate python-holidays dates
    has_dpar_2026 = (region == "KA" and year == 2026 and any("DPAR" in (r["source"] or "") for r in db_rows))
    combined: dict[str, dict[str, Any]] = {}

    if not has_dpar_2026:
        base_map = get_india_subdiv_holidays(region, (year,))
        for d, name in base_map.items():
            combined[f"{d.isoformat()}::{name}"] = {
                "holiday_date": d.isoformat(),
                "holiday_name": name,
                "region": region,
                "category": "Gazetted / Regional Public Holiday",
                "source": "python-holidays (India / State Calendar)",
                "verification_status": "verified",
            }

    for r in db_rows:
        if has_dpar_2026 and "python-holidays" in (r["source"] or ""):
            continue
        key = f"{r['holiday_date']}::{r['holiday_name']}"
        combined[key] = dict(r)

    return sorted(combined.values(), key=lambda x: x["holiday_date"])


def get_date_calendar_context(target_date: date, region: str) -> dict[str, Any]:
    """Return full holiday, weekend, and long-weekend context prioritizing authoritative DB records."""
    db = get_db()
    rows = db.execute(
        "SELECT holiday_date, holiday_name, source FROM holidays WHERE region = ? AND verification_status = 'verified'",
        (region,),
    ).fetchall()

    custom_map: dict[date, str] = {}
    dpar_2026_present = (region == "KA" and any(r["holiday_date"].startswith("2026-") and "DPAR" in (r["source"] or "") for r in rows))
    for r in rows:
        if dpar_2026_present and r["holiday_date"].startswith("2026-") and "python-holidays" in (r["source"] or ""):
            continue
        try:
            custom_map[date.fromisoformat(r["holiday_date"])] = r["holiday_name"]
        except ValueError:
            continue

    # If DPAR 2026 is present for KA, compute flags directly against authoritative KA 2026 holidays
    if dpar_2026_present and target_date.year == 2026:
        # Build clean 2025/2026/2027 map replacing 2026 KA python-holidays entries
        ka_2025 = get_india_subdiv_holidays("KA", (2025,))
        ka_2027 = get_india_subdiv_holidays("KA", (2027,))
        merged = {}
        merged.update(ka_2025)
        merged.update({d: n for d, n in custom_map.items() if d.year == 2026})
        merged.update(ka_2027)
        # Compute directly using merged map without python-holidays 2026 overriding
        from datetime import timedelta
        hol_map = merged
        is_holiday = target_date in hol_map
        holiday_name = hol_map.get(target_date)
        dow = target_date.weekday()
        is_weekend = dow >= 5
        is_pre_holiday = (target_date + timedelta(days=1)) in hol_map
        is_post_holiday = (target_date - timedelta(days=1)) in hol_map

        def is_off(d: date) -> bool:
            return d.weekday() >= 5 or (d in hol_map)

        block_len = 0
        block_start = target_date
        if is_off(target_date):
            cur = target_date
            while is_off(cur - timedelta(days=1)):
                cur -= timedelta(days=1)
            block_start = cur
            cur = target_date
            while is_off(cur + timedelta(days=1)):
                cur += timedelta(days=1)
            block_len = (cur - block_start).days + 1
        has_hol_in_block = any((block_start + timedelta(days=i)) in hol_map for i in range(block_len)) if block_len >= 3 else False
        is_long_weekend = bool(block_len >= 3 and has_hol_in_block)
        is_possible_extended = False
        if not is_long_weekend:
            if (dow == 0 and (target_date + timedelta(days=1)) in hol_map) or (dow == 4 and (target_date - timedelta(days=1)) in hol_map):
                is_possible_extended = True
        return {
            "date": target_date.isoformat(),
            "day_of_week": dow,
            "day_name": target_date.strftime("%A"),
            "month": target_date.month,
            "day_of_month": target_date.day,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "holiday_name": holiday_name,
            "is_pre_holiday": is_pre_holiday,
            "is_post_holiday": is_post_holiday,
            "is_long_weekend": is_long_weekend,
            "long_weekend_length": block_len if is_long_weekend else 0,
            "is_possible_extended_weekend": is_possible_extended,
        }

    return compute_calendar_flags(target_date, subdiv=region, custom_holidays=custom_map)
