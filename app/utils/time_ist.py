"""Strict Asia/Kolkata (IST) date/time normalization and 12-hour AM/PM formatting utilities."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

IST_TZ = ZoneInfo("Asia/Kolkata")


def now_ist(override: datetime | None = None) -> datetime:
    """Return current timezone-aware IST datetime (converting naive/other-tz inputs cleanly)."""
    if override is None:
        return datetime.now(IST_TZ)
    if override.tzinfo is None:
        return override.replace(tzinfo=IST_TZ)
    return override.astimezone(IST_TZ)


def default_ist_date_and_hour(override_now: datetime | None = None) -> tuple[date, int]:
    """Return default date and next full IST hour (rollover to tomorrow 12:00 AM at 23:xx)."""
    cur = now_ist(override_now)
    next_hr = cur.hour + 1
    if next_hr >= 24:
        return cur.date() + timedelta(days=1), 0
    return cur.date(), next_hr


def format_hour_12h(hour: int) -> str:
    """Format integer hour (0..23) as strict 12-hour AM/PM string (no leading zero on 1..9)."""
    h = int(hour) % 24
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12
    if h12 == 0:
        h12 = 12
    return f"{h12}:00 {suffix}"


def format_hour_bucket_12h(hour: int) -> str:
    """Format 1-hour bucket [h, h+1) in strict 12h AM/PM notation (e.g. '11:00 PM - 12:00 AM')."""
    start_h = int(hour) % 24
    end_h = (start_h + 1) % 24
    return f"{format_hour_12h(start_h)} - {format_hour_12h(end_h)}"


def format_window_12h(start_hour: int, end_hour_exclusive: int) -> str:
    """Format multi-hour window cleanly in 12h AM/PM notation."""
    return f"{format_hour_12h(start_hour)} - {format_hour_12h(end_hour_exclusive % 24)}"


def format_short_ist_day(target_date: date) -> str:
    """Format date as 'Mon, 30 Nov' for concise verdict/chart headers."""
    return target_date.strftime("%a, %d %b").replace(" 0", " ")
