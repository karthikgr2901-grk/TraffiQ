"""Calendar, holiday, cyclical, and forecast-safe feature engineering for TraffiQ."""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable

import holidays as pyholidays
import numpy as np
import pandas as pd


@lru_cache(maxsize=16)
def get_india_subdiv_holidays(subdiv: str, years: tuple[int, ...]) -> dict[date, str]:
    """Return verified region-specific public holidays using python-holidays."""
    cal = pyholidays.country_holidays("IN", subdiv=subdiv, years=list(years))
    return dict(cal)


def compute_calendar_flags(target_date: date, subdiv: str = "KA", custom_holidays: dict[date, str] | None = None) -> dict:
    """Compute verified holiday, pre/post-holiday, weekend, and long-weekend context for a date."""
    years = (target_date.year - 1, target_date.year, target_date.year + 1)
    hol_map = dict(get_india_subdiv_holidays(subdiv, years))
    if custom_holidays:
        hol_map.update(custom_holidays)

    is_holiday = target_date in hol_map
    holiday_name = hol_map.get(target_date)
    dow = target_date.weekday()  # 0=Mon..6=Sun
    is_weekend = dow >= 5
    is_pre_holiday = (target_date + timedelta(days=1)) in hol_map
    is_post_holiday = (target_date - timedelta(days=1)) in hol_map

    # Detect contiguous non-working block (weekend + official holidays)
    def is_off(d: date) -> bool:
        return d.weekday() >= 5 or (d in hol_map)

    block_len = 0
    block_start = target_date
    block_end = target_date
    if is_off(target_date):
        cur = target_date
        while is_off(cur - timedelta(days=1)):
            cur -= timedelta(days=1)
        block_start = cur
        cur = target_date
        while is_off(cur + timedelta(days=1)):
            cur += timedelta(days=1)
        block_end = cur
        block_len = (block_end - block_start).days + 1

    # Official long weekend: >= 3 contiguous days off that includes at least one official holiday
    has_hol_in_block = any(
        (block_start + timedelta(days=i)) in hol_map for i in range(block_len)
    ) if block_len >= 3 else False
    is_long_weekend = bool(block_len >= 3 and has_hol_in_block)

    # Possible extended weekend (requires 1 day of leave on Tue or Thu when adjacent to Mon/Fri holiday)
    is_possible_extended = False
    if not is_long_weekend:
        if dow == 0 and (target_date + timedelta(days=1)) in hol_map:  # Mon before Tue holiday
            is_possible_extended = True
        elif dow == 4 and (target_date - timedelta(days=1)) in hol_map:  # Fri after Thu holiday
            is_possible_extended = True

    # Days until next holiday & days since previous holiday (bounded search +/- 60 days)
    days_until = 60
    for delta in range(0, 61):
        if (target_date + timedelta(days=delta)) in hol_map:
            days_until = delta
            break
    days_since = 60
    for delta in range(0, 61):
        if (target_date - timedelta(days=delta)) in hol_map:
            days_since = delta
            break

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
        "days_until_next_holiday": days_until,
        "days_since_prev_holiday": days_since,
    }


def build_bengaluru_daily_features(df: pd.DataFrame, subdiv: str = "KA") -> pd.DataFrame:
    """Build strictly forecast-time-available features for Bengaluru daily traffic records.

    Notice: We intentionally exclude simultaneous targets/derived columns
    (Average Speed, Travel Time Index, Congestion Level, Road Capacity Utilization,
    Environmental Impact, Incident Reports, etc.) when predicting traffic volume/congestion,
    preventing target leakage.
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"]).dt.date
    years = tuple(sorted({d.year for d in dates} | {min(d.year for d in dates) - 1, max(d.year for d in dates) + 1}))
    hol_map = get_india_subdiv_holidays(subdiv, years)

    d_series = pd.to_datetime(out["date"])
    out["day_of_week"] = d_series.dt.day_of_week
    out["day_of_month"] = d_series.dt.day
    out["month"] = d_series.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["sin_dow"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["cos_dow"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["sin_month"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["cos_month"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)

    out["is_holiday"] = [int(d in hol_map) for d in dates]
    out["is_pre_holiday"] = [int((d + timedelta(days=1)) in hol_map) for d in dates]
    out["is_post_holiday"] = [int((d - timedelta(days=1)) in hol_map) for d in dates]

    # Long weekend indicator
    lw_flags = []
    for d in dates:
        if d.weekday() >= 5 or d in hol_map:
            # Check if adjacent day is holiday or weekend forming >= 3 days
            info = compute_calendar_flags(d, subdiv=subdiv)
            lw_flags.append(int(info["is_long_weekend"]))
        else:
            lw_flags.append(0)
    out["is_long_weekend"] = lw_flags
    out["has_roadwork"] = (out["roadwork"].astype(str).str.lower() == "yes").astype(int)
    return out


def build_hourly_cyclical_features(df: pd.DataFrame, has_dow: bool = False) -> pd.DataFrame:
    """Build cyclical time-of-day (and optional day-of-week) features for hourly profiles."""
    out = df.copy()
    out["sin_hour"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["is_morning_peak"] = out["hour"].between(8, 11).astype(int)
    out["is_evening_peak"] = out["hour"].between(17, 20).astype(int)
    if has_dow and "day_of_week" in out.columns:
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        out["sin_dow"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
        out["cos_dow"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    return out
