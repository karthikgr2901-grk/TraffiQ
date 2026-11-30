"""Centralized configuration for Bengaluru congestion thresholds, zones, dataset bounds, and validation."""
from __future__ import annotations

from datetime import date
from typing import Any

# Empirically calibrated congestion cut-offs on Kaggle Bengaluru daily dataset (N=8,936, 2022-01-01..2024-08-09):
# Empirical distribution has 43.48% right-censored saturation at 100.0 (Q25=64.29, Q50=92.39, Q75=100.0).
# - LOW (< 60.0): ~21.8th percentile citywide; captures genuinely lighter corridors/windows (e.g. Electronic City, late night).
# - NEUTRAL / MODERATE (60.0 to < 85.0): ~21.0% citywide (21.8th–42.8th pct); typical urban load (Yeshwanthpur, Whitefield, Jayanagar, Hebbal).
# - HIGH (>= 85.0): ~57.2% citywide; heavy bottleneck / ceiling-saturation regime (Indiranagar, M.G. Road, Koramangala, peak rush).
CONGESTION_THRESHOLDS = {
    "LOW_MAX": 60.0,
    "NEUTRAL_MAX": 85.0,
    "MIN_SCORE": 0.0,
    "MAX_SCORE": 100.0,
}

BENGALURU_DATASET_COVERAGE = {
    "start_date": "2022-01-01",
    "end_date": "2024-08-09",
    "row_count": 8936,
    "granularity": "daily_area_road",
    "hourly_profile_source": "BTP 168-hour junction jam_share_pct (558 junctions)",
}

ALLOWED_BENGALURU_AREA_ROADS: dict[str, tuple[str, ...]] = {
    "Electronic City": ("Hosur Road", "Silk Board Junction"),
    "Hebbal": ("Ballari Road", "Hebbal Flyover"),
    "Indiranagar": ("100 Feet Road", "CMH Road"),
    "Jayanagar": ("Jayanagar 4th Block", "South End Circle"),
    "Koramangala": ("Sarjapur Road", "Sony World Junction"),
    "M.G. Road": ("Anil Kumble Circle", "Trinity Circle"),
    "Whitefield": ("ITPL Main Road", "Marathahalli Bridge"),
    "Yeshwanthpur": ("Tumkur Road", "Yeshwanthpur Circle"),
}

WEATHER_OPTIONS: tuple[str, ...] = ("Clear", "Overcast", "Rain", "Fog", "Windy")
ROADWORK_OPTIONS: tuple[str, ...] = ("No", "Yes")

# Bounding polygons (lat, lon vertices) around the 8 core Bengaluru dataset zones,
# with centroid + 12 km nearest-zone distance cutoff for coordinate-to-zone matching.
BENGALURU_ZONE_POLYGONS: dict[str, list[tuple[float, float]]] = {
    "M.G. Road": [(12.986, 77.590), (12.986, 77.628), (12.962, 77.628), (12.962, 77.590)],
    "Indiranagar": [(12.990, 77.628), (12.990, 77.665), (12.960, 77.665), (12.960, 77.628)],
    "Koramangala": [(12.952, 77.606), (12.952, 77.648), (12.915, 77.648), (12.915, 77.606)],
    "Jayanagar": [(12.950, 77.562), (12.950, 77.602), (12.910, 77.602), (12.910, 77.562)],
    "Hebbal": [(13.065, 77.568), (13.065, 77.625), (13.005, 77.625), (13.005, 77.568)],
    "Yeshwanthpur": [(13.055, 77.515), (13.055, 77.565), (13.000, 77.565), (13.000, 77.515)],
    "Whitefield": [(13.015, 77.690), (13.015, 77.785), (12.940, 77.785), (12.940, 77.690)],
    "Electronic City": [(12.920, 77.620), (12.920, 77.695), (12.815, 77.695), (12.815, 77.620)],
}

ZONE_NEAREST_CUTOFF_KM = 12.0


def classify_congestion_level(score: float) -> str:
    """Classify clamped 0-100 congestion score into LOW / NEUTRAL / HIGH via centralized CONGESTION_THRESHOLDS."""
    val = max(CONGESTION_THRESHOLDS["MIN_SCORE"], min(CONGESTION_THRESHOLDS["MAX_SCORE"], float(score)))
    if val < CONGESTION_THRESHOLDS["LOW_MAX"]:
        return "LOW"
    if val < CONGESTION_THRESHOLDS["NEUTRAL_MAX"]:
        return "NEUTRAL"
    return "HIGH"


def congestion_band_label(category: str) -> str:
    """User-facing band label (LOW / MODERATE / HIGH)."""
    c = str(category or "").upper()
    if c == "NEUTRAL":
        return "MODERATE"
    if c in {"LOW", "MODERATE", "HIGH"}:
        return c
    return "MODERATE"


def assess_data_confidence(target_date: date, coverage_end: str | None = None) -> dict[str, Any]:
    """Compute honest forecast data confidence and staleness notice relative to training coverage end."""
    end_d = date.fromisoformat((coverage_end or BENGALURU_DATASET_COVERAGE["end_date"])[:10])
    start_d = date.fromisoformat(BENGALURU_DATASET_COVERAGE["start_date"])
    days_beyond = (target_date - end_d).days
    months_beyond = round(max(0.0, days_beyond / 30.4375), 1)

    if start_d <= target_date <= end_d:
        return {
            "level": "High",
            "days_beyond_training": 0,
            "months_beyond_training": 0.0,
            "training_end": end_d.isoformat(),
            "stale_warning": False,
            "message": "Date lies within observed Bengaluru training coverage (Jan 2022 – Aug 2024).",
        }
    if days_beyond <= 180 and days_beyond >= 0:
        return {
            "level": "Moderate",
            "days_beyond_training": int(days_beyond),
            "months_beyond_training": months_beyond,
            "training_end": end_d.isoformat(),
            "stale_warning": True,
            "message": f"Model trained on data through Aug 2024 ({months_beyond:.0f} mo ahead); live traffic shifts may not be reflected.",
        }
    return {
        "level": "Low",
        "days_beyond_training": int(max(0, days_beyond)),
        "months_beyond_training": months_beyond,
        "training_end": end_d.isoformat(),
        "stale_warning": True,
        "message": (
            "Model trained on data through Aug 2024 — forecasts ~"
            f"{months_beyond:.0f} months beyond dataset coverage reflect historical patterns plus verified calendar/events, not live conditions."
        ),
    }
