"""Curated, source-verified Bengaluru events and roadwork matcher (geodesic radius + IST time overlap)."""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import DATA_DIR
from app.utils.time_ist import IST_TZ
from ml.preprocessing import BENGALURU_AREA_COORDS, BENGALURU_ROAD_COORDS


EVENTS_JSON_PATH = DATA_DIR / "events" / "bengaluru_events.json"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


@lru_cache(maxsize=2)
def load_verified_bengaluru_events(json_path: Path = EVENTS_JSON_PATH) -> list[dict[str, Any]]:
    if not json_path.exists():
        return []
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return list(payload.get("events") or [])


def _resolve_zone_point(area_name: str, road_name: str | None = None) -> tuple[float, float] | None:
    if road_name and (area_name, road_name) in BENGALURU_ROAD_COORDS:
        return BENGALURU_ROAD_COORDS[(area_name, road_name)]
    c = BENGALURU_AREA_COORDS.get(area_name)
    return (float(c["lat"]), float(c["lon"])) if c else None


def find_matching_events(
    area_name: str,
    target_date: date,
    hour: int | None = None,
    road_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return curated Bengaluru events overlapping the zone radius and IST date/hour."""
    pt = _resolve_zone_point(area_name, road_name)
    if pt is None:
        return []
    z_lat, z_lon = pt

    if hour is None:
        win_start = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=IST_TZ)
        win_end = datetime(target_date.year, target_date.month, target_date.day, 23, 59, tzinfo=IST_TZ)
    else:
        h = max(0, min(23, int(hour)))
        win_start = datetime(target_date.year, target_date.month, target_date.day, h, 0, tzinfo=IST_TZ)
        win_end = datetime(target_date.year, target_date.month, target_date.day, h, 59, tzinfo=IST_TZ)

    matches: list[dict[str, Any]] = []
    for ev in load_verified_bengaluru_events():
        try:
            ev_s = datetime.fromisoformat(str(ev["start_ist"]))
            ev_e = datetime.fromisoformat(str(ev["end_ist"]))
            if ev_s.tzinfo is None:
                ev_s = ev_s.replace(tzinfo=IST_TZ)
            if ev_e.tzinfo is None:
                ev_e = ev_e.replace(tzinfo=IST_TZ)
        except Exception:
            continue

        if ev_e < win_start or ev_s > win_end:
            continue

        dist = _haversine_km(z_lat, z_lon, float(ev["lat"]), float(ev["lng"]))
        radius = float(ev.get("radius_km") or 4.0)
        area_hinted = area_name in (ev.get("area_hints") or [])
        road_overlap = bool(
            road_name
            and (road_name.lower() in str(ev.get("venue") or "").lower() or road_name.lower() in str(ev.get("title") or "").lower())
        )
        if dist <= radius or (area_hinted and dist <= radius * 1.35):
            is_corridor_match = (dist <= 2.5) or road_overlap
            q_imp = bool(ev.get("quantified_impact", False))
            matches.append({
                "id": ev["id"],
                "title": ev["title"],
                "category": ev["category"],
                "venue": ev.get("venue"),
                "distance_km": round(dist, 2),
                "radius_km": radius,
                "relevance_scope": "corridor" if is_corridor_match else "nearby",
                "relevance_label": "Confirmed on corridor" if is_corridor_match else f"Nearby corridor (~{round(dist, 1)} km away)",
                "confidence": ev.get("confidence", "Moderate"),
                "quantified_impact": q_imp,
                "is_roadwork": bool(ev.get("is_roadwork", False)) and is_corridor_match,
                "badge": ev["category"] if q_imp else "Context (impact not quantified)",
                "source_name": ev.get("source_name"),
                "source_url": ev.get("source_url"),
                "retrieved_date": ev.get("retrieved_date"),
                "notes": ev.get("notes"),
            })
    return matches


def load_month_verified_events(area_name: str, year: int, month: int) -> list[dict[str, Any]]:
    """Return curated verified Bengaluru events active during a calendar month, tagged with relevance scope."""
    month_start = datetime(year, month, 1, 0, 0, tzinfo=IST_TZ)
    next_y, next_m = (year + 1, 1) if month == 12 else (year, month + 1)
    month_end = datetime(next_y, next_m, 1, 0, 0, tzinfo=IST_TZ)
    pt = _resolve_zone_point(area_name, None)
    items: list[dict[str, Any]] = []
    for ev in load_verified_bengaluru_events():
        try:
            ev_s = datetime.fromisoformat(str(ev["start_ist"]))
            ev_e = datetime.fromisoformat(str(ev["end_ist"]))
            if ev_s.tzinfo is None:
                ev_s = ev_s.replace(tzinfo=IST_TZ)
            if ev_e.tzinfo is None:
                ev_e = ev_e.replace(tzinfo=IST_TZ)
        except Exception:
            continue
        if ev_e < month_start or ev_s >= month_end:
            continue
        dist = round(_haversine_km(pt[0], pt[1], float(ev["lat"]), float(ev["lng"])), 2) if pt else None
        radius = float(ev.get("radius_km") or 4.0)
        area_hinted = area_name in (ev.get("area_hints") or [])
        relevant = bool(dist is not None and (dist <= radius or (area_hinted and dist <= radius * 1.35)))
        scope = "corridor" if (dist is not None and dist <= 2.5) else ("nearby" if relevant else "citywide")
        items.append({
            "id": ev["id"],
            "title": ev["title"],
            "category": ev["category"],
            "venue": ev.get("venue"),
            "start_date": ev_s.date().isoformat(),
            "end_date": ev_e.date().isoformat(),
            "distance_km": dist,
            "relevance_scope": scope,
            "source_name": ev.get("source_name"),
            "source_url": ev.get("source_url"),
            "notes": ev.get("notes"),
        })
    return sorted(items, key=lambda x: x["start_date"])
