"""Public transport routing adapter (OpenTripPlanner or verified local GTFS; zero fabricated schedules)."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from flask import current_app

from app.providers.base import http_get_json


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def inspect_gtfs_availability(city_id: str) -> dict[str, Any]:
    """Check whether genuine GTFS static files or an OpenTripPlanner API exist for the city."""
    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip()
    gtfs_root = Path(current_app.config.get("TRANSIT_GTFS_DIR", "Data/transit"))
    city_gtfs = gtfs_root / city_id
    required = ["stops.txt", "routes.txt", "trips.txt", "stop_times.txt"]
    has_gtfs = city_gtfs.exists() and all((city_gtfs / f).exists() for f in required)

    return {
        "city_id": city_id,
        "otp_configured": bool(otp_url),
        "gtfs_configured": has_gtfs,
        "gtfs_path": str(city_gtfs) if has_gtfs else None,
        "available": bool(otp_url or has_gtfs),
    }


def get_supported_transit_modes(city_id: str) -> list[dict[str, Any]]:
    avail = inspect_gtfs_availability(city_id)
    reason = None if avail["available"] else (
        f"No verified GTFS schedule bundle (in Data/transit/{city_id}/) or OpenTripPlanner endpoint is configured; "
        "bus, metro, and suburban rail schedules are never fabricated."
    )
    return [
        {"mode": "bus", "label": "Public Bus", "category": "transit", "supported": avail["available"], "reason": reason},
        {"mode": "metro", "label": "Metro Rail", "category": "transit", "supported": avail["available"], "reason": reason},
        {"mode": "multimodal", "label": "Multimodal Public Transport", "category": "transit", "supported": avail["available"], "reason": reason},
    ]


def fetch_transit_journeys(
    city_id: str,
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    date_str: str,
    time_str: str,
    mode: str = "multimodal",
) -> dict[str, Any]:
    """Query OTP or verified local GTFS if configured; otherwise return honest unavailable status."""
    avail = inspect_gtfs_availability(city_id)
    if not avail["available"]:
        return {
            "status": "unavailable",
            "mode": mode,
            "journeys": [],
            "error": (
                f"Public transport routing ({mode}) is unavailable for {city_id}: no verified GTFS feed "
                f"or OpenTripPlanner API is configured. TraffiQ does not fabricate bus/metro schedules or fares."
            ),
        }

    # If OTP is configured, query OTP plan endpoint
    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip().rstrip("/")
    if otp_url:
        otp_mode = "TRANSIT,WALK"
        if mode == "bus":
            otp_mode = "BUS,WALK"
        elif mode == "metro":
            otp_mode = "SUBWAY,RAIL,WALK"
        plan_url = (
            f"{otp_url}/otp/routers/default/plan"
            f"?fromPlace={src_lat:.6f},{src_lon:.6f}&toPlace={dst_lat:.6f},{dst_lon:.6f}"
            f"&date={date_str}&time={time_str}&mode={otp_mode}&numItineraries=3"
        )
        ok, payload, err = http_get_json(plan_url, timeout=8.0)
        if not ok or not isinstance(payload, dict):
            return {"status": "unavailable", "mode": mode, "journeys": [], "error": err or "OTP unreachable."}
        plan = payload.get("plan") or {}
        itins = plan.get("itineraries") or []
        journeys = []
        for idx, it in enumerate(itins):
            legs = []
            for lg in it.get("legs", []):
                legs.append({
                    "mode": str(lg.get("mode", "TRANSIT")).lower(),
                    "from_name": (lg.get("from") or {}).get("name", "Origin"),
                    "to_name": (lg.get("to") or {}).get("name", "Destination"),
                    "distance_km": round(float(lg.get("distance") or 0.0) / 1000.0, 2),
                    "duration_min": round(float(lg.get("duration") or 0.0) / 60.0, 1),
                    "route_short_name": lg.get("routeShortName") or lg.get("route") or "",
                })
            journeys.append({
                "route_index": idx,
                "mode": mode,
                "duration_min": round(float(it.get("duration") or 0.0) / 60.0, 1),
                "walk_distance_km": round(float(it.get("walkDistance") or 0.0) / 1000.0, 2),
                "transfers": int(it.get("transfers") or 0),
                "legs": legs,
                "estimate_type": "scheduled_gtfs_otp",
                "data_source": "OpenTripPlanner (Static GTFS)",
            })
        return {"status": "ok" if journeys else "no_route", "mode": mode, "journeys": journeys}

    # Otherwise summarize nearest verified GTFS stops if local GTFS bundle exists
    gtfs_dir = Path(avail["gtfs_path"])
    stops = []
    with open(gtfs_dir / "stops.txt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                stops.append({
                    "stop_id": row["stop_id"],
                    "stop_name": row["stop_name"],
                    "lat": float(row["stop_lat"]),
                    "lon": float(row["stop_lon"]),
                })
            except (KeyError, ValueError):
                continue
    near_src = sorted(stops, key=lambda s: _haversine_m(src_lat, src_lon, s["lat"], s["lon"]))[:3]
    near_dst = sorted(stops, key=lambda s: _haversine_m(dst_lat, dst_lon, s["lat"], s["lon"]))[:3]
    return {
        "status": "partial_gtfs_stops_only",
        "mode": mode,
        "journeys": [],
        "nearest_origin_stops": near_src,
        "nearest_destination_stops": near_dst,
        "error": "Local GTFS stops loaded; configure OpenTripPlanner (TRANSIT_ROUTING_API_URL) for full schedule graph routing.",
    }
