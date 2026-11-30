"""Geocoding provider adapter (Google Geocoding when configured, Nominatim + verified Bengaluru Haversine matcher)."""
from __future__ import annotations

import math
import time
import urllib.parse
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from flask import current_app

from app.db import get_db
from app.providers.base import http_get_json
from ml.preprocessing import BENGALURU_AREA_COORDS, BENGALURU_ROAD_COORDS


IST_TZ = ZoneInfo("Asia/Kolkata")
BENGALURU_CENTER = (12.9716, 77.5946)
MAX_BENGALURU_CENTER_KM = 35.0
MAX_NEAREST_AREA_KM = 22.0
EXACT_MATCH_KM = 2.5


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


_GEO_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
GEO_CACHE_TTL_SEC = 600


def geocode_query(city_id: str, query: str, limit: int = 8) -> dict[str, Any]:
    """Resolve a location search against verified city dataset locations and configurable geocoder."""
    q = (query or "").strip()
    if len(q) < 2:
        return {"results": [], "provider_status": "invalid_query", "message": "Enter at least 2 characters."}

    db = get_db()
    city = db.execute("SELECT id, name, center_lat, center_lon FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        return {"results": [], "provider_status": "invalid_city", "message": "City not found."}

    results: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    # 1. Search verified dataset locations in SQLite first
    like_q = f"%{q}%"
    rows = db.execute(
        """
        SELECT name, road_name, location_type, latitude, longitude, coordinate_source
        FROM traffic_locations
        WHERE city_id = ? AND (name LIKE ? OR road_name LIKE ?)
        ORDER BY prediction_supported DESC, name ASC
        LIMIT ?
        """,
        (city_id, like_q, like_q, limit),
    ).fetchall()
    for r in rows:
        label = f"{r['name']} — {r['road_name']}" if r["road_name"] else r["name"]
        if label.lower() in seen_labels:
            continue
        seen_labels.add(label.lower())
        results.append({
            "label": label,
            "area_name": r["name"],
            "road_name": r["road_name"],
            "lat": float(r["latitude"]),
            "lon": float(r["longitude"]),
            "source": "verified_dataset_location",
            "location_type": r["location_type"],
        })

    # 2. Query configurable external geocoder (Nominatim) if more results desired
    ext_status = "skipped_sufficient_local"
    ext_error = None
    if len(results) < limit:
        cache_key = f"{city_id}:{q.lower()}"
        now = time.monotonic()
        cached = _GEO_CACHE.get(cache_key)
        if cached and now - cached[0] < GEO_CACHE_TTL_SEC:
            ext_results = cached[1]
            ext_status = "cached"
        else:
            g_server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
            base_url = current_app.config.get("GEOCODING_API_URL", "")
            ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
            if g_server_key:
                g_params = urllib.parse.urlencode({
                    "address": f"{q}, Bengaluru, Karnataka, India",
                    "components": "administrative_area:KA|country:IN",
                    "key": g_server_key,
                })
                ok, payload, err = http_get_json(f"https://maps.googleapis.com/maps/api/geocode/json?{g_params}", timeout=5.0)
                if ok and isinstance(payload, dict) and payload.get("status") == "OK":
                    ext_results = []
                    for item in payload.get("results", [])[: max(1, limit - len(results))]:
                        loc = item.get("geometry", {}).get("location") or {}
                        if "lat" in loc and "lng" in loc:
                            ext_results.append({
                                "label": str(item.get("formatted_address") or q),
                                "area_name": str(item.get("address_components", [{}])[0].get("long_name") or q),
                                "road_name": None,
                                "lat": float(loc["lat"]),
                                "lon": float(loc["lng"]),
                                "source": "google_geocoding_api",
                                "location_type": "place",
                            })
                    _GEO_CACHE[cache_key] = (now, ext_results)
                    ext_status = "ok_google"
                else:
                    ext_results = []
                    ext_status = "unavailable_google"
                    ext_error = (payload.get("error_message") if isinstance(payload, dict) else None) or err
            elif base_url:
                params = urllib.parse.urlencode({
                    "q": f"{q}, {city['name']}, India",
                    "format": "json",
                    "limit": max(1, limit - len(results)),
                    "addressdetails": 1,
                })
                ok, payload, err = http_get_json(f"{base_url}?{params}", headers={"User-Agent": ua}, timeout=5.0)
                if ok and isinstance(payload, list):
                    ext_results = []
                    for item in payload:
                        try:
                            ext_results.append({
                                "label": str(item.get("display_name", q)),
                                "area_name": str(item.get("name") or q),
                                "road_name": None,
                                "lat": float(item["lat"]),
                                "lon": float(item["lon"]),
                                "source": "nominatim_geocoder",
                                "location_type": str(item.get("type") or "place"),
                            })
                        except (KeyError, ValueError, TypeError):
                            continue
                    _GEO_CACHE[cache_key] = (now, ext_results)
                    ext_status = "ok"
                else:
                    ext_results = []
                    ext_status = "unavailable"
                    ext_error = err
            else:
                ext_results = []
                ext_status = "unconfigured"

        for er in ext_results:
            if er["label"].lower() not in seen_labels:
                seen_labels.add(er["label"].lower())
                results.append(er)

    return {
        "city_id": city_id,
        "query": q,
        "results": results[:limit],
        "external_provider_status": ext_status,
        "external_provider_error": ext_error,
    }


def reverse_geocode_point(lat: float, lon: float) -> dict[str, Any]:
    """Reverse-geocode a coordinate using configured Google Geocoding API or Nominatim fallback."""
    g_server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    if g_server_key:
        g_params = urllib.parse.urlencode({"latlng": f"{lat:.6f},{lon:.6f}", "key": g_server_key})
        ok, payload, err = http_get_json(f"https://maps.googleapis.com/maps/api/geocode/json?{g_params}", timeout=5.0)
        if ok and isinstance(payload, dict) and payload.get("status") == "OK" and payload.get("results"):
            top = payload["results"][0]
            return {"status": "ok", "source": "google_geocoding_api", "formatted_address": top.get("formatted_address")}
        return {"status": "unavailable", "source": "google_geocoding_api", "error": err or (payload.get("status") if isinstance(payload, dict) else "error")}

    ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    params = urllib.parse.urlencode({"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "json"})
    ok, payload, err = http_get_json(f"https://nominatim.openstreetmap.org/reverse?{params}", headers={"User-Agent": ua}, timeout=5.0)
    if ok and isinstance(payload, dict) and payload.get("display_name"):
        return {"status": "ok", "source": "nominatim_reverse", "formatted_address": payload.get("display_name")}
    return {"status": "unavailable", "source": "nominatim_reverse", "error": err}


def find_nearest_bengaluru_location(lat: float, lon: float, do_reverse: bool = False) -> dict[str, Any]:
    """Select the nearest supported Bengaluru traffic area using Haversine distance with explicit coverage bounds."""
    dist_center = haversine_km(lat, lon, BENGALURU_CENTER[0], BENGALURU_CENTER[1])

    candidates: list[tuple[float, str, str | None]] = []
    for (area, road), (rlat, rlon) in BENGALURU_ROAD_COORDS.items():
        candidates.append((haversine_km(lat, lon, rlat, rlon), area, road))
    for area, info in BENGALURU_AREA_COORDS.items():
        candidates.append((haversine_km(lat, lon, info["lat"], info["lon"]), area, None))

    candidates.sort(key=lambda x: x[0])
    best_dist, best_area, best_road = candidates[0]
    within_coverage = (dist_center <= MAX_BENGALURU_CENTER_KM) and (best_dist <= MAX_NEAREST_AREA_KM)
    exact_match = within_coverage and (best_dist <= EXACT_MATCH_KM)

    ist_now = datetime.now(IST_TZ)
    rev_info = reverse_geocode_point(lat, lon) if do_reverse else None

    if not within_coverage:
        notice = (
            f"Detected coordinates ({lat:.4f}, {lon:.4f}) are {dist_center:.1f} km from Bengaluru center — "
            "outside TraffiQ's Bengaluru prediction coverage. Showing manual Bengaluru selection."
        )
    elif exact_match:
        notice = f"Location matched to supported Bengaluru area: {best_area} ({best_dist:.1f} km away)."
    else:
        notice = f"Forecast for nearest supported area: {best_area} ({best_dist:.1f} km from your GPS location)."

    return {
        "within_bengaluru": within_coverage,
        "distance_to_center_km": round(dist_center, 2),
        "max_coverage_radius_km": MAX_BENGALURU_CENTER_KM,
        "nearest_area": best_area if within_coverage else None,
        "nearest_road": best_road if within_coverage else None,
        "distance_km": round(best_dist, 2),
        "exact_match": exact_match,
        "reverse_geocode": rev_info,
        "notice": notice,
        "default_date": ist_now.date().isoformat(),
        "default_hour": ist_now.hour,
        "timezone": "Asia/Kolkata",
    }
