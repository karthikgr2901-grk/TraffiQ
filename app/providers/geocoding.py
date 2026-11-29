"""Geocoding provider adapter (configurable Nominatim + verified local dataset lookup)."""
from __future__ import annotations

import time
import urllib.parse
from typing import Any

from flask import current_app

from app.db import get_db
from app.providers.base import http_get_json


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
            base_url = current_app.config.get("GEOCODING_API_URL", "")
            ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
            if base_url:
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
