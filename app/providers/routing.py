"""Configurable road routing provider adapter (OSRM; never fabricates routes or mislabels modes)."""
from __future__ import annotations

from typing import Any

from flask import current_app

from app.providers.base import http_get_json


# Profiles genuinely supported by public OSRM (router.project-osrm.org)
OSRM_PROFILE_MAP = {
    "car": "driving",
    "walking": "foot",
    "cycling": "bicycle",
}


def get_supported_road_modes() -> list[dict[str, Any]]:
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm").lower()
    url = current_app.config.get("ROAD_ROUTING_API_URL", "")
    configured = bool(url)
    return [
        {
            "mode": "car",
            "label": "Car",
            "category": "road",
            "supported": configured,
            "profile": "driving" if provider == "osrm" else "car",
            "provider": provider,
        },
        {
            "mode": "walking",
            "label": "Walking",
            "category": "road",
            "supported": configured,
            "profile": "foot" if provider == "osrm" else "foot",
            "provider": provider,
        },
        {
            "mode": "cycling",
            "label": "Cycling",
            "category": "road",
            "supported": configured,
            "profile": "bicycle" if provider == "osrm" else "bike",
            "provider": provider,
        },
        {
            "mode": "motorcycle",
            "label": "Motorcycle / Scooter",
            "category": "road",
            "supported": provider in {"valhalla", "graphhopper"},
            "reason": None
            if provider in {"valhalla", "graphhopper"}
            else "OSRM public routing does not provide a dedicated motorcycle profile; car routes are not relabelled as motorcycle.",
        },
    ]


def fetch_road_routes(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    mode: str = "car",
    alternatives: bool = True,
) -> dict[str, Any]:
    """Query configured road routing API and return actual GeoJSON geometries and estimates."""
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm").lower()
    base_url = (current_app.config.get("ROAD_ROUTING_API_URL") or "").rstrip("/")

    if mode == "motorcycle" and provider not in {"valhalla", "graphhopper"}:
        return {
            "status": "unsupported",
            "mode": mode,
            "routes": [],
            "error": "Motorcycle/scooter routing is not supported by the active OSRM provider; car routes are intentionally not relabelled.",
        }

    if mode not in OSRM_PROFILE_MAP:
        return {
            "status": "unsupported",
            "mode": mode,
            "routes": [],
            "error": f"Mode '{mode}' is not a road routing profile.",
        }

    if not base_url:
        return {
            "status": "unavailable",
            "mode": mode,
            "routes": [],
            "error": "ROAD_ROUTING_API_URL is not configured.",
        }

    profile = OSRM_PROFILE_MAP[mode]
    alt_flag = "true" if alternatives else "false"
    # Note: Public OSRM router.project-osrm.org uses 'driving' for route/v1/driving;
    # foot and bike may also work on /routed-foot/ or /route/v1/foot depending on host.
    url = (
        f"{base_url}/route/v1/{profile}/{src_lon:.6f},{src_lat:.6f};{dst_lon:.6f},{dst_lat:.6f}"
        f"?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}"
    )

    ok, payload, err = http_get_json(url, timeout=8.0)
    if not ok or not isinstance(payload, dict):
        return {
            "status": "unavailable",
            "mode": mode,
            "provider": provider,
            "routes": [],
            "error": err or "Road routing provider failed to respond.",
        }

    if payload.get("code") != "Ok":
        return {
            "status": "no_route",
            "mode": mode,
            "provider": provider,
            "routes": [],
            "error": payload.get("message") or f"Routing provider returned code {payload.get('code')}",
        }

    out_routes = []
    for idx, r in enumerate(payload.get("routes", [])):
        geom = r.get("geometry")
        if not geom or not geom.get("coordinates"):
            continue
        dist_m = float(r.get("distance") or 0.0)
        dur_s = float(r.get("duration") or 0.0)
        legs_out = []
        for leg in r.get("legs", []):
            legs_out.append({
                "mode": mode,
                "distance_km": round(float(leg.get("distance") or 0.0) / 1000.0, 2),
                "duration_min": round(float(leg.get("duration") or 0.0) / 60.0, 1),
                "summary": leg.get("summary") or "",
                "steps_count": len(leg.get("steps", [])),
            })
        out_routes.append({
            "route_index": idx,
            "mode": mode,
            "profile": profile,
            "distance_km": round(dist_m / 1000.0, 2),
            "duration_min": round(dur_s / 60.0, 1),
            "geometry": geom,
            "legs": legs_out,
            "estimate_type": "standard_road_routing_estimate",
            "data_source": f"{provider} ({profile})",
        })

    if not out_routes:
        return {
            "status": "no_route",
            "mode": mode,
            "routes": [],
            "error": "Routing response contained no valid route geometry.",
        }

    return {
        "status": "ok",
        "mode": mode,
        "provider": provider,
        "routes": out_routes,
    }
