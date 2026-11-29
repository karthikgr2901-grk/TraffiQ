"""Configurable road routing provider adapter with dedicated mode endpoints and speed sanity checks."""
from __future__ import annotations

from typing import Any

from flask import current_app

from app.providers.base import http_get_json


# Profiles genuinely supported by FOSSGIS OSRM dedicated routing instances
FOSSGIS_PROFILE_PATHS = {
    "car": ("routed-car", "driving"),
    "walking": ("routed-foot", "foot"),
    "cycling": ("routed-bike", "bicycle"),
}

OSRM_PROFILE_MAP = {
    "car": "driving",
    "walking": "foot",
    "cycling": "bicycle",
}

# Plausible physical average speed bounds (km/h) to detect misconfigured single-graph servers
MAX_MODE_SPEED_KMPH = {
    "walking": 9.0,
    "cycling": 30.0,
    "car": 130.0,
}


def get_supported_road_modes() -> list[dict[str, Any]]:
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm_multimode").lower()
    url = current_app.config.get("ROAD_ROUTING_API_URL", "")
    configured = bool(url)
    return [
        {
            "mode": "car",
            "label": "Car",
            "category": "road",
            "supported": configured,
            "profile": "driving",
            "provider": provider,
        },
        {
            "mode": "walking",
            "label": "Walking",
            "category": "road",
            "supported": configured,
            "profile": "foot",
            "provider": provider,
        },
        {
            "mode": "cycling",
            "label": "Cycling",
            "category": "road",
            "supported": configured,
            "profile": "bicycle",
            "provider": provider,
        },
        {
            "mode": "motorcycle",
            "label": "Motorcycle / Scooter",
            "category": "road",
            "supported": provider in {"valhalla", "graphhopper"},
            "reason": None
            if provider in {"valhalla", "graphhopper"}
            else "Active OSRM provider does not expose a dedicated motorcycle costing profile; car routes are never relabelled as motorcycle.",
        },
    ]


def _build_osrm_url(base_url: str, provider: str, mode: str, src_lat: float, src_lon: float, dst_lat: float, dst_lon: float, alternatives: bool) -> str:
    alt_flag = "true" if alternatives else "false"
    coords = f"{src_lon:.6f},{src_lat:.6f};{dst_lon:.6f},{dst_lat:.6f}"
    query = f"?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}"
    if "routing.openstreetmap.de" in base_url or provider == "osrm_multimode":
        prefix, profile = FOSSGIS_PROFILE_PATHS[mode]
        return f"{base_url}/{prefix}/route/v1/{profile}/{coords}{query}"
    profile = OSRM_PROFILE_MAP[mode]
    return f"{base_url}/route/v1/{profile}/{coords}{query}"


def fetch_road_routes(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    mode: str = "car",
    alternatives: bool = True,
) -> dict[str, Any]:
    """Query configured road routing API and validate mode-specific speeds & geometries."""
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm_multimode").lower()
    base_url = (current_app.config.get("ROAD_ROUTING_API_URL") or "").rstrip("/")

    if mode == "motorcycle" and provider not in {"valhalla", "graphhopper"}:
        return {
            "status": "unsupported",
            "mode": mode,
            "routes": [],
            "error": "Motorcycle/scooter routing is unsupported on OSRM (requires Valhalla or GraphHopper motorcycle profile); car routes are not relabelled.",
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

    # Note: router.project-osrm.org only hosts driving; refuse walking/cycling if pointed at it
    if "router.project-osrm.org" in base_url and mode in {"walking", "cycling"}:
        return {
            "status": "unsupported",
            "mode": mode,
            "provider": provider,
            "routes": [],
            "error": f"router.project-osrm.org serves only driving routes; configure routing.openstreetmap.de for genuine {mode} routing.",
        }

    profile = OSRM_PROFILE_MAP[mode]
    url = _build_osrm_url(base_url, provider, mode, src_lat, src_lon, dst_lat, dst_lon, alternatives)
    ok, payload, err = http_get_json(url, timeout=9.0)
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

    max_spd = MAX_MODE_SPEED_KMPH.get(mode, 130.0)
    out_routes = []
    rejected_for_speed = 0

    for idx, r in enumerate(payload.get("routes", [])):
        geom = r.get("geometry")
        if not geom or not geom.get("coordinates"):
            continue
        dist_m = float(r.get("distance") or 0.0)
        dur_s = float(r.get("duration") or 0.0)
        if dist_m <= 0 or dur_s <= 0:
            continue

        dist_km = dist_m / 1000.0
        dur_hr = dur_s / 3600.0
        avg_speed = dist_km / dur_hr if dur_hr > 0 else 999.0
        if avg_speed > max_spd:
            rejected_for_speed += 1
            continue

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
            "distance_km": round(dist_km, 2),
            "duration_min": round(dur_s / 60.0, 1),
            "avg_speed_kmph": round(avg_speed, 1),
            "geometry": geom,
            "legs": legs_out,
            "estimate_type": "standard_road_routing_estimate",
            "data_source": f"OSRM {profile} ({'FOSSGIS' if 'routing.openstreetmap.de' in base_url else provider})",
        })

    if not out_routes:
        msg = (
            f"Routing response failed {mode} speed sanity check (> {max_spd} km/h); driving route not mislabelled as {mode}."
            if rejected_for_speed > 0
            else "Routing response contained no valid route geometry."
        )
        return {
            "status": "unavailable" if rejected_for_speed > 0 else "no_route",
            "mode": mode,
            "routes": [],
            "error": msg,
        }

    return {
        "status": "ok",
        "mode": mode,
        "provider": provider,
        "routes": out_routes,
    }
