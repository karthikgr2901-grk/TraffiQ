"""Configurable road routing provider adapter with dedicated mode endpoints and speed sanity checks."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import time
import urllib.error
import urllib.request
from typing import Any
from zoneinfo import ZoneInfo

from flask import current_app

from app.providers.base import http_get_json


IST_TZ = ZoneInfo("Asia/Kolkata")
OSRM_TIMEOUT_SEC = 8.0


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


def _fetch_google_routes(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    mode: str,
    alternatives: bool,
    departure_iso: str | None = None,
) -> dict[str, Any]:
    """Query Google Routes API v2 (computeRoutes) safely when GOOGLE_MAPS_SERVER_KEY is configured."""
    server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    if not server_key:
        return {"status": "unconfigured", "mode": mode, "routes": [], "error": "GOOGLE_MAPS_SERVER_KEY not configured."}

    travel_map = {"car": "DRIVE", "walking": "WALK", "cycling": "BICYCLE"}
    if mode not in travel_map:
        return {"status": "unsupported", "mode": mode, "routes": [], "error": f"Google Routes does not support {mode}."}

    body: dict[str, Any] = {
        "origin": {"location": {"latLng": {"latitude": src_lat, "longitude": src_lon}}},
        "destination": {"location": {"latLng": {"latitude": dst_lat, "longitude": dst_lon}}},
        "travelMode": travel_map[mode],
        "polylineEncoding": "GEO_JSON_LINESTRING",
        "computeAlternativeRoutes": bool(alternatives),
        "units": "METRIC",
    }
    if mode == "car":
        body["routingPreference"] = "TRAFFIC_AWARE"
        if departure_iso:
            try:
                dep_dt = datetime.fromisoformat(departure_iso)
                if dep_dt.tzinfo is None:
                    dep_dt = dep_dt.replace(tzinfo=IST_TZ)
                now_utc = datetime.now(timezone.utc)
                if dep_dt.astimezone(timezone.utc) > now_utc:
                    body["departureTime"] = dep_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    body["trafficModel"] = "BEST_GUESS"
            except ValueError:
                pass

    req = urllib.request.Request(
        "https://routes.googleapis.com/directions/v2:computeRoutes",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": server_key,
            "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.polyline.geoJsonLinestring,routes.description",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="ignore")[:240]
        return {"status": "auth_error" if exc.code in {401, 403} else "unavailable", "mode": mode, "routes": [], "error": f"Google Routes HTTP {exc.code}: {err_txt}"}
    except Exception as exc:
        return {"status": "unavailable", "mode": mode, "routes": [], "error": str(exc)}

    raw_routes = payload.get("routes") or []
    out_routes = []
    max_spd = MAX_MODE_SPEED_KMPH.get(mode, 130.0)
    for idx, r in enumerate(raw_routes):
        geom = r.get("polyline", {}).get("geoJsonLinestring")
        dist_m = float(r.get("distanceMeters") or 0.0)
        dur_str = str(r.get("duration") or "0s").rstrip("s")
        try:
            dur_s = float(dur_str)
        except ValueError:
            dur_s = 0.0
        if not geom or dist_m <= 0 or dur_s <= 0:
            continue
        dist_km = dist_m / 1000.0
        avg_spd = dist_km / (dur_s / 3600.0)
        if avg_spd > max_spd:
            continue
        out_routes.append({
            "route_index": idx,
            "mode": mode,
            "profile": travel_map[mode].lower(),
            "distance_km": round(dist_km, 2),
            "duration_min": round(dur_s / 60.0, 1),
            "avg_speed_kmph": round(avg_spd, 1),
            "geometry": geom,
            "legs": [{
                "mode": mode,
                "distance_km": round(dist_km, 2),
                "duration_min": round(dur_s / 60.0, 1),
                "summary": r.get("description") or "Google Routes corridor",
                "steps_count": len(geom.get("coordinates", [])),
            }],
            "estimate_type": "traffic_aware_google_estimate" if mode == "car" else "google_standard_mode_estimate",
            "data_source": "Google Routes API (TRAFFIC_AWARE)" if mode == "car" else f"Google Routes API ({travel_map[mode]})",
        })
    if not out_routes:
        return {"status": "no_route", "mode": mode, "routes": [], "error": "Google Routes returned no valid geometry."}
    return {"status": "ok", "mode": mode, "provider": "google_routes", "routes": out_routes}


def fetch_road_routes(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    mode: str = "car",
    alternatives: bool = True,
    departure_iso: str | None = None,
) -> dict[str, Any]:
    """Query Google Routes API v2 if configured (with OSRM fallback) and validate mode-specific speeds."""
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm_multimode").lower()
    base_url = (current_app.config.get("ROAD_ROUTING_API_URL") or "").rstrip("/")

    if mode == "motorcycle" and provider not in {"valhalla", "graphhopper"}:
        return {
            "status": "unsupported",
            "mode": mode,
            "routes": [],
            "error": "Motorcycle/scooter routing is unsupported on OSRM/Google Routes here (requires Valhalla or GraphHopper motorcycle profile); car routes are not relabelled.",
        }

    if mode not in OSRM_PROFILE_MAP:
        return {
            "status": "unsupported",
            "mode": mode,
            "routes": [],
            "error": f"Mode '{mode}' is not a road routing profile.",
        }

    # Google Maps Terms of Service lock: NEVER display Google Routes polylines over non-Google (OSM/Leaflet) maps
    req_map_provider = str(current_app.config.get("MAP_PROVIDER", "leaflet_osm")).lower()
    g_browser_key = (current_app.config.get("GOOGLE_MAPS_BROWSER_KEY") or "").strip()
    g_server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    allow_google = (req_map_provider == "google") and bool(g_browser_key) and bool(g_server_key)
    google_note = None
    if allow_google and mode in {"car", "walking", "cycling"}:
        gres = _fetch_google_routes(src_lat, src_lon, dst_lat, dst_lon, mode, alternatives, departure_iso=departure_iso)
        if gres["status"] == "ok":
            return gres
        google_note = gres.get("error")
    elif g_server_key and not allow_google:
        google_note = "Google Routes API disabled because base map is OpenStreetMap/Leaflet (Google Maps Platform ToS lock)."

    if not base_url:
        return {
            "status": "unavailable",
            "mode": mode,
            "routes": [],
            "error": google_note or "ROAD_ROUTING_API_URL is not configured.",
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
    ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    ok, payload, err = False, None, None
    for attempt in range(2):
        ok, payload, err = http_get_json(url, headers={"User-Agent": ua}, timeout=OSRM_TIMEOUT_SEC)
        if ok and isinstance(payload, dict):
            break
        if attempt == 0:
            time.sleep(0.4)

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
        # Audit GeoJSON [lon, lat] coordinate ordering cleanly
        raw_coords = geom.get("coordinates", [])
        valid_coords = [
            [float(c[0]), float(c[1])]
            for c in raw_coords
            if isinstance(c, (list, tuple)) and len(c) >= 2 and -180.0 <= float(c[0]) <= 180.0 and -90.0 <= float(c[1]) <= 90.0
        ]
        if len(valid_coords) < 2:
            continue
        geom = {"type": "LineString", "coordinates": valid_coords}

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
                "distance_km": round(float(leg.get("distance") or 0.0) / 1000.0, 1),
                "duration_min": round(float(leg.get("duration") or 0.0) / 60.0, 1),
                "summary": leg.get("summary") or "",
                "steps_count": len(leg.get("steps", [])),
            })
        src_tag = f"OpenStreetMap (FOSSGIS OSRM {profile})" if "routing.openstreetmap.de" in base_url else f"OSRM {profile} ({provider})"
        out_routes.append({
            "route_index": idx,
            "mode": mode,
            "profile": profile,
            "distance_m": round(dist_m),
            "duration_s": round(dur_s),
            "distance_km": round(dist_km, 1),
            "duration_min": round(dur_s / 60.0, 1),
            "free_flow_duration_min": round(dur_s / 60.0, 1),
            "avg_speed_kmph": round(avg_speed, 1),
            "geometry": geom,
            "legs": legs_out,
            "estimate_type": "standard_road_routing_estimate",
            "data_source": src_tag,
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
