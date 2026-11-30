"""Journey planning, geocoding, transport modes, Traffic Feed, and Traffic News API endpoints."""
from __future__ import annotations

from datetime import date
from flask import Blueprint, jsonify, request

from app.providers.geocoding import autocomplete_locations, geocode_query, reverse_geocode_point
from app.providers.routing import fetch_road_routes, get_supported_road_modes
from app.providers.transit import (
    get_supported_transit_modes,
    search_bmrcl_metro_route,
    search_bmtc_bus_routes,
)
from app.services.feed_service import get_feed_status, list_feed_items, list_feed_sources
from app.services.incident_service import (
    INCIDENT_CATEGORIES,
    INCIDENT_SEVERITIES,
    get_incident,
    list_incidents,
)
from app.services.journey_service import plan_multimodal_journey


api_mobility = Blueprint("api_mobility", __name__, url_prefix="/api")


# ---------- JOURNEY & ROUTING ----------
@api_mobility.post("/geocode")
def geocode():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    query = str(data.get("query") or "")
    limit = min(8, max(1, int(data.get("limit", 8))))
    return jsonify(geocode_query(city_id, query, limit=limit))


@api_mobility.get("/geocode/autocomplete")
def geocode_autocomplete():
    city_id = str(request.args.get("city_id") or "bengaluru")
    query = str(request.args.get("q") or request.args.get("query") or "")
    limit = min(8, max(1, int(request.args.get("limit", 8))))
    return jsonify(autocomplete_locations(city_id, query, limit=limit))


@api_mobility.get("/geocode/reverse")
def geocode_reverse():
    try:
        lat = float(request.args["lat"])
        lon = float(request.args["lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid numeric lat and lon query parameters are required."}), 400
    return jsonify(reverse_geocode_point(lat, lon))


@api_mobility.get("/transport/modes")
def transport_modes():
    city_id = request.args.get("city_id", "bengaluru")
    return jsonify({
        "city_id": city_id,
        "road_modes": get_supported_road_modes(),
        "transit_modes": get_supported_transit_modes(city_id),
    })


@api_mobility.post("/routes")
@api_mobility.post("/routes/alternatives")
def road_routes():
    data = request.get_json(silent=True) or {}
    try:
        src_lat = float(data["src_lat"])
        src_lon = float(data["src_lon"])
        dst_lat = float(data["dst_lat"])
        dst_lon = float(data["dst_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid numeric src_lat, src_lon, dst_lat, dst_lon are required."}), 400
    if abs(src_lat - dst_lat) < 1e-5 and abs(src_lon - dst_lon) < 1e-5:
        return jsonify({"error": "Source and destination cannot be identical."}), 400
    mode = str(data.get("mode") or "car")
    res = fetch_road_routes(src_lat, src_lon, dst_lat, dst_lon, mode=mode, alternatives=True)
    status_code = 200 if res["status"] == "ok" else (400 if res["status"] == "unsupported" else 200)
    return jsonify(res), status_code


@api_mobility.post("/journey/metro")
def journey_metro():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    if city_id != "bengaluru":
        return jsonify({"status": "unavailable", "journeys": [], "error": f"Metro network graph is only verified for Bengaluru, not {city_id}."})
    try:
        src_lat, src_lon = float(data["src_lat"]), float(data["src_lon"])
        dst_lat, dst_lon = float(data["dst_lat"]), float(data["dst_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid numeric coordinates are required."}), 400
    algo = str(data.get("algorithm") or "astar").lower()
    return jsonify(search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, algorithm=algo))


@api_mobility.post("/journey/bus")
def journey_bus():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    if city_id != "bengaluru":
        return jsonify({"status": "unavailable", "journeys": [], "error": f"Bus network routes are only verified for Bengaluru, not {city_id}."})
    try:
        src_lat, src_lon = float(data["src_lat"]), float(data["src_lon"])
        dst_lat, dst_lon = float(data["dst_lat"]), float(data["dst_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid numeric coordinates are required."}), 400
    return jsonify(search_bmtc_bus_routes(src_lat, src_lon, dst_lat, dst_lon))


@api_mobility.post("/journey/plan")
@api_mobility.post("/journey/compare")
def journey_plan():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    try:
        src_lat = float(data["src_lat"])
        src_lon = float(data["src_lon"])
        dst_lat = float(data["dst_lat"])
        dst_lon = float(data["dst_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid source and destination coordinates are required."}), 400
    try:
        res = plan_multimodal_journey(
            city_id=city_id,
            src_lat=src_lat,
            src_lon=src_lon,
            dst_lat=dst_lat,
            dst_lon=dst_lon,
            date_str=str(data.get("date") or date.today().isoformat()),
            time_str=str(data.get("time") or "09:00"),
            preferred_mode=str(data.get("mode") or "car"),
            preference=str(data.get("preference") or "fastest"),
            src_area=data.get("src_area"),
            dst_area=data.get("dst_area"),
        )
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------- TRAFFIC FEED ----------
@api_mobility.get("/feed/sources")
def feed_sources():
    city_id = request.args.get("city_id")
    return jsonify({"sources": list_feed_sources(city_id=city_id, enabled_only=True)})


@api_mobility.get("/feed/items")
def feed_items():
    city_id = request.args.get("city_id")
    source_id = request.args.get("source_id")
    platform = request.args.get("platform")
    category = request.args.get("category")
    items = list_feed_items(
        city_id=city_id,
        source_id=int(source_id) if source_id else None,
        platform=platform,
        category=category,
    )
    return jsonify({"items": items, "status": get_feed_status(city_id=city_id)})


@api_mobility.get("/feed/status")
def feed_status():
    return jsonify(get_feed_status(city_id=request.args.get("city_id")))


# ---------- TRAFFIC NEWS & VERIFIED INCIDENTS ----------
@api_mobility.get("/news")
@api_mobility.get("/incidents")
def incidents_list():
    city_id = request.args.get("city_id")
    items = list_incidents(
        city_id=city_id,
        status=request.args.get("status"),
        category=request.args.get("category"),
        severity=request.args.get("severity"),
        area=request.args.get("area"),
        search=request.args.get("search"),
    )
    return jsonify({
        "categories": INCIDENT_CATEGORIES,
        "severities": INCIDENT_SEVERITIES,
        "incidents": items,
        "official_sources": list_feed_sources(city_id=city_id, enabled_only=True),
        "feed_items": list_feed_items(city_id=city_id, limit=20),
    })


@api_mobility.get("/incidents/active")
def incidents_active():
    return jsonify({
        "incidents": list_incidents(city_id=request.args.get("city_id"), status="active")
    })


@api_mobility.get("/incidents/upcoming")
def incidents_upcoming():
    return jsonify({
        "incidents": list_incidents(city_id=request.args.get("city_id"), status="scheduled")
    })


@api_mobility.get("/incidents/<int:inc_id>")
def incident_detail(inc_id: int):
    inc = get_incident(inc_id)
    if not inc:
        return jsonify({"error": "Incident not found."}), 404
    return jsonify(inc)
