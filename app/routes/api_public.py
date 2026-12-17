"""System, cities, datasets, map, prediction, analytics, calendar, and AI advisor API endpoints."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo
from flask import Blueprint, Response, current_app, jsonify, request

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.db import get_db
from app.providers.geocoding import find_nearest_bengaluru_location, is_within_bengaluru_bbox
from app.providers.holidays_provider import get_date_calendar_context, get_verified_holidays_for_year
from app.utils.time_ist import default_ist_date_and_hour, format_hour_bucket_12h
from app.providers.transit import build_bmrcl_graph, inspect_gtfs_availability, load_bmrcl_network
from app.ai.search_algorithms import astar_search, bfs_search, dijkstra_search
from app.services.advisor_service import answer_natural_query, generate_advisory
from app.services.analytics_service import (
    export_analytics_csv,
    get_analytics_summary,
    get_daily_analytics,
    get_holiday_analytics,
    get_hour_by_day_heatmap,
    get_hourly_analytics,
    get_location_comparison,
    get_monthly_analytics,
)
from app.services.calendar_service import get_monthly_traffic_calendar
from app.services.city_service import get_city, get_city_dataset_info, get_city_locations, list_cities
from app.services.hotspot_service import get_hotspots_for_city
from app.services.incident_service import list_incidents
from app.services.prediction_service import (
    get_hourly_profile_and_best_time,
    get_unified_forecast,
    get_upcoming_peak_hours,
    predict_for_city_location,
)
from ml.inference import list_city_models


api_public = Blueprint("api_public", __name__, url_prefix="/api")


# ---------- SYSTEM ----------
@api_public.get("/health")
def health():
    return jsonify({"status": "ok", "service": "TraffiQ", "timestamp": datetime.now().isoformat()})


@api_public.get("/status")
def system_status():
    cities = list_cities()
    models = list_city_models(ARTIFACTS_DIR)
    return jsonify({
        "status": "ok",
        "timezone": current_app.config["APP_TIMEZONE"],
        "active_cities": len(cities),
        "trained_city_models": len(models),
        "satellite_configured": bool(current_app.config.get("SATELLITE_TILE_URL")),
        "transit_api_configured": bool(current_app.config.get("TRANSIT_ROUTING_API_URL")),
        "routing_provider": current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm"),
    })


@api_public.get("/capabilities")
def system_capabilities():
    return jsonify({
        "cities": [
            {"id": c["id"], "name": c["name"], "capabilities": c["capabilities_json"]}
            for c in list_cities()
        ]
    })


# ---------- CITIES & DATASETS ----------
@api_public.get("/cities")
def get_cities():
    bengaluru_only = [c for c in list_cities() if c["id"] == "bengaluru"]
    return jsonify({"cities": bengaluru_only or list_cities()})


@api_public.get("/cities/<city_id>")
def get_city_detail(city_id: str):
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    return jsonify(city)


@api_public.get("/cities/<city_id>/capabilities")
def get_city_caps(city_id: str):
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    return jsonify({"city_id": city_id, "capabilities": city["capabilities_json"]})


@api_public.get("/cities/<city_id>/locations")
def get_locations(city_id: str):
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    limit = min(500, max(1, int(request.args.get("limit", 200))))
    locs = get_city_locations(city_id, limit=limit)
    return jsonify({"city_id": city_id, "locations": locs})


@api_public.get("/datasets/<city_id>/info")
def dataset_info(city_id: str):
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    return jsonify({"city_id": city_id, "datasets": get_city_dataset_info(city_id)})


@api_public.get("/datasets/<city_id>/summary")
def dataset_summary(city_id: str):
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    return jsonify(get_analytics_summary(city_id))


# ---------- MAP & GEOLOCATION ----------
@api_public.get("/map/config")
def map_config():
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    def_date, def_hr = default_ist_date_and_hour(ist_now)
    req_prov = str(current_app.config.get("MAP_PROVIDER", "leaflet_osm")).lower()
    g_browser_key = str(current_app.config.get("GOOGLE_MAPS_BROWSER_KEY") or "").strip()
    g_server_key = str(current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    use_google = (req_prov == "google") and bool(g_browser_key)
    return jsonify({
        "provider": "google" if use_google else "leaflet_osm",
        "google_maps_configured": use_google,
        "google_routes_configured": bool(g_server_key) and use_google,
        "google_maps_browser_key": g_browser_key if use_google else None,
        "config_notice": (
            None
            if use_google
            else "Rendering free OpenStreetMap road map + FOSSGIS OSRM routing (Google Maps Platform disabled when OSM map active)."
        ),
        "tile_url": current_app.config["MAP_TILE_URL"],
        "tile_attribution": current_app.config["MAP_TILE_ATTRIBUTION"],
        "default_date": def_date.isoformat(),
        "default_hour": def_hr,
        "default_hour_label": format_hour_bucket_12h(def_hr),
        "timezone": "Asia/Kolkata",
    })


@api_public.get("/location/nearest")
def nearest_supported_location():
    try:
        lat = float(request.args["lat"])
        lon = float(request.args["lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid numeric 'lat' and 'lon' query parameters are required."}), 400
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        return jsonify({"error": "Latitude or longitude out of valid bounds."}), 400
    do_rev = str(request.args.get("reverse") or "").lower() in {"1", "true", "yes"}
    return jsonify(find_nearest_bengaluru_location(lat, lon, do_reverse=do_rev))


@api_public.get("/map/locations")
def map_locations():
    city_id = request.args.get("city_id", "bengaluru")
    date_str = request.args.get("date") or date.today().isoformat()
    hour = int(request.args.get("hour", 9))
    city = get_city(city_id)
    if not city:
        return jsonify({"error": f"City '{city_id}' not found."}), 404
    locs = get_city_locations(city_id, limit=120)

    # Deduplicate by area name for cleaner primary markers on Bengaluru
    seen = set()
    markers = []
    for loc in locs:
        key = loc["name"] if city_id == "bengaluru" else loc["dataset_location_id"]
        if key in seen:
            continue
        seen.add(key)
        try:
            pred = predict_for_city_location(
                city_id=city_id,
                area_name=loc["name"],
                road_name=None if city_id == "bengaluru" else loc.get("road_name"),
                date_str=date_str,
                hour=hour,
            )
            cat = pred["category"]
            score = pred.get("predicted_congestion_level")
            hr_cat = pred.get("hourly_category")
            hr_score = pred.get("hourly_junction_jam_share_pct")
            i_lo = pred.get("interval_low")
            i_hi = pred.get("interval_high")
            p_hi = pred.get("probability_high")
            d_conf = pred.get("data_confidence")
            s_lbl = pred.get("scope_label")
        except Exception:
            cat = "UNKNOWN"
            score = None
            hr_cat = None
            hr_score = None
            i_lo = None
            i_hi = None
            p_hi = None
            d_conf = None
            s_lbl = None
        markers.append({
            "name": loc["name"],
            "road_name": loc.get("road_name"),
            "scope_label": s_lbl,
            "lat": loc["latitude"],
            "lon": loc["longitude"],
            "location_type": loc["location_type"],
            "category": cat,
            "predicted_score": score,
            "interval_low": i_lo,
            "interval_high": i_hi,
            "probability_high": p_hi,
            "data_confidence": d_conf,
            "hourly_category": hr_cat,
            "hourly_jam_share_pct": hr_score,
        })
        if len(markers) >= 80:
            break
    return jsonify({"city_id": city_id, "date": date_str, "hour": hour, "markers": markers})


@api_public.get("/map/hotspots")
def map_hotspots():
    city_id = request.args.get("city_id", "bengaluru")
    limit = min(300, max(5, int(request.args.get("limit", 100))))
    return jsonify(get_hotspots_for_city(city_id, limit=limit))


@api_public.get("/map/incidents")
def map_incidents():
    city_id = request.args.get("city_id", "bengaluru")
    items = list_incidents(city_id=city_id, status="active")
    return jsonify({"city_id": city_id, "incidents": items})


@api_public.get("/map/transport")
def map_transport():
    city_id = request.args.get("city_id", "bengaluru")
    avail = inspect_gtfs_availability(city_id)
    if city_id == "bengaluru":
        net = load_bmrcl_network()
        if net:
            stations = [s for s in net["stations"].values() if s.get("lat") is not None]
            return jsonify({
                "city_id": city_id,
                "available": True,
                "network": net["network"],
                "lines": {k: {"colour": v["colour"], "station_count": v["station_count"]} for k, v in net["lines"].items()},
                "stations": stations,
            })
    if not avail["available"]:
        return jsonify({
            "city_id": city_id,
            "available": False,
            "stations": [],
            "note": f"No verified GTFS stops bundle configured for {city_id}; transport station markers are not fabricated.",
        })
    return jsonify({"city_id": city_id, "available": True, "stations": []})


@api_public.get("/map/transport-layers")
def map_transport_layers():
    """Return operational metro, upcoming metro, railway corridors, suburban rail, and bus/rail hubs cleanly separated."""
    import json
    from pathlib import Path

    layers_path = Path(DATA_DIR) / "transit" / "bengaluru_transport_layers.json"
    ext_data = json.loads(layers_path.read_text(encoding="utf-8")) if layers_path.exists() else {}

    net = load_bmrcl_network()
    op_lines = []
    op_stations = []
    if net:
        st_map = net.get("stations") or {}
        track_segs = net.get("track_segments") or {}
        for line_name, lmeta in (net.get("lines") or {}).items():
            line_stn_names = lmeta.get("stations") or []
            # Reconstruct ordered track polyline coordinates [lon, lat] across real OSM segments
            stitched: list[list[float]] = []
            for i in range(len(line_stn_names) - 1):
                s_a, s_b = line_stn_names[i], line_stn_names[i + 1]
                seg = track_segs.get(f"{line_name}|{s_a}->{s_b}")
                if seg:
                    stitched.extend(seg if not stitched else seg[1:])
                elif s_a in st_map and s_b in st_map:
                    if not stitched:
                        stitched.append([st_map[s_a]["lon"], st_map[s_a]["lat"]])
                    stitched.append([st_map[s_b]["lon"], st_map[s_b]["lat"]])
            op_lines.append({
                "name": f"{line_name} Line",
                "line_key": line_name,
                "colour": lmeta.get("colour"),
                "station_count": lmeta.get("station_count"),
                "status": "Operational (BMRCL)",
                "coordinates": stitched,
            })
        for st in st_map.values():
            if st.get("lat") is not None and st.get("lon") is not None:
                raw_lines = st.get("lines") or []
                lines_names = [ln["line"] if isinstance(ln, dict) else str(ln) for ln in raw_lines]
                first_col = (
                    raw_lines[0].get("colour")
                    if raw_lines and isinstance(raw_lines[0], dict)
                    else (net.get("lines", {}).get(lines_names[0], {}).get("colour") if lines_names else "#247EA0")
                )
                op_stations.append({
                    "name": st["name"],
                    "lines": lines_names,
                    "is_interchange": bool(st.get("is_interchange") or len(lines_names) > 1),
                    "colour": first_col or "#247EA0",
                    "status": "Operational",
                    "lat": st["lat"],
                    "lon": st["lon"],
                })

    return jsonify({
        "city_id": "bengaluru",
        "metadata": ext_data.get("metadata", {}),
        "operational_metro": {
            "routable": True,
            "lines": op_lines,
            "stations": op_stations,
        },
        "upcoming_metro": {
            "routable": False,
            "notice": "Not available for current journeys.",
            "corridors": (ext_data.get("upcoming_metro") or {}).get("corridors", []),
            "stations": (ext_data.get("upcoming_metro") or {}).get("stations", []),
        },
        "railways": {
            "routable": False,
            "notice": "Conventional SWR railway corridors (informational only; not routable).",
            "corridors": (ext_data.get("railways") or {}).get("corridors", []),
            "stations": (ext_data.get("railways") or {}).get("stations", []),
        },
        "suburban_rail": {
            "routable": False,
            "notice": "K-RIDE BSRP corridors (0 km operational — not available for current journeys).",
            "corridors": (ext_data.get("suburban_rail") or {}).get("corridors", []),
        },
        "bus_stations": ext_data.get("bus_stations", []),
        "railway_stations": (ext_data.get("railways") or {}).get("stations", []),
    })


@api_public.get("/corridors")
def list_corridors_meta():
    from app.services.corridor_routing_service import load_bengaluru_corridors
    return jsonify({"city_id": "bengaluru", "corridors": load_bengaluru_corridors()})


@api_public.route("/routes/alternatives", methods=["GET", "POST"])
def route_alternatives_endpoint():
    """Return better alternative corridors, departure shifts, & Metro with calibrated TTI and savings gate."""
    from app.services.corridor_routing_service import compute_better_route_options, get_corridor_Endpoints

    payload = request.get_json(silent=True) or {} if request.method == "POST" else request.args
    area = str(payload.get("area") or payload.get("area_name") or "").strip() or None
    road = str(payload.get("road") or payload.get("road_name") or "").strip() or None
    def_d, def_h = default_ist_date_and_hour()
    date_str = str(payload.get("date") or def_d.isoformat())[:10]
    try:
        hour = int(payload["hour"]) if payload.get("hour") not in (None, "") else def_h
        if not (0 <= hour <= 23):
            raise ValueError("hour out of bounds")
    except (TypeError, ValueError):
        return jsonify({"error": "hour must be an integer 0..23"}), 400

    src_lat = payload.get("src_lat")
    src_lon = payload.get("src_lon")
    dst_lat = payload.get("dst_lat")
    dst_lon = payload.get("dst_lon")

    if all(v not in (None, "") for v in (src_lat, src_lon, dst_lat, dst_lon)):
        try:
            slat, slon, dlat, dlon = float(src_lat), float(src_lon), float(dst_lat), float(dst_lon)
        except ValueError:
            return jsonify({"error": "Numeric coordinates required."}), 400
    elif area:
        c = get_corridor_Endpoints(area, road)
        if not c:
            return jsonify({"error": f"Unknown Bengaluru corridor '{area}'."}), 400
        slat, slon = float(c["start"][0]), float(c["start"][1])
        dlat, dlon = float(c["end"][0]), float(c["end"][1])
    else:
        return jsonify({"error": "Provide either src/dst coordinates or Bengaluru area corridor."}), 400

    if not is_within_bengaluru_bbox(slat, slon) or not is_within_bengaluru_bbox(dlat, dlon):
        return jsonify({"error": "Origin and destination must lie within Bengaluru bounds."}), 400

    return jsonify(compute_better_route_options(
        src_lat=slat, src_lon=slon, dst_lat=dlat, dst_lon=dlon,
        date_str=date_str, hour=hour, corridor_area=area, corridor_road=road,
    ))


# ---------- PREDICTION (UNIFIED CONTRACT + LEGACY COMPAT) ----------
@api_public.route("/forecast", methods=["GET", "POST"])
def unified_forecast():
    """Single source-of-truth congestion forecast endpoint returning canonical schema."""
    payload = request.get_json(silent=True) or {} if request.method == "POST" else request.args
    city_id = str(payload.get("city_id") or "bengaluru").strip()
    area = str(payload.get("area") or payload.get("area_name") or "").strip()
    road = payload.get("road") if "road" in payload else payload.get("road_name")
    date_str = payload.get("date")
    hour = payload.get("hour")
    weather = payload.get("weather") or "Auto"
    roadwork = payload.get("roadwork") or "Auto"
    period = payload.get("period") or "around_selected"
    try:
        res = get_unified_forecast(
            city_id=city_id,
            area_name=area,
            road_name=road,
            date_str=date_str,
            hour=hour,
            weather=weather,
            roadwork=roadwork,
            period=period,
        )
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_public.post("/predict")
def predict_single():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru").strip()
    area_name = str(data.get("area_name") or "").strip()
    if not area_name:
        return jsonify({"error": "area_name is required."}), 400
    try:
        raw_hr = data.get("hour")
        res = predict_for_city_location(
            city_id=city_id,
            area_name=area_name,
            road_name=data.get("road_name"),
            date_str=data.get("date"),
            hour=int(raw_hr) if raw_hr is not None else None,
            weather=str(data.get("weather") or "Auto"),
            roadwork=str(data.get("roadwork") or "Auto"),
        )
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_public.post("/predict/batch")
def predict_batch():
    data = request.get_json(silent=True) or {}
    items = data.get("requests") or []
    if not isinstance(items, list) or len(items) > 60:
        return jsonify({"error": "Provide 1 to 60 items in 'requests'."}), 400
    results = []
    for item in items:
        try:
            results.append(predict_for_city_location(
                city_id=str(item.get("city_id") or "bengaluru"),
                area_name=str(item.get("area_name") or ""),
                road_name=item.get("road_name"),
                date_str=item.get("date"),
                hour=int(item.get("hour", 9)),
            ))
        except Exception as exc:
            results.append({"error": str(exc), "input": item})
    return jsonify({"results": results})


@api_public.post("/predict/hourly")
@api_public.post("/predict/best-time")
def predict_hourly_or_best():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru").strip()
    area_name = str(data.get("area_name") or "").strip()
    if not area_name:
        return jsonify({"error": "area_name is required."}), 400
    try:
        raw_sh = data.get("start_hour")
        raw_eh = data.get("end_hour")
        res = get_hourly_profile_and_best_time(
            city_id=city_id,
            area_name=area_name,
            date_str=data.get("date"),
            road_name=data.get("road_name"),
            start_hour=int(raw_sh) if raw_sh is not None else None,
            end_hour=int(raw_eh) if raw_eh is not None else None,
            period=str(data.get("period") or "daytime"),
        )
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_public.get("/peak-hours/upcoming")
def upcoming_peak_hours():
    area = str(request.args.get("area") or request.args.get("area_name") or "Koramangala").strip()
    raw_days = request.args.get("days", "7")
    raw_offset = request.args.get("offset", "0")
    tfilter = str(request.args.get("time_filter") or "all").strip().lower()
    bfilter = str(request.args.get("band_filter") or "all").strip().upper()
    efilter = str(request.args.get("event_filter") or "all").strip().lower()
    try:
        days_n = int(raw_days)
        off_n = int(raw_offset)
        return jsonify(get_upcoming_peak_hours(
            area_name=area,
            days=days_n,
            start_offset=off_n,
            time_filter=tfilter,
            band_filter=bfilter,
            event_filter=efilter,
        ))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


# ---------- CALENDAR ----------
@api_public.get("/calendar/month")
def calendar_month():
    city_id = request.args.get("city_id", "bengaluru")
    area_name = request.args.get("area_name", "")
    ist_today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    year = int(request.args.get("year", ist_today.year))
    month = int(request.args.get("month", ist_today.month))
    hour = int(request.args.get("hour", 9))
    mode = str(request.args.get("mode") or "daily_outlook").lower()
    if not area_name:
        locs = get_city_locations(city_id, limit=1)
        area_name = locs[0]["name"] if locs else ""
    try:
        return jsonify(get_monthly_traffic_calendar(city_id, area_name, year, month, hour=hour, mode=mode))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_public.get("/calendar/holidays")
def calendar_holidays():
    city_id = request.args.get("city_id", "bengaluru")
    city = get_city(city_id)
    if not city:
        return jsonify({"error": "Unknown city."}), 404
    year = int(request.args.get("year", date.today().year))
    return jsonify({
        "city_id": city_id,
        "region": city["holiday_region"],
        "year": year,
        "holidays": get_verified_holidays_for_year(city["holiday_region"], year),
    })


@api_public.get("/calendar/events")
def calendar_events():
    city_id = request.args.get("city_id", "bengaluru")
    db = get_db()
    rows = db.execute("SELECT * FROM public_events WHERE city_id = ? ORDER BY start_datetime ASC", (city_id,)).fetchall()
    return jsonify({"city_id": city_id, "events": [dict(r) for r in rows]})


@api_public.post("/calendar/predict")
def calendar_date_predict():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    area_name = str(data.get("area_name") or "").strip()
    date_str = str(data.get("date") or date.today().isoformat())[:10]
    hour = int(data.get("hour", 9))
    city = get_city(city_id)
    if not city:
        return jsonify({"error": "Unknown city."}), 404
    if not area_name:
        locs = get_city_locations(city_id, limit=1)
        area_name = locs[0]["name"] if locs else ""
    try:
        cal_ctx = get_date_calendar_context(date.fromisoformat(date_str), city["holiday_region"])
        pred = predict_for_city_location(city_id, area_name, date_str=date_str, hour=hour)
        hourly = get_hourly_profile_and_best_time(city_id, area_name, date_str=date_str)
        adv = generate_advisory(city_id, area_name, date_str=date_str, hour=hour)
        return jsonify({
            "calendar": cal_ctx,
            "prediction": pred,
            "hourly": hourly,
            "advisory": adv,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------- ANALYTICS & MODELS ----------
@api_public.get("/analytics/summary")
def analytics_summary():
    city_id = request.args.get("city_id", "bengaluru")
    area = request.args.get("area")
    return jsonify(get_analytics_summary(city_id, area_filter=area))


@api_public.get("/analytics/hourly")
def analytics_hourly():
    return jsonify(get_hourly_analytics(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/daily")
def analytics_daily():
    return jsonify(get_daily_analytics(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/monthly")
def analytics_monthly():
    return jsonify(get_monthly_analytics(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/locations")
def analytics_locations():
    return jsonify(get_location_comparison(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/holidays")
def analytics_holidays():
    return jsonify(get_holiday_analytics(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/heatmap")
def analytics_heatmap():
    return jsonify(get_hour_by_day_heatmap(request.args.get("city_id", "bengaluru")))


@api_public.get("/analytics/export")
def analytics_export():
    city_id = request.args.get("city_id", "bengaluru")
    csv_text = export_analytics_csv(city_id)
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=traffiq_{city_id}_analytics.csv"},
    )


@api_public.post("/advisor")
@api_public.post("/ai/reason")
def advisor_endpoint():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    area_name = str(data.get("area_name") or "").strip()
    if not area_name:
        locs = get_city_locations(city_id, limit=1)
        area_name = locs[0]["name"] if locs else ""
    return jsonify(generate_advisory(
        city_id=city_id,
        area_name=area_name,
        date_str=data.get("date"),
        hour=int(data.get("hour", 9)),
        road_name=data.get("road_name"),
    ))


@api_public.post("/ai/search")
def ai_graph_search():
    data = request.get_json(silent=True) or {}
    start_st = str(data.get("start_station") or "").strip()
    goal_st = str(data.get("goal_station") or "").strip()
    algo = str(data.get("algorithm") or "astar").lower()
    g, net = build_bmrcl_graph()
    if g is None or net is None:
        return jsonify({"error": "Verified BMRCL Namma Metro graph is unavailable."}), 404
    if not start_st or not goal_st:
        return jsonify({
            "stations": sorted(net["stations"].keys()),
            "lines": {k: {"colour": v["colour"], "station_count": v["station_count"]} for k, v in net["lines"].items()},
        })
    if algo == "bfs":
        res = bfs_search(g, start_st, goal_st)
    elif algo == "dijkstra":
        res = dijkstra_search(g, start_st, goal_st)
    else:
        res = astar_search(g, start_st, goal_st)
    res["comparison"] = {
        "bfs": {k: v for k, v in bfs_search(g, start_st, goal_st).items() if k != "edges"},
        "dijkstra": {k: v for k, v in dijkstra_search(g, start_st, goal_st).items() if k != "edges"},
        "astar": {k: v for k, v in astar_search(g, start_st, goal_st).items() if k != "edges"},
    }
    return jsonify(res)


@api_public.post("/advisor/query")
def advisor_query():
    data = request.get_json(silent=True) or {}
    city_id = str(data.get("city_id") or "bengaluru")
    question = str(data.get("question") or "").strip()
    try:
        return jsonify(answer_natural_query(city_id, question, data.get("date"), int(data.get("hour", 9))))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_public.get("/models/info")
@api_public.get("/models/metrics")
def models_info():
    return jsonify({"models": list_city_models(ARTIFACTS_DIR)})
