"""Multimodal journey planning, incident intersection checks, and transparent mode comparison."""
from __future__ import annotations

import math
from typing import Any

from app.providers.routing import fetch_road_routes, get_supported_road_modes
from app.providers.transit import fetch_transit_journeys, get_supported_transit_modes
from app.services.incident_service import list_incidents
from app.services.prediction_service import predict_for_city_location


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _check_route_incidents(geometry: dict[str, Any] | None, active_incidents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify verified active incidents whose coordinates lie within 1.2 km of route coordinates."""
    if not geometry or not geometry.get("coordinates") or not active_incidents:
        return []
    coords = geometry["coordinates"]
    step = max(1, len(coords) // 40)
    sampled = coords[::step] + [coords[-1]]
    warnings = []
    for inc in active_incidents:
        ilat, ilon = inc.get("latitude"), inc.get("longitude")
        if ilat is None or ilon is None:
            continue
        min_d = min(_haversine_km(float(ilat), float(ilon), float(c[1]), float(c[0])) for c in sampled)
        if min_d <= 1.2:
            warnings.append({
                "incident_id": inc["id"],
                "title": inc["title"],
                "category": inc["category"],
                "severity": inc["severity"],
                "affected_area": inc["affected_area"],
                "distance_km": round(min_d, 2),
                "diversion_details": inc.get("diversion_details"),
                "recommended_alt_route": inc.get("recommended_alt_route"),
            })
    return warnings


def plan_multimodal_journey(
    city_id: str,
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    date_str: str,
    time_str: str = "09:00",
    preferred_mode: str = "car",
    preference: str = "fastest",
    src_area: str | None = None,
    dst_area: str | None = None,
) -> dict[str, Any]:
    """Retrieve genuine road & transit routes, attach incident & area prediction context, and rank transparently."""
    if abs(src_lat - dst_lat) < 1e-5 and abs(src_lon - dst_lon) < 1e-5:
        raise ValueError("Source and destination locations are identical.")

    try:
        hour = int(str(time_str).split(":")[0])
    except (ValueError, IndexError):
        hour = 9

    active_incidents = list_incidents(city_id=city_id, status="active")
    road_modes = {m["mode"]: m for m in get_supported_road_modes()}
    transit_modes = {m["mode"]: m for m in get_supported_transit_modes(city_id)}

    options: list[dict[str, Any]] = []
    mode_status: dict[str, Any] = {}

    if preferred_mode == "compare_all":
        modes_to_query = ["car", "walking", "cycling", "metro", "bus"]
    elif preferred_mode in {"car", "walking", "cycling", "motorcycle", "bus", "metro", "multimodal"}:
        modes_to_query = [preferred_mode]
    else:
        modes_to_query = ["car"]

    for m in modes_to_query:
        if m in road_modes:
            dep_iso = f"{date_str}T{time_str}:00" if date_str and time_str else None
            res = fetch_road_routes(src_lat, src_lon, dst_lat, dst_lon, mode=m, alternatives=True, departure_iso=dep_iso)
            mode_status[m] = {"status": res["status"], "error": res.get("error")}
            for r in res.get("routes", []):
                inc_warnings = _check_route_incidents(r.get("geometry"), active_incidents)
                has_closure = any(w["category"] == "Road Closure" for w in inc_warnings)
                r["incident_warnings"] = inc_warnings
                r["closure_affected"] = has_closure
                r["transfers"] = 0
                r["walk_distance_km"] = r["distance_km"] if m == "walking" else 0.0
                r["fare_info"] = "Fuel / parking depends on vehicle"
                options.append(r)
        elif m in transit_modes:
            tres = fetch_transit_journeys(city_id, src_lat, src_lon, dst_lat, dst_lon, date_str, time_str, mode=m)
            mode_status[m] = {"status": tres["status"], "error": tres.get("error")}
            for j in tres.get("journeys", []):
                j["incident_warnings"] = [
                    i for i in active_incidents
                    if (m == "metro" and i["category"] == "Metro Service Disruption")
                    or (m == "bus" and i["category"] == "Bus Service Disruption")
                ]
                j["closure_affected"] = False
                options.append(j)

    # Separate timed options from untimed verified network options so missing duration is never treated as 0 min!
    timed_opts = [o for o in options if o.get("duration_min") is not None]
    if timed_opts:
        durs = [o["duration_min"] for o in timed_opts]
        dists = [o.get("distance_km") or 0.0 for o in timed_opts]
        d_min, d_max = min(durs), max(durs)
        s_min, s_max = min(dists), max(dists)
        for o in timed_opts:
            n_dur = (o["duration_min"] - d_min) / (d_max - d_min) if d_max > d_min else 0.0
            n_dist = ((o.get("distance_km") or 0.0) - s_min) / (s_max - s_min) if s_max > s_min else 0.0
            inc_pen = 1.0 if o.get("closure_affected") else min(1.0, 0.35 * len(o.get("incident_warnings", [])))
            w_walk = 0.25 if preference == "less_walking" else 0.0
            n_walk = 1.0 if o["mode"] == "walking" else 0.0
            raw_pen = 0.60 * n_dur + 0.25 * inc_pen + 0.15 * n_dist + w_walk * n_walk
            o["recommendation_score"] = round(max(0.0, 1.0 - raw_pen), 3)

    for o in options:
        if o.get("duration_min") is None:
            # Untimed transit network option: score by transfers, walking access, and disruptions (never pretend duration is 0!)
            xfer_pen = 0.15 * min(3, int(o.get("transfers") or 0))
            walk_pen = 0.10 * min(1.0, float(o.get("walk_distance_km") or 0.0) / 3.0)
            dis_pen = 0.35 if o.get("incident_warnings") else 0.0
            pub_bonus = 0.10 if preference == "public_transport" else 0.0
            o["recommendation_score"] = round(max(0.0, min(1.0, 0.80 - xfer_pen - walk_pen - dis_pen + pub_bonus)), 3)

    if preference == "public_transport":
        options.sort(key=lambda x: (0 if x["mode"] in {"metro", "bus", "multimodal"} else 1, -x.get("recommendation_score", 0)))
    elif preference == "fewest_transfers":
        options.sort(key=lambda x: (x.get("transfers", 0), x.get("duration_min") if x.get("duration_min") is not None else 9999))
    elif preference == "less_walking":
        options.sort(key=lambda x: (x.get("walk_distance_km", 0.0), x.get("duration_min") if x.get("duration_min") is not None else 9999))
    elif preference == "avoid_incidents":
        options.sort(key=lambda x: (1 if x.get("closure_affected") else 0, len(x.get("incident_warnings", [])), -x.get("recommendation_score", 0)))
    else:
        # Fastest: timed routes sorted by score/duration first, followed by untimed verified transit guidance
        options.sort(key=lambda x: (0 if x.get("duration_min") is not None else 1, -x.get("recommendation_score", 0), x.get("duration_min") or 9999))

    area_advisories = []
    for label, area in [("Origin Area", src_area), ("Destination Area", dst_area)]:
        if area:
            try:
                p = predict_for_city_location(city_id=city_id, area_name=area, date_str=date_str, hour=hour)
                area_advisories.append({
                    "role": label,
                    "area_name": area,
                    "category": p["category"],
                    "predicted_congestion_level": p.get("predicted_congestion_level"),
                    "hourly_category": p.get("hourly_category"),
                    "note": "Area-level ML advisory; standard road routing times are not adjusted with synthetic segment delays.",
                })
            except Exception:
                pass

    return {
        "city_id": city_id,
        "date": date_str,
        "time": time_str,
        "preferred_mode": preferred_mode,
        "preference": preference,
        "scoring_formula": (
            "Timed road routes: 1 - (0.60*norm_duration + 0.25*incident_penalty + 0.15*norm_distance); "
            "Untimed transit routes are never ranked as 0-minute trips and are scored separately by transfers, walking access, and disruptions."
        ),
        "mode_status": mode_status,
        "options": options,
        "area_advisories": area_advisories,
        "active_city_incidents": active_incidents[:10],
    }
