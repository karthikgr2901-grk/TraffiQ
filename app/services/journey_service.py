"""Smart journey planning, incident checks, coordinate-to-zone congestion adjustment, and preference ranking."""
from __future__ import annotations

import math
from typing import Any

from app.providers.geocoding import is_within_bengaluru_bbox
from app.providers.routing import fetch_road_routes, get_supported_road_modes
from app.providers.transit import fetch_transit_journeys, get_supported_transit_modes
from app.services.incident_service import list_incidents
from app.services.prediction_service import predict_for_city_location
from ml.journey_congestion import (
    compute_car_congestion_duration_range,
    predict_zone_congestion_for_journey,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def format_duration_hm(minutes: float | None) -> str | None:
    """Format duration cleanly: '42 min' under 60, '1 h 12 min' at or above 60."""
    if minutes is None:
        return None
    m_int = max(1, int(round(float(minutes))))
    if m_int < 60:
        return f"{m_int} min"
    hrs, rem = divmod(m_int, 60)
    return f"{hrs} h {rem} min" if rem else f"{hrs} h"


def format_duration_range_hm(min_m: int, max_m: int) -> str:
    if max_m < 60:
        return f"{min_m}–{max_m} min"
    return f"{format_duration_hm(min_m)} – {format_duration_hm(max_m)}"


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
                "distance_km": round(min_d, 1),
                "diversion_details": inc.get("diversion_details"),
                "recommended_alt_route": inc.get("recommended_alt_route"),
            })
    return warnings


def plan_smart_journey(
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
    """Validate Bengaluru coordinates, query genuine road/transit profiles, apply zone congestion, and rank."""
    straight_km = _haversine_km(src_lat, src_lon, dst_lat, dst_lon)
    if straight_km < 0.1:
        raise ValueError("Origin and destination must be at least 100 m apart.")

    if city_id == "bengaluru" and (
        not is_within_bengaluru_bbox(src_lat, src_lon) or not is_within_bengaluru_bbox(dst_lat, dst_lon)
    ):
        raise ValueError("Both origin and destination must lie within Bengaluru bounds (lat 12.75–13.20, lon 77.35–77.85).")

    try:
        hour = int(str(time_str).split(":")[0])
    except (ValueError, IndexError):
        hour = 9

    active_incidents = list_incidents(city_id=city_id, status="active")
    road_modes = {m["mode"]: m for m in get_supported_road_modes()}
    transit_modes = {m["mode"]: m for m in get_supported_transit_modes(city_id)}

    # Compute zone-based departure-time congestion first so Car duration range uses it
    zone_advisories = []
    src_pred = None
    dst_pred = None
    if city_id == "bengaluru":
        src_inc_cnt = sum(1 for i in active_incidents if i.get("latitude") is not None and _haversine_km(src_lat, src_lon, float(i["latitude"]), float(i["longitude"])) <= 2.5)
        dst_inc_cnt = sum(1 for i in active_incidents if i.get("latitude") is not None and _haversine_km(dst_lat, dst_lon, float(i["latitude"]), float(i["longitude"])) <= 2.5)
        src_pred = predict_zone_congestion_for_journey(src_lat, src_lon, date_str, time_str, incidents_count=src_inc_cnt, preferred_zone=src_area)
        dst_pred = predict_zone_congestion_for_journey(dst_lat, dst_lon, date_str, time_str, incidents_count=dst_inc_cnt, preferred_zone=dst_area)
        for role_lbl, p in [("Origin", src_pred), ("Destination", dst_pred)]:
            zone_advisories.append({
                "role": role_lbl,
                "zone_name": p["zone_name"],
                "area_name": p["zone_name"],
                "predicted_for_label": f"Predicted for: {p['zone_name']} zone",
                "predicted_score": p["predicted_score"],
                "predicted_congestion_level": p["predicted_score"],
                "score_range": p["score_range"],
                "category": p["category"],
                "confidence": p["confidence"],
                "within_zone_cutoff": p["within_zone_cutoff"],
                "distance_to_zone_km": p["distance_to_zone_km"],
                "match_type": p["match_type"],
                "date": p["date"],
                "hour": p["hour"],
                "day_type": p["day_type"],
                "data_source": p["data_source"],
            })
    else:
        for role_lbl, area in [("Origin Area", src_area), ("Destination Area", dst_area)]:
            if area:
                try:
                    p = predict_for_city_location(city_id=city_id, area_name=area, date_str=date_str, hour=hour)
                    zone_advisories.append({
                        "role": role_lbl,
                        "zone_name": area,
                        "area_name": area,
                        "predicted_score": round(float(p.get("predicted_congestion_level") or 0.0), 1),
                        "category": p["category"],
                        "confidence": "Moderate",
                    })
                except Exception:
                    pass

    options: list[dict[str, Any]] = []
    mode_status: dict[str, Any] = {}

    if preferred_mode == "compare_all":
        modes_to_query = ["car", "walking", "cycling", "metro", "bus"]
    elif preferred_mode in {"car", "walking", "cycling", "motorcycle", "bus", "metro", "combined_transit", "multimodal"}:
        modes_to_query = [preferred_mode]
    else:
        modes_to_query = ["car"]

    for m in modes_to_query:
        if m in road_modes:
            dep_iso = f"{date_str}T{time_str}:00" if date_str and time_str else None
            res = fetch_road_routes(src_lat, src_lon, dst_lat, dst_lon, mode=m, alternatives=True, departure_iso=dep_iso)
            mode_status[m] = {
                "status": res["status"],
                "error": res.get("error"),
                "suggested_alternative": res.get("suggested_alternative"),
            }
            for r in res.get("routes", []):
                inc_warnings = _check_route_incidents(r.get("geometry"), active_incidents)
                has_closure = any(w["category"] == "Road Closure" for w in inc_warnings)
                r["incident_warnings"] = inc_warnings
                r["incidents_display"] = ", ".join(w["title"] for w in inc_warnings) if inc_warnings else "No data"
                r["closure_affected"] = has_closure
                r["transfers"] = 0
                r["walk_distance_km"] = round(float(r["distance_km"]), 1) if m == "walking" else 0.0
                r["fare_info"] = "Fuel / parking depends on vehicle"

                if m == "car" and src_pred and dst_pred:
                    ff_min = float(r.get("free_flow_duration_min") or r["duration_min"])
                    adj_mid, d_lo, d_hi, range_str = compute_car_congestion_duration_range(ff_min, src_pred, dst_pred)
                    r["free_flow_duration_min"] = round(ff_min, 1)
                    r["duration_min"] = adj_mid
                    r["duration_range_min"] = [d_lo, d_hi]
                    r["duration_display"] = format_duration_range_hm(d_lo, d_hi)
                    if "OSRM" in str(r.get("data_source") or ""):
                        r["data_source"] = f"{r['data_source']} + Zone Congestion Model"
                else:
                    r["duration_display"] = format_duration_hm(r.get("duration_min"))
                options.append(r)

        elif m in transit_modes or m == "multimodal":
            tres = fetch_transit_journeys(city_id, src_lat, src_lon, dst_lat, dst_lon, date_str, time_str, mode=m)
            mode_status[m] = {
                "status": tres["status"],
                "error": tres.get("error"),
                "next_first_train": tres.get("next_first_train"),
                "suggested_alternative": tres.get("suggested_alternative"),
            }
            for j in tres.get("journeys", []):
                inc_warnings = [
                    {
                        "incident_id": i["id"],
                        "title": i["title"],
                        "category": i["category"],
                        "severity": i["severity"],
                    }
                    for i in active_incidents
                    if (m == "metro" and i["category"] == "Metro Service Disruption")
                    or (m == "bus" and i["category"] == "Bus Service Disruption")
                ]
                j["incident_warnings"] = inc_warnings
                j["incidents_display"] = ", ".join(w["title"] for w in inc_warnings) if inc_warnings else "No data"
                j["closure_affected"] = False
                if j.get("mode") == "bus":
                    j["duration_display"] = "Guidance only"
                else:
                    j["duration_display"] = format_duration_hm(j.get("duration_min"))
                options.append(j)

    # Compute transparent composite score over timed options vs guidance-only options
    timed_opts = [o for o in options if o.get("duration_min") is not None]
    if timed_opts:
        durs = [float(o["duration_min"]) for o in timed_opts]
        dists = [float(o.get("distance_km") or 0.0) for o in timed_opts]
        d_min, d_max = min(durs), max(durs)
        s_min, s_max = min(dists), max(dists)
        for o in timed_opts:
            n_dur = (float(o["duration_min"]) - d_min) / (d_max - d_min) if d_max > d_min else 0.0
            n_dist = (float(o.get("distance_km") or 0.0) - s_min) / (s_max - s_min) if s_max > s_min else 0.0
            inc_pen = 1.0 if o.get("closure_affected") else min(1.0, 0.35 * len(o.get("incident_warnings", [])))
            w_walk = 0.35 if preference == "less_walking" else 0.0
            walk_norm = min(1.0, float(o.get("walk_distance_km") or 0.0) / 5.0)
            xfer_pen = (0.20 if preference == "fewest_transfers" else 0.05) * min(3, int(o.get("transfers") or 0))
            pub_bonus = 0.20 if (preference == "public_transport" and o["mode"] in {"metro", "bus", "combined_transit"}) else 0.0
            raw_pen = 0.60 * n_dur + 0.25 * inc_pen + 0.15 * n_dist + w_walk * walk_norm + xfer_pen - pub_bonus
            o["recommendation_score"] = round(max(0.0, min(1.0, 1.0 - raw_pen)), 3)

    for o in options:
        if o.get("duration_min") is None:
            xfer_pen = 0.15 * min(3, int(o.get("transfers") or 0))
            walk_pen = 0.10 * min(1.0, float(o.get("walk_distance_km") or 0.0) / 3.0)
            dis_pen = 0.35 if o.get("incident_warnings") else 0.0
            pub_bonus = 0.15 if preference == "public_transport" else 0.0
            o["recommendation_score"] = round(max(0.0, min(1.0, 0.72 - xfer_pen - walk_pen - dis_pen + pub_bonus)), 3)

    # Preference sorting guaranteed to distinguish rankings visibly
    if preference == "public_transport":
        mode_rank = {"metro": 0, "combined_transit": 1, "bus": 2, "cycling": 3, "car": 4, "walking": 5}
        options.sort(key=lambda x: (mode_rank.get(x["mode"], 6), x.get("duration_min") if x.get("duration_min") is not None else 9999))
    elif preference == "fewest_transfers":
        options.sort(key=lambda x: (int(x.get("transfers") or 0), x.get("duration_min") if x.get("duration_min") is not None else 9999, float(x.get("distance_km") or 0.0)))
    elif preference == "less_walking":
        options.sort(key=lambda x: (float(x.get("walk_distance_km") or 0.0), 1 if x["mode"] == "walking" else 0, x.get("duration_min") if x.get("duration_min") is not None else 9999))
    elif preference == "avoid_incidents":
        options.sort(key=lambda x: (1 if x.get("closure_affected") else 0, len(x.get("incident_warnings", [])), 1 if x["mode"] in {"walking", "car"} and len(x.get("incident_warnings", [])) else 0, x.get("duration_min") if x.get("duration_min") is not None else 9999))
    else:
        options.sort(key=lambda x: (0 if x.get("duration_min") is not None else 1, x.get("duration_min") if x.get("duration_min") is not None else 9999, -x.get("recommendation_score", 0)))

    return {
        "city_id": city_id,
        "date": date_str,
        "time": time_str,
        "preferred_mode": preferred_mode,
        "preference": preference,
        "scoring_formula": (
            "Car durations adjust free-flow road time by departure-hour Zone+DayType congestion estimates (shown as min–max ranges). "
            "Namma Metro durations combine pedestrian access walks, time-of-day BMRCL headway waits, segment run+dwell times, and interchange penalties. "
            "BMTC bus shows stop sequences only ('Guidance only') without invented schedules or fares."
        ),
        "mode_status": mode_status,
        "options": options,
        "zone_advisories": zone_advisories,
        "area_advisories": zone_advisories,
        "active_city_incidents": active_incidents[:10],
    }


# Internal backwards-compatible symbol alias (not exposed in public UI)
plan_multimodal_journey = plan_smart_journey
