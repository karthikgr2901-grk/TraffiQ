"""Corridor-aware alternative route discovery, segment-by-segment TTI scoring, departure shifts, and Metro options."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any

from flask import current_app

from app.config import DATA_DIR
from app.providers.base import http_get_json
from app.providers.routing import FOSSGIS_PROFILE_PATHS, MAX_MODE_SPEED_KMPH, OSRM_TIMEOUT_SEC, fetch_road_routes
from app.providers.transit import search_bmrcl_metro_route
from app.services.prediction_service import get_unified_forecast
from app.utils.time_ist import IST_TZ, format_hour_12h
from ml.journey_congestion import map_coordinate_to_zone
from ml.tti_calibration import score_to_tti_range


CORRIDORS_JSON_PATH = DATA_DIR / "transit" / "bengaluru_corridors_osm.json"
DETOUR_MAX_RATIO = 1.40
OVERLAP_THRESHOLD = 0.80


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


@lru_cache(maxsize=1)
def load_bengaluru_corridors() -> list[dict[str, Any]]:
    if not CORRIDORS_JSON_PATH.exists():
        return []
    return list(json.loads(CORRIDORS_JSON_PATH.read_text(encoding="utf-8")).get("corridors") or [])


def get_corridor_Endpoints(area_name: str, road_name: str | None = None) -> dict[str, Any] | None:
    corrs = load_bengaluru_corridors()
    for c in corrs:
        if c["area"] == area_name and (road_name is None or c["road"] == road_name):
            return c
    for c in corrs:
        if c["area"] == area_name:
            return c
    return None


def _compute_route_overlap(coords_a: list[list[float]], coords_b: list[list[float]], radius_km: float = 0.12) -> float:
    """Estimate fraction of sampled coords_a points lying within radius_km of coords_b."""
    if not coords_a or not coords_b:
        return 0.0
    step_a = max(1, len(coords_a) // 25)
    step_b = max(1, len(coords_b) // 35)
    sa = coords_a[::step_a]
    sb = coords_b[::step_b]
    near = 0
    for lon_a, lat_a in sa:
        min_d = min(_haversine_km(lat_a, lon_a, lat_b, lon_b) for lon_b, lat_b in sb)
        if min_d <= radius_km:
            near += 1
    return near / max(1, len(sa))


def _fetch_via_waypoint_osrm(
    src_lat: float,
    src_lon: float,
    via_lat: float,
    via_lon: float,
    dst_lat: float,
    dst_lon: float,
) -> dict[str, Any] | None:
    base_url = (current_app.config.get("ROAD_ROUTING_API_URL") or "").rstrip("/")
    provider = current_app.config.get("ROAD_ROUTING_PROVIDER", "osrm_multimode").lower()
    if not base_url:
        return None
    coords = f"{src_lon:.6f},{src_lat:.6f};{via_lon:.6f},{via_lat:.6f};{dst_lon:.6f},{dst_lat:.6f}"
    query = "?overview=full&geometries=geojson&steps=true&alternatives=false"
    if "routing.openstreetmap.de" in base_url or provider == "osrm_multimode":
        prefix, profile = FOSSGIS_PROFILE_PATHS["car"]
        url = f"{base_url}/{prefix}/route/v1/{profile}/{coords}{query}"
    else:
        url = f"{base_url}/route/v1/driving/{coords}{query}"

    ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    ok, payload, _ = http_get_json(url, headers={"User-Agent": ua}, timeout=OSRM_TIMEOUT_SEC)
    if not ok or not isinstance(payload, dict) or payload.get("code") != "Ok":
        return None
    routes = payload.get("routes") or []
    if not routes:
        return None
    r = routes[0]
    dist_km = float(r["distance"]) / 1000.0
    dur_min = float(r["duration"]) / 60.0
    if dist_km <= 0.05 or dur_min <= 0.2 or (dist_km / (dur_min / 60.0)) > MAX_MODE_SPEED_KMPH["car"]:
        return None
    legs_txt = [lg.get("summary") for lg in (r.get("legs") or []) if lg.get("summary")]
    return {
        "distance_km": round(dist_km, 2),
        "free_flow_duration_min": round(dur_min, 1),
        "geometry": r.get("geometry"),
        "summary": " → ".join(legs_txt) if legs_txt else "Parallel bypass corridor",
        "data_source": "OSRM Driving (via parallel corridor)",
    }


def score_route_with_zones(
    geometry: dict[str, Any] | None,
    free_flow_min: float,
    date_str: str,
    hour: int,
    zone_cache: dict[tuple[str, int], float] | None = None,
) -> dict[str, Any]:
    """Sample polyline segments, map each segment to its nearest Bengaluru zone, and apply fitted TTI."""
    coords = (geometry or {}).get("coordinates") or []
    cache = zone_cache if zone_cache is not None else {}

    def _get_zone_score(zname: str, hr: int) -> float:
        key = (zname, hr)
        if key not in cache:
            try:
                fc = get_unified_forecast(city_id="bengaluru", area_name=zname, date_str=date_str, hour=hr)
                cache[key] = float(fc["prediction"]["expected_value"])
            except Exception:
                cache[key] = 75.0
        return cache[key]

    if len(coords) < 2:
        tti_info = score_to_tti_range(75.0)
        mid = round(free_flow_min * tti_info["tti_mid"], 1)
        lo = max(1, int(round(free_flow_min * tti_info["tti_low"])))
        hi = max(lo + 1, int(round(free_flow_min * tti_info["tti_high"])))
        return {"mid_min": mid, "low_min": lo, "high_min": hi, "mean_congestion": 75.0, "zones_crossed": [], "tti": tti_info}

    step = max(1, len(coords) // 12)
    pts = coords[::step]
    if pts[-1] != coords[-1]:
        pts = pts + [coords[-1]]

    weighted_sum = 0.0
    total_w = 0.0
    zones_crossed: list[str] = []
    for i in range(len(pts) - 1):
        lon1, lat1 = pts[i]
        lon2, lat2 = pts[i + 1]
        seg_km = max(0.05, _haversine_km(lat1, lon1, lat2, lon2))
        mid_lat = 0.5 * (lat1 + lat2)
        mid_lon = 0.5 * (lon1 + lon2)
        zinfo = map_coordinate_to_zone(mid_lat, mid_lon)
        zname = zinfo["zone_name"]
        if zname not in zones_crossed:
            zones_crossed.append(zname)
        sc = _get_zone_score(zname, hour)
        weighted_sum += seg_km * sc
        total_w += seg_km

    mean_cong = weighted_sum / max(1e-6, total_w)
    tti_info = score_to_tti_range(mean_cong)
    mid_min = round(free_flow_min * tti_info["tti_mid"], 1)
    lo_min = max(1, int(round(free_flow_min * tti_info["tti_low"])))
    hi_min = max(lo_min + 1, int(round(free_flow_min * tti_info["tti_high"])))
    return {
        "mid_min": mid_min,
        "low_min": lo_min,
        "high_min": hi_min,
        "mean_congestion": round(mean_cong, 1),
        "zones_crossed": zones_crossed,
        "tti": tti_info,
    }


def _evaluate_savings_gate(main_mid: float, main_lo: float, cand_mid: float, cand_hi: float) -> tuple[bool, float, str | None]:
    savings = round(main_mid - cand_mid, 1)
    min_req = max(3.0, 0.10 * main_mid)
    if savings < min_req:
        return False, savings, None
    likely_req = max(5.0, 0.15 * main_mid)
    conf = "likely" if (savings >= likely_req and cand_hi <= main_lo + 4.0) else "possible"
    return True, savings, conf


def compute_better_route_options(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    date_str: str,
    hour: int,
    corridor_area: str | None = None,
    corridor_road: str | None = None,
) -> dict[str, Any]:
    """Compute main car route + filtered parallel corridors, departure shift, & Metro with honest savings gate."""
    zone_cache: dict[tuple[str, int], float] = {}
    road_res = fetch_road_routes(src_lat, src_lon, dst_lat, dst_lon, mode="car", alternatives=True)
    if road_res.get("status") != "ok" or not road_res.get("routes"):
        return {
            "status": road_res.get("status", "unavailable"),
            "error": road_res.get("error") or "Road routing unavailable right now.",
            "main_route": None,
            "options": [],
            "best_option_message": "Routing service is currently unavailable; congestion forecast remains active.",
        }

    raw_routes = road_res["routes"]
    main_raw = raw_routes[0]
    main_ff = float(main_raw.get("free_flow_duration_min") or main_raw["duration_min"])
    main_km = float(main_raw["distance_km"])
    main_score = score_route_with_zones(main_raw.get("geometry"), main_ff, date_str, hour, zone_cache)

    main_route_out = {
        "kind": "main_route",
        "label": "Current primary corridor",
        "distance_km": main_km,
        "free_flow_min": round(main_ff, 1),
        "duration_min": main_score["mid_min"],
        "duration_range_min": [main_score["low_min"], main_score["high_min"]],
        "mean_congestion": main_score["mean_congestion"],
        "zones_crossed": main_score["zones_crossed"],
        "geometry": main_raw.get("geometry"),
        "data_source": main_raw.get("data_source", "OSRM Driving + TTI Calibration"),
    }

    accepted_geoms = [main_raw.get("geometry", {}).get("coordinates") or []]
    candidates: list[dict[str, Any]] = []

    # 1. Inspect OSRM native alternatives
    for idx, alt_raw in enumerate(raw_routes[1:], start=1):
        alt_km = float(alt_raw["distance_km"])
        if alt_km > main_km * DETOUR_MAX_RATIO:
            continue
        alt_coords = (alt_raw.get("geometry") or {}).get("coordinates") or []
        if any(_compute_route_overlap(alt_coords, prev) >= OVERLAP_THRESHOLD for prev in accepted_geoms):
            continue
        alt_ff = float(alt_raw.get("free_flow_duration_min") or alt_raw["duration_min"])
        alt_score = score_route_with_zones(alt_raw.get("geometry"), alt_ff, date_str, hour, zone_cache)
        ok_save, save_min, conf = _evaluate_savings_gate(
            main_score["mid_min"], main_score["low_min"], alt_score["mid_min"], alt_score["high_min"]
        )
        accepted_geoms.append(alt_coords)
        if ok_save:
            candidates.append({
                "kind": "road_alternative",
                "label": f"Parallel route #{idx}",
                "distance_km": alt_km,
                "duration_min": alt_score["mid_min"],
                "duration_range_min": [alt_score["low_min"], alt_score["high_min"]],
                "savings_min": save_min,
                "saving_confidence": conf,
                "zones_crossed": alt_score["zones_crossed"],
                "geometry": alt_raw.get("geometry"),
                "note": f"~{save_min:.0f} min faster ({conf}) • {alt_km:.1f} km",
            })

    # 2. Via-waypoint parallel corridors from OSM corridor metadata when fewer than 2 road alternatives found
    if len(candidates) < 2 and corridor_area:
        c_meta = get_corridor_Endpoints(corridor_area, corridor_road)
        for v_idx, wp in enumerate((c_meta or {}).get("bypass_waypoints") or []):
            if len(candidates) >= 2:
                break
            via_r = _fetch_via_waypoint_osrm(src_lat, src_lon, float(wp[0]), float(wp[1]), dst_lat, dst_lon)
            if not via_r or via_r["distance_km"] > main_km * DETOUR_MAX_RATIO:
                continue
            v_coords = (via_r.get("geometry") or {}).get("coordinates") or []
            if any(_compute_route_overlap(v_coords, prev) >= OVERLAP_THRESHOLD for prev in accepted_geoms):
                continue
            v_score = score_route_with_zones(via_r.get("geometry"), via_r["free_flow_duration_min"], date_str, hour, zone_cache)
            ok_save, save_min, conf = _evaluate_savings_gate(
                main_score["mid_min"], main_score["low_min"], v_score["mid_min"], v_score["high_min"]
            )
            accepted_geoms.append(v_coords)
            if ok_save:
                candidates.append({
                    "kind": "road_via_corridor",
                    "label": f"Bypass via {via_r['summary']}",
                    "distance_km": via_r["distance_km"],
                    "duration_min": v_score["mid_min"],
                    "duration_range_min": [v_score["low_min"], v_score["high_min"]],
                    "savings_min": save_min,
                    "saving_confidence": conf,
                    "zones_crossed": v_score["zones_crossed"],
                    "geometry": via_r.get("geometry"),
                    "note": f"~{save_min:.0f} min faster ({conf}) • {via_r['distance_km']:.1f} km",
                })

    # 3. Alternate departure time (-40 min / earlier hour OR +60 min)
    try:
        dep_dt = datetime.fromisoformat(f"{date_str}T{hour:02d}:00:00").replace(tzinfo=IST_TZ)
    except ValueError:
        dep_dt = datetime.now(IST_TZ).replace(hour=hour, minute=0, second=0, microsecond=0)
    shift_options = [dep_dt - timedelta(minutes=40), dep_dt + timedelta(minutes=60)]
    best_shift = None
    for s_dt in shift_options:
        s_score = score_route_with_zones(main_raw.get("geometry"), main_ff, s_dt.date().isoformat(), s_dt.hour, zone_cache)
        ok_save, save_min, conf = _evaluate_savings_gate(
            main_score["mid_min"], main_score["low_min"], s_score["mid_min"], s_score["high_min"]
        )
        if ok_save and (best_shift is None or save_min > best_shift["savings_min"]):
            hr_txt = format_hour_12h(s_dt.hour).replace(":00 ", f":{s_dt.minute:02d} ")
            best_shift = {
                "kind": "departure_shift",
                "label": f"Leave at {hr_txt}",
                "distance_km": main_km,
                "duration_min": s_score["mid_min"],
                "duration_range_min": [s_score["low_min"], s_score["high_min"]],
                "savings_min": save_min,
                "saving_confidence": conf,
                "note": f"Same route • ~{save_min:.0f} min faster ({conf}) if departing {hr_txt}",
            }
    if best_shift:
        candidates.append(best_shift)

    # 4. Namma Metro alternative when available & saves meaningful time or beats heavy jam
    try:
        m_res = search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, date_str=date_str, time_str=f"{hour:02d}:00")
        if m_res.get("status") == "ok" and m_res.get("journeys"):
            mj = m_res["journeys"][0]
            m_min = float(mj["duration_min"])
            ok_save, save_min, conf = _evaluate_savings_gate(main_score["mid_min"], main_score["low_min"], m_min, m_min + 4.0)
            if ok_save:
                candidates.append({
                    "kind": "metro",
                    "label": "Namma Metro",
                    "distance_km": round(float(mj.get("distance_km") or main_km), 1),
                    "duration_min": round(m_min, 1),
                    "duration_range_min": [int(round(m_min)), int(round(m_min + 4))],
                    "savings_min": save_min,
                    "saving_confidence": conf,
                    "fare_info": mj.get("fare_info"),
                    "note": f"~{save_min:.0f} min faster ({conf}) • {mj.get('fare_info') or 'BMRCL fare'}",
                })
    except Exception:
        pass

    candidates.sort(key=lambda c: (-c["savings_min"], c["duration_min"]))
    top3 = candidates[:3]
    msg = (
        f"{len(top3)} faster option(s) identified."
        if top3
        else "Your main route is already the best option at this time."
    )
    return {
        "status": "ok",
        "main_route": main_route_out,
        "options": top3,
        "best_option_message": msg,
        "tti_calibration": main_score["tti"],
    }
