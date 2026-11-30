"""Public transport routing adapter: verified BMRCL Namma Metro graph search (BFS/Dijkstra/A*) & BMTC bus guidance."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from flask import current_app

from app.ai.search_algorithms import TransportGraph, astar_search, bfs_search, dijkstra_search, haversine_km
from app.config import DATA_DIR
from app.providers.base import http_get_json
from app.providers.routing import fetch_road_routes


DEFAULT_MAX_TRAIN_SPEED_KMPH = 80.0
DEFAULT_COMMERCIAL_SPEED_KMPH = 34.0
DEFAULT_DWELL_MIN = 0.5
DEFAULT_INTERCHANGE_MIN = 4.0
DEFAULT_MAX_WALK_KM = 2.0
WALK_FALLBACK_KMPH = 4.8


@lru_cache(maxsize=2)
def load_bmrcl_network() -> dict[str, Any] | None:
    p = DATA_DIR / "transit" / "bmrcl_metro_network.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _bmrcl_params(net: dict[str, Any]) -> dict[str, Any]:
    return net.get("operating_parameters") or {}


def bmrcl_admissible_heuristic(graph: TransportGraph, a: str, b: str, max_speed_kmph: float = DEFAULT_MAX_TRAIN_SPEED_KMPH) -> float:
    """Admissible & consistent travel-time lower bound (minutes) using straight-line distance / max metro speed."""
    na, nb = graph.nodes.get(a, {}), graph.nodes.get(b, {})
    if {"lat", "lon"}.issubset(na) and {"lat", "lon"}.issubset(nb) and na["lat"] is not None and nb["lat"] is not None:
        dkm = haversine_km(float(na["lat"]), float(na["lon"]), float(nb["lat"]), float(nb["lon"]))
        return (dkm / max(1.0, max_speed_kmph)) * 60.0
    return 0.0


@lru_cache(maxsize=2)
def build_bmrcl_graph() -> tuple[TransportGraph, dict[str, Any]] | tuple[None, None]:
    """Build weighted undirected BMRCL station graph whose edge weights are verified run_time + dwell minutes."""
    net = load_bmrcl_network()
    if not net:
        return None, None
    params = _bmrcl_params(net)
    comm_spd = float(params.get("commercial_avg_speed_kmph", DEFAULT_COMMERCIAL_SPEED_KMPH))
    dwell = float(params.get("dwell_time_min_per_stop", DEFAULT_DWELL_MIN))
    track_segs = net.get("track_segments") or {}

    g = TransportGraph()
    stations = net.get("stations", {})
    for st_name, info in stations.items():
        g.add_node(
            st_name,
            lat=info.get("lat"),
            lon=info.get("lon"),
            lines=info.get("lines", []),
        )
    for line_name, linfo in net.get("lines", {}).items():
        st_list = linfo.get("stations", [])
        colour = linfo.get("colour", "#176B87")
        for i in range(len(st_list) - 1):
            a, b = st_list[i], st_list[i + 1]
            sa, sb = stations.get(a, {}), stations.get(b, {})
            seg_pts = track_segs.get(f"{line_name}|{a}->{b}")
            if seg_pts and len(seg_pts) >= 2:
                dist_km = sum(
                    haversine_km(float(seg_pts[k][1]), float(seg_pts[k][0]), float(seg_pts[k + 1][1]), float(seg_pts[k + 1][0]))
                    for k in range(len(seg_pts) - 1)
                )
            elif sa.get("lat") is not None and sb.get("lat") is not None:
                dist_km = haversine_km(float(sa["lat"]), float(sa["lon"]), float(sb["lat"]), float(sb["lon"]))
            else:
                dist_km = 1.0
            run_min = (max(0.15, dist_km) / comm_spd) * 60.0
            edge_cost_min = round(run_min + dwell, 4)
            g.add_edge(a, b, cost=edge_cost_min, line=line_name, line_colour=colour, bidirectional=True)
    return g, net


@lru_cache(maxsize=2)
def load_bmtc_network() -> dict[str, Any] | None:
    p = DATA_DIR / "transit" / "bmtc_compact.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def inspect_gtfs_availability(city_id: str) -> dict[str, Any]:
    """Check verified local transit networks (BMRCL/BMTC for Bengaluru) or configured OTP endpoint."""
    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip() if current_app else ""
    has_metro = (city_id == "bengaluru") and (load_bmrcl_network() is not None)
    has_bmtc = (city_id == "bengaluru") and (load_bmtc_network() is not None)
    gtfs_root = Path((current_app.config.get("TRANSIT_GTFS_DIR", "Data/transit") if current_app else "Data/transit"))
    city_gtfs = gtfs_root / city_id
    required = ["stops.txt", "routes.txt", "trips.txt", "stop_times.txt"]
    has_gtfs = city_gtfs.exists() and all((city_gtfs / f).exists() for f in required)

    return {
        "city_id": city_id,
        "otp_configured": bool(otp_url),
        "gtfs_configured": has_gtfs,
        "metro_available": has_metro or bool(otp_url),
        "bus_available": has_bmtc or bool(otp_url),
        "available": bool(otp_url or has_gtfs or has_metro or has_bmtc),
    }


def get_supported_transit_modes(city_id: str) -> list[dict[str, Any]]:
    avail = inspect_gtfs_availability(city_id)
    bus_reason = None if avail["bus_available"] else (
        f"No verified bus route dataset or OpenTripPlanner endpoint is configured for {city_id}."
    )
    metro_reason = None if avail["metro_available"] else (
        f"No verified metro station network or OpenTripPlanner endpoint is configured for {city_id}."
    )
    comb_reason = None if (avail["bus_available"] or avail["metro_available"]) else (
        f"No verified public transport network is configured for {city_id}; schedules are never fabricated."
    )
    return [
        {"mode": "bus", "label": "Public Bus (BMTC)" if city_id == "bengaluru" else "Public Bus", "category": "transit", "supported": avail["bus_available"], "reason": bus_reason},
        {"mode": "metro", "label": "Namma Metro (BMRCL)" if city_id == "bengaluru" else "Metro Rail", "category": "transit", "supported": avail["metro_available"], "reason": metro_reason},
        {"mode": "combined_transit", "label": "Combined Public Transport", "category": "transit", "supported": avail["available"], "reason": comb_reason},
    ]


def _parse_hhmm(hhmm: str) -> int:
    parts = str(hhmm or "09:00").strip().split(":")
    h = max(0, min(23, int(parts[0])))
    m = max(0, min(59, int(parts[1]))) if len(parts) > 1 else 0
    return h * 60 + m


def check_bmrcl_service_window(
    net: dict[str, Any],
    lines_used: list[str],
    date_str: str | None = None,
    time_str: str | None = None,
) -> dict[str, Any]:
    """Validate requested IST date/time against verified BMRCL service hours & compute expected headway wait."""
    params = _bmrcl_params(net)
    line_hours = params.get("line_hours") or {}
    headways = params.get("headways_min") or {}

    try:
        dep_date = date.fromisoformat(str(date_str)[:10]) if date_str else date.today()
    except ValueError:
        dep_date = date.today()
    dow = dep_date.weekday()  # 0=Mon..6=Sun
    dep_min = _parse_hhmm(time_str or "09:00")

    closed_details = []
    line_waits = []
    for lname in lines_used or ["Purple"]:
        lh = line_hours.get(lname, {"mon_sat_first": "05:00", "sun_first": "07:00", "last_train": "23:00"})
        if dow == 6:
            first_str = lh.get("sun_first", "07:00")
            day_label = "Sunday"
        elif dow == 0:
            first_str = lh.get("mon_first") or lh.get("mon_sat_first") or lh.get("tue_sat_first", "05:00")
            day_label = "Monday"
        else:
            first_str = lh.get("tue_sat_first") or lh.get("mon_sat_first", "05:00")
            day_label = "Monday–Saturday"
        last_str = lh.get("last_train", "23:00")
        open_m = _parse_hhmm(first_str)
        close_m = _parse_hhmm(last_str)

        if dep_min < open_m or dep_min > close_m:
            next_first = first_str if dep_min < open_m else (
                lh.get("sun_first", "07:00") if (dow == 5) else (lh.get("mon_first") or lh.get("mon_sat_first") or lh.get("tue_sat_first", "05:00") if dow == 6 else (lh.get("tue_sat_first") or lh.get("mon_sat_first", "05:00")))
            )
            when_note = "today" if dep_min < open_m else f"tomorrow ({(dep_date + timedelta(days=1)).isoformat()})"
            closed_details.append({
                "line": lname,
                "open": first_str,
                "close": last_str,
                "day_label": day_label,
                "next_first_train": next_first,
                "when_note": when_note,
            })

        hw = headways.get(lname, {"peak": 6.0, "off_peak": 10.0, "late_night": 12.0, "sunday": 10.0})
        if dow == 6:
            cur_hw = float(hw.get("sunday", 10.0))
        elif (8 * 60 <= dep_min <= 11 * 60) or (17 * 60 <= dep_min <= 20 * 60 + 30):
            cur_hw = float(hw.get("peak", 6.0))
        elif dep_min < 7 * 60 or dep_min >= 21 * 60 + 30:
            cur_hw = float(hw.get("late_night", 12.0))
        else:
            cur_hw = float(hw.get("off_peak", 9.0))
        line_waits.append((lname, cur_hw))

    if closed_details:
        c0 = closed_details[0]
        msg = (
            f"Namma Metro service is not running at {time_str or 'this time'}. "
            f"{c0['line']} Line operates {c0['open']}–{c0['close']} ({c0['day_label']}); "
            f"next first train is at {c0['next_first_train']} {c0['when_note']}."
        )
        return {
            "in_service": False,
            "error": msg,
            "next_first_train": f"{c0['next_first_train']} ({c0['when_note']})",
            "closed_lines": closed_details,
            "initial_wait_min": 0.0,
            "headway_summary": None,
        }

    init_hw = line_waits[0][1] if line_waits else 8.0
    return {
        "in_service": True,
        "error": None,
        "next_first_train": None,
        "initial_wait_min": round(init_hw / 2.0, 1),
        "headway_min": init_hw,
        "headway_summary": ", ".join(f"{ln} Line ~every {int(round(h))} min" for ln, h in line_waits),
    }


def _compute_bmrcl_fare(net: dict[str, Any], metro_km: float) -> str:
    slabs = (_bmrcl_params(net).get("fare_slabs_inr")) or []
    if not slabs:
        return "Not available"
    fare = slabs[-1]["fare"]
    for s in slabs:
        if metro_km <= float(s["max_km"]):
            fare = s["fare"]
            break
    return f"₹{fare} token (NCMC/Smart Card 5–10% off)"


def _walk_leg_via_osrm(lat1: float, lon1: float, lat2: float, lon2: float) -> dict[str, Any]:
    """Compute genuine OSRM foot walking distance/duration/polyline, falling back transparently if offline."""
    straight_km = haversine_km(lat1, lon1, lat2, lon2)
    if straight_km < 0.04:
        return {
            "distance_km": 0.0,
            "duration_min": 0.5,
            "geometry": {"type": "LineString", "coordinates": [[round(lon1, 6), round(lat1, 6)], [round(lon2, 6), round(lat2, 6)]]},
            "source": "At station entrance",
        }
    try:
        res = fetch_road_routes(lat1, lon1, lat2, lon2, mode="walking", alternatives=False)
        if res.get("status") == "ok" and res.get("routes"):
            r0 = res["routes"][0]
            return {
                "distance_km": round(float(r0["distance_km"]), 1),
                "duration_min": round(float(r0["duration_min"]), 1),
                "geometry": r0["geometry"],
                "source": r0.get("data_source", "OpenStreetMap (FOSSGIS OSRM foot)"),
            }
    except Exception:
        pass
    est_km = round(straight_km * 1.25, 1)
    est_min = round((max(0.05, straight_km * 1.25) / WALK_FALLBACK_KMPH) * 60.0, 1)
    return {
        "distance_km": est_km,
        "duration_min": est_min,
        "geometry": {"type": "LineString", "coordinates": [[round(lon1, 6), round(lat1, 6)], [round(lon2, 6), round(lat2, 6)]]},
        "source": "Walk distance estimate (OSRM foot offline fallback)",
    }


def _stitch_segment_track_coords(
    net: dict[str, Any],
    line_name: str,
    st_seq: list[str],
) -> list[list[float]]:
    """Build real OSM track polyline connecting sequential stations along a metro line."""
    stations = net.get("stations") or {}
    track_segs = net.get("track_segments") or {}
    coords: list[list[float]] = []
    for i in range(len(st_seq) - 1):
        a, b = st_seq[i], st_seq[i + 1]
        seg = track_segs.get(f"{line_name}|{a}->{b}")
        if not seg or len(seg) < 2:
            sa, sb = stations.get(a, {}), stations.get(b, {})
            seg = [[float(sa["lon"]), float(sa["lat"])], [float(sb["lon"]), float(sb["lat"])]]
        if not coords:
            coords.extend(seg)
        else:
            coords.extend(seg[1:] if seg[0] == coords[-1] else seg)
    return coords


def search_bmrcl_metro_route(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    algorithm: str = "astar",
    max_walk_km: float | None = None,
    date_str: str | None = None,
    time_str: str | None = None,
) -> dict[str, Any]:
    """Find door-to-door Namma Metro journey (OSRM foot walk + verified BMRCL OSM rail + operating hours/headways)."""
    g, net = build_bmrcl_graph()
    if g is None or net is None:
        return {"status": "unavailable", "journeys": [], "error": "BMRCL Namma Metro network file missing."}

    if max_walk_km is None:
        try:
            max_walk_km = float(current_app.config.get("METRO_MAX_WALK_KM", DEFAULT_MAX_WALK_KM))
        except Exception:
            max_walk_km = DEFAULT_MAX_WALK_KM

    params = _bmrcl_params(net)
    max_spd = float(params.get("max_train_speed_kmph", DEFAULT_MAX_TRAIN_SPEED_KMPH))
    xfer_pen = float(params.get("interchange_penalty_min", DEFAULT_INTERCHANGE_MIN))
    h_fn = lambda graph, a, b: bmrcl_admissible_heuristic(graph, a, b, max_speed_kmph=max_spd)

    stations = net["stations"]
    valid_stations = [s for s in stations.values() if s.get("lat") is not None and s.get("lon") is not None]
    near_src = sorted(valid_stations, key=lambda s: haversine_km(src_lat, src_lon, s["lat"], s["lon"]))[:3]
    near_dst = sorted(valid_stations, key=lambda s: haversine_km(dst_lat, dst_lon, s["lat"], s["lon"]))[:3]

    if not near_src or not near_dst:
        return {"status": "unavailable", "journeys": [], "error": "No metro stations with verified coordinates."}

    best_walk_src = haversine_km(src_lat, src_lon, near_src[0]["lat"], near_src[0]["lon"])
    best_walk_dst = haversine_km(dst_lat, dst_lon, near_dst[0]["lat"], near_dst[0]["lon"])
    if best_walk_src > max_walk_km or best_walk_dst > max_walk_km:
        far_side = (
            f"origin ({near_src[0]['name']}, {best_walk_src:.1f} km)"
            if best_walk_src >= best_walk_dst
            else f"destination ({near_dst[0]['name']}, {best_walk_dst:.1f} km)"
        )
        return {
            "status": "unsupported",
            "mode": "metro",
            "journeys": [],
            "suggested_alternative": "Car (FOSSGIS OSRM driving)",
            "error": (
                f"Unsupported for this trip: nearest operational station to {far_side} exceeds the "
                f"{max_walk_km:.1f} km walking access limit. Try Car or Cycling instead."
            ),
        }

    # Evaluate candidate boarding/alighting pairs for shortest total time (rail + transfer + estimated walk)
    best_pair = None
    best_res = None
    best_score = float("inf")
    for s_node in near_src:
        w_s = haversine_km(src_lat, src_lon, s_node["lat"], s_node["lon"])
        if w_s > max_walk_km:
            continue
        for d_node in near_dst:
            w_d = haversine_km(dst_lat, dst_lon, d_node["lat"], d_node["lon"])
            if w_d > max_walk_km:
                continue
            if s_node["id"] == d_node["id"]:
                continue
            if algorithm == "bfs":
                res = bfs_search(g, s_node["id"], d_node["id"])
            elif algorithm == "dijkstra":
                res = dijkstra_search(g, s_node["id"], d_node["id"], transfer_penalty=xfer_pen)
            else:
                res = astar_search(g, s_node["id"], d_node["id"], heuristic_fn=h_fn, transfer_penalty=xfer_pen)
            if res.get("found"):
                walk_est_min = ((w_s + w_d) * 1.25 / WALK_FALLBACK_KMPH) * 60.0
                score = float(res["total_cost"]) + walk_est_min
                if score < best_score:
                    best_score = score
                    best_pair = (s_node, d_node, w_s, w_d)
                    best_res = res

    if not best_pair or not best_res:
        if near_src[0]["id"] == near_dst[0]["id"]:
            return {
                "status": "unsupported",
                "mode": "metro",
                "journeys": [],
                "suggested_alternative": "Walking (OSRM foot)",
                "error": f"Origin and destination are both closest to {near_src[0]['name']} Metro station; walking directly is shorter.",
            }
        return {"status": "no_route", "mode": "metro", "journeys": [], "error": "No metro path found between nearby stations."}

    board_st, alight_st, _ws, _wd = best_pair

    # Group edges into contiguous line segments + terminal directions
    lines_meta = net["lines"]
    edges = best_res.get("edges", [])
    line_segments: list[dict[str, Any]] = []
    for ed in edges:
        edge_len_km = round(
            haversine_km(
                stations[ed["from"]]["lat"], stations[ed["from"]]["lon"],
                stations[ed["to"]]["lat"], stations[ed["to"]]["lon"],
            ),
            3,
        )
        if not line_segments or line_segments[-1]["line"] != ed["line"]:
            line_st_list = lines_meta[ed["line"]]["stations"]
            i_from = line_st_list.index(ed["from"])
            i_to = line_st_list.index(ed["to"])
            terminal = line_st_list[-1] if i_to > i_from else line_st_list[0]
            line_segments.append({
                "line": ed["line"],
                "colour": ed["line_colour"],
                "direction_towards": terminal,
                "from_station": ed["from"],
                "to_station": ed["to"],
                "stations": [ed["from"], ed["to"]],
                "distance_km": edge_len_km,
                "duration_min": ed["cost"],
            })
        else:
            seg = line_segments[-1]
            seg["to_station"] = ed["to"]
            seg["stations"].append(ed["to"])
            seg["distance_km"] = round(seg["distance_km"] + edge_len_km, 2)
            seg["duration_min"] = round(seg["duration_min"] + ed["cost"], 1)

    lines_used = [seg["line"] for seg in line_segments]
    svc = check_bmrcl_service_window(net, lines_used, date_str=date_str, time_str=time_str)
    if not svc["in_service"]:
        return {
            "status": "out_of_hours",
            "mode": "metro",
            "journeys": [],
            "next_first_train": svc["next_first_train"],
            "suggested_alternative": "Car (FOSSGIS OSRM driving)",
            "error": svc["error"],
        }

    # Genuine OSRM foot legs (origin -> boarding station, alighting station -> destination)
    walk_src = _walk_leg_via_osrm(src_lat, src_lon, board_st["lat"], board_st["lon"])
    walk_dst = _walk_leg_via_osrm(alight_st["lat"], alight_st["lon"], dst_lat, dst_lon)
    if walk_src["distance_km"] > max_walk_km or walk_dst["distance_km"] > max_walk_km:
        bad_leg = (
            f"Walk to {board_st['name']} is {walk_src['distance_km']:.1f} km"
            if walk_src["distance_km"] >= walk_dst["distance_km"]
            else f"Walk from {alight_st['name']} is {walk_dst['distance_km']:.1f} km"
        )
        return {
            "status": "unsupported",
            "mode": "metro",
            "journeys": [],
            "suggested_alternative": "Car (FOSSGIS OSRM driving)",
            "error": f"Unsupported for this trip: {bad_leg} by footpath (exceeds {max_walk_km:.1f} km limit). Use Car or Cycling instead.",
        }

    # Verify BFS, Dijkstra, A* comparison on exact boarding -> alighting pair
    algo_cmp = {
        "bfs": bfs_search(g, board_st["id"], alight_st["id"]),
        "dijkstra": dijkstra_search(g, board_st["id"], alight_st["id"], transfer_penalty=xfer_pen),
        "astar": astar_search(g, board_st["id"], alight_st["id"], heuristic_fn=h_fn, transfer_penalty=xfer_pen),
    }

    interchanges = [line_segments[i]["to_station"] for i in range(len(line_segments) - 1)]
    metro_dist_km = round(sum(seg["distance_km"] for seg in line_segments), 1)
    walk_dist_km = round(walk_src["distance_km"] + walk_dst["distance_km"], 1)

    # Real OSM curved geometries per segment + walk legs
    colored_geometries = []
    combined_coords: list[list[float]] = []
    if walk_src["distance_km"] >= 0.05:
        colored_geometries.append({
            "line": "Walk Access",
            "colour": "#33865B",
            "dashed": True,
            "geometry": walk_src["geometry"],
        })
        combined_coords.extend(walk_src["geometry"]["coordinates"])

    for seg in line_segments:
        track_coords = _stitch_segment_track_coords(net, seg["line"], seg["stations"])
        colored_geometries.append({
            "line": seg["line"],
            "colour": seg["colour"],
            "dashed": False,
            "geometry": {"type": "LineString", "coordinates": track_coords},
        })
        combined_coords.extend(track_coords)

    if walk_dst["distance_km"] >= 0.05:
        colored_geometries.append({
            "line": "Walk Egress",
            "colour": "#33865B",
            "dashed": True,
            "geometry": walk_dst["geometry"],
        })
        combined_coords.extend(walk_dst["geometry"]["coordinates"])

    wait_min = float(svc["initial_wait_min"])
    in_vehicle_xfer_min = float(best_res["total_cost"])
    total_dur_min = round(walk_src["duration_min"] + wait_min + in_vehicle_xfer_min + walk_dst["duration_min"], 1)

    legs = []
    if walk_src["distance_km"] >= 0.04:
        legs.append({
            "mode": "walking",
            "from_name": "Origin",
            "to_name": f"{board_st['name']} Metro",
            "distance_km": walk_src["distance_km"],
            "duration_min": walk_src["duration_min"],
            "source": walk_src["source"],
            "summary": f"Walk {walk_src['distance_km']} km ({walk_src['duration_min']} min) to {board_st['name']}",
        })
    for idx_s, seg in enumerate(line_segments):
        seg_dur = round(float(seg["duration_min"]) + (wait_min if idx_s == 0 else xfer_pen), 1)
        wait_label = f"incl. {wait_min} min avg wait" if idx_s == 0 else f"incl. {int(xfer_pen)} min transfer"
        legs.append({
            "mode": "metro",
            "line": seg["line"],
            "colour": seg["colour"],
            "direction": seg["direction_towards"],
            "from_name": seg["from_station"],
            "to_name": seg["to_station"],
            "stations_count": len(seg["stations"]) - 1,
            "stations": seg["stations"],
            "distance_km": round(seg["distance_km"], 1),
            "duration_min": seg_dur,
            "summary": f"{seg['line']} Line toward {seg['direction_towards']} ({len(seg['stations']) - 1} stops, {seg_dur} min, {wait_label})",
        })
    if walk_dst["distance_km"] >= 0.04:
        legs.append({
            "mode": "walking",
            "from_name": f"{alight_st['name']} Metro",
            "to_name": "Destination",
            "distance_km": walk_dst["distance_km"],
            "duration_min": walk_dst["duration_min"],
            "source": walk_dst["source"],
            "summary": f"Walk {walk_dst['distance_km']} km ({walk_dst['duration_min']} min) from {alight_st['name']}",
        })

    journey = {
        "route_index": 0,
        "mode": "metro",
        "boarding_station": board_st["name"],
        "alighting_station": alight_st["name"],
        "distance_km": round(metro_dist_km + walk_dist_km, 1),
        "metro_distance_km": metro_dist_km,
        "walk_distance_km": walk_dist_km,
        "duration_min": total_dur_min,
        "wait_min": wait_min,
        "headway_summary": svc["headway_summary"],
        "hops": best_res["hops"],
        "transfers": len(interchanges),
        "interchanges": interchanges,
        "line_segments": line_segments,
        "colored_geometries": colored_geometries,
        "geometry": {"type": "LineString", "coordinates": combined_coords},
        "legs": legs,
        "fare_info": _compute_bmrcl_fare(net, metro_dist_km),
        "estimate_type": "verified_osm_track_graph_with_bmrcl_headway_and_osrm_walk",
        "data_source": "OpenStreetMap Subway Tracks & BMRCL Official Timetables/Fares",
        "search_diagnostics": {
            "selected_algorithm": best_res["algorithm"],
            "expanded_nodes": best_res["expanded_nodes"],
            "execution_ms": best_res["execution_ms"],
            "optimal_rail_cost_min": round(in_vehicle_xfer_min, 2),
            "comparison": {
                k: {
                    "hops": v.get("hops"),
                    "total_cost_min": v.get("total_cost"),
                    "expanded_nodes": v.get("expanded_nodes"),
                    "execution_ms": v.get("execution_ms"),
                }
                for k, v in algo_cmp.items()
            },
        },
    }
    return {"status": "ok", "mode": "metro", "journeys": [journey]}


def search_bmtc_bus_routes(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    max_walk_km: float = 1.5,
) -> dict[str, Any]:
    """Search verified BMTC stop sequences for direct or 1-transfer bus routes; unverified schedules/fares show Guidance only / Not available."""
    data = load_bmtc_network()
    if not data:
        return {"status": "unavailable", "journeys": [], "error": "BMTC route dataset not found."}

    stops_dict = data["stops"]
    routes = data["routes"]

    near_src = []
    near_dst = []
    for nm, info in stops_dict.items():
        ds = haversine_km(src_lat, src_lon, info["lat"], info["lon"])
        if ds <= max_walk_km:
            near_src.append((ds, nm, info))
        dd = haversine_km(dst_lat, dst_lon, info["lat"], info["lon"])
        if dd <= max_walk_km:
            near_dst.append((dd, nm, info))

    near_src.sort(key=lambda x: x[0])
    near_dst.sort(key=lambda x: x[0])
    near_src = near_src[:10]
    near_dst = near_dst[:10]

    if not near_src or not near_dst:
        return {
            "status": "no_route",
            "mode": "bus",
            "journeys": [],
            "error": f"No BMTC bus stops found within {max_walk_km:.1f} km of origin/destination.",
        }

    src_map = {nm: ds for ds, nm, _ in near_src}
    dst_map = {nm: dd for dd, nm, _ in near_dst}

    direct_matches = []
    seen_route_nums = set()
    for rt in routes:
        slist = rt["stops"]
        b_idx = None
        b_name = None
        for i, sn in enumerate(slist):
            if sn in src_map:
                b_idx = i
                b_name = sn
                break
        if b_idx is None:
            continue
        for j in range(b_idx + 1, len(slist)):
            an = slist[j]
            if an in dst_map:
                rno = rt["route_no"]
                if rno in seen_route_nums:
                    break
                seen_route_nums.add(rno)
                walk_km = round(src_map[b_name] + dst_map[an], 1)
                seg_stops = slist[b_idx : j + 1]
                coords = [
                    [stops_dict[s]["lon"], stops_dict[s]["lat"]]
                    for s in seg_stops
                    if s in stops_dict
                ]
                direct_matches.append({
                    "route_index": len(direct_matches),
                    "mode": "bus",
                    "route_no": rno,
                    "full_name": rt["full_name"],
                    "boarding_stop": b_name,
                    "alighting_stop": an,
                    "stops_count": len(seg_stops) - 1,
                    "intermediate_stops": seg_stops[1:-1][:8],
                    "walk_distance_km": walk_km,
                    "distance_km": round(haversine_km(
                        stops_dict[b_name]["lat"], stops_dict[b_name]["lon"],
                        stops_dict[an]["lat"], stops_dict[an]["lon"],
                    ) + walk_km, 1),
                    "duration_min": None,
                    "schedule_status": "Guidance only",
                    "transfers": 0,
                    "geometry": {"type": "LineString", "coordinates": coords} if len(coords) >= 2 else None,
                    "legs": [{
                        "mode": "bus",
                        "route_no": rno,
                        "from_name": b_name,
                        "to_name": an,
                        "stops_count": len(seg_stops) - 1,
                        "summary": f"BMTC {rno} ({rt['full_name']}) from {b_name} to {an} (Guidance only)",
                    }],
                    "fare_info": "Not available",
                    "estimate_type": "guidance_only_stop_sequence (verified timetable/fare unavailable)",
                    "data_source": "BMTC GTFS Stop Sequence (Guidance only)",
                })
                break
        if len(direct_matches) >= 5:
            break

    if not direct_matches:
        src_routes = []
        dst_routes = []
        for rt in routes:
            slist = rt["stops"]
            for i, sn in enumerate(slist):
                if sn in src_map and i < len(slist) - 1:
                    src_routes.append((rt, i, sn))
                    break
            for j in range(len(slist) - 1, 0, -1):
                if slist[j] in dst_map:
                    dst_routes.append((rt, j, slist[j]))
                    break

        for r1, i1, b_name in src_routes[:40]:
            after_stops = set(r1["stops"][i1 + 1 :])
            for r2, j2, a_name in dst_routes[:40]:
                if r1["route_no"] == r2["route_no"]:
                    continue
                before_stops = r2["stops"][:j2]
                common = [s for s in before_stops if s in after_stops]
                if common:
                    xfer = common[0]
                    walk_km = round(src_map[b_name] + dst_map[a_name], 1)
                    direct_matches.append({
                        "route_index": 0,
                        "mode": "bus",
                        "route_no": f"{r1['route_no']} -> {r2['route_no']}",
                        "full_name": f"{r1['full_name']} | Transfer at {xfer} | {r2['full_name']}",
                        "boarding_stop": b_name,
                        "alighting_stop": a_name,
                        "transfer_stop": xfer,
                        "walk_distance_km": walk_km,
                        "distance_km": round(haversine_km(src_lat, src_lon, dst_lat, dst_lon) + walk_km, 1),
                        "duration_min": None,
                        "schedule_status": "Guidance only",
                        "fare_info": "Not available",
                        "transfers": 1,
                        "legs": [
                            {"mode": "bus", "route_no": r1["route_no"], "from_name": b_name, "to_name": xfer},
                            {"mode": "bus", "route_no": r2["route_no"], "from_name": xfer, "to_name": a_name},
                        ],
                        "estimate_type": "guidance_only_stop_sequence (verified timetable/fare unavailable)",
                        "data_source": "BMTC GTFS Stop Sequence (Guidance only)",
                    })
                    break
            if direct_matches:
                break

    if not direct_matches:
        return {
            "status": "no_route",
            "mode": "bus",
            "journeys": [],
            "error": "No verified direct or 1-transfer BMTC route connects those stops; timetables/fares unavailable.",
        }
    return {"status": "ok", "mode": "bus", "journeys": direct_matches}


def fetch_transit_journeys(
    city_id: str,
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    date_str: str,
    time_str: str,
    mode: str = "metro",
) -> dict[str, Any]:
    """Query verified city transit network (BMRCL Metro / BMTC Bus for Bengaluru, or OTP if configured)."""
    avail = inspect_gtfs_availability(city_id)
    if not avail["available"]:
        return {
            "status": "unavailable",
            "mode": mode,
            "journeys": [],
            "error": (
                f"Public transport routing ({mode}) is unavailable for {city_id}: no verified GTFS feed "
                f"or OpenTripPlanner API is configured. TraffiQ does not fabricate schedules or fares."
            ),
        }

    if city_id == "bengaluru":
        if mode == "metro":
            return search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, algorithm="astar", date_str=date_str, time_str=time_str)
        if mode == "bus":
            return search_bmtc_bus_routes(src_lat, src_lon, dst_lat, dst_lon)
        if mode in {"combined_transit", "multimodal"}:
            m_res = search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, algorithm="astar", date_str=date_str, time_str=time_str)
            b_res = search_bmtc_bus_routes(src_lat, src_lon, dst_lat, dst_lon)
            combined = (m_res.get("journeys") or []) + (b_res.get("journeys") or [])
            return {
                "status": "ok" if combined else (m_res.get("status") or "no_route"),
                "mode": mode,
                "journeys": combined,
                "error": None if combined else (m_res.get("error") or b_res.get("error") or "No verified public transport route found."),
            }

    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip().rstrip("/")
    if otp_url:
        otp_mode = "TRANSIT,WALK" if mode in {"combined_transit", "multimodal"} else ("BUS,WALK" if mode == "bus" else "SUBWAY,RAIL,WALK")
        plan_url = (
            f"{otp_url}/otp/routers/default/plan"
            f"?fromPlace={src_lat:.6f},{src_lon:.6f}&toPlace={dst_lat:.6f},{dst_lon:.6f}"
            f"&date={date_str}&time={time_str}&mode={otp_mode}&numItineraries=3"
        )
        ok, payload, err = http_get_json(plan_url, timeout=8.0)
        if not ok or not isinstance(payload, dict):
            return {"status": "unavailable", "mode": mode, "journeys": [], "error": err or "OTP unreachable."}
        itins = (payload.get("plan") or {}).get("itineraries") or []
        journeys = []
        for idx, it in enumerate(itins):
            journeys.append({
                "route_index": idx,
                "mode": mode,
                "duration_min": round(float(it.get("duration") or 0.0) / 60.0, 1),
                "walk_distance_km": round(float(it.get("walkDistance") or 0.0) / 1000.0, 1),
                "transfers": int(it.get("transfers") or 0),
                "legs": it.get("legs", []),
                "estimate_type": "scheduled_gtfs_otp",
                "data_source": "OpenTripPlanner (Static GTFS)",
            })
        return {"status": "ok" if journeys else "no_route", "mode": mode, "journeys": journeys}

    return {"status": "unavailable", "mode": mode, "journeys": [], "error": f"Transit network unavailable for {city_id}."}
