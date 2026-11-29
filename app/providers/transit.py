"""Public transport routing adapter: BMRCL Namma Metro graph search (BFS/Dijkstra/A*) & BMTC bus network."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from flask import current_app

from app.ai.search_algorithms import TransportGraph, astar_search, bfs_search, dijkstra_search, haversine_km
from app.config import DATA_DIR
from app.providers.base import http_get_json


@lru_cache(maxsize=2)
def load_bmrcl_network() -> dict[str, Any] | None:
    p = DATA_DIR / "transit" / "bmrcl_metro_network.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def build_bmrcl_graph() -> tuple[TransportGraph, dict[str, Any]] | tuple[None, None]:
    net = load_bmrcl_network()
    if not net:
        return None, None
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
            if sa.get("lat") is not None and sb.get("lat") is not None:
                cost = haversine_km(float(sa["lat"]), float(sa["lon"]), float(sb["lat"]), float(sb["lon"]))
            else:
                cost = 1.0  # fallback unit hop if coordinate missing
            g.add_edge(a, b, cost=max(0.2, round(cost, 4)), line=line_name, line_colour=colour, bidirectional=True)
    return g, net


@lru_cache(maxsize=2)
def load_bmtc_network() -> dict[str, Any] | None:
    p = DATA_DIR / "transit" / "bmtc_compact.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def inspect_gtfs_availability(city_id: str) -> dict[str, Any]:
    """Check verified local transit networks (BMRCL/BMTC for Bengaluru) or configured OTP endpoint."""
    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip()
    has_metro = (city_id == "bengaluru") and (load_bmrcl_network() is not None)
    has_bmtc = (city_id == "bengaluru") and (load_bmtc_network() is not None)
    gtfs_root = Path(current_app.config.get("TRANSIT_GTFS_DIR", "Data/transit"))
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
    multi_reason = None if (avail["bus_available"] or avail["metro_available"]) else (
        f"No verified public transport network is configured for {city_id}; schedules are never fabricated."
    )
    return [
        {"mode": "bus", "label": "Public Bus (BMTC)" if city_id == "bengaluru" else "Public Bus", "category": "transit", "supported": avail["bus_available"], "reason": bus_reason},
        {"mode": "metro", "label": "Namma Metro (BMRCL)" if city_id == "bengaluru" else "Metro Rail", "category": "transit", "supported": avail["metro_available"], "reason": metro_reason},
        {"mode": "multimodal", "label": "Multimodal Public Transport", "category": "transit", "supported": avail["available"], "reason": multi_reason},
    ]


def search_bmrcl_metro_route(
    src_lat: float,
    src_lon: float,
    dst_lat: float,
    dst_lon: float,
    algorithm: str = "astar",
    max_walk_km: float = 3.5,
) -> dict[str, Any]:
    """Find a verified Namma Metro journey between nearest accessible operational stations using BFS/Dijkstra/A*."""
    g, net = build_bmrcl_graph()
    if g is None or net is None:
        return {"status": "unavailable", "journeys": [], "error": "BMRCL Namma Metro network file missing."}

    stations = net["stations"]
    valid_stations = [s for s in stations.values() if s.get("lat") is not None and s.get("lon") is not None]
    near_src = sorted(valid_stations, key=lambda s: haversine_km(src_lat, src_lon, s["lat"], s["lon"]))[:3]
    near_dst = sorted(valid_stations, key=lambda s: haversine_km(dst_lat, dst_lon, s["lat"], s["lon"]))[:3]

    if not near_src or not near_dst:
        return {"status": "unavailable", "journeys": [], "error": "No metro stations with verified coordinates."}

    best_walk_src = haversine_km(src_lat, src_lon, near_src[0]["lat"], near_src[0]["lon"])
    best_walk_dst = haversine_km(dst_lat, dst_lon, near_dst[0]["lat"], near_dst[0]["lon"])
    if best_walk_src > max_walk_km or best_walk_dst > max_walk_km:
        return {
            "status": "no_route",
            "journeys": [],
            "error": (
                f"Nearest operational metro station is {max(best_walk_src, best_walk_dst):.1f} km away "
                f"(exceeds {max_walk_km:.1f} km pedestrian access radius)."
            ),
        }

    # Evaluate candidate boarding/alighting pairs for shortest total network + walk cost
    best_pair = None
    best_res = None
    best_score = float("inf")
    for s_node in near_src:
        w_s = haversine_km(src_lat, src_lon, s_node["lat"], s_node["lon"])
        for d_node in near_dst:
            if s_node["id"] == d_node["id"]:
                continue
            w_d = haversine_km(dst_lat, dst_lon, d_node["lat"], d_node["lon"])
            if algorithm == "bfs":
                res = bfs_search(g, s_node["id"], d_node["id"])
            elif algorithm == "dijkstra":
                res = dijkstra_search(g, s_node["id"], d_node["id"])
            else:
                res = astar_search(g, s_node["id"], d_node["id"])
            if res.get("found"):
                score = float(res["total_cost"]) + 2.0 * (w_s + w_d)
                if score < best_score:
                    best_score = score
                    best_pair = (s_node, d_node, w_s, w_d)
                    best_res = res

    if not best_pair or not best_res:
        return {"status": "no_route", "journeys": [], "error": "No metro path found between nearby stations."}

    board_st, alight_st, w_src, w_dst = best_pair
    # Also compute BFS, Dijkstra, A* comparison on the exact chosen station pair for AI demonstration
    algo_cmp = {
        "bfs": bfs_search(g, board_st["id"], alight_st["id"]),
        "dijkstra": dijkstra_search(g, board_st["id"], alight_st["id"]),
        "astar": astar_search(g, board_st["id"], alight_st["id"]),
    }

    # Group edges into contiguous line segments + determine terminal direction
    lines_meta = net["lines"]
    edges = best_res.get("edges", [])
    line_segments: list[dict[str, Any]] = []
    for ed in edges:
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
                "distance_km": ed["cost"],
            })
        else:
            seg = line_segments[-1]
            seg["to_station"] = ed["to"]
            seg["stations"].append(ed["to"])
            seg["distance_km"] = round(seg["distance_km"] + ed["cost"], 2)

    interchanges = [line_segments[i]["to_station"] for i in range(len(line_segments) - 1)]
    station_coords = [
        [stations[s]["lon"], stations[s]["lat"]]
        for s in best_res["path"]
        if stations[s].get("lat") is not None
    ]
    metro_dist_km = round(sum(e["cost"] for e in edges), 2)
    walk_dist_km = round(w_src + w_dst, 2)

    # Build colour-coded map segments (schematic station-to-station alignment)
    colored_geometries = []
    for seg in line_segments:
        coords = [
            [stations[s]["lon"], stations[s]["lat"]]
            for s in seg["stations"]
            if stations[s].get("lat") is not None
        ]
        colored_geometries.append({
            "line": seg["line"],
            "colour": seg["colour"],
            "geometry": {"type": "LineString", "coordinates": coords},
        })

    legs = []
    if w_src > 0.05:
        legs.append({
            "mode": "walking",
            "from_name": "Origin",
            "to_name": f"{board_st['name']} Metro",
            "distance_km": round(w_src, 2),
            "duration_min": None,
            "summary": f"Walk {round(w_src, 2)} km to {board_st['name']} station",
        })
    for seg in line_segments:
        legs.append({
            "mode": "metro",
            "line": seg["line"],
            "colour": seg["colour"],
            "direction": seg["direction_towards"],
            "from_name": seg["from_station"],
            "to_name": seg["to_station"],
            "stations_count": len(seg["stations"]) - 1,
            "stations": seg["stations"],
            "distance_km": round(seg["distance_km"], 2),
            "duration_min": None,
            "summary": f"{seg['line']} Line toward {seg['direction_towards']} ({len(seg['stations']) - 1} stops)",
        })
    if w_dst > 0.05:
        legs.append({
            "mode": "walking",
            "from_name": f"{alight_st['name']} Metro",
            "to_name": "Destination",
            "distance_km": round(w_dst, 2),
            "duration_min": None,
            "summary": f"Walk {round(w_dst, 2)} km from {alight_st['name']} station",
        })

    journey = {
        "route_index": 0,
        "mode": "metro",
        "boarding_station": board_st["name"],
        "alighting_station": alight_st["name"],
        "distance_km": round(metro_dist_km + walk_dist_km, 2),
        "metro_distance_km": metro_dist_km,
        "walk_distance_km": walk_dist_km,
        "duration_min": None,  # Never fabricate train schedules/wait times without live GTFS!
        "hops": best_res["hops"],
        "transfers": len(interchanges),
        "interchanges": interchanges,
        "line_segments": line_segments,
        "colored_geometries": colored_geometries,
        "geometry": {"type": "LineString", "coordinates": station_coords},
        "legs": legs,
        "fare_info": "Official fare table requires live BMRCL tariff feed",
        "estimate_type": "verified_network_graph_search (schematic station alignment; timetable not fabricated)",
        "data_source": "BMRCL Operational Network (Purple, Green, Yellow, Pink Phase 1)",
        "search_diagnostics": {
            "selected_algorithm": best_res["algorithm"],
            "expanded_nodes": best_res["expanded_nodes"],
            "execution_ms": best_res["execution_ms"],
            "comparison": {
                k: {
                    "hops": v.get("hops"),
                    "total_cost_km": v.get("total_cost"),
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
    """Search verified BMTC stop sequences for direct or 1-transfer bus routes without fabricating schedules."""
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
                walk_km = round(src_map[b_name] + dst_map[an], 2)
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
                    ) + walk_km, 2),
                    "duration_min": None,  # Source caveat: timetables are not claimed as exact schedules
                    "transfers": 0,
                    "geometry": {"type": "LineString", "coordinates": coords} if len(coords) >= 2 else None,
                    "legs": [{
                        "mode": "bus",
                        "route_no": rno,
                        "from_name": b_name,
                        "to_name": an,
                        "stops_count": len(seg_stops) - 1,
                        "summary": f"BMTC {rno} ({rt['full_name']}) from {b_name} to {an}",
                    }],
                    "fare_info": "BMTC fare depends on bus class (Ordinary/Vayu Vajra)",
                    "estimate_type": "verified_route_stop_sequence (exact departure/arrival times unavailable)",
                    "data_source": "Vonter/bmtc-gtfs (Namma BMTC 2.0 stop & route sequence)",
                })
                break
        if len(direct_matches) >= 5:
            break

    # If no direct bus route found, find 1-transfer BMTC connections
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
                    walk_km = round(src_map[b_name] + dst_map[a_name], 2)
                    direct_matches.append({
                        "route_index": 0,
                        "mode": "bus",
                        "route_no": f"{r1['route_no']} -> {r2['route_no']}",
                        "full_name": f"{r1['full_name']} | Transfer at {xfer} | {r2['full_name']}",
                        "boarding_stop": b_name,
                        "alighting_stop": a_name,
                        "transfer_stop": xfer,
                        "walk_distance_km": walk_km,
                        "distance_km": round(haversine_km(src_lat, src_lon, dst_lat, dst_lon) + walk_km, 2),
                        "duration_min": None,
                        "transfers": 1,
                        "legs": [
                            {"mode": "bus", "route_no": r1["route_no"], "from_name": b_name, "to_name": xfer},
                            {"mode": "bus", "route_no": r2["route_no"], "from_name": xfer, "to_name": a_name},
                        ],
                        "estimate_type": "verified_1_transfer_bus_guidance (timetables unavailable)",
                        "data_source": "Vonter/bmtc-gtfs (Namma BMTC 2.0 stop & route sequence)",
                    })
                    break
            if direct_matches:
                break

    if not direct_matches:
        return {
            "status": "no_route",
            "mode": "bus",
            "journeys": [],
            "error": "No direct or 1-transfer BMTC route connects those stops; consult official BMTC planner https://mybmtc.karnataka.gov.in/.",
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
    mode: str = "multimodal",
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

    # Bengaluru verified BMRCL Metro & BMTC Bus network
    if city_id == "bengaluru":
        if mode == "metro":
            return search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, algorithm="astar")
        if mode == "bus":
            return search_bmtc_bus_routes(src_lat, src_lon, dst_lat, dst_lon)
        if mode == "multimodal":
            m_res = search_bmrcl_metro_route(src_lat, src_lon, dst_lat, dst_lon, algorithm="astar")
            b_res = search_bmtc_bus_routes(src_lat, src_lon, dst_lat, dst_lon)
            combined = (m_res.get("journeys") or []) + (b_res.get("journeys") or [])
            return {
                "status": "ok" if combined else "no_route",
                "mode": "multimodal",
                "journeys": combined,
                "error": None if combined else "No verified metro or bus connections found nearby.",
            }

    otp_url = (current_app.config.get("TRANSIT_ROUTING_API_URL") or "").strip().rstrip("/")
    if otp_url:
        otp_mode = "TRANSIT,WALK" if mode == "multimodal" else ("BUS,WALK" if mode == "bus" else "SUBWAY,RAIL,WALK")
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
                "walk_distance_km": round(float(it.get("walkDistance") or 0.0) / 1000.0, 2),
                "transfers": int(it.get("transfers") or 0),
                "legs": it.get("legs", []),
                "estimate_type": "scheduled_gtfs_otp",
                "data_source": "OpenTripPlanner (Static GTFS)",
            })
        return {"status": "ok" if journeys else "no_route", "mode": mode, "journeys": journeys}

    return {"status": "unavailable", "mode": mode, "journeys": [], "error": f"Transit network unavailable for {city_id}."}
