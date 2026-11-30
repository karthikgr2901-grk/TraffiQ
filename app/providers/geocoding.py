"""Swappable geocoding & Bengaluru autocomplete provider (Local Gazetteer + Photon Komoot / Google Geocoding)."""
from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

from flask import current_app

from app.config import DATA_DIR
from app.db import get_db
from app.providers.base import http_get_json
from ml.preprocessing import BENGALURU_AREA_COORDS, BENGALURU_ROAD_COORDS


IST_TZ = ZoneInfo("Asia/Kolkata")
BENGALURU_CENTER = (12.9716, 77.5946)
# Approximate municipal & commuter metro-region bounds for Bengaluru: (min_lon, min_lat, max_lon, max_lat)
BENGALURU_BBOX = (77.35, 12.75, 77.85, 13.20)
MAX_BENGALURU_CENTER_KM = 35.0
MAX_NEAREST_AREA_KM = 22.0
EXACT_MATCH_KM = 2.5
DEDUP_RADIUS_KM = 0.15  # 150 m deduplication window

_GEO_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_REV_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
GEO_CACHE_TTL_SEC = 600


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def is_within_bengaluru_bbox(lat: float, lon: float) -> bool:
    min_lon, min_lat, max_lon, max_lat = BENGALURU_BBOX
    return (min_lat <= float(lat) <= max_lat) and (min_lon <= float(lon) <= max_lon)


def _norm_place(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _nearest_supported_area_name(lat: float, lon: float) -> str | None:
    best_name = None
    best_d = 999.0
    for area, info in BENGALURU_AREA_COORDS.items():
        d = haversine_km(lat, lon, info["lat"], info["lon"])
        if d < best_d:
            best_d = d
            best_name = area
    return best_name if best_d <= MAX_NEAREST_AREA_KM else None


@lru_cache(maxsize=2)
def load_local_bengaluru_gazetteer() -> list[dict[str, Any]]:
    """Build instant local gazetteer combining verified Bengaluru areas, roads, and operational Namma Metro stations."""
    items: list[dict[str, Any]] = []

    # 1. Supported Traffic Areas
    for area, info in BENGALURU_AREA_COORDS.items():
        items.append({
            "primary_name": area,
            "secondary_label": f"Traffic Hub, Bengaluru",
            "label": f"{area}, Bengaluru",
            "area_name": area,
            "road_name": None,
            "category_type": "area",
            "lat": float(info["lat"]),
            "lon": float(info["lon"]),
            "source": "local_gazetteer",
            "location_type": "area",
            "attribution": "TraffiQ Verified Bengaluru Gazetteer",
        })

    # 2. Verified Area Corridors / Roads
    for (area, road), (rlat, rlon) in BENGALURU_ROAD_COORDS.items():
        items.append({
            "primary_name": road,
            "secondary_label": f"{area}, Bengaluru",
            "label": f"{road} — {area}, Bengaluru",
            "area_name": area,
            "road_name": road,
            "category_type": "road",
            "lat": float(rlat),
            "lon": float(rlon),
            "source": "local_gazetteer",
            "location_type": "road",
            "attribution": "TraffiQ Verified Bengaluru Gazetteer",
        })

    # 3. Verified Operational Namma Metro Stations
    metro_path = DATA_DIR / "transit" / "bmrcl_metro_network.json"
    if metro_path.exists():
        try:
            net = json.loads(metro_path.read_text(encoding="utf-8"))
            for st_name, st_info in (net.get("stations") or {}).items():
                la, lo = st_info.get("lat"), st_info.get("lon")
                if la is None or lo is None or not is_within_bengaluru_bbox(la, lo):
                    continue
                line_names = [li.get("line") for li in (st_info.get("lines") or []) if li.get("line")]
                lines_str = " & ".join(line_names) + " Line" if line_names else "Namma Metro"
                nearest_area = _nearest_supported_area_name(float(la), float(lo))
                items.append({
                    "primary_name": st_name,
                    "secondary_label": f"{lines_str} Metro Station, Bengaluru",
                    "label": f"{st_name} ({lines_str}, Bengaluru)",
                    "area_name": nearest_area or st_name,
                    "road_name": None,
                    "category_type": "metro",
                    "lat": float(la),
                    "lon": float(lo),
                    "source": "local_gazetteer",
                    "location_type": "metro_station",
                    "attribution": "OpenStreetMap & BMRCL",
                })
        except Exception:
            pass

    return items


def _score_local_match(q_norm: str, item: dict[str, Any]) -> float:
    """Rank local entries strictly: exact prefix > word-prefix > substring > light fuzzy match."""
    pname = _norm_place(item["primary_name"])
    slabel = _norm_place(item.get("secondary_label") or "")
    if not pname or not q_norm:
        return 0.0

    # 1. Exact string match or exact start prefix
    if pname == q_norm:
        base = 120.0
    elif pname.startswith(q_norm):
        base = 100.0
    else:
        words = pname.split()
        if any(w.startswith(q_norm) for w in words):
            base = 86.0
        elif q_norm in pname:
            base = 70.0
        elif any(w.startswith(q_norm) for w in slabel.split()):
            base = 56.0
        elif q_norm in slabel:
            base = 46.0
        else:
            # Light typo-tolerant fuzzy match (never overwhelms real prefix/substring hits)
            ratio = SequenceMatcher(None, q_norm, pname[: max(len(q_norm) + 4, len(pname))]).ratio()
            best_word_ratio = max((SequenceMatcher(None, q_norm, w).ratio() for w in words), default=0.0)
            best_r = max(ratio, best_word_ratio)
            if best_r < 0.62:
                return 0.0
            base = 25.0 + 20.0 * best_r

    # Center proximity tie-breaker (up to +2.0 points)
    dist_cbd = haversine_km(item["lat"], item["lon"], BENGALURU_CENTER[0], BENGALURU_CENTER[1])
    return base + max(0.0, 2.0 - 0.08 * dist_cbd)


def _is_duplicate_candidate(cand: dict[str, Any], accepted: list[dict[str, Any]]) -> bool:
    c_norm = _norm_place(cand.get("primary_name") or cand.get("label") or "")
    for ex in accepted:
        e_norm = _norm_place(ex.get("primary_name") or ex.get("label") or "")
        d = haversine_km(float(cand["lat"]), float(cand["lon"]), float(ex["lat"]), float(ex["lon"]))
        if d <= DEDUP_RADIUS_KM and (c_norm == e_norm or c_norm in e_norm or e_norm in c_norm):
            return True
        if c_norm == e_norm and d <= 0.35:
            return True
    return False


class AutocompleteProvider:
    """Base interface so remote geocoding providers can be swapped without changing routes/UI."""

    name = "base"

    def search(self, query: str, limit: int = 8) -> tuple[list[dict[str, Any]], str, str | None]:
        raise NotImplementedError

    def reverse(self, lat: float, lon: float) -> dict[str, Any]:
        raise NotImplementedError


class PhotonGeocodingProvider(AutocompleteProvider):
    """Komoot Photon OSM geocoder (explicitly allows autocomplete, filtered strictly to Bengaluru bbox)."""

    name = "photon"

    def __init__(self, base_url: str, user_agent: str):
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent

    @staticmethod
    def _classify_feature(props: dict[str, Any]) -> str:
        ok = str(props.get("osm_key") or "").lower()
        ov = str(props.get("osm_value") or "").lower()
        otype = str(props.get("type") or "").lower()
        nm = str(props.get("name") or "").lower()
        if "metro" in nm or (ok == "railway" and ov in {"station", "halt", "subway_entrance"}):
            return "metro"
        if ok == "highway" or ov in {"residential", "primary", "secondary", "tertiary", "trunk", "road"} or otype == "street":
            return "road"
        if otype in {"district", "locality", "city", "borough"} or ov in {"suburb", "neighbourhood", "quarter", "town", "village"}:
            return "area"
        return "landmark"

    @staticmethod
    def _format_feature(feat: dict[str, Any]) -> dict[str, Any] | None:
        coords = (feat.get("geometry") or {}).get("coordinates")
        props = feat.get("properties") or {}
        if not coords or len(coords) < 2:
            return None
        lon, lat = float(coords[0]), float(coords[1])
        if not is_within_bengaluru_bbox(lat, lon):
            return None

        primary = str(props.get("name") or props.get("street") or props.get("locality") or "").strip()
        if not primary:
            return None
        loc_parts = []
        for k in ("locality", "district", "city"):
            val = str(props.get(k) or "").strip()
            if val and val.lower() != primary.lower() and val not in loc_parts:
                loc_parts.append(val)
        if not any("bengaluru" in p.lower() or "bangalore" in p.lower() for p in loc_parts):
            loc_parts.append("Bengaluru")
        secondary = ", ".join(loc_parts[:2])
        cat_type = PhotonGeocodingProvider._classify_feature(props)
        nearest_area = _nearest_supported_area_name(lat, lon)
        return {
            "primary_name": primary,
            "secondary_label": secondary,
            "label": f"{primary}, {secondary}" if secondary else primary,
            "area_name": nearest_area or primary,
            "road_name": str(props.get("street")) if props.get("street") else None,
            "category_type": cat_type,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "source": "photon_osm",
            "location_type": str(props.get("osm_value") or props.get("type") or "place"),
            "attribution": "© OpenStreetMap contributors",
        }

    def search(self, query: str, limit: int = 8) -> tuple[list[dict[str, Any]], str, str | None]:
        min_lon, min_lat, max_lon, max_lat = BENGALURU_BBOX
        params = urllib.parse.urlencode({
            "q": query,
            "lat": f"{BENGALURU_CENTER[0]:.4f}",
            "lon": f"{BENGALURU_CENTER[1]:.4f}",
            "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "limit": max(8, min(15, limit * 2)),
            "lang": "en",
        })
        url = f"{self.base_url}/api?{params}"
        ok, payload, err = http_get_json(url, headers={"User-Agent": self.user_agent}, timeout=7.5)
        if not ok or not isinstance(payload, dict):
            return [], "unavailable", err or "Photon autocomplete unavailable"
        out = []
        for feat in payload.get("features") or []:
            item = self._format_feature(feat)
            if item:
                out.append(item)
        return out, "ok_photon", None

    def reverse(self, lat: float, lon: float) -> dict[str, Any]:
        params = urllib.parse.urlencode({"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "lang": "en"})
        url = f"{self.base_url}/reverse?{params}"
        ok, payload, err = http_get_json(url, headers={"User-Agent": self.user_agent}, timeout=7.5)
        if ok and isinstance(payload, dict) and payload.get("features"):
            feat = payload["features"][0]
            props = feat.get("properties") or {}
            name = str(props.get("name") or props.get("street") or "").strip()
            locality = str(props.get("locality") or props.get("district") or props.get("suburb") or "").strip()
            city = str(props.get("city") or "Bengaluru").strip()
            parts = [p for p in [name, locality, city] if p]
            dedup_parts: list[str] = []
            for p in parts:
                if p.lower() not in [d.lower() for d in dedup_parts]:
                    dedup_parts.append(p)
            formatted = ", ".join(dedup_parts[:3]) if dedup_parts else f"Dropped pin ({lat:.4f}, {lon:.4f})"
            return {
                "status": "ok",
                "source": "photon_reverse",
                "formatted_address": formatted,
                "short_name": dedup_parts[0] if dedup_parts else formatted,
                "attribution": "© OpenStreetMap contributors",
            }
        return {"status": "unavailable", "source": "photon_reverse", "error": err or "No Photon reverse match"}


class GoogleGeocodingProvider(AutocompleteProvider):
    """Server-side Google Geocoding API provider when GOOGLE_MAPS_SERVER_KEY is configured."""

    name = "google"

    def __init__(self, server_key: str):
        self.server_key = server_key

    def search(self, query: str, limit: int = 8) -> tuple[list[dict[str, Any]], str, str | None]:
        params = urllib.parse.urlencode({
            "address": f"{query}, Bengaluru, Karnataka, India",
            "components": "administrative_area:KA|country:IN",
            "key": self.server_key,
        })
        ok, payload, err = http_get_json(f"https://maps.googleapis.com/maps/api/geocode/json?{params}", timeout=5.0)
        if not ok or not isinstance(payload, dict) or payload.get("status") != "OK":
            msg = (payload.get("error_message") if isinstance(payload, dict) else None) or err
            return [], "unavailable_google", msg
        out = []
        for item in (payload.get("results") or [])[:limit]:
            loc = (item.get("geometry") or {}).get("location") or {}
            if "lat" not in loc or "lng" not in loc:
                continue
            la, lo = float(loc["lat"]), float(loc["lng"])
            if not is_within_bengaluru_bbox(la, lo):
                continue
            primary = str((item.get("address_components") or [{}])[0].get("long_name") or query)
            formatted = str(item.get("formatted_address") or primary)
            out.append({
                "primary_name": primary,
                "secondary_label": formatted,
                "label": formatted,
                "area_name": _nearest_supported_area_name(la, lo) or primary,
                "road_name": None,
                "category_type": "landmark",
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "source": "google_geocoding_api",
                "location_type": "place",
                "attribution": "Google Maps Platform",
            })
        return out, "ok_google", None

    def reverse(self, lat: float, lon: float) -> dict[str, Any]:
        params = urllib.parse.urlencode({"latlng": f"{lat:.6f},{lon:.6f}", "key": self.server_key})
        ok, payload, err = http_get_json(f"https://maps.googleapis.com/maps/api/geocode/json?{params}", timeout=5.0)
        if ok and isinstance(payload, dict) and payload.get("status") == "OK" and payload.get("results"):
            top = payload["results"][0]
            addr = str(top.get("formatted_address") or "")
            return {
                "status": "ok",
                "source": "google_geocoding_api",
                "formatted_address": addr,
                "short_name": addr.split(",")[0].strip() if addr else f"Dropped pin ({lat:.4f}, {lon:.4f})",
            }
        return {"status": "unavailable", "source": "google_geocoding_api", "error": err or "Google reverse failed"}


def _get_autocomplete_provider() -> AutocompleteProvider:
    g_server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    pref = (current_app.config.get("GEOCODING_PROVIDER") or "photon").lower()
    if pref == "google" and g_server_key:
        return GoogleGeocodingProvider(g_server_key)
    photon_url = current_app.config.get("PHOTON_GEOCODER_URL", "https://photon.komoot.io")
    ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    return PhotonGeocodingProvider(photon_url, ua)


def autocomplete_locations(city_id: str, query: str, limit: int = 8) -> dict[str, Any]:
    """Autocomplete Bengaluru locations: instant ranked Local Gazetteer + Photon Komoot (cached, deduplicated)."""
    q = (query or "").strip()
    if len(q) < 2:
        return {
            "city_id": city_id,
            "query": q,
            "results": [],
            "provider_status": "invalid_query",
            "message": "Enter at least 2 characters.",
        }
    if city_id != "bengaluru":
        return {"city_id": city_id, "query": q, "results": [], "provider_status": "unsupported_city"}

    limit = max(1, min(8, int(limit)))
    q_norm = _norm_place(q)

    # 1. Local Gazetteer (Areas + Corridors + 88 BMRCL Stations) matched instantly
    scored_local: list[tuple[float, dict[str, Any]]] = []
    for item in load_local_bengaluru_gazetteer():
        sc = _score_local_match(q_norm, item)
        if sc > 0.0:
            scored_local.append((sc, item))
    scored_local.sort(key=lambda x: (-x[0], x[1]["primary_name"]))

    accepted: list[dict[str, Any]] = []
    for _sc, item in scored_local:
        if not _is_duplicate_candidate(item, accepted):
            accepted.append(dict(item))
        if len(accepted) >= limit:
            break

    # 2. Supplement up to `limit` with Photon (cached in memory; no Nominatim autocomplete!)
    ext_status = "local_only"
    ext_error = None
    if len(accepted) < limit:
        cache_key = f"auto:{city_id}:{q_norm}"
        now = time.monotonic()
        cached = _GEO_CACHE.get(cache_key)
        if cached and now - cached[0] < GEO_CACHE_TTL_SEC:
            ext_results = cached[1]
            ext_status = "cached"
        else:
            provider = _get_autocomplete_provider()
            ext_results, ext_status, ext_error = provider.search(q, limit=limit)
            if ext_status.startswith("ok"):
                _GEO_CACHE[cache_key] = (now, ext_results)

        for er in ext_results:
            if not _is_duplicate_candidate(er, accepted):
                accepted.append(er)
            if len(accepted) >= limit:
                break

    return {
        "city_id": city_id,
        "query": q,
        "results": accepted[:limit],
        "external_provider_status": ext_status,
        "external_provider_error": ext_error,
        "attribution": "© OpenStreetMap contributors",
    }


def geocode_query(city_id: str, query: str, limit: int = 8) -> dict[str, Any]:
    """Unified forward geocoder (uses local gazetteer + Photon for Bengaluru without scraping Nominatim)."""
    if city_id == "bengaluru":
        return autocomplete_locations(city_id, query, limit=limit)

    q = (query or "").strip()
    if len(q) < 2:
        return {"results": [], "provider_status": "invalid_query", "message": "Enter at least 2 characters."}
    db = get_db()
    city = db.execute("SELECT id, name FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        return {"results": [], "provider_status": "invalid_city", "message": "City not found."}
    like_q = f"%{q}%"
    rows = db.execute(
        "SELECT name, road_name, location_type, latitude, longitude FROM traffic_locations WHERE city_id = ? AND (name LIKE ? OR road_name LIKE ?) LIMIT ?",
        (city_id, like_q, like_q, limit),
    ).fetchall()
    return {
        "city_id": city_id,
        "query": q,
        "results": [
            {
                "label": f"{r['name']} — {r['road_name']}" if r["road_name"] else r["name"],
                "primary_name": r["name"],
                "area_name": r["name"],
                "road_name": r["road_name"],
                "lat": float(r["latitude"]),
                "lon": float(r["longitude"]),
                "source": "verified_dataset_location",
                "location_type": r["location_type"],
            }
            for r in rows
        ],
        "external_provider_status": "local_only",
        "external_provider_error": None,
    }


def reverse_geocode_point(lat: float, lon: float) -> dict[str, Any]:
    """Reverse-geocode coordinates using Google (if active), else Photon Komoot, with Dropped Pin fallback."""
    cache_key = f"rev:{lat:.4f},{lon:.4f}"
    now = time.monotonic()
    cached = _REV_CACHE.get(cache_key)
    if cached and now - cached[0] < GEO_CACHE_TTL_SEC:
        return dict(cached[1])

    fallback_name = f"Dropped pin ({lat:.4f}, {lon:.4f})"
    g_server_key = (current_app.config.get("GOOGLE_MAPS_SERVER_KEY") or "").strip()
    if g_server_key:
        g_res = GoogleGeocodingProvider(g_server_key).reverse(lat, lon)
        if g_res.get("status") == "ok":
            g_res["within_bengaluru"] = is_within_bengaluru_bbox(lat, lon)
            g_res["nearest_area"] = _nearest_supported_area_name(lat, lon)
            _REV_CACHE[cache_key] = (now, g_res)
            return g_res

    photon_url = current_app.config.get("PHOTON_GEOCODER_URL", "https://photon.komoot.io")
    ua = current_app.config.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    p_res = PhotonGeocodingProvider(photon_url, ua).reverse(lat, lon)
    if p_res.get("status") == "ok":
        p_res["within_bengaluru"] = is_within_bengaluru_bbox(lat, lon)
        p_res["nearest_area"] = _nearest_supported_area_name(lat, lon)
        _REV_CACHE[cache_key] = (now, p_res)
        return p_res

    # Fallback: try nearest local Bengaluru hub if within 1.5 km, else standard 4-decimal Dropped pin
    near = _nearest_supported_area_name(lat, lon)
    out = {
        "status": "fallback",
        "source": "dropped_pin",
        "formatted_address": fallback_name,
        "short_name": fallback_name,
        "within_bengaluru": is_within_bengaluru_bbox(lat, lon),
        "nearest_area": near,
        "error": p_res.get("error"),
    }
    return out


def find_nearest_bengaluru_location(lat: float, lon: float, do_reverse: bool = False) -> dict[str, Any]:
    """Select nearest supported Bengaluru traffic area using Haversine distance with explicit coverage bounds."""
    dist_center = haversine_km(lat, lon, BENGALURU_CENTER[0], BENGALURU_CENTER[1])

    candidates: list[tuple[float, str, str | None]] = []
    for (area, road), (rlat, rlon) in BENGALURU_ROAD_COORDS.items():
        candidates.append((haversine_km(lat, lon, rlat, rlon), area, road))
    for area, info in BENGALURU_AREA_COORDS.items():
        candidates.append((haversine_km(lat, lon, info["lat"], info["lon"]), area, None))

    candidates.sort(key=lambda x: x[0])
    best_dist, best_area, best_road = candidates[0]
    within_coverage = (dist_center <= MAX_BENGALURU_CENTER_KM) and (best_dist <= MAX_NEAREST_AREA_KM) and is_within_bengaluru_bbox(lat, lon)
    exact_match = within_coverage and (best_dist <= EXACT_MATCH_KM)

    ist_now = datetime.now(IST_TZ)
    rev_info = reverse_geocode_point(lat, lon) if do_reverse else None

    if not within_coverage:
        notice = (
            f"Detected coordinates ({lat:.4f}, {lon:.4f}) are {dist_center:.1f} km from Bengaluru center — "
            "outside TraffiQ's Bengaluru prediction coverage. Showing manual Bengaluru selection."
        )
    elif exact_match:
        notice = f"Location matched to supported Bengaluru area: {best_area} ({best_dist:.1f} km away)."
    else:
        notice = f"Forecast for nearest supported area: {best_area} ({best_dist:.1f} km from your GPS location)."

    return {
        "within_bengaluru": within_coverage,
        "distance_to_center_km": round(dist_center, 2),
        "max_coverage_radius_km": MAX_BENGALURU_CENTER_KM,
        "nearest_area": best_area if within_coverage else None,
        "nearest_road": best_road if within_coverage else None,
        "distance_km": round(best_dist, 2),
        "exact_match": exact_match,
        "reverse_geocode": rev_info,
        "notice": notice,
        "default_date": ist_now.date().isoformat(),
        "default_hour": ist_now.hour,
        "timezone": "Asia/Kolkata",
    }
