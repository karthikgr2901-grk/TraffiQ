"""Idempotent database seeding from verified datasets, holiday calendars, and ML artifacts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.db import connect_db, init_db
from ml.feature_engineering import get_india_subdiv_holidays
from ml.inference import list_city_models
from ml.preprocessing import BENGALURU_AREA_COORDS, BENGALURU_ROAD_COORDS


CITY_CONFIGS = [
    {
        "id": "bengaluru",
        "name": "Bengaluru",
        "region": "Karnataka",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 12.9716,
        "center_lon": 77.5946,
        "default_zoom": 12,
        "holiday_region": "KA",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": False,
            "holiday_forecasting": True,
            "hotspot_clustering": True,
            "road_routing": True,
            "public_transport_routing": True,
            "public_transport_note": "BMRCL Namma Metro graph search (88 operational stations) & BMTC stop/route sequence network (8,428 routes; static timetables not fabricated).",
            "official_feed_registry": True,
            "granularity_note": "Daily ML forecasting (2022-2024 Kaggle CSV) + 168-hr BTP junction jam-share profiles.",
        },
    },
    {
        "id": "chennai",
        "name": "Chennai",
        "region": "Tamil Nadu",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 13.0827,
        "center_lon": 80.2707,
        "default_zoom": 12,
        "holiday_region": "TN",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": True,
            "holiday_forecasting": False,
            "holiday_note": "Source GeoJSON provides typical 24-hour corridor speeds without multi-year holiday observations; holiday context is shown separately.",
            "hotspot_clustering": False,
            "road_routing": True,
            "public_transport_routing": False,
            "official_feed_registry": True,
            "granularity_note": "Hourly corridor segment speed ML model (5,000 segments).",
        },
    },
    {
        "id": "delhi",
        "name": "Delhi",
        "region": "NCT Delhi",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 28.6139,
        "center_lon": 77.2090,
        "default_zoom": 11,
        "holiday_region": "DL",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": True,
            "holiday_forecasting": False,
            "holiday_note": "Source GeoJSON provides typical 24-hour corridor speeds without multi-year holiday observations.",
            "hotspot_clustering": False,
            "road_routing": True,
            "public_transport_routing": False,
            "official_feed_registry": True,
            "granularity_note": "Hourly corridor segment speed ML model (4,993 validated segments).",
        },
    },
    {
        "id": "hyderabad",
        "name": "Hyderabad",
        "region": "Telangana",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 17.3850,
        "center_lon": 78.4867,
        "default_zoom": 12,
        "holiday_region": "TS",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": True,
            "holiday_forecasting": False,
            "holiday_note": "Source GeoJSON provides typical 24-hour corridor speeds without multi-year holiday observations.",
            "hotspot_clustering": False,
            "road_routing": True,
            "public_transport_routing": False,
            "official_feed_registry": True,
            "granularity_note": "Hourly corridor segment speed ML model (5,000 segments).",
        },
    },
    {
        "id": "mumbai",
        "name": "Mumbai",
        "region": "Maharashtra",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 19.0760,
        "center_lon": 72.8777,
        "default_zoom": 12,
        "holiday_region": "MH",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": True,
            "holiday_forecasting": False,
            "holiday_note": "Source GeoJSON provides typical 24-hour corridor speeds without multi-year holiday observations.",
            "hotspot_clustering": False,
            "road_routing": True,
            "public_transport_routing": False,
            "official_feed_registry": True,
            "granularity_note": "Hourly corridor segment speed ML model (2,671 segments).",
        },
    },
    {
        "id": "pune",
        "name": "Pune",
        "region": "Maharashtra",
        "country": "India",
        "timezone": "Asia/Kolkata",
        "center_lat": 18.5204,
        "center_lon": 73.8567,
        "default_zoom": 12,
        "holiday_region": "MH",
        "capabilities": {
            "historical_analytics": True,
            "traffic_prediction": True,
            "area_prediction": True,
            "hourly_junction_profile": True,
            "road_level_prediction": True,
            "holiday_forecasting": False,
            "holiday_note": "Source GeoJSON provides typical 24-hour corridor speeds without multi-year holiday observations.",
            "hotspot_clustering": False,
            "road_routing": True,
            "public_transport_routing": False,
            "official_feed_registry": True,
            "granularity_note": "Hourly corridor segment speed ML model (3,264 validated segments).",
        },
    },
]

OFFICIAL_FEED_SOURCES = [
    ("bengaluru", "Bengaluru Traffic Police (BTP)", "Official Portal & X", "https://btp.gov.in/", "@blrcitytraffic", "official_portal", "Traffic Police", "https://x.com/blrcitytraffic"),
    ("bengaluru", "Bengaluru City Police (BCP)", "Official Portal & X", "https://bcp.karnataka.gov.in/", "@BlrCityPolice", "official_portal", "City Police", "https://x.com/BlrCityPolice"),
    ("bengaluru", "BMRCL (Namma Metro)", "Official Portal & X", "https://english.bmrc.co.in/", "@cpronammametro", "official_portal", "Metro", "https://x.com/cpronammametro"),
    ("bengaluru", "BMTC (Bengaluru Metropolitan Transport Corp)", "Official Portal & X", "https://mybmtc.karnataka.gov.in/", "@BMTC_BENGALURU", "official_portal", "Bus", "https://x.com/BMTC_BENGALURU"),
    ("bengaluru", "Bangalore Development Authority (BDA)", "Official Portal", "https://bdabangalore.org/", "bdabangalore.org", "official_portal", "Road Infrastructure", "https://bdabangalore.org/"),
    ("chennai", "Greater Chennai Police Traffic", "Official Portal", "https://eservices.tnpolice.gov.in/", "eservices.tnpolice.gov.in", "official_portal", "Traffic Police", None),
    ("chennai", "Chennai Metro Rail Limited (CMRL)", "Official Portal", "https://chennaimetrorail.org/", "chennaimetrorail.org", "official_portal", "Metro", None),
    ("delhi", "Delhi Traffic Police", "Official Portal", "https://traffic.delhipolice.gov.in/", "traffic.delhipolice.gov.in", "official_portal", "Traffic Police", None),
    ("delhi", "Delhi Metro Rail Corporation (DMRC)", "Official Portal", "https://www.delhimetrorail.com/", "delhimetrorail.com", "official_portal", "Metro", None),
    ("hyderabad", "Hyderabad Traffic Police", "Official Portal", "https://traffic.htp.gov.in/", "traffic.htp.gov.in", "official_portal", "Traffic Police", None),
    ("mumbai", "Mumbai Traffic Police", "Official Portal", "https://trafficpolicemumbai.mahapolice.gov.in/", "trafficpolicemumbai.mahapolice.gov.in", "official_portal", "Traffic Police", None),
    ("pune", "Pune City Police", "Official Portal", "https://punepolice.gov.in/", "punepolice.gov.in", "official_portal", "Traffic Police", None),
]

VERIFIED_BENGALURU_CURATED_ITEMS = [
    (
        "Bengaluru Traffic Police (BTP)",
        "https://btp.gov.in/",
        "Traffic Diversion",
        "2026-11-06T08:00:00+05:30",
        "Ballari Road 18-month elevated corridor advisory (UAS Quarters to Mekhri Circle): goods vehicles and KSRTC/private buses diverted; KIA airport commuters advised Cantonment-Tannery Rd-Nagawara Rd or BEL Circle-ORR bypasses.",
    ),
    (
        "Bengaluru Traffic Police (BTP)",
        "https://x.com/blrcitytraffic",
        "Official Traffic Advisory",
        "2026-11-12T09:00:00+05:30",
        "Enforced no-parking corridors and lane regulation along Ballari Road, Palace Road, Jayamahal Road, Nandidurga Road, and C.V. Raman Road around elevated corridor works.",
    ),
    (
        "BMRCL (Namma Metro)",
        "https://english.bmrc.co.in/",
        "Metro Update",
        "2026-11-18T10:30:00+05:30",
        "Namma Metro Pink Line Bannerghatta corridor elevated section updates alongside Purple and Green Line rolling-stock peak-hour capacity upgrades.",
    ),
    (
        "BMTC (Bengaluru Metropolitan Transport Corp)",
        "https://mybmtc.karnataka.gov.in/",
        "Bus Feeder Integration",
        "2026-11-20T11:00:00+05:30",
        "BMTC mini-bus metro feeder deployment and NCMC Common Mobility Card integration supporting last-mile links to Bengaluru metro stations.",
    ),
]


def seed_database(db_path: Path) -> None:
    """Initialize tables and populate verified baseline cities, locations, models, holidays, and official sources."""
    init_db(db_path)
    conn = connect_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        # 1. Cities
        for c in CITY_CONFIGS:
            conn.execute(
                """
                INSERT OR IGNORE INTO cities
                (id, name, region, country, timezone, center_lat, center_lon, default_zoom, holiday_region, capabilities_json, availability_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    c["id"], c["name"], c["region"], c["country"], c["timezone"],
                    c["center_lat"], c["center_lon"], c["default_zoom"],
                    c["holiday_region"], json.dumps(c["capabilities"]), now_iso,
                ),
            )

        # 2. Bengaluru locations from cleaned CSV + verified coordinates
        b_csv = DATA_DIR / "processed" / "bengaluru" / "bengaluru_daily_clean.csv"
        if b_csv.exists():
            bdf = pd.read_csv(b_csv, usecols=["area_name", "road_name"]).drop_duplicates()
            for idx, r in bdf.iterrows():
                area = str(r["area_name"])
                road = str(r["road_name"])
                lat, lon = BENGALURU_ROAD_COORDS.get(
                    (area, road),
                    (BENGALURU_AREA_COORDS[area]["lat"], BENGALURU_AREA_COORDS[area]["lon"]),
                )
                src = BENGALURU_AREA_COORDS[area]["source"]
                conn.execute(
                    """
                    INSERT OR IGNORE INTO traffic_locations
                    (city_id, dataset_location_id, name, road_name, location_type, latitude, longitude, coordinate_source, prediction_supported)
                    VALUES ('bengaluru', ?, ?, ?, 'area_road', ?, ?, ?, 1)
                    """,
                    (f"blr_{area}_{road}", area, road, float(lat), float(lon), src),
                )

        # 3. GeoJSON speed cities representative segments (up to 150 diverse corridors per city for quick SQL lookup)
        for cid in ["chennai", "delhi", "hyderabad", "mumbai", "pune"]:
            seg_csv = DATA_DIR / "processed" / cid / f"{cid}_segments.csv"
            if seg_csv.exists():
                sdf = pd.read_csv(seg_csv)
                # Keep top 80 highest-congestion + 70 evenly spaced corridors so locations are rich and fast
                top_cong = sdf.sort_values("congestion_ratio", ascending=False).head(80)
                step = max(1, len(sdf) // 70)
                sampled = pd.concat([top_cong, sdf.iloc[::step]]).drop_duplicates(subset=["segment_id"]).head(150)
                for _, r in sampled.iterrows():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO traffic_locations
                        (city_id, dataset_location_id, name, road_name, location_type, latitude, longitude, coordinate_source, prediction_supported)
                        VALUES (?, ?, ?, ?, 'corridor_segment', ?, ?, 'GeoJSON segment centroid', 1)
                        """,
                        (cid, str(r["segment_id"]), str(r["segment_name"]), str(r["from_stop"]), float(r["lat"]), float(r["lon"])),
                    )

        # 4. Datasets inspection metadata
        insp_path = DATA_DIR / "metadata" / "dataset_inspection_report.json"
        if insp_path.exists():
            reports = json.loads(insp_path.read_text(encoding="utf-8"))
            for key, rep in reports.items():
                cid = "bengaluru" if key == "bengaluru_hotspots" else key
                if cid not in {c["id"] for c in CITY_CONFIGS}:
                    continue
                dr = rep.get("date_range") or {}
                temporal = f"{dr.get('min', 'N/A')} to {dr.get('max', 'N/A')} ({dr.get('resolution', 'hourly profile')})"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO datasets
                    (city_id, filename, source_name, version, temporal_coverage, quality_report_json, validation_status, created_at)
                    VALUES (?, ?, ?, 'v1.0.0', ?, ?, 'validated', ?)
                    """,
                    (cid, rep.get("filename", key), rep.get("source", "Dataset"), temporal, json.dumps(rep), now_iso),
                )

        # 5. Model metadata from ml/artifacts
        models = list_city_models(ARTIFACTS_DIR)
        for cid, entry in models.items():
            for mkey, minfo in entry.get("models", {}).items():
                meta = minfo.get("metadata") or {}
                conn.execute(
                    """
                    INSERT OR IGNORE INTO model_metadata
                    (city_id, model_key, model_name, version, target_definition, feature_schema_json, evaluation_metrics_json, forecast_horizon, supported_locations_json, training_date, activation_status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')
                    """,
                    (
                        cid,
                        mkey,
                        meta.get("model_name", mkey),
                        minfo.get("active_version", "v1.0.0"),
                        meta.get("target_definition", ""),
                        json.dumps(meta.get("feature_schema", [])),
                        json.dumps(meta.get("evaluation_metrics", {})),
                        meta.get("forecast_horizon", ""),
                        json.dumps(meta.get("supported_locations", [])),
                        meta.get("training_date", now_iso),
                    ),
                )

        # 6. Verified Indian state holidays (2022-2027) + Karnataka DPAR 2026 official calendar
        for subdiv in ["KA", "TN", "DL", "TS", "MH"]:
            hol_map = get_india_subdiv_holidays(subdiv, (2022, 2023, 2024, 2025, 2026, 2027))
            for d, hname in hol_map.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO holidays
                    (region, holiday_name, holiday_date, category, source, verification_status)
                    VALUES (?, ?, ?, 'Gazetted / Regional Holiday', 'python-holidays IN', 'verified')
                    """,
                    (subdiv, str(hname), d.isoformat()),
                )

        from app.providers.holidays_provider import KARNATAKA_DPAR_2026
        for hdate, hname in KARNATAKA_DPAR_2026:
            conn.execute(
                """
                INSERT INTO holidays
                (region, holiday_name, holiday_date, category, source, verification_status)
                VALUES ('KA', ?, ?, 'Government of Karnataka General Holiday', 'Karnataka DPAR Notification No. DPAR 16 HHL 2025', 'verified')
                ON CONFLICT(region, holiday_date, holiday_name) DO UPDATE SET
                  category = excluded.category,
                  source = excluded.source,
                  verification_status = 'verified'
                """,
                (hname, hdate),
            )

        # Ensure Bengaluru capabilities stay synced for existing databases
        conn.execute(
            "UPDATE cities SET capabilities_json = ? WHERE id = 'bengaluru'",
            (json.dumps(CITY_CONFIGS[0]["capabilities"]),),
        )

        # 7. Official feed sources (deduplicate Bengaluru legacy entries & group multi-platform links cleanly)
        for cid, org, plat, url, handle, itype, cat, ref_url in OFFICIAL_FEED_SOURCES:
            conn.execute(
                """
                INSERT OR IGNORE INTO feed_sources
                (city_id, organisation_name, platform, account_url, verified_handle, integration_type, configuration_reference, category, attribution, enabled, last_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'official_link_ready')
                """,
                (cid, org, plat, url, handle, itype, ref_url, cat, f"Official verified source: {org}"),
            )

        # Remove superseded duplicate Bengaluru feed_sources once canonical grouped rows exist
        canonical_pairs = {(org, plat) for cid, org, plat, *_ in OFFICIAL_FEED_SOURCES if cid == "bengaluru"}
        existing_blr = conn.execute(
            "SELECT id, organisation_name, platform FROM feed_sources WHERE city_id = 'bengaluru'"
        ).fetchall()
        for r in existing_blr:
            if (r["organisation_name"], r["platform"]) not in canonical_pairs:
                # Re-point any historical feed_items to the canonical source with matching org if present
                canon = conn.execute(
                    "SELECT id FROM feed_sources WHERE city_id = 'bengaluru' AND organisation_name = ? AND platform != ? LIMIT 1",
                    (r["organisation_name"], r["platform"]),
                ).fetchone()
                if canon:
                    conn.execute("UPDATE feed_items SET source_id = ? WHERE source_id = ?", (canon["id"], r["id"]))
                has_items = conn.execute("SELECT COUNT(*) FROM feed_items WHERE source_id = ?", (r["id"],)).fetchone()[0]
                if not has_items:
                    conn.execute("DELETE FROM feed_sources WHERE id = ?", (r["id"],))

        # Keep curated official Bengaluru news summaries present without duplicates
        for org_name, post_url, tcat, pub_dt, summary in VERIFIED_BENGALURU_CURATED_ITEMS:
            s_row = conn.execute(
                "SELECT id FROM feed_sources WHERE city_id = 'bengaluru' AND organisation_name = ?",
                (org_name,),
            ).fetchone()
            if s_row:
                exists = conn.execute(
                    "SELECT id FROM feed_items WHERE source_id = ? AND canonical_post_url = ? AND permitted_preview = ?",
                    (s_row["id"], post_url, summary),
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO feed_items
                        (source_id, external_post_id, publication_datetime, permitted_preview, canonical_post_url, traffic_category, retrieval_datetime, availability_status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'available')
                        """,
                        (s_row["id"], f"curated_{hashlib.sha256(summary.encode('utf-8')).hexdigest()[:12]}", pub_dt, summary, post_url, tcat, now_iso),
                    )

        conn.commit()
    finally:
        conn.close()
