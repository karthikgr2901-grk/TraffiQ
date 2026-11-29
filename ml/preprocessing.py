"""Data cleaning, validation, canonical schema mapping, and EDA summary generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Verified coordinates for the 8 Bengaluru areas in Banglore_traffic_Dataset.csv
# Derived from matching Bengaluru Traffic Police junctions in Data/bengaluru_hotspots.geojson
# and verified Bengaluru municipal coordinates.
BENGALURU_AREA_COORDS = {
    "Indiranagar": {"lat": 12.9784, "lon": 77.6408, "source": "BTP BM Shri Junction / CMH-100ft corridor"},
    "Whitefield": {"lat": 12.9698, "lon": 77.7499, "source": "BTP Whitefield / ITPL corridor"},
    "Koramangala": {"lat": 12.9352, "lon": 77.6245, "source": "BTP Koramangala / Sony World corridor"},
    "M.G. Road": {"lat": 12.9756, "lon": 77.6066, "source": "BTP Trinity Circle / MG Road corridor"},
    "Jayanagar": {"lat": 12.9299, "lon": 77.5824, "source": "BTP Jayanagar 4th Block corridor"},
    "Hebbal": {"lat": 13.0358, "lon": 77.5970, "source": "BTP Hebbal Flyover / Bellary Rd corridor"},
    "Yeshwanthpur": {"lat": 13.0285, "lon": 77.5409, "source": "BTP Goruguntepalya / Yeshwanthpur corridor"},
    "Electronic City": {"lat": 12.8452, "lon": 77.6602, "source": "BTP Electronic City / Hosur Rd corridor"},
}

BENGALURU_ROAD_COORDS = {
    ("Indiranagar", "100 Feet Road"): (12.9784, 77.6407),
    ("Indiranagar", "CMH Road"): (12.9778, 77.6407),
    ("Whitefield", "ITPL Main Road"): (12.9854, 77.7366),
    ("Whitefield", "Marathahalli Bridge"): (12.9562, 77.7010),
    ("Koramangala", "Sony World Junction"): (12.9355, 77.6267),
    ("Koramangala", "Sarjapur Road"): (12.9279, 77.6332),
    ("M.G. Road", "Anil Kumble Circle"): (12.9765, 77.5993),
    ("M.G. Road", "Trinity Circle"): (12.9720, 77.6193),
    ("Jayanagar", "Jayanagar 4th Block"): (12.9299, 77.5824),
    ("Jayanagar", "South End Circle"): (12.9369, 77.5798),
    ("Hebbal", "Ballari Road"): (13.0144, 77.5856),
    ("Hebbal", "Hebbal Flyover"): (13.0430, 77.5890),
    ("Yeshwanthpur", "Tumkur Road"): (13.0318, 77.5408),
    ("Yeshwanthpur", "Yeshwanthpur Circle"): (13.0285, 77.5409),
    ("Electronic City", "Hosur Road"): (12.8712, 77.6527),
    ("Electronic City", "Silk Board Junction"): (12.9172, 77.6234),
}


def classify_congestion_from_score(congestion_pct: float) -> str:
    """Classify congestion percentage (0-100) into LOW / NEUTRAL / HIGH.

    Thresholds are grounded in Road Capacity & Congestion Level distributions:
    - LOW: < 50% congestion (relatively free-flowing)
    - NEUTRAL: 50% to < 80% congestion (moderate/typical urban traffic)
    - HIGH: >= 80% congestion (heavy/congested conditions)
    """
    if congestion_pct < 50.0:
        return "LOW"
    if congestion_pct < 80.0:
        return "NEUTRAL"
    return "HIGH"


def classify_congestion_ratio(ratio: float) -> str:
    """Classify 0..1 congestion ratio (used in GeoJSON speed profiles) into LOW / NEUTRAL / HIGH."""
    if ratio < 0.25:
        return "LOW"
    if ratio < 0.50:
        return "NEUTRAL"
    return "HIGH"


def clean_bengaluru_csv(raw_csv: Path, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and canonicalize the Bengaluru daily Kaggle dataset without discarding real congestion peaks."""
    df = pd.read_csv(raw_csv)
    initial_rows = len(df)

    # Standardize string columns
    for col in ["Area Name", "Road/Intersection Name", "Weather Conditions", "Roadwork and Construction Activity"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Parse and validate dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = int(df["Date"].isnull().sum())
    df = df.dropna(subset=["Date"]).copy()

    # Drop exact duplicate rows
    exact_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Validate physical bounds (preserve genuine high-volume/high-congestion peaks!)
    impossible_speed = int(((df["Average Speed"] <= 0) | (df["Average Speed"] > 140)).sum())
    impossible_vol = int((df["Traffic Volume"] < 0).sum())
    df = df[(df["Average Speed"] > 0) & (df["Average Speed"] <= 140) & (df["Traffic Volume"] >= 0)].copy()
    df["Congestion Level"] = df["Congestion Level"].clip(lower=0.0, upper=100.0)
    df["Road Capacity Utilization"] = df["Road Capacity Utilization"].clip(lower=0.0, upper=100.0)

    # Canonical schema mapping
    canonical = pd.DataFrame({
        "city_id": "bengaluru",
        "date": df["Date"].dt.strftime("%Y-%m-%d"),
        "area_name": df["Area Name"],
        "road_name": df["Road/Intersection Name"],
        "traffic_volume": df["Traffic Volume"].astype(int),
        "avg_speed_kmph": df["Average Speed"].astype(float).round(3),
        "travel_time_index": df["Travel Time Index"].astype(float).round(4),
        "congestion_level": df["Congestion Level"].astype(float).round(3),
        "congestion_category": df["Congestion Level"].apply(classify_congestion_from_score),
        "road_capacity_util": df["Road Capacity Utilization"].astype(float).round(3),
        "incident_reports": df["Incident Reports"].astype(int),
        "public_transport_usage": df["Public Transport Usage"].astype(float).round(3),
        "signal_compliance": df["Traffic Signal Compliance"].astype(float).round(3),
        "parking_usage": df["Parking Usage"].astype(float).round(3),
        "pedestrian_cyclist_count": df["Pedestrian and Cyclist Count"].astype(int),
        "weather": df["Weather Conditions"],
        "roadwork": df["Roadwork and Construction Activity"],
    })
    canonical["latitude"] = [
        BENGALURU_ROAD_COORDS.get((a, r), (BENGALURU_AREA_COORDS[a]["lat"], BENGALURU_AREA_COORDS[a]["lon"]))[0]
        for a, r in zip(canonical["area_name"], canonical["road_name"])
    ]
    canonical["longitude"] = [
        BENGALURU_ROAD_COORDS.get((a, r), (BENGALURU_AREA_COORDS[a]["lat"], BENGALURU_AREA_COORDS[a]["lon"]))[1]
        for a, r in zip(canonical["area_name"], canonical["road_name"])
    ]
    canonical = canonical.sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)

    out_dir = processed_dir / "bengaluru"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "bengaluru_daily_clean.csv"
    canonical.to_csv(out_csv, index=False)

    report = {
        "city_id": "bengaluru",
        "source_file": raw_csv.name,
        "output_file": str(out_csv),
        "initial_rows": initial_rows,
        "cleaned_rows": len(canonical),
        "invalid_dates_removed": invalid_dates,
        "duplicate_rows_removed": exact_dupes,
        "impossible_values_removed": impossible_speed + impossible_vol,
        "category_distribution": canonical["congestion_category"].value_counts().to_dict(),
    }
    return canonical, report


def clean_bengaluru_hotspots(raw_geojson: Path, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Expand and validate Bengaluru Traffic Police 168-hour hotspot profiles."""
    with open(raw_geojson, encoding="utf-8") as f:
        data = json.load(f)

    junction_rows = []
    hourly_rows = []
    invalid_coords = 0

    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            invalid_coords += 1
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if not (12.5 <= lat <= 13.5 and 77.1 <= lon <= 78.2):
            invalid_coords += 1
            continue

        jid = str(props.get("id", ""))
        name = str(props.get("name") or "Unknown Junction").strip()
        corridor = str(props.get("corridor") or "Non-corridor").strip()
        ps = str(props.get("police_station") or "Unknown").strip()
        arr = props.get("jam_share_pct_by_hour_of_week") or []

        junction_rows.append({
            "junction_id": jid,
            "name": name,
            "corridor": corridor,
            "police_station": ps,
            "agency": str(props.get("agency") or "Bengaluru Traffic Police"),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "jam_share_pct": float(props.get("jam_share_pct") or 0.0),
            "peak_jam_share_pct": float(props.get("peak_jam_share_pct") or 0.0),
            "peak_hour_of_week": int(props.get("peak_hour_of_week") or 0),
            "typical_queue_m": float(props.get("typical_queue_m") or 0.0),
            "severe_or_high_pct": float(props.get("severe_or_high_pct") or 0.0),
            "recurring_pct": float(props.get("recurring_pct") or 0.0),
            "alerts": int(props.get("alerts") or 0),
        })

        if len(arr) == 168:
            for how, val in enumerate(arr):
                if val is None:
                    continue
                hourly_rows.append({
                    "junction_id": jid,
                    "corridor": corridor,
                    "police_station": ps,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "hour_of_week": how,
                    "day_of_week": how // 24,
                    "hour": how % 24,
                    "jam_share_pct": float(val),
                    "alerts": int(props.get("alerts") or 0),
                })

    jdf = pd.DataFrame(junction_rows)
    hdf = pd.DataFrame(hourly_rows)
    out_dir = processed_dir / "bengaluru"
    out_dir.mkdir(parents=True, exist_ok=True)
    jdf.to_csv(out_dir / "bengaluru_junctions.csv", index=False)
    hdf.to_csv(out_dir / "bengaluru_junctions_hourly.csv", index=False)

    return jdf, {
        "city_id": "bengaluru",
        "junctions": len(jdf),
        "hourly_observations": len(hdf),
        "invalid_coords_removed": invalid_coords,
    }


def clean_city_speeds_geojson(
    city_id: str, raw_geojson: Path, processed_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean and canonicalize a city's corridor segment speed GeoJSON into segment & hourly tables."""
    with open(raw_geojson, encoding="utf-8") as f:
        data = json.load(f)

    seg_rows = []
    hourly_rows = []
    invalid = 0

    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if not coords:
            invalid += 1
            continue

        lons = [float(c[0]) for c in coords]
        lats = [float(c[1]) for c in coords]
        clat = float(np.mean(lats))
        clon = float(np.mean(lons))
        if not (5.0 <= clat <= 36.0 and 68.0 <= clon <= 98.0):
            invalid += 1
            continue

        sid = str(props.get("id", ""))
        from_stop = str(props.get("from_stop") or "Unknown").strip()
        to_stop = str(props.get("to_stop") or "Unknown").strip()
        length_m = float(props.get("length_m") or 0.0)
        free_flow = props.get("free_flow_kmph")
        typical_spd = props.get("speed_kmph_typical")
        cong = props.get("congestion")
        if length_m <= 0 or typical_spd is None:
            invalid += 1
            continue

        free_flow_val = float(free_flow) if free_flow is not None and free_flow > 0 else float(typical_spd)
        cong_val = float(cong) if cong is not None else max(0.0, 1.0 - float(typical_spd) / max(free_flow_val, 1.0))
        cong_val = float(np.clip(cong_val, 0.0, 1.0))

        seg_rows.append({
            "city_id": city_id,
            "segment_id": sid,
            "from_stop": from_stop,
            "to_stop": to_stop,
            "segment_name": f"{from_stop} -> {to_stop}",
            "length_m": round(length_m, 1),
            "free_flow_kmph": round(free_flow_val, 2),
            "typical_speed_kmph": round(float(typical_spd), 2),
            "congestion_ratio": round(cong_val, 4),
            "congestion_category": classify_congestion_ratio(cong_val),
            "lat": round(clat, 6),
            "lon": round(clon, 6),
            "start_lat": round(lats[0], 6),
            "start_lon": round(lons[0], 6),
            "end_lat": round(lats[-1], 6),
            "end_lon": round(lons[-1], 6),
        })

        hrs = props.get("typical_kmph_by_hour") or []
        for hr, spd in enumerate(hrs):
            if spd is None or float(spd) <= 0:
                continue
            spd_f = float(spd)
            hr_cong = float(np.clip(1.0 - spd_f / max(free_flow_val, 1.0), 0.0, 1.0))
            hourly_rows.append({
                "city_id": city_id,
                "segment_id": sid,
                "from_stop": from_stop,
                "to_stop": to_stop,
                "length_m": round(length_m, 1),
                "free_flow_kmph": round(free_flow_val, 2),
                "lat": round(clat, 6),
                "lon": round(clon, 6),
                "hour": hr,
                "speed_kmph": round(spd_f, 2),
                "congestion_ratio": round(hr_cong, 4),
                "congestion_category": classify_congestion_ratio(hr_cong),
            })

    sdf = pd.DataFrame(seg_rows)
    hdf = pd.DataFrame(hourly_rows)
    out_dir = processed_dir / city_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(out_dir / f"{city_id}_segments.csv", index=False)
    hdf.to_csv(out_dir / f"{city_id}_hourly_speeds.csv", index=False)

    return sdf, hdf, {
        "city_id": city_id,
        "segments_clean": len(sdf),
        "hourly_observations": len(hdf),
        "invalid_removed": invalid,
        "category_distribution": sdf["congestion_category"].value_counts().to_dict() if not sdf.empty else {},
    }


def preprocess_all(data_dir: Path) -> dict[str, Any]:
    """Run cleaning pipelines for Bengaluru and all available city speed datasets."""
    processed_dir = data_dir / "processed"
    metadata_dir = data_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    b_csv = data_dir / "Banglore_traffic_Dataset.csv"
    if b_csv.exists():
        _, rep = clean_bengaluru_csv(b_csv, processed_dir)
        summary["bengaluru_daily"] = rep

    b_hot = data_dir / "bengaluru_hotspots.geojson"
    if b_hot.exists():
        _, rep = clean_bengaluru_hotspots(b_hot, processed_dir)
        summary["bengaluru_hotspots"] = rep

    for cid in ["chennai", "delhi", "hyderabad", "mumbai", "pune"]:
        gp = data_dir / f"{cid}_speeds.geojson"
        if gp.exists():
            _, _, rep = clean_city_speeds_geojson(cid, gp, processed_dir)
            summary[cid] = rep

    (metadata_dir / "preprocessing_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    res = preprocess_all(base / "Data")
    print(json.dumps(res, indent=2))
