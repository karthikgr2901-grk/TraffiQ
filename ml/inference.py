"""Cached model registry loader, inference service, and rollback utilities."""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.feature_engineering import compute_calendar_flags
from ml.preprocessing import classify_congestion_from_score, classify_congestion_ratio


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def list_city_models(artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Return registry metadata for all cities with trained artifacts."""
    out: dict[str, Any] = {}
    if not artifacts_root.exists():
        return out
    for city_dir in sorted(artifacts_root.iterdir()):
        if not city_dir.is_dir():
            continue
        reg_file = city_dir / "registry.json"
        if not reg_file.exists():
            continue
        reg = json.loads(reg_file.read_text(encoding="utf-8"))
        city_entry = {"city_id": city_dir.name, "models": {}}
        for mkey, minfo in reg.get("models", {}).items():
            active_ver = minfo.get("active_version")
            meta_file = city_dir / active_ver / f"{mkey}_metadata.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            city_entry["models"][mkey] = {
                "active_version": active_ver,
                "available_versions": minfo.get("versions", []),
                "metadata": meta,
            }
        out[city_dir.name] = city_entry
    return out


def activate_model_version(city_id: str, model_key: str, version: str, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Activate or roll back to a previously validated local model version."""
    city_dir = artifacts_root / city_id
    reg_file = city_dir / "registry.json"
    if not reg_file.exists():
        raise FileNotFoundError(f"No model registry for city {city_id}")
    model_file = city_dir / version / f"{model_key}.joblib"
    meta_file = city_dir / version / f"{model_key}_metadata.json"
    if not model_file.exists() or not meta_file.exists():
        raise FileNotFoundError(f"Model artifact {model_key} version {version} not found for {city_id}")

    reg = json.loads(reg_file.read_text(encoding="utf-8"))
    if model_key not in reg.get("models", {}):
        raise KeyError(f"Model key {model_key} not registered for {city_id}")
    reg["models"][model_key]["active_version"] = version
    reg["models"][model_key]["latest_metadata"] = str(meta_file)
    reg_file.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    load_model_bundle.cache_clear()
    return json.loads(meta_file.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def load_model_bundle(city_id: str, model_key: str, version: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and cache a trusted local joblib model bundle and its metadata."""
    city_dir = ARTIFACTS_DIR / city_id
    reg_file = city_dir / "registry.json"
    if not reg_file.exists():
        raise FileNotFoundError(f"Model registry missing for {city_id}")
    reg = json.loads(reg_file.read_text(encoding="utf-8"))
    minfo = reg.get("models", {}).get(model_key)
    if not minfo:
        raise FileNotFoundError(f"Model {model_key} not found for {city_id}")
    ver = version or minfo["active_version"]
    bundle_path = city_dir / ver / f"{model_key}.joblib"
    meta_path = city_dir / ver / f"{model_key}_metadata.json"
    bundle = joblib.load(bundle_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return bundle, meta


def predict_bengaluru_area(
    area_name: str,
    road_name: str | None,
    target_date: date,
    hour: int = 9,
    weather: str = "Clear",
    roadwork: str = "No",
    junctions_df: pd.DataFrame | None = None,
    area_coords: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Generate both daily area/road ML prediction and hourly BTP junction profile prediction for Bengaluru."""
    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    supported_areas = bundle["supported_areas"]
    if area_name not in supported_areas:
        raise ValueError(f"Unsupported Bengaluru area '{area_name}'. Supported: {supported_areas}")

    roads_for_area = bundle["supported_roads"].get(area_name, [])
    chosen_road = road_name if road_name in roads_for_area else (roads_for_area[0] if roads_for_area else "")

    cal = compute_calendar_flags(target_date, subdiv="KA")
    dow = cal["day_of_week"]
    month = cal["month"]
    row = pd.DataFrame([{
        "area_name": area_name,
        "road_name": chosen_road,
        "weather": weather,
        "day_of_week": dow,
        "day_of_month": cal["day_of_month"],
        "month": month,
        "is_weekend": int(cal["is_weekend"]),
        "sin_dow": math.sin(2 * math.pi * dow / 7.0),
        "cos_dow": math.cos(2 * math.pi * dow / 7.0),
        "sin_month": math.sin(2 * math.pi * (month - 1) / 12.0),
        "cos_month": math.cos(2 * math.pi * (month - 1) / 12.0),
        "is_holiday": int(cal["is_holiday"]),
        "is_pre_holiday": int(cal["is_pre_holiday"]),
        "is_post_holiday": int(cal["is_post_holiday"]),
        "is_long_weekend": int(cal["is_long_weekend"]),
        "has_roadwork": 1 if str(roadwork).lower() == "yes" else 0,
    }])

    pred_cong = float(np.clip(bundle["congestion_model"].predict(row[bundle["feature_cols"]])[0], 0.0, 100.0))
    pred_vol = float(np.clip(bundle["volume_model"].predict(row[bundle["feature_cols"]])[0], 0.0, 150000.0))
    daily_cat = classify_congestion_from_score(pred_cong)

    # Also evaluate hourly junction model near area coordinates if available
    hourly_jam_pct = None
    hourly_cat = None
    hourly_model_meta = None
    if area_coords is not None:
        try:
            h_bundle, h_meta = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
            lat, lon = area_coords
            corridor = "Non-corridor"
            ps = "Unknown"
            if junctions_df is not None and not junctions_df.empty:
                dists = np.hypot(junctions_df["lat"] - lat, junctions_df["lon"] - lon)
                nearest = junctions_df.iloc[int(dists.idxmin())]
                corridor = str(nearest.get("corridor") or "Non-corridor")
                ps = str(nearest.get("police_station") or "Unknown")
            h_row = pd.DataFrame([{
                "corridor": corridor,
                "police_station": ps,
                "lat": lat,
                "lon": lon,
                "day_of_week": dow,
                "hour": int(hour),
                "is_weekend": int(cal["is_weekend"]),
                "is_morning_peak": int(8 <= hour <= 11),
                "is_evening_peak": int(17 <= hour <= 20),
                "sin_hour": math.sin(2 * math.pi * hour / 24.0),
                "cos_hour": math.cos(2 * math.pi * hour / 24.0),
                "sin_dow": math.sin(2 * math.pi * dow / 7.0),
                "cos_dow": math.cos(2 * math.pi * dow / 7.0),
            }])
            hourly_jam_pct = float(np.clip(h_bundle["model"].predict(h_row[h_bundle["feature_cols"]])[0], 0.0, 100.0))
            # Classify jam share pct: <10% LOW, 10-25% NEUTRAL, >=25% HIGH
            if hourly_jam_pct < 10.0:
                hourly_cat = "LOW"
            elif hourly_jam_pct < 25.0:
                hourly_cat = "NEUTRAL"
            else:
                hourly_cat = "HIGH"
            hourly_model_meta = h_meta
        except FileNotFoundError:
            pass

    return {
        "city_id": "bengaluru",
        "area_name": area_name,
        "road_name": chosen_road,
        "date": target_date.isoformat(),
        "hour": int(hour),
        "predicted_congestion_level": round(pred_cong, 2),
        "predicted_traffic_volume": int(round(pred_vol)),
        "category": daily_cat,
        "daily_category": daily_cat,
        "hourly_junction_jam_share_pct": round(hourly_jam_pct, 2) if hourly_jam_pct is not None else None,
        "hourly_category": hourly_cat,
        "uncertainty_p80": bundle.get("residual_p80"),
        "calendar": cal,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("version"),
        "hourly_model_name": hourly_model_meta.get("model_name") if hourly_model_meta else None,
        "limitations": meta.get("known_limitations", []),
    }


def predict_segment_city_area(
    city_id: str,
    segment_row: dict[str, Any],
    target_date: date,
    hour: int = 9,
    subdiv: str = "TN",
) -> dict[str, Any]:
    """Predict hourly speed and congestion category for a GeoJSON speed city segment/corridor."""
    bundle, meta = load_model_bundle(city_id, f"{city_id}_hourly_speeds")
    cal = compute_calendar_flags(target_date, subdiv=subdiv)
    ff = float(segment_row.get("free_flow_kmph") or 25.0)
    row = pd.DataFrame([{
        "length_m": float(segment_row.get("length_m") or 500.0),
        "free_flow_kmph": ff,
        "lat": float(segment_row["lat"]),
        "lon": float(segment_row["lon"]),
        "hour": int(hour),
        "is_morning_peak": int(8 <= hour <= 11),
        "is_evening_peak": int(17 <= hour <= 20),
        "sin_hour": math.sin(2 * math.pi * hour / 24.0),
        "cos_hour": math.cos(2 * math.pi * hour / 24.0),
    }])
    pred_speed = float(np.clip(bundle["model"].predict(row[bundle["feature_cols"]])[0], 1.0, 120.0))
    cong_ratio = float(np.clip(1.0 - pred_speed / max(ff, 1.0), 0.0, 1.0))
    cat = classify_congestion_ratio(cong_ratio)
    return {
        "city_id": city_id,
        "area_name": segment_row.get("segment_name") or segment_row.get("from_stop"),
        "segment_id": segment_row.get("segment_id"),
        "date": target_date.isoformat(),
        "hour": int(hour),
        "predicted_speed_kmph": round(pred_speed, 2),
        "free_flow_kmph": round(ff, 2),
        "predicted_congestion_ratio": round(cong_ratio, 4),
        "predicted_congestion_level": round(cong_ratio * 100.0, 1),
        "category": cat,
        "uncertainty_p80_kmph": bundle.get("residual_p80"),
        "calendar": cal,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("version"),
        "limitations": meta.get("known_limitations", []),
    }
