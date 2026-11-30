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
from ml.preprocessing import BENGALURU_AREA_COORDS, BENGALURU_ROAD_COORDS, classify_congestion_from_score, classify_congestion_ratio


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
    try:
        from app.services.prediction_service import invalidate_prediction_cache
        invalidate_prediction_cache()
    except Exception:
        pass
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


def _build_daily_feature_dict(
    area_name: str,
    chosen_road: str,
    cal: dict[str, Any],
    weather: str = "Clear",
    roadwork: str = "No",
) -> dict[str, Any]:
    dow = int(cal["day_of_week"])
    month = int(cal["month"])
    return {
        "area_name": area_name,
        "road_name": chosen_road,
        "weather": weather,
        "season": cal.get("season", "Post-Monsoon"),
        "festival_category": cal.get("festival_category", "None"),
        "day_of_week": dow,
        "day_of_month": int(cal["day_of_month"]),
        "month": month,
        "week_of_year": int(cal.get("week_of_year", 1)),
        "is_weekend": int(cal["is_weekend"]),
        "is_working_day": int(cal.get("is_working_day", not cal["is_weekend"] and not cal["is_holiday"])),
        "sin_dow": math.sin(2 * math.pi * dow / 7.0),
        "cos_dow": math.cos(2 * math.pi * dow / 7.0),
        "sin_month": math.sin(2 * math.pi * (month - 1) / 12.0),
        "cos_month": math.cos(2 * math.pi * (month - 1) / 12.0),
        "is_holiday": int(cal["is_holiday"]),
        "is_pre_holiday": int(cal["is_pre_holiday"]),
        "is_post_holiday": int(cal["is_post_holiday"]),
        "is_pre_festival_window": int(cal.get("is_pre_festival_window", cal["is_pre_holiday"])),
        "is_post_festival_window": int(cal.get("is_post_festival_window", cal["is_post_holiday"])),
        "days_until_next_holiday": int(cal.get("days_until_next_holiday", 60)),
        "days_since_prev_holiday": int(cal.get("days_since_prev_holiday", 60)),
        "is_long_weekend": int(cal["is_long_weekend"]),
        "consecutive_off_days": int(cal.get("consecutive_off_days", 0)),
        "is_first_working_day_after_holiday": int(cal.get("is_first_working_day_after_holiday", 0)),
        "has_roadwork": 1 if str(roadwork).lower() == "yes" else 0,
    }


def _resolve_area_probe_points(
    area_name: str,
    road_name: str | None,
    area_coords: tuple[float, float] | None,
) -> list[tuple[float, float]]:
    """Return representative coordinates for area or specific road corridor."""
    if road_name and (area_name, road_name) in BENGALURU_ROAD_COORDS:
        return [BENGALURU_ROAD_COORDS[(area_name, road_name)]]
    road_pts = [pt for (a, _r), pt in BENGALURU_ROAD_COORDS.items() if a == area_name]
    if road_pts:
        return road_pts
    if area_coords is not None:
        return [area_coords]
    c = BENGALURU_AREA_COORDS.get(area_name)
    return [(c["lat"], c["lon"])] if c else []


def _compute_unified_hour_score(
    daily_baseline: float,
    hourly_jam_pct: float | None,
    hour: int,
    cal: dict[str, Any],
    weather: str = "Clear",
    roadwork: str = "No",
    area_daytime_anchor: float | None = None,
) -> float:
    """Blend Kaggle road baseline with per-area normalized BTP 168-hr junction curve and verified calendar context."""
    if hourly_jam_pct is None:
        return float(np.clip(daily_baseline, 0.0, 100.0))

    # Normalize relative to THAT area's own daytime junction rush intensity (not a fixed citywide 20%!)
    # This avoids permanently pinning outer-ring corridors (e.g. Electronic City / Whitefield) into LOW all day.
    anchor = max(3.5, float(area_daytime_anchor if area_daytime_anchor is not None else 12.0))
    rel_ratio = (max(float(hourly_jam_pct), 0.0) + 1.5) / (anchor + 1.5)
    hour_factor = 0.56 + 0.52 * min(1.30, rel_ratio ** 0.58)
    score = daily_baseline * hour_factor

    # Verified calendar modifiers (Karnataka holidays & weekends adjust rush shape transparently)
    if cal.get("is_holiday") or cal.get("day_of_week") == 6:
        if 6 <= hour <= 11:
            score *= 0.86
        elif 12 <= hour <= 16:
            score *= 0.94
        elif 17 <= hour <= 21:
            score *= 0.97
    elif cal.get("day_of_week") == 5:  # Saturday: softer morning rush, busy afternoon/evening shopping corridor
        if 6 <= hour <= 10:
            score *= 0.91
        elif 17 <= hour <= 21:
            score *= 1.03

    if str(weather).lower() in {"rain", "fog"}:
        score *= 1.05
    if str(roadwork).lower() == "yes":
        score += 5.0

    return float(np.clip(score, 6.0, 100.0))


def _evaluate_hourly_idw(
    h_bundle: dict[str, Any],
    junctions_df: pd.DataFrame | None,
    probe_points: list[tuple[float, float]],
    dow: int,
    hours: list[int],
    is_weekend: bool,
) -> dict[int, float]:
    """Evaluate active hourly junction ML model across K=5 nearest junctions per corridor probe point with IDW."""
    if not probe_points:
        return {}
    fcols = h_bundle["feature_cols"]
    model = h_bundle["model"]

    all_point_outputs: list[dict[int, float]] = []
    for lat, lon in probe_points:
        if junctions_df is not None and not junctions_df.empty:
            dlat = junctions_df["lat"] - lat
            dlon = junctions_df["lon"] - lon
            dists_km = np.hypot(dlat * 111.0, dlon * 108.0)
            k_idx = dists_km.nsmallest(min(5, len(junctions_df))).index
            weights = 1.0 / (dists_km.loc[k_idx].to_numpy(dtype=float) + 0.35)
            weights /= weights.sum()
            near = junctions_df.loc[k_idx]
            j_list = [
                (
                    str(row.get("corridor") or "Non-corridor"),
                    str(row.get("police_station") or "Unknown"),
                    float(row["lat"]),
                    float(row["lon"]),
                )
                for _, row in near.iterrows()
            ]
        else:
            weights = np.array([1.0], dtype=float)
            j_list = [("Non-corridor", "Unknown", lat, lon)]

        rows = []
        for hr in hours:
            for corr, ps, jlat, jlon in j_list:
                cd_lat = jlat - 12.9716
                cd_lon = jlon - 77.5946
                rows.append({
                    "corridor": corr,
                    "police_station": ps,
                    "lat": jlat,
                    "lon": jlon,
                    "dist_cbd_km": math.hypot(cd_lat * 111.0, cd_lon * 108.0),
                    "angle_cbd": math.atan2(cd_lat, cd_lon),
                    "day_of_week": int(dow),
                    "hour": int(hr),
                    "is_weekend": int(is_weekend),
                    "is_morning_peak": int(8 <= hr <= 11),
                    "is_evening_peak": int(17 <= hr <= 20),
                    "sin_hour": math.sin(2 * math.pi * hr / 24.0),
                    "cos_hour": math.cos(2 * math.pi * hr / 24.0),
                    "sin_dow": math.sin(2 * math.pi * dow / 7.0),
                    "cos_dow": math.cos(2 * math.pi * dow / 7.0),
                })

        df_in = pd.DataFrame(rows)
        preds = np.clip(model.predict(df_in[fcols]), 0.0, 100.0)
        k = len(j_list)
        pt_out: dict[int, float] = {}
        for idx_h, hr in enumerate(hours):
            chunk = preds[idx_h * k : (idx_h + 1) * k]
            pt_out[int(hr)] = float(np.clip(np.dot(weights, chunk), 0.0, 100.0))
        all_point_outputs.append(pt_out)

    merged: dict[int, float] = {}
    for hr in hours:
        merged[int(hr)] = float(np.mean([p[int(hr)] for p in all_point_outputs]))
    return merged


def _daytime_anchor_from_curve(jam_map: dict[int, float]) -> float:
    daytime_vals = [v for h, v in jam_map.items() if 8 <= h <= 20]
    if not daytime_vals:
        return 12.0
    return max(3.5, float(np.percentile(daytime_vals, 65)))


def predict_bengaluru_area(
    area_name: str,
    road_name: str | None,
    target_date: date,
    hour: int = 9,
    weather: str = "Clear",
    roadwork: str = "No",
    junctions_df: pd.DataFrame | None = None,
    area_coords: tuple[float, float] | None = None,
    custom_holidays: dict[date, str] | None = None,
) -> dict[str, Any]:
    """Generate both daily area/road ML prediction and hourly BTP junction profile prediction for Bengaluru."""
    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    supported_areas = bundle["supported_areas"]
    if area_name not in supported_areas:
        raise ValueError(f"Unsupported Bengaluru area '{area_name}'. Supported: {supported_areas}")

    roads_for_area = bundle["supported_roads"].get(area_name, [])
    chosen_road = road_name if road_name in roads_for_area else (roads_for_area[0] if roads_for_area else "")

    cal = compute_calendar_flags(target_date, subdiv="KA", override_holidays=custom_holidays)
    dow = cal["day_of_week"]

    # When area-level (road_name is None), average across the area's verified roads for daily baseline stability
    if road_name is None and len(roads_for_area) > 1:
        rows_area = [_build_daily_feature_dict(area_name, rd, cal, weather, roadwork) for rd in roads_for_area]
        df_area = pd.DataFrame(rows_area)
        pred_cong = float(np.clip(bundle["congestion_model"].predict(df_area[bundle["feature_cols"]]).mean(), 0.0, 100.0))
        pred_vol = float(np.clip(bundle["volume_model"].predict(df_area[bundle["feature_cols"]]).mean(), 0.0, 150000.0))
    else:
        row = pd.DataFrame([_build_daily_feature_dict(area_name, chosen_road, cal, weather, roadwork)])
        pred_cong = float(np.clip(bundle["congestion_model"].predict(row[bundle["feature_cols"]])[0], 0.0, 100.0))
        pred_vol = float(np.clip(bundle["volume_model"].predict(row[bundle["feature_cols"]])[0], 0.0, 150000.0))
    daily_cat = classify_congestion_from_score(pred_cong)

    # Evaluate hourly junction model across all 24h so the area's own daytime anchor normalizes cleanly
    hourly_jam_pct = None
    area_anchor = None
    hourly_model_meta = None
    probe_pts = _resolve_area_probe_points(area_name, road_name, area_coords)
    if probe_pts:
        try:
            h_bundle, h_meta = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
            jam_map = _evaluate_hourly_idw(
                h_bundle=h_bundle,
                junctions_df=junctions_df,
                probe_points=probe_pts,
                dow=dow,
                hours=list(range(24)),
                is_weekend=bool(cal["is_weekend"]),
            )
            hourly_jam_pct = jam_map.get(int(hour))
            area_anchor = _daytime_anchor_from_curve(jam_map)
            hourly_model_meta = h_meta
        except FileNotFoundError:
            pass

    unified_score = _compute_unified_hour_score(
        pred_cong, hourly_jam_pct, int(hour), cal, weather, roadwork, area_daytime_anchor=area_anchor
    )
    unified_cat = classify_congestion_from_score(unified_score)

    return {
        "city_id": "bengaluru",
        "area_name": area_name,
        "road_name": chosen_road if road_name is not None else ", ".join(roads_for_area),
        "date": target_date.isoformat(),
        "hour": int(hour),
        "predicted_congestion_level": round(unified_score, 2),
        "daily_baseline_congestion": round(pred_cong, 2),
        "predicted_traffic_volume": int(round(pred_vol)),
        "category": unified_cat,
        "daily_category": daily_cat,
        "hourly_junction_jam_share_pct": round(hourly_jam_pct, 2) if hourly_jam_pct is not None else None,
        "hourly_category": unified_cat,
        "uncertainty_p80": bundle.get("residual_p80"),
        "calendar": cal,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("version"),
        "hourly_model_name": hourly_model_meta.get("model_name") if hourly_model_meta else None,
        "hourly_model_version": hourly_model_meta.get("version") if hourly_model_meta else None,
        "granularity_label": "Daily Kaggle ML Baseline + BTP 168-hr Junction Profile Estimate",
        "limitations": meta.get("known_limitations", []),
    }


def predict_bengaluru_area_24h(
    area_name: str,
    road_name: str | None,
    target_date: date,
    weather: str = "Clear",
    roadwork: str = "No",
    junctions_df: pd.DataFrame | None = None,
    area_coords: tuple[float, float] | None = None,
    custom_holidays: dict[date, str] | None = None,
) -> list[dict[str, Any]]:
    """Fast vectorized 24-hour unified prediction profile for a Bengaluru area and date."""
    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    if area_name not in bundle["supported_areas"]:
        raise ValueError(f"Unsupported Bengaluru area '{area_name}'.")
    roads_for_area = bundle["supported_roads"].get(area_name, [])
    chosen_road = road_name if road_name in roads_for_area else (roads_for_area[0] if roads_for_area else "")
    cal = compute_calendar_flags(target_date, subdiv="KA", override_holidays=custom_holidays)

    if road_name is None and len(roads_for_area) > 1:
        df_in = pd.DataFrame([_build_daily_feature_dict(area_name, rd, cal, weather, roadwork) for rd in roads_for_area])
        daily_base = float(np.clip(bundle["congestion_model"].predict(df_in[bundle["feature_cols"]]).mean(), 0.0, 100.0))
    else:
        df_in = pd.DataFrame([_build_daily_feature_dict(area_name, chosen_road, cal, weather, roadwork)])
        daily_base = float(np.clip(bundle["congestion_model"].predict(df_in[bundle["feature_cols"]])[0], 0.0, 100.0))
    daily_cat = classify_congestion_from_score(daily_base)

    jam_map: dict[int, float] = {}
    h_meta: dict[str, Any] = {}
    area_anchor = None
    probe_pts = _resolve_area_probe_points(area_name, road_name, area_coords)
    if probe_pts:
        try:
            h_bundle, h_meta = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
            jam_map = _evaluate_hourly_idw(
                h_bundle=h_bundle,
                junctions_df=junctions_df,
                probe_points=probe_pts,
                dow=cal["day_of_week"],
                hours=list(range(24)),
                is_weekend=bool(cal["is_weekend"]),
            )
            area_anchor = _daytime_anchor_from_curve(jam_map)
        except FileNotFoundError:
            pass

    results = []
    for hr in range(24):
        jam = jam_map.get(hr)
        u_score = _compute_unified_hour_score(daily_base, jam, hr, cal, weather, roadwork, area_daytime_anchor=area_anchor)
        u_cat = classify_congestion_from_score(u_score)
        results.append({
            "hour": hr,
            "score": round(u_score, 2),
            "daily_baseline_congestion": round(daily_base, 2),
            "hourly_junction_jam_share_pct": round(jam, 2) if jam is not None else None,
            "category": u_cat,
            "daily_category": daily_cat,
            "model_version": meta.get("version"),
            "hourly_model_version": h_meta.get("version"),
            "calendar": cal,
        })
    return results


def predict_bengaluru_calendar_month_batch(
    area_name: str,
    dates: list[date],
    hour: int = 9,
    mode: str = "hour",
    junctions_df: pd.DataFrame | None = None,
    custom_holidays: dict[date, str] | None = None,
) -> list[dict[str, Any]]:
    """Batch-predict every date in a calendar month in two vectorized ML calls (no per-day loop)."""
    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    if area_name not in bundle["supported_areas"]:
        raise ValueError(f"Unsupported Bengaluru area '{area_name}'.")
    roads_for_area = bundle["supported_roads"].get(area_name, []) or [""]

    cals = [compute_calendar_flags(d, subdiv="KA", override_holidays=custom_holidays) for d in dates]
    rows = []
    for cal in cals:
        for rd in roads_for_area:
            rows.append(_build_daily_feature_dict(area_name, rd, cal, weather="Clear", roadwork="No"))
    df_batch = pd.DataFrame(rows)
    raw_daily_preds = np.clip(bundle["congestion_model"].predict(df_batch[bundle["feature_cols"]]), 0.0, 100.0)
    k_roads = len(roads_for_area)
    daily_scores = [float(np.mean(raw_daily_preds[i * k_roads : (i + 1) * k_roads])) for i in range(len(dates))]

    # Evaluate hourly curves once per unique day-of-week (0..6) when mode == 'hour'
    dow_jam_curves: dict[int, tuple[dict[int, float], float]] = {}
    if mode != "daily":
        probe_pts = _resolve_area_probe_points(area_name, None, None)
        if probe_pts:
            try:
                h_bundle, _ = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
                for dow in sorted({c["day_of_week"] for c in cals}):
                    jm = _evaluate_hourly_idw(
                        h_bundle=h_bundle,
                        junctions_df=junctions_df,
                        probe_points=probe_pts,
                        dow=dow,
                        hours=list(range(24)),
                        is_weekend=(dow >= 5),
                    )
                    dow_jam_curves[dow] = (jm, _daytime_anchor_from_curve(jm))
            except FileNotFoundError:
                pass

    out = []
    for cal, d_score in zip(cals, daily_scores):
        if mode == "daily":
            score = d_score
        else:
            jm, anchor = dow_jam_curves.get(cal["day_of_week"], ({}, None))
            jam_val = jm.get(int(hour))
            score = _compute_unified_hour_score(d_score, jam_val, int(hour), cal, area_daytime_anchor=anchor)
        out.append({
            "date": cal["date"],
            "calendar": cal,
            "daily_score": round(d_score, 2),
            "predicted_score": round(score, 2),
            "category": classify_congestion_from_score(score),
            "daily_category": classify_congestion_from_score(d_score),
            "model_version": meta.get("version"),
        })
    return out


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
