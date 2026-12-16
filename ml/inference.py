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

from ml.config import (
    BENGALURU_DATASET_COVERAGE,
    CONGESTION_THRESHOLDS,
    assess_data_confidence,
    classify_congestion_level,
    congestion_band_label,
)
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
    target_d = date.fromisoformat(str(cal["date"])[:10])
    doy = float(target_d.timetuple().tm_yday)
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
        "sin_doy": math.sin(2 * math.pi * doy / 365.25),
        "cos_doy": math.cos(2 * math.pi * doy / 365.25),
        "is_holiday": int(cal["is_holiday"]),
        "is_pre_holiday": int(cal["is_pre_holiday"]),
        "is_post_holiday": int(cal["is_post_holiday"]),
        "is_pre_festival_window": int(cal.get("is_pre_festival_window", cal["is_pre_holiday"])),
        "is_post_festival_window": int(cal.get("is_post_festival_window", cal["is_post_holiday"])),
        "days_until_next_holiday": int(cal.get("days_until_next_holiday", 60)),
        "days_since_prev_holiday": int(cal["days_since_prev_holiday"]) if "days_since_prev_holiday" in cal else 60,
        "is_long_weekend": int(cal["is_long_weekend"]),
        "consecutive_off_days": int(cal.get("consecutive_off_days", 0)),
        "is_first_working_day_after_holiday": int(cal.get("is_first_working_day_after_holiday", 0)),
        "bridge_day": int(cal.get("is_possible_extended_weekend", 0)),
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


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = max(0.025, min(0.975, float(p)))
    return math.log(pc / (1.0 - pc))


def _build_smoothed_logit_24h_curve(
    daily_baseline: float,
    jam_map: dict[int, float] | None,
    cal: dict[str, Any],
    beta: float = 1.25,
    eps: float = 0.25,
) -> dict[int, float]:
    """Build 24h congestion curve in logit space anchored on active daytime hours (08:00..21:00).

    Kaggle daily congestion targets measure corridor daytime bottlenecks (heavily saturated near 100.0
    in dense areas such as Koramangala), whereas BTP 168-hour telemetry captures overnight vs peak
    intensity ratios (~0.8% jam share at 00:00 vs ~25% at 18:00 in Koramangala). Anchoring the
    08:00..21:00 active-commuting mean to ``daily_baseline`` prevents 12:00 AM–5:00 AM from being
    artificially dragged into HIGH bottlenecks while preserving each corridor's true BTP midnight vs
    morning vs evening shape.
    """
    daily_clamped = float(np.clip(daily_baseline, 5.0, 98.5))
    if not jam_map:
        return {h: daily_clamped for h in range(24)}

    sm_jam: list[float] = []
    for h in range(24):
        j_prev = float(jam_map.get((h - 1) % 24, 0.5))
        j_curr = float(jam_map.get(h, 0.5))
        j_next = float(jam_map.get((h + 1) % 24, 0.5))
        smoothed = 0.10 * max(0.0, j_prev) + 0.80 * max(0.0, j_curr) + 0.10 * max(0.0, j_next)
        # Mild smooth cosine gradient across zero-sensor night hours avoids artificial flat integer ties
        overnight_grad = 0.04 * math.cos(2.0 * math.pi * (h - 16) / 24.0) if (h < 6 or h >= 22) else 0.0
        sm_jam.append(math.log((smoothed + eps) / 100.0) + overnight_grad)

    daytime_anchor = sum(sm_jam[h] for h in range(8, 22)) / 14.0
    offsets = [beta * (rz - daytime_anchor) for rz in sm_jam]

    target_p = daily_clamped / 100.0
    base_logit = _logit(target_p)
    lo, hi = -4.0, 4.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        avg_day = sum(_sigmoid(base_logit + mid + offsets[h]) for h in range(8, 22)) / 14.0
        if avg_day < target_p:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)

    return {
        h: float(np.clip(_sigmoid(base_logit + delta + offsets[h]) * 100.0, 2.0, 99.6))
        for h in range(24)
    }


def _compute_unified_hour_score(
    daily_baseline: float,
    hourly_jam_pct: float | None,
    hour: int,
    cal: dict[str, Any],
    weather: str = "Clear",
    roadwork: str = "No",
    area_daytime_anchor: float | None = None,
    jam_map: dict[int, float] | None = None,
) -> float:
    """Compatibility wrapper returning a single hour score from the mean-constrained logit 24h curve."""
    if jam_map:
        curve = _build_smoothed_logit_24h_curve(daily_baseline, jam_map, cal)
        return float(curve.get(int(hour), daily_baseline))
    if hourly_jam_pct is None:
        return float(np.clip(daily_baseline, 0.0, 100.0))
    synth_map = {h: (hourly_jam_pct if h == int(hour) else (area_daytime_anchor or 10.0)) for h in range(24)}
    curve = _build_smoothed_logit_24h_curve(daily_baseline, synth_map, cal)
    return float(curve.get(int(hour), daily_baseline))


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


def _daily_point_interval_and_prob(
    bundle: dict[str, Any],
    df_in: pd.DataFrame,
    is_area_avg: bool,
) -> tuple[float, float, float, float, float]:
    """Return (daily_point, daily_vol, q_low, q_high, prob_high) supporting v2 CQR & legacy v1 fallback."""
    fcols = bundle["feature_cols"]
    pts = np.clip(bundle["congestion_model"].predict(df_in[fcols]), 0.0, 100.0)
    vols = np.clip(bundle["volume_model"].predict(df_in[fcols]), 0.0, 150000.0)
    daily_point = float(pts.mean() if is_area_avg else pts[0])
    daily_vol = float(vols.mean() if is_area_avg else vols[0])

    pad = float(bundle.get("conformal_pad", 0.0) or 0.0)
    if "q10_model" in bundle and "q90_model" in bundle:
        p10 = np.clip(bundle["q10_model"].predict(df_in[fcols]), 0.0, 100.0)
        p90 = np.clip(bundle["q90_model"].predict(df_in[fcols]), 0.0, 100.0)
        raw_lo = float(p10.mean() if is_area_avg else p10[0])
        raw_hi = float(p90.mean() if is_area_avg else p90[0])
        lo = max(0.0, min(daily_point, min(raw_lo, raw_hi) - pad))
        hi = min(100.0, max(daily_point, max(raw_lo, raw_hi) + pad))
    else:
        r80 = float(bundle.get("residual_p80") or 18.0)
        lo = max(0.0, daily_point - r80)
        hi = min(100.0, daily_point + r80)

    if "high_prob_model" in bundle:
        probs = np.clip(bundle["high_prob_model"].predict_proba(df_in[fcols])[:, 1], 0.0, 1.0)
        prob_high = float(probs.mean() if is_area_avg else probs[0])
    else:
        prob_high = float(np.clip(1.0 / (1.0 + math.exp(-(daily_point - CONGESTION_THRESHOLDS["NEUTRAL_MAX"]) / 8.0)), 0.02, 0.98))

    return daily_point, daily_vol, lo, hi, prob_high


def _lookup_typical_daily_and_n(
    bundle: dict[str, Any],
    area_name: str,
    road_name: str | None,
    roads_for_area: list[str],
    dow: int,
    fallback: float,
) -> tuple[float, int]:
    emp = bundle.get("empirical_tables") or {}
    ar_dow = emp.get("area_road_dow") or {}
    if road_name:
        rec = ar_dow.get(f"{area_name}|{road_name}|{dow}")
        if rec:
            return float(rec["mean"]), int(rec["n"])
        rec_ar = (emp.get("area_road") or {}).get(f"{area_name}|{road_name}")
        if rec_ar:
            return float(rec_ar["mean"]), int(rec_ar["n"])
    else:
        vals = [ar_dow[f"{area_name}|{rd}|{dow}"] for rd in roads_for_area if f"{area_name}|{rd}|{dow}" in ar_dow]
        if vals:
            return float(np.mean([v["mean"] for v in vals])), int(sum(v["n"] for v in vals))
        rec_ad = (emp.get("area_dow") or {}).get(f"{area_name}|{dow}")
        if rec_ad:
            return float(rec_ad["mean"]), int(rec_ad["n"])
    return float(fallback), 0


def _hourly_interval_bounds(
    hour_val: float,
    daily_point: float,
    daily_lo: float,
    daily_hi: float,
) -> tuple[float, float]:
    """Propagate CQR daily lower/upper spread smoothly to each hour on probability scale."""
    down_spread = max(3.5, daily_point - daily_lo)
    up_spread = max(3.5, daily_hi - daily_point)
    # Near boundaries, quantile bands compress naturally due to [0, 100] censoring
    lo_h = max(0.0, round(hour_val - down_spread * min(1.0, max(0.35, hour_val / max(daily_point, 1.0))), 1))
    hi_h = min(100.0, round(hour_val + up_spread * min(1.0, max(0.35, (100.0 - hour_val) / max(100.0 - daily_point, 1.0))), 1))
    return lo_h, max(lo_h, hi_h)


def _lookup_corridor_baseline_and_n(
    bundle: dict[str, Any],
    area_name: str,
    road_name: str | None,
    roads_for_area: list[str],
    fallback: float,
) -> tuple[float, int]:
    emp = bundle.get("empirical_tables") or {}
    ar_map = emp.get("area_road") or {}
    if road_name:
        rec = ar_map.get(f"{area_name}|{road_name}")
        if rec:
            return float(rec["mean"]), int(rec["n"])
    vals = [ar_map[f"{area_name}|{rd}"] for rd in roads_for_area if f"{area_name}|{rd}" in ar_map]
    if vals:
        return float(np.mean([v["mean"] for v in vals])), int(sum(v["n"] for v in vals))
    return float(fallback), 0


def _operational_context_deltas(weather: str, roadwork: str) -> tuple[float, float]:
    """Historical Kaggle weather/roadwork attributes yield zero holdout gain; surface as advisories only."""
    return 0.0, 0.0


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
    """Generate unified daily prediction, CQR interval, additive attribution components, and 24h logit curve."""
    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    supported_areas = bundle["supported_areas"]
    if area_name not in supported_areas:
        raise ValueError(f"Unsupported Bengaluru area '{area_name}'. Supported: {supported_areas}")

    roads_for_area = bundle["supported_roads"].get(area_name, [])
    chosen_road = road_name if road_name in roads_for_area else (roads_for_area[0] if roads_for_area else "")

    cal = compute_calendar_flags(target_date, subdiv="KA", override_holidays=custom_holidays)
    dow = int(cal["day_of_week"])

    is_area_avg = road_name is None and len(roads_for_area) > 1
    if is_area_avg:
        rows_area = [_build_daily_feature_dict(area_name, rd, cal, weather, roadwork) for rd in roads_for_area]
        df_in = pd.DataFrame(rows_area)
    else:
        df_in = pd.DataFrame([_build_daily_feature_dict(area_name, chosen_road, cal, weather, roadwork)])

    pred_cong_raw, pred_vol, daily_lo_raw, daily_hi_raw, daily_prob_high = _daily_point_interval_and_prob(
        bundle, df_in, is_area_avg=is_area_avg
    )
    w_adj, rw_adj = _operational_context_deltas(weather, roadwork)
    ctx_adj = w_adj + rw_adj
    pred_cong = float(np.clip(pred_cong_raw + ctx_adj, 0.0, 100.0))
    daily_lo = float(np.clip(daily_lo_raw + ctx_adj * 0.7, 0.0, 100.0))
    daily_hi = float(np.clip(daily_hi_raw + ctx_adj, 0.0, 100.0))
    daily_cat = classify_congestion_from_score(pred_cong)

    jam_map: dict[int, float] = {}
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
            hourly_model_meta = h_meta
        except FileNotFoundError:
            pass

    raw_curve_24 = _build_smoothed_logit_24h_curve(pred_cong_raw, jam_map, cal)
    curve_24 = {h: float(np.clip(raw_curve_24[h] + ctx_adj, 0.0, 100.0)) for h in range(24)}
    hr_i = max(0, min(23, int(hour)))
    unified_score = round(curve_24[hr_i], 1)
    unified_cat = classify_congestion_from_score(unified_score)
    h_lo, h_hi = _hourly_interval_bounds(unified_score, pred_cong, daily_lo, daily_hi)

    logit_p = _logit(daily_prob_high) + (_logit(unified_score / 100.0) - _logit(max(1.0, pred_cong_raw) / 100.0)) * 0.85
    hour_prob_high = round(_sigmoid(logit_p), 3)

    corridor_base, corridor_n = _lookup_corridor_baseline_and_n(
        bundle, area_name, road_name if road_name in roads_for_area else None, roads_for_area, pred_cong_raw
    )
    typical_daily, typ_n = _lookup_typical_daily_and_n(
        bundle, area_name, road_name if road_name in roads_for_area else None, roads_for_area, dow, pred_cong_raw
    )
    typical_curve = _build_smoothed_logit_24h_curve(typical_daily, jam_map, {**cal, "is_holiday": False})
    typical_hr = round(typical_curve[hr_i], 1)
    delta_typ = round(unified_score - typical_hr, 1)

    hourly_jam_pct = jam_map.get(hr_i)
    scope_label = (
        f"{area_name} — {chosen_road}"
        if (road_name and road_name in roads_for_area)
        else f"{area_name} (Area avg — all corridors)"
    )
    data_conf = assess_data_confidence(target_date, BENGALURU_DATASET_COVERAGE["end_date"])

    return {
        "city_id": "bengaluru",
        "area_name": area_name,
        "road_name": chosen_road if road_name is not None else ", ".join(roads_for_area),
        "selected_road": chosen_road if (road_name and road_name in roads_for_area) else None,
        "scope_label": scope_label,
        "date": target_date.isoformat(),
        "hour": hr_i,
        "predicted_congestion_level": unified_score,
        "daily_baseline_congestion": round(pred_cong, 1),
        "daily_raw_baseline": round(pred_cong_raw, 1),
        "corridor_baseline": round(corridor_base, 1),
        "corridor_sample_n": corridor_n,
        "weather_adj": round(w_adj, 1),
        "roadwork_adj": round(rw_adj, 1),
        "predicted_traffic_volume": int(round(pred_vol)),
        "category": unified_cat,
        "band_label": congestion_band_label(unified_cat),
        "daily_category": daily_cat,
        "interval_low": h_lo,
        "interval_high": h_hi,
        "nominal_interval_level": float(bundle.get("nominal_interval_level", 0.80)),
        "probability_high": hour_prob_high,
        "typical_for_this_time": typical_hr,
        "typical_sample_n": typ_n,
        "delta_vs_typical": delta_typ,
        "hourly_junction_jam_share_pct": round(hourly_jam_pct, 2) if hourly_jam_pct is not None else None,
        "hourly_category": unified_cat,
        "uncertainty_p80": round((h_hi - h_lo) / 2.0, 2),
        "hourly_24": [
            {
                "hour": h,
                "expected_value": round(curve_24[h], 1),
                "raw_expected_value": round(raw_curve_24[h], 1),
                "interval_low": _hourly_interval_bounds(round(curve_24[h], 1), pred_cong, daily_lo, daily_hi)[0],
                "interval_high": _hourly_interval_bounds(round(curve_24[h], 1), pred_cong, daily_lo, daily_hi)[1],
                "band": classify_congestion_from_score(curve_24[h]),
                "hourly_jam_share_pct": round(jam_map[h], 2) if h in jam_map else None,
            }
            for h in range(24)
        ],
        "calendar": cal,
        "data_confidence": data_conf,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("version"),
        "hourly_model_name": hourly_model_meta.get("model_name") if hourly_model_meta else None,
        "hourly_model_version": hourly_model_meta.get("version") if hourly_model_meta else None,
        "granularity_label": "Profile-based estimate (Daily Kaggle baseline + smoothed BTP 168-hr curve)",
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
    """Fast unified 24-hour prediction profile matching predict_bengaluru_area identically."""
    base = predict_bengaluru_area(
        area_name=area_name,
        road_name=road_name,
        target_date=target_date,
        hour=0,
        weather=weather,
        roadwork=roadwork,
        junctions_df=junctions_df,
        area_coords=area_coords,
        custom_holidays=custom_holidays,
    )
    results = []
    for pt in base["hourly_24"]:
        results.append({
            "hour": pt["hour"],
            "score": pt["expected_value"],
            "interval_low": pt["interval_low"],
            "interval_high": pt["interval_high"],
            "daily_baseline_congestion": base["daily_baseline_congestion"],
            "hourly_junction_jam_share_pct": pt["hourly_jam_share_pct"],
            "category": pt["band"],
            "daily_category": base["daily_category"],
            "model_version": base.get("model_version"),
            "hourly_model_version": base.get("hourly_model_version"),
            "calendar": base["calendar"],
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
    """Batch-predict every date in a calendar month consistently with the unified logit 24h model."""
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

    dow_jam_curves: dict[int, dict[int, float]] = {}
    if mode != "daily":
        probe_pts = _resolve_area_probe_points(area_name, None, None)
        if probe_pts:
            try:
                h_bundle, _ = load_model_bundle("bengaluru", "bengaluru_hourly_junctions")
                for dow in sorted({c["day_of_week"] for c in cals}):
                    dow_jam_curves[dow] = _evaluate_hourly_idw(
                        h_bundle=h_bundle,
                        junctions_df=junctions_df,
                        probe_points=probe_pts,
                        dow=dow,
                        hours=list(range(24)),
                        is_weekend=(dow >= 5),
                    )
            except FileNotFoundError:
                pass

    hr_i = max(0, min(23, int(hour)))
    out = []
    for cal, d_score in zip(cals, daily_scores):
        if mode == "daily":
            score = d_score
        else:
            jm = dow_jam_curves.get(cal["day_of_week"], {})
            curve = _build_smoothed_logit_24h_curve(d_score, jm, cal)
            score = curve.get(hr_i, d_score)
        score_r = round(float(score), 1)
        d_r = round(float(d_score), 1)
        out.append({
            "date": cal["date"],
            "calendar": cal,
            "daily_score": d_r,
            "predicted_score": score_r,
            "category": classify_congestion_from_score(score_r),
            "daily_category": classify_congestion_from_score(d_r),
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
