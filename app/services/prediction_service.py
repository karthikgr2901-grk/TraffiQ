"""Traffic prediction and peak-hour analysis service backed by trained ML artifacts."""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from app.config import DATA_DIR
from app.db import get_db
from ml.inference import predict_bengaluru_area, predict_segment_city_area
from ml.preprocessing import BENGALURU_AREA_COORDS


@lru_cache(maxsize=8)
def _load_junctions_df() -> pd.DataFrame:
    p = DATA_DIR / "processed" / "bengaluru" / "bengaluru_junctions.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@lru_cache(maxsize=8)
def _load_segments_df(city_id: str) -> pd.DataFrame:
    p = DATA_DIR / "processed" / city_id / f"{city_id}_segments.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _parse_date(date_str: str | None) -> date:
    if not date_str:
        return date.today()
    return date.fromisoformat(str(date_str)[:10])


def predict_for_city_location(
    city_id: str,
    area_name: str,
    road_name: str | None = None,
    date_str: str | None = None,
    hour: int = 9,
    weather: str = "Clear",
    roadwork: str = "No",
) -> dict[str, Any]:
    """Generate validated ML prediction, historical context, and active incidents for a city location."""
    target_date = _parse_date(date_str)
    hour = max(0, min(23, int(hour)))
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        raise ValueError(f"Unknown city '{city_id}'.")
    if city["availability_status"] != "active":
        raise ValueError(f"City '{city['name']}' is not currently prediction-enabled.")

    if city_id == "bengaluru":
        coords_info = BENGALURU_AREA_COORDS.get(area_name)
        coords = (coords_info["lat"], coords_info["lon"]) if coords_info else None
        jdf = _load_junctions_df()
        pred = predict_bengaluru_area(
            area_name=area_name,
            road_name=road_name,
            target_date=target_date,
            hour=hour,
            weather=weather,
            roadwork=roadwork,
            junctions_df=jdf,
            area_coords=coords,
        )
        # Historical area baseline from cleaned CSV
        b_csv = DATA_DIR / "processed" / "bengaluru" / "bengaluru_daily_clean.csv"
        if b_csv.exists():
            bdf = pd.read_csv(b_csv)
            sub = bdf[bdf["area_name"] == area_name]
            if road_name and (sub["road_name"] == road_name).any():
                sub = sub[sub["road_name"] == road_name]
            if not sub.empty:
                pred["historical_summary"] = {
                    "sample_count": int(len(sub)),
                    "mean_congestion": round(float(sub["congestion_level"].mean()), 2),
                    "mean_volume": int(round(float(sub["traffic_volume"].mean()))),
                    "mean_speed_kmph": round(float(sub["avg_speed_kmph"].mean()), 2),
                    "high_congestion_share_pct": round(float((sub["congestion_category"] == "HIGH").mean() * 100), 1),
                }
        pred["data_status"] = "ML Model Forecast (Daily Kaggle Baseline + Hourly BTP Junction Profile)"
    else:
        sdf = _load_segments_df(city_id)
        if sdf.empty:
            raise ValueError(f"No validated segment data available for {city_id}.")
        match = sdf[(sdf["segment_name"] == area_name) | (sdf["segment_id"] == area_name) | (sdf["from_stop"] == area_name)]
        if match.empty:
            match = sdf[sdf["segment_name"].str.contains(str(area_name), case=False, na=False)]
        if match.empty:
            raise ValueError(f"Location '{area_name}' was not found in {city['name']} validated corridors.")
        seg_row = match.iloc[0].to_dict()
        pred = predict_segment_city_area(
            city_id=city_id,
            segment_row=seg_row,
            target_date=target_date,
            hour=hour,
            subdiv=city["holiday_region"],
        )
        pred["historical_summary"] = {
            "segment_length_m": float(seg_row["length_m"]),
            "free_flow_kmph": float(seg_row["free_flow_kmph"]),
            "typical_speed_kmph": float(seg_row["typical_speed_kmph"]),
            "typical_congestion_pct": round(float(seg_row["congestion_ratio"]) * 100, 1),
        }
        pred["data_status"] = "ML Model Forecast (Corridor Segment Speed Profile)"

    # Attach active verified incidents affecting this city / area
    inc_rows = db.execute(
        """
        SELECT id, title, category, severity, affected_area, affected_road, status, start_datetime, end_datetime, diversion_details, source_name, source_url
        FROM traffic_incidents
        WHERE city_id = ? AND status IN ('active', 'scheduled')
        ORDER BY CASE severity WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END
        """,
        (city_id,),
    ).fetchall()
    relevant_incidents = []
    for r in inc_rows:
        rd = dict(r)
        if not area_name or area_name.lower() in (rd.get("affected_area") or "").lower() or (rd.get("affected_area") or "").lower() in area_name.lower():
            relevant_incidents.append(rd)
    pred["relevant_incidents"] = relevant_incidents
    pred["city_active_incidents_count"] = len(inc_rows)
    return pred


def get_hourly_profile_and_best_time(
    city_id: str,
    area_name: str,
    date_str: str | None = None,
    road_name: str | None = None,
    start_hour: int = 6,
    end_hour: int = 22,
) -> dict[str, Any]:
    """Compute hour-by-hour predictions (0..23) and identify morning peak, evening peak, and best departure window."""
    target_date = _parse_date(date_str)
    hourly_points = []
    for hr in range(24):
        res = predict_for_city_location(
            city_id=city_id,
            area_name=area_name,
            road_name=road_name,
            date_str=target_date.isoformat(),
            hour=hr,
        )
        if city_id == "bengaluru":
            score = res.get("hourly_junction_jam_share_pct")
            if score is None:
                score = res["predicted_congestion_level"]
            cat = res.get("hourly_category") or res["category"]
            metric_label = "Junction Jam Share (%)"
        else:
            score = res["predicted_congestion_level"]
            cat = res["category"]
            metric_label = "Congestion Index (%)"
        hourly_points.append({
            "hour": hr,
            "label": f"{hr:02d}:00",
            "score": round(float(score), 2),
            "category": cat,
            "predicted_speed_kmph": res.get("predicted_speed_kmph"),
            "daily_congestion_level": res.get("predicted_congestion_level"),
        })

    morning = [p for p in hourly_points if 6 <= p["hour"] <= 12]
    evening = [p for p in hourly_points if 16 <= p["hour"] <= 22]
    window = [p for p in hourly_points if start_hour <= p["hour"] <= end_hour] or hourly_points

    morning_peak = max(morning, key=lambda p: p["score"])
    evening_peak = max(evening, key=lambda p: p["score"])
    highest_slot = max(hourly_points, key=lambda p: p["score"])
    lowest_slot = min(window, key=lambda p: p["score"])

    # Best consecutive 2-hour window within requested departure range
    best_window = lowest_slot["label"]
    if len(window) >= 2:
        pairs = [
            (window[i], window[i + 1], (window[i]["score"] + window[i + 1]["score"]) / 2.0)
            for i in range(len(window) - 1)
        ]
        best_pair = min(pairs, key=lambda x: x[2])
        best_window = f"{best_pair[0]['label']} - {best_pair[1]['hour'] + 1:02d}:00"

    return {
        "city_id": city_id,
        "area_name": area_name,
        "road_name": road_name,
        "date": target_date.isoformat(),
        "metric_label": metric_label,
        "granularity_note": (
            "Hourly Bengaluru pattern uses the BTP 168-hr junction jam-share ML model for the selected area coordinates; daily CSV model captures location baseline."
            if city_id == "bengaluru"
            else "Hourly pattern uses the city's corridor segment speed ML model across hours 00:00-23:00."
        ),
        "hourly": hourly_points,
        "morning_peak": morning_peak,
        "evening_peak": evening_peak,
        "highest_period": highest_slot,
        "lowest_period": lowest_slot,
        "recommended_departure_window": best_window,
    }
