"""Historical traffic analytics, statistical summaries, heatmaps, and CSV export service."""
from __future__ import annotations

import csv
import io
import json
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from app.config import DATA_DIR
from ml.feature_engineering import build_bengaluru_daily_features


@lru_cache(maxsize=4)
def _load_bengaluru_daily_enriched() -> pd.DataFrame:
    p = DATA_DIR / "processed" / "bengaluru" / "bengaluru_daily_clean.csv"
    df = pd.read_csv(p)
    df = build_bengaluru_daily_features(df, subdiv="KA")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date_dt"].dt.strftime("%Y-%m")
    return df


@lru_cache(maxsize=8)
def _load_city_hourly_speeds(city_id: str) -> pd.DataFrame:
    p = DATA_DIR / "processed" / city_id / f"{city_id}_hourly_speeds.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@lru_cache(maxsize=4)
def _load_bengaluru_junction_hourly() -> pd.DataFrame:
    p = DATA_DIR / "processed" / "bengaluru" / "bengaluru_junctions_hourly.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def get_analytics_summary(city_id: str, area_filter: str | None = None) -> dict[str, Any]:
    """Compute real descriptive statistics and congestion category distribution for the selected city."""
    if city_id == "bengaluru":
        df = _load_bengaluru_daily_enriched()
        if area_filter and area_filter in df["area_name"].values:
            df = df[df["area_name"] == area_filter]
        cats = df["congestion_category"].value_counts().to_dict()
        vol = df["traffic_volume"]
        cong = df["congestion_level"]
        spd = df["avg_speed_kmph"]
        return {
            "city_id": city_id,
            "area_filter": area_filter,
            "record_count": int(len(df)),
            "date_range": f"{df['date'].min()} to {df['date'].max()}",
            "category_distribution": {k: int(cats.get(k, 0)) for k in ["LOW", "NEUTRAL", "HIGH"]},
            "statistics": {
                "congestion_level": {
                    "mean": round(float(cong.mean()), 2),
                    "median": round(float(cong.median()), 2),
                    "std": round(float(cong.std(ddof=1)), 2),
                    "min": round(float(cong.min()), 2),
                    "max": round(float(cong.max()), 2),
                    "p25": round(float(cong.quantile(0.25)), 2),
                    "p75": round(float(cong.quantile(0.75)), 2),
                    "p90": round(float(cong.quantile(0.90)), 2),
                },
                "traffic_volume": {
                    "mean": round(float(vol.mean()), 1),
                    "median": round(float(vol.median()), 1),
                    "std": round(float(vol.std(ddof=1)), 1),
                    "min": int(vol.min()),
                    "max": int(vol.max()),
                },
                "avg_speed_kmph": {
                    "mean": round(float(spd.mean()), 2),
                    "median": round(float(spd.median()), 2),
                    "std": round(float(spd.std(ddof=1)), 2),
                    "min": round(float(spd.min()), 2),
                    "max": round(float(spd.max()), 2),
                },
            },
        }

    hdf = _load_city_hourly_speeds(city_id)
    if hdf.empty:
        return {"city_id": city_id, "record_count": 0, "error": "Dataset not available."}
    cats = hdf["congestion_category"].value_counts().to_dict()
    spd = hdf["speed_kmph"]
    cong = hdf["congestion_ratio"] * 100.0
    return {
        "city_id": city_id,
        "record_count": int(len(hdf)),
        "unique_segments": int(hdf["segment_id"].nunique()),
        "date_range": "Aggregated 24-hour corridor profile (no multi-year date span)",
        "category_distribution": {k: int(cats.get(k, 0)) for k in ["LOW", "NEUTRAL", "HIGH"]},
        "statistics": {
            "speed_kmph": {
                "mean": round(float(spd.mean()), 2),
                "median": round(float(spd.median()), 2),
                "std": round(float(spd.std(ddof=1)), 2),
                "min": round(float(spd.min()), 2),
                "max": round(float(spd.max()), 2),
            },
            "congestion_pct": {
                "mean": round(float(cong.mean()), 2),
                "median": round(float(cong.median()), 2),
                "p90": round(float(cong.quantile(0.90)), 2),
            },
        },
    }


def get_hourly_analytics(city_id: str) -> dict[str, Any]:
    if city_id == "bengaluru":
        jh = _load_bengaluru_junction_hourly()
        g = jh.groupby("hour")[["jam_share_pct"]].mean().reset_index()
        return {
            "city_id": city_id,
            "source": "Bengaluru Traffic Police 558 junctions (hourly jam share %)",
            "series": [{"hour": int(r["hour"]), "label": f"{int(r['hour']):02d}:00", "value": round(float(r["jam_share_pct"]), 2)} for _, r in g.iterrows()],
        }
    hdf = _load_city_hourly_speeds(city_id)
    g = hdf.groupby("hour")[["speed_kmph", "congestion_ratio"]].mean().reset_index()
    return {
        "city_id": city_id,
        "source": f"{city_id.title()} corridor hourly speed profiles",
        "series": [
            {
                "hour": int(r["hour"]),
                "label": f"{int(r['hour']):02d}:00",
                "speed_kmph": round(float(r["speed_kmph"]), 2),
                "value": round(float(r["congestion_ratio"]) * 100.0, 2),
            }
            for _, r in g.iterrows()
        ],
    }


def get_daily_analytics(city_id: str) -> dict[str, Any]:
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    if city_id == "bengaluru":
        df = _load_bengaluru_daily_enriched()
        g = df.groupby("day_of_week")[["congestion_level", "traffic_volume", "avg_speed_kmph"]].mean().reset_index()
        jh = _load_bengaluru_junction_hourly()
        jg = jh.groupby("day_of_week")["jam_share_pct"].mean().to_dict()
        return {
            "city_id": city_id,
            "series": [
                {
                    "day_index": int(r["day_of_week"]),
                    "day": day_names[int(r["day_of_week"])],
                    "congestion_level": round(float(r["congestion_level"]), 2),
                    "traffic_volume": round(float(r["traffic_volume"]), 1),
                    "avg_speed_kmph": round(float(r["avg_speed_kmph"]), 2),
                    "btp_jam_share_pct": round(float(jg.get(int(r["day_of_week"]), 0.0)), 2),
                }
                for _, r in g.iterrows()
            ],
        }
    return {
        "city_id": city_id,
        "series": [],
        "note": f"Day-of-week breakdown is unavailable because {city_id.title()}'s GeoJSON contains a single 24-hour typical profile.",
    }


def get_monthly_analytics(city_id: str) -> dict[str, Any]:
    if city_id != "bengaluru":
        return {"city_id": city_id, "series": [], "note": "Monthly trend requires multi-year dated observations (available for Bengaluru)."}
    df = _load_bengaluru_daily_enriched()
    g = df.groupby("year_month")[["congestion_level", "traffic_volume", "avg_speed_kmph"]].mean().reset_index()
    return {
        "city_id": city_id,
        "series": [
            {
                "month": r["year_month"],
                "congestion_level": round(float(r["congestion_level"]), 2),
                "traffic_volume": round(float(r["traffic_volume"]), 1),
                "avg_speed_kmph": round(float(r["avg_speed_kmph"]), 2),
            }
            for _, r in g.iterrows()
        ],
    }


def get_location_comparison(city_id: str) -> dict[str, Any]:
    if city_id == "bengaluru":
        df = _load_bengaluru_daily_enriched()
        g = (
            df.groupby("area_name")
            .agg(
                observations=("date", "count"),
                mean_congestion=("congestion_level", "mean"),
                mean_volume=("traffic_volume", "mean"),
                mean_speed=("avg_speed_kmph", "mean"),
                high_pct=("congestion_category", lambda s: (s == "HIGH").mean() * 100.0),
            )
            .reset_index()
            .sort_values("mean_congestion", ascending=False)
        )
        return {
            "city_id": city_id,
            "locations": [
                {
                    "name": r["area_name"],
                    "observations": int(r["observations"]),
                    "mean_congestion": round(float(r["mean_congestion"]), 2),
                    "mean_volume": round(float(r["mean_volume"]), 1),
                    "mean_speed_kmph": round(float(r["mean_speed"]), 2),
                    "high_congestion_pct": round(float(r["high_pct"]), 1),
                }
                for _, r in g.iterrows()
            ],
        }
    p = DATA_DIR / "processed" / city_id / f"{city_id}_segments.csv"
    sdf = pd.read_csv(p)
    top = sdf.sort_values("congestion_ratio", ascending=False).head(15)
    return {
        "city_id": city_id,
        "locations": [
            {
                "name": r["segment_name"],
                "length_m": float(r["length_m"]),
                "mean_congestion": round(float(r["congestion_ratio"]) * 100.0, 1),
                "mean_speed_kmph": float(r["typical_speed_kmph"]),
                "free_flow_kmph": float(r["free_flow_kmph"]),
            }
            for _, r in top.iterrows()
        ],
    }


def get_holiday_analytics(city_id: str) -> dict[str, Any]:
    if city_id != "bengaluru":
        return {
            "city_id": city_id,
            "available": False,
            "note": f"Holiday traffic comparison requires dated historical records; {city_id.title()}'s dataset contains aggregated 24-hour profiles.",
        }
    df = _load_bengaluru_daily_enriched()
    groups = {
        "Regular Weekday": df[(df["is_weekend"] == 0) & (df["is_holiday"] == 0) & (df["is_pre_holiday"] == 0) & (df["is_post_holiday"] == 0)],
        "Weekend": df[(df["is_weekend"] == 1) & (df["is_holiday"] == 0)],
        "Official Holiday": df[df["is_holiday"] == 1],
        "Pre-Holiday": df[df["is_pre_holiday"] == 1],
        "Post-Holiday": df[df["is_post_holiday"] == 1],
        "Long Weekend": df[df["is_long_weekend"] == 1],
    }
    rows = []
    for label, sub in groups.items():
        if sub.empty:
            continue
        rows.append({
            "group": label,
            "observations": int(len(sub)),
            "mean_congestion": round(float(sub["congestion_level"].mean()), 2),
            "mean_volume": round(float(sub["traffic_volume"].mean()), 1),
            "mean_speed_kmph": round(float(sub["avg_speed_kmph"].mean()), 2),
        })
    return {"city_id": city_id, "available": True, "comparison": rows}


def get_hour_by_day_heatmap(city_id: str) -> dict[str, Any]:
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    if city_id == "bengaluru":
        jh = _load_bengaluru_junction_hourly()
        piv = jh.pivot_table(index="day_of_week", columns="hour", values="jam_share_pct", aggfunc="mean").round(1)
        matrix = []
        for d in range(7):
            row_vals = [float(piv.loc[d, h]) if (d in piv.index and h in piv.columns) else 0.0 for h in range(24)]
            matrix.append({"day": day_names[d], "hours": row_vals})
        return {"city_id": city_id, "metric": "Mean Junction Jam Share (%)", "matrix": matrix}

    hdf = _load_city_hourly_speeds(city_id)
    g = hdf.groupby("hour")["congestion_ratio"].mean()
    row_vals = [round(float(g.get(h, 0.0)) * 100.0, 1) for h in range(24)]
    return {
        "city_id": city_id,
        "metric": "Mean Corridor Congestion Ratio (%) — Typical Day",
        "matrix": [{"day": "Typical Day", "hours": row_vals}],
    }


def export_analytics_csv(city_id: str) -> str:
    """Export city location comparison & summary metrics as CSV."""
    comp = get_location_comparison(city_id)
    rows = comp.get("locations", [])
    buf = io.StringIO()
    if not rows:
        return "city_id,note\n" + f"{city_id},No rows available\n"
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
