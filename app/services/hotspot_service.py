"""Traffic hotspot clustering & ranking service."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd

from app.config import DATA_DIR


@lru_cache(maxsize=2)
def _load_hotspots_df() -> pd.DataFrame:
    p = DATA_DIR / "metadata" / "bengaluru_hotspots_clustered.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def get_hotspots_for_city(city_id: str, limit: int = 120) -> dict[str, Any]:
    if city_id == "bengaluru":
        df = _load_hotspots_df()
        rep_path = DATA_DIR / "metadata" / "hotspot_clustering_report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
        if df.empty:
            return {"city_id": city_id, "available": False, "hotspots": []}
        sub = df.head(limit)
        return {
            "city_id": city_id,
            "available": True,
            "clustering_summary": {
                "selected_k": rep.get("selected_k"),
                "silhouette_score": rep.get("selected_silhouette_score"),
                "clusters": rep.get("clusters", []),
                "scoring_formula": rep.get("scoring_formula"),
            },
            "hotspots": sub.to_dict(orient="records"),
        }

    # For segment speed cities, return highest recurring congestion corridor segments
    seg_csv = DATA_DIR / "processed" / city_id / f"{city_id}_segments.csv"
    if not seg_csv.exists():
        return {"city_id": city_id, "available": False, "hotspots": []}
    sdf = pd.read_csv(seg_csv)
    top = sdf.sort_values("congestion_ratio", ascending=False).head(limit)
    items = []
    for rank, (_, r) in enumerate(top.iterrows(), start=1):
        items.append({
            "hotspot_rank": rank,
            "name": r["segment_name"],
            "corridor": f"{r['from_stop']} -> {r['to_stop']}",
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "congestion_pct": round(float(r["congestion_ratio"]) * 100.0, 1),
            "typical_speed_kmph": float(r["typical_speed_kmph"]),
            "free_flow_kmph": float(r["free_flow_kmph"]),
            "cluster_label": r["congestion_category"],
        })
    return {
        "city_id": city_id,
        "available": True,
        "clustering_summary": {"note": "Ranked by corridor congestion ratio (1 - typical_speed / free_flow_speed)."},
        "hotspots": items,
    }
