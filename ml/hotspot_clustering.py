"""Congestion hotspot ranking and K-Means clustering on Bengaluru Traffic Police junctions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def analyze_bengaluru_hotspots(junctions_csv: Path, output_dir: Path) -> dict[str, Any]:
    """Evaluate K-Means clusters (k=2..7) using Silhouette Score and rank recurring congestion hotspots."""
    df = pd.read_csv(junctions_csv)
    features = [
        "jam_share_pct",
        "peak_jam_share_pct",
        "typical_queue_m",
        "severe_or_high_pct",
        "recurring_pct",
        "alerts",
    ]
    X = df[features].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    silhouette_scores = {}
    best_k = 3
    best_score = -1.0
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        silhouette_scores[str(k)] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = k

    final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df["cluster_id"] = final_km.fit_predict(X_scaled)

    # Characterize clusters from actual mean jam_share_pct & severity (never hardcode cluster number!)
    cluster_means = df.groupby("cluster_id")[
        ["jam_share_pct", "peak_jam_share_pct", "typical_queue_m", "alerts"]
    ].mean()
    ordered_clusters = cluster_means.sort_values("jam_share_pct").index.tolist()

    tier_names = {}
    for rank, cid in enumerate(ordered_clusters):
        if rank == len(ordered_clusters) - 1:
            tier_names[cid] = "Severe Recurring Hotspot"
        elif rank == 0:
            tier_names[cid] = "Lower-Intensity Junction"
        else:
            tier_names[cid] = "Moderate / Peak-Sensitive Hotspot"

    df["cluster_label"] = df["cluster_id"].map(tier_names)

    # Transparent composite hotspot severity score (documented weights)
    # 0.40 * normalized jam_share_pct + 0.30 * normalized peak_jam_share_pct + 0.15 * normalized recurring_pct + 0.15 * normalized alerts
    def norm(col: pd.Series) -> pd.Series:
        rng = float(col.max() - col.min())
        return (col - col.min()) / rng if rng > 0 else col * 0.0

    df["hotspot_score"] = (
        0.40 * norm(df["jam_share_pct"])
        + 0.30 * norm(df["peak_jam_share_pct"])
        + 0.15 * norm(df["recurring_pct"])
        + 0.15 * norm(df["alerts"])
    ).round(4)

    # Decode peak_hour_of_week (0..167) into human-readable day and hour
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df["peak_day"] = df["peak_hour_of_week"].apply(lambda x: day_names[int(x) // 24 % 7])
    df["peak_hour"] = df["peak_hour_of_week"].apply(lambda x: int(x) % 24)

    df = df.sort_values("hotspot_score", ascending=False).reset_index(drop=True)
    df["hotspot_rank"] = np.arange(1, len(df) + 1)

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "bengaluru_hotspots_clustered.csv", index=False)

    cluster_summary = []
    for cid in ordered_clusters:
        sub = df[df["cluster_id"] == cid]
        cluster_summary.append({
            "cluster_id": int(cid),
            "label": tier_names[cid],
            "count": int(len(sub)),
            "mean_jam_share_pct": round(float(sub["jam_share_pct"].mean()), 2),
            "mean_peak_jam_share_pct": round(float(sub["peak_jam_share_pct"].mean()), 2),
            "mean_typical_queue_m": round(float(sub["typical_queue_m"].mean()), 1),
            "mean_alerts": round(float(sub["alerts"].mean()), 1),
        })

    report = {
        "total_junctions": int(len(df)),
        "features_used": features,
        "silhouette_scores_by_k": silhouette_scores,
        "selected_k": best_k,
        "selected_silhouette_score": round(best_score, 4),
        "scoring_formula": "0.40*norm(jam_share_pct) + 0.30*norm(peak_jam_share_pct) + 0.15*norm(recurring_pct) + 0.15*norm(alerts)",
        "clusters": cluster_summary,
        "top_10_hotspots": df.head(10)[
            ["hotspot_rank", "name", "corridor", "police_station", "jam_share_pct", "peak_jam_share_pct", "peak_day", "peak_hour", "typical_queue_m", "cluster_label", "hotspot_score"]
        ].to_dict(orient="records"),
    }
    (output_dir / "hotspot_clustering_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    rep = analyze_bengaluru_hotspots(
        base / "Data" / "processed" / "bengaluru" / "bengaluru_junctions.csv",
        base / "Data" / "metadata",
    )
    print("Selected k:", rep["selected_k"], "Silhouette:", rep["selected_silhouette_score"])
