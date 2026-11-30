"""Centralized configuration for Bengaluru congestion thresholds, zones, and mapping cutoffs."""
from __future__ import annotations

# Documented congestion category cut-offs (0-100 scale):
# - LOW (< 50.0%): Light to flowing conditions; minimal signal delay.
# - NEUTRAL (50.0% to < 80.0%): Typical urban corridor load; expect moderate queueing at junctions.
# - HIGH (>= 80.0%): Heavy saturation / bottleneck conditions (matches Kaggle BTP heavy-jam regime).
CONGESTION_THRESHOLDS = {
    "LOW_MAX": 50.0,
    "NEUTRAL_MAX": 80.0,
    "MIN_SCORE": 0.0,
    "MAX_SCORE": 100.0,
}

# Bounding polygons (lat, lon vertices) around the 8 core Bengaluru dataset zones,
# with centroid + 12 km nearest-zone distance cutoff for coordinate-to-zone matching.
BENGALURU_ZONE_POLYGONS: dict[str, list[tuple[float, float]]] = {
    "M.G. Road": [(12.986, 77.590), (12.986, 77.628), (12.962, 77.628), (12.962, 77.590)],
    "Indiranagar": [(12.990, 77.628), (12.990, 77.665), (12.960, 77.665), (12.960, 77.628)],
    "Koramangala": [(12.952, 77.606), (12.952, 77.648), (12.915, 77.648), (12.915, 77.606)],
    "Jayanagar": [(12.950, 77.562), (12.950, 77.602), (12.910, 77.602), (12.910, 77.562)],
    "Hebbal": [(13.065, 77.568), (13.065, 77.625), (13.005, 77.625), (13.005, 77.568)],
    "Yeshwanthpur": [(13.055, 77.515), (13.055, 77.565), (13.000, 77.565), (13.000, 77.515)],
    "Whitefield": [(13.015, 77.690), (13.015, 77.785), (12.940, 77.785), (12.940, 77.690)],
    "Electronic City": [(12.920, 77.620), (12.920, 77.695), (12.815, 77.695), (12.815, 77.620)],
}

ZONE_NEAREST_CUTOFF_KM = 12.0


def classify_congestion_level(score: float) -> str:
    """Classify clamped 0-100 congestion score using centralized CONGESTION_THRESHOLDS."""
    val = max(CONGESTION_THRESHOLDS["MIN_SCORE"], min(CONGESTION_THRESHOLDS["MAX_SCORE"], float(score)))
    if val < CONGESTION_THRESHOLDS["LOW_MAX"]:
        return "LOW"
    if val < CONGESTION_THRESHOLDS["NEUTRAL_MAX"]:
        return "NEUTRAL"
    return "HIGH"
