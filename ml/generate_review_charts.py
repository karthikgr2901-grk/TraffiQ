"""Generate genuine ML evaluation charts, residual diagnostics, and latency measurements for review docs."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parent.parent / "instance" / "mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.feature_engineering import build_bengaluru_daily_features
from ml.inference import list_city_models, load_model_bundle


BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "docs" / "review" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run() -> dict:
    # 1. Measure inference latency & extract test-split predictions for Bengaluru daily
    raw = pd.read_csv(BASE_DIR / "Data" / "processed" / "bengaluru" / "bengaluru_daily_clean.csv")
    df = build_bengaluru_daily_features(raw, subdiv="KA").sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)
    n = len(df)
    test_df = df.iloc[int(n * 0.85):].copy()

    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    model = bundle["congestion_model"]
    fcols = bundle["feature_cols"]

    t0 = time.perf_counter()
    preds = np.clip(model.predict(test_df[fcols]), 0.0, 100.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_row_ms = elapsed_ms / max(len(test_df), 1)

    y_true = test_df["congestion_level"].to_numpy()
    residuals = y_true - preds

    # Chart 1: Actual vs Predicted Congestion (Test Set)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    ax.scatter(y_true, preds, alpha=0.25, s=14, color="#176B87", edgecolors="none")
    ax.plot([0, 100], [0, 100], "--", color="#BF4545", linewidth=1.2, label="Ideal y = x")
    ax.set_title("Bengaluru Daily Congestion: Actual vs Predicted (Test Set, n=1,341)")
    ax.set_xlabel("Actual Congestion Level (%)")
    ax.set_ylabel("Predicted Congestion Level (%)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_actual_vs_pred.png")
    plt.close(fig)

    # Chart 2: Residual Distribution
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.hist(residuals, bins=30, color="#31748A", edgecolor="#14232D", alpha=0.85)
    ax.axvline(0.0, color="#BF4545", linestyle="--", linewidth=1.2)
    ax.set_title("Bengaluru Daily Model Residual Distribution (Actual - Predicted)")
    ax.set_xlabel("Residual (percentage points)")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_residuals.png")
    plt.close(fig)

    # Chart 3: Area-wise Mean Congestion Comparison
    area_means = df.groupby("area_name")["congestion_level"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    colors = ["#BF4545" if v >= 80 else ("#C68A28" if v >= 50 else "#33865B") for v in area_means.values]
    ax.barh(area_means.index, area_means.values, color=colors)
    ax.set_title("Bengaluru Historical Mean Congestion by Area (2022-2024)")
    ax.set_xlabel("Mean Congestion Level (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_area_congestion.png")
    plt.close(fig)

    # Chart 4: Multi-City Selected Model R2 Comparison
    all_models = list_city_models(BASE_DIR / "ml" / "artifacts")
    labels, r2s = [], []
    for cid in ["bengaluru", "chennai", "delhi", "hyderabad", "mumbai", "pune"]:
        for mkey, minfo in all_models.get(cid, {}).get("models", {}).items():
            labels.append(mkey)
            r2s.append(minfo["metadata"].get("evaluation_metrics", {}).get("r2", 0.0))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    ax.barh(labels, r2s, color="#176B87")
    ax.set_title("Out-of-Sample Test R-squared Across Validated TraffiQ Models")
    ax.set_xlabel("Test R-squared")
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "multi_city_model_r2.png")
    plt.close(fig)

    timings = {
        "bengaluru_daily_test_batch_ms": round(elapsed_ms, 3),
        "bengaluru_daily_per_row_ms": round(per_row_ms, 4),
        "test_rows": int(len(test_df)),
        "residual_mean": round(float(np.mean(residuals)), 3),
        "residual_std": round(float(np.std(residuals)), 3),
    }
    (OUT_DIR / "eval_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return timings


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
