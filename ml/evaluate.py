"""Model evaluation report generator and EDA chart generator for TraffiQ."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from ml.inference import list_city_models


def generate_eda_and_eval_summary(data_dir: Path, artifacts_dir: Path, docs_dir: Path) -> dict[str, Any]:
    """Compile reproducible statistical EDA & ML evaluation summaries."""
    os.environ.setdefault("MPLCONFIGDIR", str((data_dir.parent / "instance" / "mplconfig").resolve()))
    models = list_city_models(artifacts_dir)
    prep_path = data_dir / "metadata" / "preprocessing_report.json"
    prep = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}

    b_csv = data_dir / "processed" / "bengaluru" / "bengaluru_daily_clean.csv"
    eda_stats: dict[str, Any] = {}
    if b_csv.exists():
        df = pd.read_csv(b_csv)
        df["date_dt"] = pd.to_datetime(df["date"])
        df["dow"] = df["date_dt"].dt.day_of_week
        df["is_weekend"] = df["dow"] >= 5
        eda_stats["bengaluru"] = {
            "row_count": int(len(df)),
            "date_min": str(df["date"].min()),
            "date_max": str(df["date"].max()),
            "volume_mean": round(float(df["traffic_volume"].mean()), 1),
            "volume_median": round(float(df["traffic_volume"].median()), 1),
            "volume_std": round(float(df["traffic_volume"].std(ddof=1)), 1),
            "congestion_mean": round(float(df["congestion_level"].mean()), 2),
            "congestion_median": round(float(df["congestion_level"].median()), 2),
            "speed_mean": round(float(df["avg_speed_kmph"].mean()), 2),
            "weekday_mean_congestion": round(float(df[~df["is_weekend"]]["congestion_level"].mean()), 2),
            "weekend_mean_congestion": round(float(df[df["is_weekend"]]["congestion_level"].mean()), 2),
            "area_summary": (
                df.groupby("area_name")[["traffic_volume", "congestion_level", "avg_speed_kmph"]]
                .mean()
                .round(2)
                .to_dict(orient="index")
            ),
        }

    summary = {"preprocessing": prep, "models": models, "eda": eda_stats}
    docs_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "metadata" / "evaluation_overview.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    out = generate_eda_and_eval_summary(base / "Data", base / "ml" / "artifacts", base / "docs")
    print("Compiled evaluation summary for models:", list(out["models"].keys()))
