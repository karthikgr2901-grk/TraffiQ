"""Dataset discovery, schema inspection, and data quality reporting for TraffiQ."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CITY_DATASETS = [
    {
        "city_id": "bengaluru",
        "city_name": "Bengaluru",
        "state": "Karnataka",
        "holiday_subdiv": "KA",
        "filename": "Banglore_traffic_Dataset.csv",
        "dataset_type": "daily_tabular",
        "source": "Kaggle Bengaluru Traffic Dataset",
        "license": "Dataset author license (Kaggle)",
    },
    {
        "city_id": "bengaluru_hotspots",
        "city_name": "Bengaluru (BTP Junction Hotspots)",
        "state": "Karnataka",
        "holiday_subdiv": "KA",
        "filename": "bengaluru_hotspots.geojson",
        "dataset_type": "hotspot_geojson",
        "source": "Bengaluru Traffic Police (BTP) Junction Jam-Share Profiles",
        "license": "Open public traffic intelligence export",
    },
    {
        "city_id": "chennai",
        "city_name": "Chennai",
        "state": "Tamil Nadu",
        "holiday_subdiv": "TN",
        "filename": "chennai_speeds.geojson",
        "dataset_type": "segment_speeds_geojson",
        "source": "Corridor Bus-Stop Segment Speed Profiles (Chennai)",
        "license": "Open transit/road speed dataset",
    },
    {
        "city_id": "delhi",
        "city_name": "Delhi",
        "state": "Delhi",
        "holiday_subdiv": "DL",
        "filename": "delhi_speeds.geojson",
        "dataset_type": "segment_speeds_geojson",
        "source": "Corridor Bus-Stop Segment Speed Profiles (Delhi)",
        "license": "Open transit/road speed dataset",
    },
    {
        "city_id": "hyderabad",
        "city_name": "Hyderabad",
        "state": "Telangana",
        "holiday_subdiv": "TS",
        "filename": "hyderabad_speeds.geojson",
        "dataset_type": "segment_speeds_geojson",
        "source": "Corridor Bus-Stop Segment Speed Profiles (Hyderabad)",
        "license": "Open transit/road speed dataset",
    },
    {
        "city_id": "mumbai",
        "city_name": "Mumbai",
        "state": "Maharashtra",
        "holiday_subdiv": "MH",
        "filename": "mumbai_speeds.geojson",
        "dataset_type": "segment_speeds_geojson",
        "source": "Corridor Bus-Stop Segment Speed Profiles (Mumbai)",
        "license": "Open transit/road speed dataset",
    },
    {
        "city_id": "pune",
        "city_name": "Pune",
        "state": "Maharashtra",
        "holiday_subdiv": "MH",
        "filename": "pune_speeds.geojson",
        "dataset_type": "segment_speeds_geojson",
        "source": "Corridor Bus-Stop Segment Speed Profiles (Pune)",
        "license": "Open transit/road speed dataset",
    },
]


def inspect_tabular_file(file_path: Path, city_id: str, source: str = "Uploaded Dataset") -> dict[str, Any]:
    """Inspect a CSV, XLSX, or Parquet tabular traffic dataset without modifying it."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported tabular format: {suffix}")

    missing_counts = {str(k): int(v) for k, v in df.isnull().sum().items()}
    dtypes = {str(k): str(v) for k, v in df.dtypes.items()}
    duplicates = int(df.duplicated().sum())

    # Detect date/timestamp column candidates
    date_col = None
    for cand in ["Date", "date", "timestamp", "Timestamp", "datetime", "Datetime"]:
        if cand in df.columns:
            date_col = cand
            break

    date_range = None
    invalid_dates = 0
    if date_col:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        invalid_dates = int(parsed.isnull().sum())
        valid = parsed.dropna()
        if not valid.empty:
            has_time = bool((valid.dt.hour != 0).any() or (valid.dt.minute != 0).any())
            date_range = {
                "column": date_col,
                "min": str(valid.min()),
                "max": str(valid.max()),
                "resolution": "sub-daily/hourly" if has_time else "daily",
                "invalid_count": invalid_dates,
            }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != date_col]

    stats: dict[str, Any] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        stats[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "q25": round(q1, 4),
            "q75": round(q3, 4),
            "iqr_outlier_count": outliers,
        }

    limitations = []
    if date_range and date_range["resolution"] == "daily":
        limitations.append("Daily granularity only: cannot produce true hourly predictions from this CSV alone.")
    if "Congestion Level" in df.columns:
        capped_share = float((df["Congestion Level"] >= 99.999).mean())
        if capped_share > 0.1:
            limitations.append(
                f"Congestion Level is right-censored/capped at 100.0 in {capped_share * 100:.1f}% of rows."
            )
    if "Traffic Volume" in df.columns and "Environmental Impact" in df.columns:
        corr = float(df["Traffic Volume"].corr(df["Environmental Impact"]))
        if corr > 0.999:
            limitations.append(
                "Environmental Impact is an exact linear transform of Traffic Volume (r > 0.999) and must not be used as an independent predictor."
            )
    if "Area Name" in df.columns and "Latitude" not in df.columns:
        limitations.append("Dataset contains area and road names without raw latitude/longitude columns.")

    locations = []
    if "Area Name" in df.columns:
        locations = sorted(df["Area Name"].dropna().astype(str).unique().tolist())

    roads = []
    if "Road/Intersection Name" in df.columns:
        roads = sorted(df["Road/Intersection Name"].dropna().astype(str).unique().tolist())

    return {
        "city_id": city_id,
        "filename": file_path.name,
        "format": suffix.lstrip("."),
        "source": source,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "dtypes": dtypes,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_values": missing_counts,
        "duplicate_rows": duplicates,
        "date_range": date_range,
        "supported_areas": locations,
        "supported_roads": roads,
        "numeric_summary": stats,
        "suitability": {
            "forecasting": bool(date_range is not None and len(df) >= 200),
            "hourly_forecasting": bool(date_range and date_range["resolution"] != "daily"),
            "congestion_classification": True,
            "holiday_analysis": bool(date_range is not None),
            "route_level_prediction": False,
        },
        "limitations": limitations,
    }


def inspect_geojson_file(file_path: Path, city_id: str, dataset_type: str, source: str) -> dict[str, Any]:
    """Inspect a GeoJSON traffic dataset (BTP hotspots or segment speed profiles)."""
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    features = data.get("features", [])
    geom_types = sorted({feat.get("geometry", {}).get("type", "Unknown") for feat in features})
    prop_keys = sorted({k for feat in features[:50] for k in feat.get("properties", {}).keys()})

    missing_coords = 0
    lats, lons = [], []
    for feat in features:
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        if not coords:
            missing_coords += 1
            continue
        if geom.get("type") == "Point" and len(coords) >= 2:
            lons.append(float(coords[0]))
            lats.append(float(coords[1]))
        elif geom.get("type") == "LineString" and len(coords) >= 1:
            lons.append(float(np.mean([c[0] for c in coords])))
            lats.append(float(np.mean([c[1] for c in coords])))

    bbox = None
    if lats and lons:
        bbox = {
            "min_lat": round(min(lats), 5),
            "max_lat": round(max(lats), 5),
            "min_lon": round(min(lons), 5),
            "max_lon": round(max(lons), 5),
            "center_lat": round(float(np.mean(lats)), 5),
            "center_lon": round(float(np.mean(lons)), 5),
        }

    missing_props = {}
    for k in prop_keys:
        missing_props[k] = sum(1 for feat in features if feat.get("properties", {}).get(k) is None)

    limitations = []
    if dataset_type == "hotspot_geojson":
        limitations.append(
            "Contains 168-hour-of-week recurring jam-share profiles across 558 junctions without calendar dates; suitable for hourly junction profiling and clustering, not date-specific holiday variation."
        )
        suitability = {
            "forecasting": True,
            "hourly_forecasting": True,
            "congestion_classification": True,
            "holiday_analysis": False,
            "route_level_prediction": False,
        }
    else:
        total_hr_slots = len(features) * 24
        null_hr_slots = sum(
            (feat.get("properties", {}).get("typical_kmph_by_hour") or []).count(None)
            for feat in features
        )
        null_pct = (null_hr_slots / total_hr_slots * 100.0) if total_hr_slots else 0.0
        limitations.append(
            f"Aggregated 24-hour typical bus-corridor segment speeds (missing {null_pct:.1f}% of hourly slots); lacks multi-year calendar dates or holiday observations."
        )
        suitability = {
            "forecasting": True,
            "hourly_forecasting": True,
            "congestion_classification": True,
            "holiday_analysis": False,
            "route_level_prediction": True,
        }

    return {
        "city_id": city_id,
        "filename": file_path.name,
        "format": "geojson",
        "dataset_type": dataset_type,
        "source": source,
        "feature_count": len(features),
        "geometry_types": geom_types,
        "property_keys": prop_keys,
        "missing_properties": missing_props,
        "missing_coordinates": missing_coords,
        "bounding_box": bbox,
        "suitability": suitability,
        "limitations": limitations,
    }


def inspect_all_datasets(data_dir: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Run inspection across all configured datasets in Data/ and save metadata JSON."""
    reports: dict[str, Any] = {}
    for spec in CITY_DATASETS:
        fp = data_dir / spec["filename"]
        if not fp.exists():
            reports[spec["city_id"]] = {"status": "missing", "filename": spec["filename"]}
            continue
        if spec["dataset_type"] == "daily_tabular":
            rep = inspect_tabular_file(fp, spec["city_id"], spec["source"])
        else:
            rep = inspect_geojson_file(fp, spec["city_id"], spec["dataset_type"], spec["source"])
        rep["license"] = spec["license"]
        rep["state"] = spec["state"]
        rep["holiday_subdiv"] = spec["holiday_subdiv"]
        reports[spec["city_id"]] = rep

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "dataset_inspection_report.json"
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    reps = inspect_all_datasets(base / "Data", base / "Data" / "metadata")
    for cid, rep in reps.items():
        print(cid, "->", rep.get("rows") or rep.get("feature_count"), "records")
