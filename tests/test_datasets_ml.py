"""Tests for dataset inspection, preprocessing, feature engineering, and ML inference."""
from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path

from ml.feature_engineering import build_bengaluru_daily_features, compute_calendar_flags
from ml.inference import activate_model_version, list_city_models, predict_bengaluru_area
from ml.inspect_dataset import inspect_all_datasets


BASE_DIR = Path(__file__).resolve().parent.parent


class TestDatasetsAndML(unittest.TestCase):
    def test_inspection_report_covers_all_cities(self):
        rep_path = BASE_DIR / "Data" / "metadata" / "dataset_inspection_report.json"
        self.assertTrue(rep_path.exists())
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        for cid in ["bengaluru", "bengaluru_hotspots", "chennai", "delhi", "hyderabad", "mumbai", "pune"]:
            self.assertIn(cid, rep)

    def test_model_registry_has_all_six_cities(self):
        models = list_city_models(BASE_DIR / "ml" / "artifacts")
        for cid in ["bengaluru", "chennai", "delhi", "hyderabad", "mumbai", "pune"]:
            self.assertIn(cid, models)
        self.assertIn("bengaluru_daily", models["bengaluru"]["models"])
        self.assertIn("bengaluru_hourly_junctions", models["bengaluru"]["models"])

    def test_bengaluru_prediction_and_invalid_area(self):
        pred = predict_bengaluru_area("Koramangala", "Sarjapur Road", date(2026, 8, 15), hour=9)
        self.assertIn(pred["category"], {"LOW", "NEUTRAL", "HIGH"})
        self.assertTrue(pred["calendar"]["is_holiday"])
        with self.assertRaises(ValueError):
            predict_bengaluru_area("Atlantis_Invalid", None, date(2026, 8, 15))

    def test_no_target_leakage_in_feature_schema(self):
        models = list_city_models(BASE_DIR / "ml" / "artifacts")
        schema = models["bengaluru"]["models"]["bengaluru_daily"]["metadata"]["feature_schema"]
        forbidden = {"congestion_level", "traffic_volume", "avg_speed_kmph", "environmental_impact", "travel_time_index"}
        self.assertTrue(forbidden.isdisjoint(set(schema)))

    def test_model_activation_roundtrip(self):
        reg_path = BASE_DIR / "ml" / "artifacts" / "bengaluru" / "registry.json"
        orig_ver = json.loads(reg_path.read_text(encoding="utf-8"))["models"]["bengaluru_daily"]["active_version"]
        try:
            meta_v1 = activate_model_version("bengaluru", "bengaluru_daily", "v1.0.0", BASE_DIR / "ml" / "artifacts")
            self.assertEqual(meta_v1["version"], "v1.0.0")
            meta_v12 = activate_model_version("bengaluru", "bengaluru_daily", "v1.2.0", BASE_DIR / "ml" / "artifacts")
            self.assertEqual(meta_v12["version"], "v1.2.0")
            self.assertIn("ExtraTreesRegressor", meta_v12["candidate_comparison"])
            self.assertIn("holiday_ablation", meta_v12)
            self.assertIn("pre_festival", meta_v12["slice_evaluation"])
        finally:
            activate_model_version("bengaluru", "bengaluru_daily", orig_ver, BASE_DIR / "ml" / "artifacts")

    def test_hotspot_clustering_report_valid(self):
        hpath = BASE_DIR / "Data" / "metadata" / "hotspot_clustering_report.json"
        self.assertTrue(hpath.exists())
        hrep = json.loads(hpath.read_text(encoding="utf-8"))
        self.assertEqual(hrep["total_junctions"], 558)
        self.assertGreater(hrep["selected_silhouette_score"], 0.2)


if __name__ == "__main__":
    unittest.main()
