"""Phase 1 tests: unified /api/forecast contract, validation, cross-consumer equality, smoothed logit curve, and v2.0.0 metrics."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app import create_app
from ml.config import CONGESTION_THRESHOLDS
from ml.journey_congestion import predict_zone_congestion_for_journey


BASE_DIR = Path(__file__).resolve().parent.parent


class TestPhase1ContractAndModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_phase1.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_forecast_contract_schema_and_validation(self):
        r = self.client.get("/api/forecast?area=Electronic%20City&date=2026-11-30&hour=21")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()

        for key in [
            "inputs", "scope_label", "prediction", "typical_for_this_time",
            "delta_vs_typical", "hourly", "peak_windows", "best_window",
            "avoid_window", "reasons", "events", "data_confidence", "model",
        ]:
            self.assertIn(key, d)

        self.assertEqual(d["inputs"]["timezone"], "Asia/Kolkata")
        self.assertEqual(d["inputs"]["hour"], 21)
        self.assertEqual(d["inputs"]["hour_label"], "9:00 PM - 10:00 PM")
        self.assertIn("Area avg", d["scope_label"])

        pred = d["prediction"]
        self.assertGreaterEqual(pred["expected_value"], 0.0)
        self.assertLessEqual(pred["expected_value"], 100.0)
        self.assertIn(pred["band"], {"LOW", "NEUTRAL", "HIGH"})
        self.assertLessEqual(pred["interval"]["low"], pred["expected_value"])
        self.assertGreaterEqual(pred["interval"]["high"], pred["expected_value"])
        self.assertEqual(pred["interval"]["nominal_level"], 0.80)
        self.assertGreaterEqual(pred["probability_high"], 0.0)
        self.assertLessEqual(pred["probability_high"], 1.0)
        self.assertEqual(len(d["hourly"]), 24)
        self.assertEqual(d["hourly"][0]["bucket_label"], "12:00 AM - 1:00 AM")
        self.assertEqual(d["hourly"][23]["bucket_label"], "11:00 PM - 12:00 AM")
        self.assertTrue(d["data_confidence"]["stale_warning"])
        self.assertIn("Aug 2024", d["data_confidence"]["message"])

        # Strict 400 validation
        for bad_url in [
            "/api/forecast?area=Atlantis",
            "/api/forecast?area=Electronic%20City&road=ITPL%20Main%20Road",
            "/api/forecast?area=Hebbal&date=2026-13-99",
            "/api/forecast?area=Hebbal&date=2026-11-30&hour=25",
            "/api/forecast?area=Hebbal&date=2026-11-30&hour=9&weather=Tornado",
        ]:
            rb = self.client.get(bad_url)
            self.assertEqual(rb.status_code, 400, f"Expected 400 for {bad_url}, got {rb.status_code}")

    def test_cross_consumer_equality_and_overnight_smoothness(self):
        # Compare /api/forecast, /api/map/locations, /api/predict, /api/predict/hourly, and Journey zone prediction
        fc = self.client.get("/api/forecast?area=Electronic%20City&date=2026-12-02&hour=14").get_json()
        map_locs = self.client.get("/api/map/locations?city_id=bengaluru&date=2026-12-02&hour=14").get_json()["markers"]
        ec_marker = next(m for m in map_locs if m["name"] == "Electronic City")
        pr = self.client.post("/api/predict", json={"city_id": "bengaluru", "area_name": "Electronic City", "date": "2026-12-02", "hour": 14}).get_json()
        hr_list = self.client.post("/api/predict/hourly", json={"city_id": "bengaluru", "area_name": "Electronic City", "date": "2026-12-02", "period": "all_day"}).get_json()["hourly"]

        expected_val = fc["prediction"]["expected_value"]
        self.assertEqual(expected_val, ec_marker["predicted_score"])
        self.assertEqual(expected_val, pr["predicted_congestion_level"])
        self.assertEqual(expected_val, hr_list[14]["score"])

        # Journey zone service agrees closely with map/forecast area score
        jp = predict_zone_congestion_for_journey(12.8452, 77.6602, "2026-12-02", "14:00", preferred_zone="Electronic City")
        self.assertEqual(jp["predicted_score"], expected_val)

        # Daytime hours (08:00..21:00) anchor cleanly to daily baseline (< 1.5 pts) & overnight hours are NOT a flat plateau
        hourly_vals = [h["expected_value"] for h in fc["hourly"]]
        mean_day_hr = sum(hourly_vals[8:22]) / 14.0
        self.assertLess(abs(mean_day_hr - fc["daily_baseline_congestion"]), 1.5)
        overnight = hourly_vals[1:6]
        self.assertGreaterEqual(len(set(overnight)), 3, f"Overnight curve plateaued unexpectedly: {overnight}")

        # Koramangala midnight (12:00 AM - 1:00 AM) must reflect genuine LOW BTP off-peak and NOT recommend 8 AM as Best Time
        fc_kora_0 = self.client.get("/api/forecast?area=Koramangala&date=2026-12-17&hour=0").get_json()
        self.assertEqual(fc_kora_0["prediction"]["band"], "LOW")
        self.assertLess(fc_kora_0["prediction"]["expected_value"], CONGESTION_THRESHOLDS["LOW_MAX"])
        self.assertNotIn("8:00 AM - 10:00 AM", fc_kora_0["best_window"]["label"])

        # Heteroscedastic CQR intervals differ across low vs high congestion zones (never constant +/-23.35)
        fc_kora = self.client.get("/api/forecast?area=Koramangala&date=2026-12-02&hour=14").get_json()
        w_ec = fc["prediction"]["interval"]["high"] - fc["prediction"]["interval"]["low"]
        w_kora = fc_kora["prediction"]["interval"]["high"] - fc_kora["prediction"]["interval"]["low"]
        self.assertNotAlmostEqual(w_ec, w_kora, places=1)

    def test_v2_metrics_and_model_card_honesty(self):
        ver_dir = BASE_DIR / "ml" / "artifacts" / "bengaluru" / "v2.0.0"
        metrics_file = ver_dir / "metrics.json"
        card_file = ver_dir / "MODEL_CARD.md"
        self.assertTrue(metrics_file.exists())
        self.assertTrue(card_file.exists())

        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        self.assertEqual(metrics["thresholds"]["LOW_MAX"], CONGESTION_THRESHOLDS["LOW_MAX"])
        self.assertEqual(metrics["thresholds"]["NEUTRAL_MAX"], CONGESTION_THRESHOLDS["NEUTRAL_MAX"])
        self.assertIn("walk_forward_cv", metrics)
        self.assertEqual(len(metrics["walk_forward_cv"]["GlobalMeanBaseline"]["folds"]), 4)
        self.assertIn("paired_bootstrap_holdout", metrics)
        self.assertIn("ship_decision", metrics)
        cov = metrics["quantile_conformal"]["holdout_empirical_coverage"]
        self.assertGreaterEqual(cov, 0.72)
        self.assertLessEqual(cov, 0.92)


if __name__ == "__main__":
    unittest.main()
