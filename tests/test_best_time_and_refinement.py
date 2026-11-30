"""Tests for period-aware Best Time optimization, IST elapsed hours, incident cache invalidation, and consistency."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app import create_app
from app.services.admin_service import enroll_admin
from app.services.incident_service import create_incident
from app.services.prediction_service import get_hourly_profile_and_best_time, predict_for_city_location
from ml.preprocessing import classify_congestion_from_score


IST = ZoneInfo("Asia/Kolkata")


class TestBestTimeAndRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_best_time.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()
        with cls.app.app_context():
            enroll_admin("btadmin", "btadmin@example.com", "StrongAdminPass123")

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_best_time_varies_by_area_and_period(self):
        r_wf = self.client.post("/api/predict/best-time", json={
            "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "period": "all_day"
        }).get_json()
        r_mg = self.client.post("/api/predict/best-time", json={
            "city_id": "bengaluru", "area_name": "M.G. Road", "date": "2026-12-02", "period": "all_day"
        }).get_json()
        self.assertNotEqual(r_wf["recommended_departure_window"], r_mg["recommended_departure_window"])
        self.assertTrue(r_wf["alternative_departure_window"])

        r_aft = self.client.post("/api/predict/best-time", json={
            "city_id": "bengaluru", "area_name": "Electronic City", "date": "2026-12-02", "period": "afternoon"
        }).get_json()
        start_hr = int(r_aft["recommended_departure_window"][:2])
        self.assertGreaterEqual(start_hr, 12)
        self.assertLessEqual(start_hr, 16)

        r_eve = self.client.post("/api/predict/best-time", json={
            "city_id": "bengaluru", "area_name": "Indiranagar", "date": "2026-12-02", "period": "evening"
        }).get_json()
        eve_hr = int(r_eve["recommended_departure_window"][:2])
        self.assertGreaterEqual(eve_hr, 17)
        self.assertLessEqual(eve_hr, 22)

    def test_today_elapsed_hours_excluded_and_past_period_fallback(self):
        with self.app.app_context():
            now_1130 = datetime(2026, 12, 2, 11, 30, tzinfo=IST)
            r_all = get_hourly_profile_and_best_time(
                "bengaluru", "Whitefield", date_str="2026-12-02", period="all_day", now_ist=now_1130
            )
            chosen_hr = int(r_all["recommended_departure_window"][:2])
            self.assertGreaterEqual(chosen_hr, 12)
            self.assertFalse(r_all["no_remaining_today"])

            r_past_morn = get_hourly_profile_and_best_time(
                "bengaluru", "Whitefield", date_str="2026-12-02", period="morning", now_ist=now_1130
            )
            self.assertTrue(r_past_morn["no_remaining_today"])
            self.assertTrue(r_past_morn["recommended_departure_window"].startswith("Tomorrow"))

    def test_classification_consistency_across_map_chart_and_prediction(self):
        locs = self.client.get("/api/map/locations?city_id=bengaluru&date=2026-12-02&hour=14").get_json()["markers"]
        wf = next(m for m in locs if m["name"] == "Whitefield")
        self.assertEqual(wf["category"], classify_congestion_from_score(wf["predicted_score"]))

        hourly = self.client.post("/api/predict/hourly", json={
            "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "period": "all_day"
        }).get_json()["hourly"]
        h14 = next(h for h in hourly if h["hour"] == 14)
        self.assertEqual(wf["category"], h14["category"])
        self.assertEqual(wf["predicted_score"], h14["score"])

    def test_incident_updates_invalidate_cache_and_adjust_prediction(self):
        with self.app.app_context():
            before = predict_for_city_location("bengaluru", "Hebbal", date_str="2026-12-05", hour=10)
            self.assertFalse(before["incident_adjusted"])
            bt_before = get_hourly_profile_and_best_time("bengaluru", "Hebbal", date_str="2026-12-05", period="all_day")

            create_incident({
                "city_id": "bengaluru",
                "title": "Hebbal Flyover Maintenance Block",
                "category": "Road Construction",
                "description": "Lane restriction on flyover approach.",
                "affected_area": "Hebbal",
                "affected_road": "Bellary Road",
                "severity": "HIGH",
                "status": "active",
                "start_datetime": "2026-12-05T08:00:00",
                "end_datetime": "2026-12-05T18:00:00",
                "source_name": "BTP",
            }, admin_id=1, admin_username="btadmin")

            after = predict_for_city_location("bengaluru", "Hebbal", date_str="2026-12-05", hour=10)
            self.assertTrue(after["incident_adjusted"])
            self.assertGreater(after["predicted_congestion_level"], before["predicted_congestion_level"])
            bt_after = get_hourly_profile_and_best_time("bengaluru", "Hebbal", date_str="2026-12-05", period="all_day")
            self.assertEqual(bt_after["relevant_incidents_count"], 1)
            self.assertGreater(bt_after["hourly"][10]["score"], bt_before["hourly"][10]["score"])

    def test_unsupported_area_and_clean_public_advisor_copy(self):
        bad = self.client.post("/api/predict/best-time", json={
            "city_id": "bengaluru", "area_name": "NonExistentWard999", "date": "2026-12-02"
        })
        self.assertEqual(bad.status_code, 400)

        adv = self.client.post("/api/advisor", json={
            "city_id": "bengaluru", "area_name": "Indiranagar", "date": "2026-08-15", "hour": 9
        }).get_json()
        self.assertNotIn("Backward Chaining", adv["explanation"])
        self.assertNotIn("Rule R", adv["explanation"])
        self.assertIn("reasoning_trace", adv)  # internal reasoning trace retained


if __name__ == "__main__":
    unittest.main()
