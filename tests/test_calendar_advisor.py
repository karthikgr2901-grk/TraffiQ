"""Tests for regional holidays, long-weekend detection, traffic calendar, and AI advisor rules."""
from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from app import create_app
from ml.feature_engineering import compute_calendar_flags


class TestCalendarAndAdvisor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_cal.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_verified_holiday_and_long_weekend_detection(self):
        # 2026-01-26 is Monday (Republic Day) -> Sat Jan 24 + Sun Jan 25 + Mon Jan 26 = 3-day official long weekend!
        flags = compute_calendar_flags(date(2026, 1, 26), subdiv="KA")
        self.assertTrue(flags["is_holiday"])
        self.assertIn("Republic Day", flags["holiday_name"])
        self.assertTrue(flags["is_long_weekend"])
        self.assertEqual(flags["long_weekend_length"], 3)

        # Verify authoritative Karnataka DPAR 2026 DB holidays (Kanakadasa Jayanti Nov 27 Friday -> 3-day long weekend!)
        with self.app.app_context():
            from app.providers.holidays_provider import get_date_calendar_context
            kanaka = get_date_calendar_context(date(2026, 11, 27), "KA")
            self.assertTrue(kanaka["is_holiday"])
            self.assertIn("Kanakadasa", kanaka["holiday_name"])
            self.assertTrue(kanaka["is_long_weekend"])
            self.assertEqual(kanaka["long_weekend_length"], 3)

        # Ordinary working Wednesday should not be marked holiday or long weekend
        workday = compute_calendar_flags(date(2026, 2, 11), subdiv="KA")
        self.assertFalse(workday["is_holiday"])
        self.assertFalse(workday["is_long_weekend"])

    def test_calendar_month_endpoint_leap_year_and_standard(self):
        # Feb 2024 leap year has 29 days
        r = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Whitefield&year=2024&month=2&hour=9")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(len(data["days"]), 29)

    def test_advisor_structured_and_natural_query(self):
        adv = self.client.post("/api/advisor", json={
            "city_id": "bengaluru", "area_name": "Koramangala", "date": "2026-01-26", "hour": 9
        })
        self.assertEqual(adv.status_code, 200)
        aj = adv.get_json()
        self.assertIn("R07", aj["rules_triggered"])
        self.assertIn("R01", aj["rules_triggered"])
        self.assertIn("reasoning_trace", aj)

        q = self.client.post("/api/advisor/query", json={
            "city_id": "bengaluru", "question": "When is the best time to travel to Hebbal?"
        })
        self.assertEqual(q.status_code, 200)
        self.assertEqual(q.get_json()["matched_location"], "Hebbal")

        # Unsupported location returns R11
        unsup = self.client.post("/api/advisor", json={
            "city_id": "bengaluru", "area_name": "UnknownZone999", "date": "2026-11-30", "hour": 9
        })
        self.assertEqual(unsup.get_json()["predicted_category"], "UNAVAILABLE")
        self.assertIn("R11", unsup.get_json()["rules_triggered"])


if __name__ == "__main__":
    unittest.main()
