"""Phase 2 tests: verified events/holidays, Open-Meteo/climatology, additive reasons reconciliation, and strict IST 12h timing."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.providers.events_provider import find_matching_events
from app.providers.holidays_provider import get_verified_holidays_for_year
from app.providers.weather_provider import resolve_weather
from app.services.prediction_service import get_hourly_profile_and_best_time, get_unified_forecast
from app.utils.time_ist import (
    IST_TZ,
    default_ist_date_and_hour,
    format_hour_12h,
    format_hour_bucket_12h,
    format_short_ist_day,
    now_ist,
)


BASE_DIR = Path(__file__).resolve().parent.parent


class TestPhase2DataAndTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_phase2.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_ist_12h_formatting_midnight_rollover_and_utc_input(self):
        self.assertEqual(format_hour_12h(0), "12:00 AM")
        self.assertEqual(format_hour_12h(12), "12:00 PM")
        self.assertEqual(format_hour_bucket_12h(23), "11:00 PM - 12:00 AM")
        self.assertEqual(format_short_ist_day(date(2026, 11, 30)), "Mon, 30 Nov")

        # 23:20 IST -> rolls over to tomorrow 12:00 AM
        d_next, h_next = default_ist_date_and_hour(datetime(2026, 11, 30, 23, 20, tzinfo=IST_TZ))
        self.assertEqual(d_next, date(2026, 12, 1))
        self.assertEqual(h_next, 0)

        # UTC client clock 18:10 UTC == 23:40 IST (still rolls over cleanly to 2026-12-01 00:00 IST)
        utc_dt = datetime(2026, 11, 30, 18, 10, tzinfo=timezone.utc)
        self.assertEqual(now_ist(utc_dt).hour, 23)
        d_utc, h_utc = default_ist_date_and_hour(utc_dt)
        self.assertEqual(d_utc, date(2026, 12, 1))
        self.assertEqual(h_utc, 0)

        # Leap year 2028-02-29 handled cleanly
        cal_leap = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Whitefield&year=2028&month=2&hour=9").get_json()
        self.assertEqual(len(cal_leap["days"]), 29)

    def test_verified_events_holidays_and_weather_auto_and_offline(self):
        ev_raw = json.loads((BASE_DIR / "Data" / "events" / "bengaluru_events.json").read_text(encoding="utf-8"))
        for ev in ev_raw["events"]:
            self.assertTrue(ev.get("source_url"))
            self.assertTrue(ev.get("retrieved_date"))

        # BIEC IMTEX 2027 matches Yeshwanthpur with unquantified badge, NOT Electronic City
        yesh_ev = find_matching_events("Yeshwanthpur", date(2027, 1, 22), hour=10)
        self.assertTrue(any("IMTEX" in e["title"] for e in yesh_ev))
        self.assertTrue(any(e["badge"] == "Context (impact not quantified)" for e in yesh_ev))
        ec_imtex = find_matching_events("Electronic City", date(2027, 1, 22), hour=10)
        self.assertFalse(any("IMTEX" in e["title"] for e in ec_imtex))

        # Karnataka DPAR 2027 verified holidays loaded across full 12 months
        with self.app.app_context():
            h27 = get_verified_holidays_for_year("KA", 2027)
            dates_27 = {h["holiday_date"]: h["holiday_name"] for h in h27}
            self.assertIn("2027-01-15", dates_27)
            self.assertIn("2027-04-07", dates_27)
            self.assertIn("2027-11-01", dates_27)

        # Open-Meteo Auto with attribution vs beyond-16d climatology fallback
        fake_om = {
            "hourly": {
                "time": ["2026-12-01T09:00"],
                "temperature_2m": [22.5],
                "precipitation": [2.4],
                "weather_code": [61],
                "wind_speed_10m": [12.0],
            }
        }
        with patch("app.providers.weather_provider.now_ist", return_value=datetime(2026, 11, 30, 21, 0, tzinfo=IST_TZ)), \
             patch("app.providers.weather_provider.http_get_json", return_value=(True, fake_om, None)):
            from app.providers.weather_provider import _OM_CACHE
            _OM_CACHE["fetched_at"] = 0.0
            _OM_CACHE["failed_until"] = 0.0
            _OM_CACHE["hourly"] = {}
            w_om = resolve_weather(date(2026, 12, 1), 9, "Auto")
            self.assertEqual(w_om["weather"], "Rain")
            self.assertEqual(w_om["mode"], "auto_open_meteo")
            self.assertIn("Open-Meteo", w_om["attribution"])

        # Offline / beyond-16d fallback returns explicit unavailable (never masquerading climatology as a daily forecast)
        with patch("app.providers.weather_provider.http_get_json", return_value=(False, None, "offline")):
            from app.providers.weather_provider import clear_weather_cache
            clear_weather_cache()
            w_cl = resolve_weather(date(2027, 8, 15), 9, "Auto")
            self.assertEqual(w_cl["mode"], "unavailable")
            self.assertFalse(w_cl["available"])
            self.assertIn("unavailable", w_cl["display_condition"].lower())

    def test_additive_reasons_reconcile_and_period_edge_hint(self):
        with self.app.app_context():
            for params in [
                {"area_name": "Electronic City", "road_name": "Hosur Road", "date_str": "2026-11-30", "hour": 21, "weather": "Clear", "roadwork": "No"},
                {"area_name": "Electronic City", "road_name": "Hosur Road", "date_str": "2026-11-30", "hour": 9, "weather": "Rain", "roadwork": "Yes"},
                {"area_name": "Hebbal", "road_name": "Ballari Road", "date_str": "2026-11-30", "hour": 18, "weather": "Fog", "roadwork": "Auto"},
            ]:
                fc = get_unified_forecast(**params)
                self.assertGreater(len(fc["reasons"]), 0)
                self.assertLessEqual(len(fc["reasons"]), 4)
                total_r = round(sum(float(r["delta_pts"]) for r in fc["reasons"]), 1)
                self.assertLessEqual(
                    abs(total_r - fc["prediction"]["expected_value"]),
                    0.15,
                    f"Additive reasons sum {total_r} != predicted {fc['prediction']['expected_value']} ({fc['reasons']})",
                )

            # Elapsed period edge hint
            late = get_hourly_profile_and_best_time(
                "bengaluru", "Whitefield", date_str="2026-11-30", period="morning",
                now_ist=datetime(2026, 11, 30, 12, 30, tzinfo=IST_TZ),
            )
            self.assertTrue(late["no_remaining_today"])
            self.assertIn("Full Day", late["edge_hint"])
            self.assertTrue(late["recommended_departure_window_12h"].startswith("Tomorrow "))


if __name__ == "__main__":
    unittest.main()
