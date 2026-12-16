"""Tests for period-aware Best Time optimization, IST elapsed hours, incident cache invalidation, and consistency."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from app import create_app
from app.providers.routing import fetch_road_routes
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
        target_day = (datetime.now(IST) + timedelta(days=3)).strftime("%Y-%m-%d")
        with self.app.app_context():
            before = predict_for_city_location("bengaluru", "Hebbal", date_str=target_day, hour=10)
            self.assertFalse(before["incident_adjusted"])
            bt_before = get_hourly_profile_and_best_time("bengaluru", "Hebbal", date_str=target_day, period="all_day")

            create_incident({
                "city_id": "bengaluru",
                "title": "Hebbal Flyover Maintenance Block",
                "category": "Road Construction",
                "description": "Lane restriction on flyover approach.",
                "affected_area": "Hebbal",
                "affected_road": "Bellary Road",
                "severity": "HIGH",
                "status": "active",
                "start_datetime": f"{target_day}T08:00:00",
                "end_datetime": f"{target_day}T18:00:00",
                "source_name": "BTP",
            }, admin_id=1, admin_username="btadmin")

            after = predict_for_city_location("bengaluru", "Hebbal", date_str=target_day, hour=10)
            self.assertTrue(after["incident_adjusted"])
            self.assertGreater(after["predicted_congestion_level"], before["predicted_congestion_level"])
            bt_after = get_hourly_profile_and_best_time("bengaluru", "Hebbal", date_str=target_day, period="all_day")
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

    def test_temporal_hours_electronic_city_varies_not_flat_low(self):
        hours_checked = [0, 3, 7, 9, 12, 15, 18, 20, 23]
        scores = {}
        cats = {}
        for hr in hours_checked:
            p = self.client.post("/api/predict", json={
                "city_id": "bengaluru", "area_name": "Electronic City", "date": "2026-12-02", "hour": hr
            }).get_json()
            scores[hr] = p["predicted_congestion_level"]
            cats[hr] = p["category"]
        # Daytime-anchored BTP profile produces calm night/early morning and clear rush uplift
        self.assertEqual(cats[3], "LOW")
        self.assertEqual(cats[18], "NEUTRAL")
        self.assertGreater(scores[9], scores[3] + 30.0)
        self.assertGreater(scores[18], scores[9])
        self.assertGreater(scores[18], scores[3] + 50.0)

        # Higher-volume tech corridor (Whitefield) hits NEUTRAL by 9 AM and 6 PM while staying LOW at 3 AM
        wf_3 = self.client.post("/api/predict", json={
            "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "hour": 3
        }).get_json()
        wf_9 = self.client.post("/api/predict", json={
            "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "hour": 9
        }).get_json()
        wf_18 = self.client.post("/api/predict", json={
            "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "hour": 18
        }).get_json()
        self.assertEqual(wf_3["category"], "LOW")
        self.assertEqual(wf_9["category"], "NEUTRAL")
        self.assertEqual(wf_18["category"], "NEUTRAL")

    def test_calendar_festival_pre_post_long_weekend_and_modes(self):
        cal_hr = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Electronic%20City&year=2026&month=12&hour=18&mode=hour").get_json()
        cats = {d["category"] for d in cal_hr["days"]}
        self.assertIn("NEUTRAL", cats)
        xmas_pre = next(d for d in cal_hr["days"] if d["date"] == "2026-12-23")
        xmas = next(d for d in cal_hr["days"] if d["date"] == "2026-12-25")
        xmas_post = next(d for d in cal_hr["days"] if d["date"] == "2026-12-26")
        self.assertTrue(xmas_pre["is_pre_festival_window"])
        self.assertTrue(xmas["is_holiday"])
        self.assertTrue(xmas["is_long_weekend"])
        self.assertTrue(xmas_post["is_post_festival_window"])

        for cal_mode in ("morning", "evening", "daily"):
            cm = self.client.get(f"/api/calendar/month?city_id=bengaluru&area_name=Electronic%20City&year=2026&month=12&mode={cal_mode}").get_json()
            self.assertEqual(cm["mode"], cal_mode)
            self.assertEqual(len(cm["days"]), 31)
            self.assertIn("weather", cm["days"][0])

    def test_travel_periods_include_full_day_and_night_with_inbounds_backup(self):
        for pkey, valid_hrs in [("full_day", set(range(24))), ("night", {22, 23, 0, 1, 2, 3, 4, 5}), ("afternoon", {12, 13, 14, 15, 16})]:
            r = self.client.post("/api/predict/best-time", json={
                "city_id": "bengaluru", "area_name": "Whitefield", "date": "2026-12-02", "period": pkey
            }).get_json()
            s_hr = int(r["recommended_departure_window"][:2])
            self.assertIn(s_hr, valid_hrs, f"Primary {s_hr} outside {pkey}")
            if r.get("alternative_departure_window"):
                alt_hr = int(r["alternative_departure_window"][:2])
                self.assertIn(alt_hr, valid_hrs, f"Backup {alt_hr} outside {pkey}")

    def test_nearest_geolocation_inside_outside_bengaluru(self):
        r_in = self.client.get("/api/location/nearest?lat=12.971&lon=77.745").get_json()
        self.assertTrue(r_in["within_bengaluru"])
        self.assertEqual(r_in["nearest_area"], "Whitefield")

        r_out = self.client.get("/api/location/nearest?lat=19.0760&lon=72.8777").get_json()
        self.assertFalse(r_out["within_bengaluru"])
        self.assertIsNone(r_out["nearest_area"])

        r_bad = self.client.get("/api/location/nearest?lat=999&lon=77")
        self.assertEqual(r_bad.status_code, 400)

    def test_map_config_no_satellite_no_secret_and_google_fallback(self):
        cfg = self.client.get("/api/map/config").get_json()
        self.assertNotIn("satellite_tile_url", cfg)
        self.assertNotIn("satellite_available", cfg)
        self.assertEqual(cfg["provider"], "leaflet_osm")
        self.assertTrue(cfg["config_notice"])

        home_html = self.client.get("/").get_data(as_text=True)
        self.assertNotIn("ovToggleSatellite", home_html)
        self.assertNotIn("ovToggleTraffic", home_html)
        self.assertNotIn("Current Traffic", home_html)
        self.assertIn("logo-full.svg", home_html)

        news_html = self.client.get("/news").get_data(as_text=True)
        self.assertIn("nwLightbox", news_html)
        self.assertIn("nwZoomInBtn", news_html)

        for icon_path in [
            "/static/icons/favicon.svg",
            "/static/icons/logo-full.svg",
            "/static/icons/logo-mark.svg",
            "/static/icons/traffiq-logo-light.svg",
            "/static/icons/traffiq-logo-dark.svg",
            "/static/icons/traffiq-mark.svg",
        ]:
            ir = self.client.get(icon_path)
            self.assertEqual(ir.status_code, 200)
            ir.close()

        srcs = self.client.get("/api/feed/sources?city_id=bengaluru").get_json()["sources"]
        names = [s["organisation_name"] for s in srcs]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual(len(names), 6)

        # Simulate Google Routes HTTP 403 -> clean fallback to OSRM without raising
        with self.app.app_context():
            self.app.config["GOOGLE_MAPS_SERVER_KEY"] = "test-invalid-key"
            with patch("app.providers.routing._fetch_google_routes", return_value={"status": "auth_error", "mode": "car", "routes": [], "error": "HTTP 403"}):
                with patch("app.providers.routing.http_get_json", return_value=(False, None, "offline")):
                    res = fetch_road_routes(12.9716, 77.5946, 12.9352, 77.6245, mode="car")
                    self.assertEqual(res["status"], "unavailable")
            self.app.config["GOOGLE_MAPS_SERVER_KEY"] = ""

    def test_koramangala_midnight_low_and_all_high_honest_best_time(self):
        fc_mid = self.client.get("/api/forecast?city_id=bengaluru&area_name=Koramangala&date=2026-12-18&hour=0").get_json()
        self.assertEqual(fc_mid["prediction"]["band"], "LOW")
        self.assertLess(fc_mid["prediction"]["expected_value"], 50.0)
        bw = fc_mid["best_window"]
        self.assertFalse(bw["all_high"])
        # Practical +/-4h around midnight must never suggest daytime 8 AM rush when midnight was chosen
        self.assertNotIn("8:00 AM", bw["label"])
        self.assertLessEqual(bw["mean_score"], fc_mid["prediction"]["expected_value"] + 0.5)

        fc_day = self.client.get("/api/forecast?city_id=bengaluru&area_name=Koramangala&date=2026-12-18&hour=9&period=daytime").get_json()
        self.assertEqual(fc_day["prediction"]["band"], "HIGH")
        self.assertTrue(fc_day["best_window"]["all_high"])
        self.assertIn("Heavy traffic is expected throughout your selected travel period", fc_day["best_window"]["notice"])

    def test_upcoming_peak_hours_grouped_and_weather_horizon(self):
        up7 = self.client.get("/api/peak-hours/upcoming?city_id=bengaluru&area_name=Koramangala&range=7d").get_json()
        self.assertEqual(up7["area"], "Koramangala")
        self.assertGreaterEqual(len(up7["days"]), 7)
        for day in up7["days"]:
            self.assertIn("blocks", day)
            self.assertIn("best_departure", day)
            self.assertIn("weather_available", day)
            self.assertTrue(len(day["blocks"]) >= 1)
            self.assertIn("time_window", day["blocks"][0])
            self.assertIn("period_title", day["blocks"][0])

        far = self.client.get("/api/forecast?city_id=bengaluru&area_name=Indiranagar&date=2027-06-15&hour=18").get_json()
        self.assertFalse(far["weather"]["available"])
        self.assertIn("Weather forecast unavailable", far["weather"]["condition"])
        self.assertIn("unavailable beyond the 16-day forecast horizon", far["inputs"]["weather_summary"])


if __name__ == "__main__":
    unittest.main()
