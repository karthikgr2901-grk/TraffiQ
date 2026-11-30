"""Tests for geocoding, mode-specific routing sanity checks, transit isolation, feed sources, and SSRF/XSS."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.providers.routing import fetch_road_routes
from app.security import sanitize_text, validate_external_url


class TestRoutingFeedAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_mob.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_geocode_local_dataset_locations(self):
        r = self.client.post("/api/geocode", json={"city_id": "bengaluru", "query": "Indiranagar"})
        self.assertEqual(r.status_code, 200)
        res = r.get_json()["results"]
        self.assertGreater(len(res), 0)
        self.assertIn(res[0]["source"], {"local_gazetteer", "verified_dataset_location"})

    def test_identical_origin_dest_rejected(self):
        r = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9716, "dst_lon": 77.5946,
            "date": "2026-11-30", "time": "09:00", "mode": "car",
        })
        self.assertEqual(r.status_code, 400)

    def test_walking_speed_sanity_rejects_driving_speed_mislabel(self):
        # Simulate a misconfigured OSRM server returning 6.44 km in 8.3 min (46.5 km/h) for walking
        fake_driving_payload = {
            "code": "Ok",
            "routes": [{
                "distance": 6440.0,
                "duration": 498.0,
                "geometry": {"type": "LineString", "coordinates": [[77.64, 12.97], [77.62, 12.93]]},
                "legs": [{"distance": 6440.0, "duration": 498.0, "summary": "Car Road", "steps": []}],
            }],
        }
        with self.app.app_context():
            with patch("app.providers.routing.http_get_json", return_value=(True, fake_driving_payload, None)):
                res = fetch_road_routes(12.9784, 77.6408, 12.9352, 77.6245, mode="walking")
                self.assertEqual(res["status"], "unavailable")
                self.assertEqual(res["routes"], [])

    def test_bengaluru_metro_works_while_other_cities_isolated(self):
        # Indiranagar (12.9784, 77.6408) -> Jayanagar (12.9299, 77.5824): both within 2 km walk of operational Metro
        r_blr = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9784, "src_lon": 77.6408,
            "dst_lat": 12.9299, "dst_lon": 77.5824,
            "date": "2026-11-30", "time": "09:00", "mode": "metro",
        })
        self.assertEqual(r_blr.status_code, 200)
        self.assertEqual(r_blr.get_json()["mode_status"]["metro"]["status"], "ok")
        self.assertGreater(len(r_blr.get_json()["options"]), 0)

        # Chennai has no configured GTFS/Metro graph -> must report unavailable (no Bengaluru leakage!)
        r_chn = self.client.post("/api/journey/plan", json={
            "city_id": "chennai",
            "src_lat": 13.0827, "src_lon": 80.2707,
            "dst_lat": 13.0418, "dst_lon": 80.2341,
            "date": "2026-11-30", "time": "09:00", "mode": "metro",
        })
        self.assertEqual(r_chn.get_json()["mode_status"]["metro"]["status"], "unavailable")
        self.assertEqual(r_chn.get_json()["options"], [])

    def test_motorcycle_not_relabelled_under_osrm(self):
        r = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9352, "dst_lon": 77.6245,
            "date": "2026-11-30", "time": "09:00", "mode": "motorcycle",
        })
        self.assertEqual(r.get_json()["mode_status"]["motorcycle"]["status"], "unsupported")

    def test_official_feed_registry_and_ssrf_xss(self):
        src = self.client.get("/api/feed/sources?city_id=bengaluru").get_json()["sources"]
        self.assertGreaterEqual(len(src), 4)
        self.assertLessEqual(len(src), 6)
        ok1, _ = validate_external_url("http://127.0.0.1:8080/secret", allow_empty=False)
        ok2, _ = validate_external_url("http://169.254.169.254/latest/meta-data/", allow_empty=False)
        ok4, _ = validate_external_url("https://btp.gov.in/", allow_empty=False)
        self.assertFalse(ok1)
        self.assertFalse(ok2)
        self.assertTrue(ok4)
        self.assertNotIn("<script>", sanitize_text("<script>alert(1)</script>"))


if __name__ == "__main__":
    unittest.main()
