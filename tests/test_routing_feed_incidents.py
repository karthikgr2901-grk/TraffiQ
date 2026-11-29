"""Tests for geocoding, mode boundaries, transit honesty, feed sources, and SSRF/XSS guards."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app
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
        self.assertEqual(res[0]["source"], "verified_dataset_location")

    def test_identical_origin_dest_rejected(self):
        r = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9716, "dst_lon": 77.5946,
            "date": "2026-11-30", "time": "09:00", "mode": "car",
        })
        self.assertEqual(r.status_code, 400)

    def test_motorcycle_not_relabelled_and_transit_honestly_unavailable(self):
        r = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9352, "dst_lon": 77.6245,
            "date": "2026-11-30", "time": "09:00", "mode": "motorcycle",
        })
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["mode_status"]["motorcycle"]["status"], "unsupported")
        self.assertEqual(data["options"], [])

        r_metro = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9352, "dst_lon": 77.6245,
            "date": "2026-11-30", "time": "09:00", "mode": "metro",
        })
        self.assertEqual(r_metro.get_json()["mode_status"]["metro"]["status"], "unavailable")
        self.assertEqual(r_metro.get_json()["options"], [])

    def test_official_feed_registry_has_no_fabricated_posts(self):
        src = self.client.get("/api/feed/sources?city_id=bengaluru").get_json()["sources"]
        self.assertGreaterEqual(len(src), 4)
        items = self.client.get("/api/feed/items?city_id=bengaluru").get_json()["items"]
        self.assertEqual(items, [])

    def test_ssrf_and_xss_guards(self):
        ok1, _ = validate_external_url("http://127.0.0.1:8080/secret", allow_empty=False)
        ok2, _ = validate_external_url("http://169.254.169.254/latest/meta-data/", allow_empty=False)
        ok3, _ = validate_external_url("file:///etc/passwd", allow_empty=False)
        ok4, _ = validate_external_url("https://btp.gov.in/", allow_empty=False)
        self.assertFalse(ok1)
        self.assertFalse(ok2)
        self.assertFalse(ok3)
        self.assertTrue(ok4)
        cleaned = sanitize_text("<script>alert(1)</script>")
        self.assertNotIn("<script>", cleaned)


if __name__ == "__main__":
    unittest.main()
