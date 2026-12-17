"""Tests for all 17 frontend pages and core multi-city REST APIs."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestCorePagesAndAPIs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_core.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_all_public_pages_render_200(self):
        routes = [
            "/", "/map", "/journey", "/peak-hours",
            "/calendar", "/feed", "/news", "/about", "/admin/login", "/privacy", "/terms",
        ]
        for r in routes:
            resp = self.client.get(r)
            self.assertEqual(resp.status_code, 200, f"Page {r} failed with {resp.status_code}")

        # Removed standalone AI/Analytics/Models/Forecast pages cleanly redirect
        for removed in ["/analytics", "/advisor", "/management", "/models", "/prediction"]:
            resp_rm = self.client.get(removed)
            self.assertEqual(resp_rm.status_code, 302, f"Removed page {removed} expected 302, got {resp_rm.status_code}")

        # Verify 5-tab Bengaluru-only navigation on home page
        home_html = self.client.get("/").get_data(as_text=True)
        for label in ["Control Map", "Traffic Insights &amp; Calendar", "Journey Planner", "Alerts &amp; Feeds", "About TraffiQ"]:
            self.assertIn(label, home_html)
        self.assertIn("Bengaluru, Karnataka", home_html)
        self.assertNotIn("AI &amp; Analytics", home_html)
        self.assertNotIn("Models &amp; Info", home_html)
        self.assertNotIn("globalCitySelect", home_html)

        # /admin requires authentication -> redirects to /admin/login
        resp_admin = self.client.get("/admin")
        self.assertEqual(resp_admin.status_code, 302)

    def test_static_assets_and_template_dom_ids(self):
        import re
        for asset in [
            "/static/css/traffiq.css",
            "/static/js/traffiq-core.js",
            "/static/js/traffiq-map.js",
            "/static/js/traffiq-charts.js",
            "/static/icons/favicon.svg",
        ]:
            ra = self.client.get(asset)
            self.assertEqual(ra.status_code, 200, f"Static asset {asset} failed")
            ra.close()

        pages = [
            "/", "/map", "/journey", "/peak-hours",
            "/calendar", "/feed", "/news", "/about", "/admin/login", "/privacy", "/terms",
        ]
        for p in pages:
            html = self.client.get(p).get_data(as_text=True)
            for eid in set(re.findall(r"getElementById\(['\"]([a-zA-Z0-9_-]+)['\"]\)", html)):
                self.assertTrue(
                    f'id="{eid}"' in html or f"id='{eid}'" in html,
                    f"Page {p} references missing DOM id '{eid}'",
                )

    def test_bengaluru_only_public_cities_and_predictions(self):
        cities_resp = self.client.get("/api/cities")
        self.assertEqual(cities_resp.status_code, 200)
        cities = cities_resp.get_json()["cities"]
        self.assertEqual(len(cities), 1)
        self.assertEqual(cities[0]["id"], "bengaluru")

        locs = self.client.get("/api/cities/bengaluru/locations?limit=5").get_json()["locations"]
        self.assertGreater(len(locs), 0)
        first_area = locs[0]["name"]
        pred = self.client.post("/api/predict", json={
            "city_id": "bengaluru", "area_name": first_area, "date": "2026-11-30", "hour": 9
        })
        self.assertEqual(pred.status_code, 200, f"Predict failed: {pred.get_json()}")
        pdata = pred.get_json()
        self.assertEqual(pdata["city_id"], "bengaluru")
        self.assertIn(pdata["category"], {"LOW", "NEUTRAL", "HIGH"})

    def test_analytics_and_csv_export(self):
        r1 = self.client.get("/api/analytics/summary?city_id=bengaluru")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.get_json()["record_count"], 8936)

        exp = self.client.get("/api/analytics/export?city_id=bengaluru")
        self.assertEqual(exp.status_code, 200)
        self.assertIn("text/csv", exp.content_type)
        self.assertIn("Koramangala", exp.get_data(as_text=True))

    def test_unknown_city_returns_404_or_400(self):
        r = self.client.get("/api/cities/nonexistent_city")
        self.assertEqual(r.status_code, 404)
        p = self.client.post("/api/predict", json={"city_id": "nonexistent_city", "area_name": "X"})
        self.assertEqual(p.status_code, 400)


if __name__ == "__main__":
    unittest.main()
