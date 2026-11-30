"""Phase 4 UI, navigation cleanup, Liquid Glass fallbacks, 12h IST defaults, and no-Current-Traffic verification."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestPhase4UiAndGlass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_phase4.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_current_traffic_completely_removed_and_single_gps_control(self):
        for route in ["/", "/map", "/prediction", "/peak-hours", "/calendar"]:
            html = self.client.get(route).get_data(as_text=True)
            self.assertNotIn("Current Traffic", html, f"'Current Traffic' leaked into {route}")
            self.assertNotIn("ovToggleTraffic", html)
            self.assertNotIn("setTrafficLayer", html)

        home_html = self.client.get("/").get_data(as_text=True)
        self.assertNotIn("ovUseLocInlineBtn", home_html)
        self.assertNotIn("Peaks Today", home_html)
        self.assertIn("ovLocateBtn", home_html)
        self.assertIn("ovRoadSelect", home_html)
        self.assertIn("invalidateSize", home_html)
        self.assertIn("nextFullIstDateAndHour", home_html)
        self.assertIn("Aug 2024", home_html)

        js_map_resp = self.client.get("/static/js/traffiq-map.js")
        js_map = js_map_resp.get_data(as_text=True)
        js_map_resp.close()
        self.assertNotIn("setTrafficLayer", js_map)
        self.assertNotIn("googleTrafficSupported", js_map)

    def test_forecast_peak_calendar_12h_and_auto_controls(self):
        pr_html = self.client.get("/prediction").get_data(as_text=True)
        self.assertIn("/api/forecast", pr_html)
        self.assertIn('value="Auto" selected>Auto (Open-Meteo', pr_html)
        self.assertIn('value="Auto" selected>Auto (Verified Works)', pr_html)
        self.assertIn("Aug 2024", pr_html)
        self.assertIn("renderHourlyForecast", pr_html)

        pk_html = self.client.get("/peak-hours").get_data(as_text=True)
        self.assertIn("recommended_departure_window_12h", pk_html)
        self.assertIn("avoid_window", pk_html)
        self.assertIn("Aug 2024", pk_html)

        cal_html = self.client.get("/calendar").get_data(as_text=True)
        self.assertIn("12-Month", cal_html)
        self.assertIn("DPAR 2026 / 2027", cal_html)
        self.assertIn("Aug 2024", cal_html)

    def test_liquid_glass_css_fallbacks_and_journey_untouched(self):
        css_resp = self.client.get("/static/css/traffiq.css")
        css = css_resp.get_data(as_text=True)
        css_resp.close()
        self.assertIn("saturate(0.45)", css)
        self.assertIn("@supports not", css)
        self.assertIn("prefers-reduced-transparency: reduce", css)
        self.assertIn("tq-alert-item", css)
        self.assertIn("word-break: break-word", css)

        jp_html = self.client.get("/journey").get_data(as_text=True)
        self.assertIn("Smart Journey Planner", jp_html)
        self.assertIn("logo-full.svg", jp_html)


if __name__ == "__main__":
    unittest.main()
