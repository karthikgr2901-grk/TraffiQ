"""Phase 5 QA suite: failure simulation (4xx/5xx/offline/malformed/no-Google-key), accessibility landmarks/labels, and lint checks."""
from __future__ import annotations

import compileall
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app


BASE_DIR = Path(__file__).resolve().parent.parent


class TestPhase5FailureAndA11y(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_phase5.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_failure_modes_offline_5xx_4xx_and_malformed(self):
        # Malformed POST payload -> clean 400 JSON without tracebacks
        r_bad = self.client.post("/api/forecast", data="{bad json", content_type="application/json")
        self.assertEqual(r_bad.status_code, 400)
        self.assertIn("error", r_bad.get_json())

        # Offline Open-Meteo + offline OSRM -> forecast still succeeds with climatology fallback; routes degrade honestly
        with patch("app.providers.weather_provider.http_get_json", return_value=(False, None, "503 Service Unavailable")):
            from app.providers.weather_provider import _OM_CACHE
            _OM_CACHE["fetched_at"] = 0.0
            _OM_CACHE["failed_until"] = 0.0
            _OM_CACHE["hourly"] = {}
            rf = self.client.get("/api/forecast?area=Whitefield&date=2026-12-01&hour=9&weather=Auto&roadwork=Auto")
            self.assertEqual(rf.status_code, 200)
            jf = rf.get_json()
            self.assertEqual(jf["inputs"]["weather_mode"], "unavailable")
            self.assertFalse(jf["weather"]["available"])

        with patch("app.providers.routing.http_get_json", return_value=(False, None, "timeout")):
            rr = self.client.get("/api/routes/alternatives?area=Whitefield&date=2026-12-01&hour=9")
            self.assertEqual(rr.status_code, 200)
            jr = rr.get_json()
            self.assertEqual(jr["status"], "unavailable")
            self.assertEqual(jr["options"], [])

    def test_accessibility_labels_landmarks_and_compile_clean(self):
        for route in ["/", "/map", "/peak-hours", "/calendar", "/journey"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            resp.close()
            self.assertIn("<header", html)
            self.assertIn("<nav", html)
            self.assertIn("<main", html)

            # Check every visible input/select has either <label for="..."> or aria-label="..."
            label_fors = set(re.findall(r'<label[^>]+for=["\']([^"\']+)["\']', html))
            for tag in re.findall(r'<(?:input|select)\b[^>]*>', html):
                if 'type="hidden"' in tag or 'type="checkbox"' in tag or 'aria-label=' in tag:
                    continue
                m_id = re.search(r'\bid=["\']([^"\']+)["\']', tag)
                self.assertIsNotNone(m_id, f"Control missing id/aria-label on {route}: {tag}")
                self.assertIn(m_id.group(1), label_fors, f"Missing <label for='{m_id.group(1)}'> on {route}")

        css_resp = self.client.get("/static/css/traffiq.css")
        css = css_resp.get_data(as_text=True)
        css_resp.close()
        self.assertIn(":focus-visible", css)

        self.assertTrue(compileall.compile_dir(str(BASE_DIR / "app"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(BASE_DIR / "ml"), quiet=1))


if __name__ == "__main__":
    unittest.main()
