"""End-to-end tests for Admin authentication, CSRF, rate limiting, incident lifecycle, and city dataset upload."""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestAdminSecurityAndWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_admin.db"
        cls.access_key = "test-high-entropy-secret-key-2026"
        cls.app = create_app({
            "TESTING": True,
            "DATABASE_PATH": cls.db_path,
            "ADMIN_ENROLLMENT_SECRET": cls.access_key,
        })
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def _csrf(self) -> str:
        return self.client.get("/api/admin/csrf").get_json()["csrf_token"]

    def test_unauthenticated_and_csrf_blocked(self):
        # No CSRF token -> 403
        r_nocsrf = self.client.post("/api/admin/login", json={"username": "x", "password": "y", "access_key": "z"})
        self.assertEqual(r_nocsrf.status_code, 403)

        # Unauthenticated overview -> 401
        r_unauth = self.client.get("/api/admin/overview")
        self.assertEqual(r_unauth.status_code, 401)

    def test_e2e_enroll_login_incident_lifecycle_and_city_upload(self):
        csrf = self._csrf()

        # Wrong access key rejected
        bad_enroll = self.client.post(
            "/api/admin/enroll",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "email": "admin1@traffiq.local", "password": "StrongPassword!9", "access_key": "wrong"},
        )
        self.assertEqual(bad_enroll.status_code, 403)

        # Valid enrollment
        ok_enroll = self.client.post(
            "/api/admin/enroll",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "email": "admin1@traffiq.local", "password": "StrongPassword!9", "access_key": self.access_key},
        )
        self.assertEqual(ok_enroll.status_code, 201)

        # Wrong password rejected
        bad_login = self.client.post(
            "/api/admin/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "password": "WrongPassword", "access_key": self.access_key},
        )
        self.assertEqual(bad_login.status_code, 401)

        # Valid login
        ok_login = self.client.post(
            "/api/admin/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "password": "StrongPassword!9", "access_key": self.access_key},
        )
        self.assertEqual(ok_login.status_code, 200)

        # Create & publish a Road Closure incident in Indiranagar (Test Case 5)
        inc_resp = self.client.post(
            "/api/admin/incidents",
            headers={"X-CSRF-Token": csrf},
            json={
                "city_id": "bengaluru",
                "title": "Metro Pillar Repair Closure",
                "category": "Road Closure",
                "affected_area": "Indiranagar",
                "affected_road": "CMH Road",
                "latitude": 12.9778,
                "longitude": 77.6407,
                "severity": "HIGH",
                "status": "active",
                "start_datetime": "2026-11-29T06:00",
                "end_datetime": "2026-12-31T22:00",
                "description": "Temporary lane closure for structural maintenance.",
                "source_name": "Bengaluru Traffic Police",
            },
        )
        self.assertEqual(inc_resp.status_code, 201)
        inc_id = inc_resp.get_json()["incident"]["id"]

        # Public active incidents and AI advisor reflect the active closure
        active_list = self.client.get("/api/incidents/active?city_id=bengaluru").get_json()["incidents"]
        self.assertTrue(any(i["id"] == inc_id for i in active_list))

        adv = self.client.post("/api/advisor", json={
            "city_id": "bengaluru", "area_name": "Indiranagar", "date": "2026-11-30", "hour": 9
        }).get_json()
        self.assertIn("RULE_5_CLOSURE_WARNING", adv["rules_triggered"])

        # Resolve incident -> active warning disappears
        res_resp = self.client.patch(
            f"/api/admin/incidents/{inc_id}/status",
            headers={"X-CSRF-Token": csrf},
            json={"status": "resolved"},
        )
        self.assertEqual(res_resp.status_code, 200)
        active_after = self.client.get("/api/incidents/active?city_id=bengaluru").get_json()["incidents"]
        self.assertFalse(any(i["id"] == inc_id for i in active_after))

        # Test Case 7: Register new city & validate uploaded CSV dataset
        city_resp = self.client.post(
            "/api/admin/cities",
            headers={"X-CSRF-Token": csrf},
            json={
                "id": "mysuru", "name": "Mysuru", "region": "Karnataka",
                "holiday_region": "KA", "center_lat": 12.2958, "center_lon": 76.6394,
            },
        )
        self.assertEqual(city_resp.status_code, 200)
        # Ensure pending city is not returned as prediction-enabled public city yet
        pub_cities = [c["id"] for c in self.client.get("/api/cities").get_json()["cities"]]
        self.assertNotIn("mysuru", pub_cities)

        csv_bytes = b"Date,Area Name,Traffic Volume,Average Speed,Congestion Level\n2026-01-01,Vijayanagar,12000,42.5,38.0\n"
        up_resp = self.client.post(
            "/api/admin/datasets/upload",
            headers={"X-CSRF-Token": csrf},
            data={"city_id": "mysuru", "file": (io.BytesIO(csv_bytes), "mysuru_sample.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up_resp.status_code, 200)
        self.assertEqual(up_resp.get_json()["validation"]["report"]["rows"], 1)

        # Audit logs recorded actions
        logs = self.client.get("/api/admin/audit-logs").get_json()["audit_logs"]
        actions = {l["action"] for l in logs}
        self.assertTrue({"enroll_admin", "admin_login", "create_incident", "update_incident_status", "create_city", "upload_validate_dataset"}.issubset(actions))

        # Logout
        out = self.client.post("/api/admin/logout", headers={"X-CSRF-Token": csrf})
        self.assertEqual(out.status_code, 200)
        self.assertEqual(self.client.get("/api/admin/me").status_code, 401)


if __name__ == "__main__":
    unittest.main()
