"""End-to-end tests for single-admin authentication, CSRF, incident lifecycle, and city dataset upload."""
from __future__ import annotations

import io
import tempfile
import unittest
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from app import create_app


class TestAdminSecurityAndWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_admin.db"
        cls.app = create_app({
            "TESTING": True,
            "DATABASE_PATH": cls.db_path,
        })
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def _csrf(self) -> str:
        return self.client.get("/api/admin/csrf").get_json()["csrf_token"]

    def test_unauthenticated_and_csrf_blocked(self):
        anon_client = self.app.test_client()
        r_nocsrf = anon_client.post("/api/admin/login", json={"username": "x", "password": "y"})
        self.assertEqual(r_nocsrf.status_code, 403)

        r_unauth = anon_client.get("/api/admin/overview")
        self.assertEqual(r_unauth.status_code, 401)

    def test_e2e_single_admin_incident_lifecycle_and_city_upload(self):
        csrf = self._csrf()

        # First-time single admin creation succeeds without secret key
        ok_enroll = self.client.post(
            "/api/admin/enroll",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "email": "admin1@traffiq.local", "password": "StrongPassword!9"},
        )
        self.assertEqual(ok_enroll.status_code, 201)

        # Creating a second admin must be blocked (single-admin enforcement)
        second_enroll = self.client.post(
            "/api/admin/enroll",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin2", "email": "admin2@traffiq.local", "password": "StrongPassword!9"},
        )
        self.assertEqual(second_enroll.status_code, 403)

        # Sign out and verify wrong password is rejected, then valid login succeeds
        self.client.post("/api/admin/logout", headers={"X-CSRF-Token": csrf})
        bad_login = self.client.post(
            "/api/admin/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "password": "WrongPassword"},
        )
        self.assertEqual(bad_login.status_code, 401)

        ok_login = self.client.post(
            "/api/admin/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "password": "StrongPassword!9"},
        )
        self.assertEqual(ok_login.status_code, 200)

        ist = ZoneInfo("Asia/Kolkata")
        now_ist = datetime.now(ist)
        inc_start = (now_ist - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M")
        inc_end = (now_ist + timedelta(days=5)).strftime("%Y-%m-%dT%H:%M")

        # Create & publish a Road Closure incident in Indiranagar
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
                "start_datetime": inc_start,
                "end_datetime": inc_end,
                "description": "Temporary lane closure for structural maintenance.",
                "source_name": "Bengaluru Traffic Police",
            },
        )
        self.assertEqual(inc_resp.status_code, 201)
        inc_id = inc_resp.get_json()["incident"]["id"]

        active_list = self.client.get("/api/incidents/active?city_id=bengaluru").get_json()["incidents"]
        self.assertTrue(any(i["id"] == inc_id for i in active_list))

        adv = self.client.post("/api/advisor", json={
            "city_id": "bengaluru", "area_name": "Indiranagar", "date": now_ist.strftime("%Y-%m-%d"), "hour": 9
        }).get_json()
        self.assertIn("R04", adv["rules_triggered"])

        res_resp = self.client.patch(
            f"/api/admin/incidents/{inc_id}/status",
            headers={"X-CSRF-Token": csrf},
            json={"status": "resolved"},
        )
        self.assertEqual(res_resp.status_code, 200)
        active_after = self.client.get("/api/incidents/active?city_id=bengaluru").get_json()["incidents"]
        self.assertFalse(any(i["id"] == inc_id for i in active_after))

        # Register new city & validate uploaded CSV dataset
        city_resp = self.client.post(
            "/api/admin/cities",
            headers={"X-CSRF-Token": csrf},
            json={
                "id": "mysuru", "name": "Mysuru", "region": "Karnataka",
                "holiday_region": "KA", "center_lat": 12.2958, "center_lon": 76.6394,
            },
        )
        self.assertEqual(city_resp.status_code, 200)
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

        logs = self.client.get("/api/admin/audit-logs").get_json()["audit_logs"]
        actions = {l["action"] for l in logs}
        self.assertTrue({"enroll_admin", "admin_login", "create_incident", "update_incident_status", "create_city", "upload_validate_dataset"}.issubset(actions))

        out = self.client.post("/api/admin/logout", headers={"X-CSRF-Token": csrf})
        self.assertEqual(out.status_code, 200)
        self.assertEqual(self.client.get("/api/admin/me").status_code, 401)

    def test_news_image_upload_validation_and_automatic_expiry_cleanup(self):
        from PIL import Image
        from app.services.incident_service import cleanup_expired_news, list_incidents

        ist = ZoneInfo("Asia/Kolkata")
        base_day = (datetime.now(ist) + timedelta(days=2)).date()
        start_ist = datetime.combine(base_day, time(10, 0), tzinfo=ist)
        end_ist = datetime.combine(base_day, time(12, 0), tzinfo=ist)
        start_str = start_ist.strftime("%Y-%m-%dT%H:%M")
        end_str = end_ist.strftime("%Y-%m-%dT%H:%M")

        csrf = self._csrf()
        # Sign in as existing admin1 (created in previous test or create if run standalone)
        login_r = self.client.post(
            "/api/admin/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "admin1", "password": "StrongPassword!9"},
        )
        if login_r.status_code != 200:
            self.client.post(
                "/api/admin/enroll",
                headers={"X-CSRF-Token": csrf},
                json={"username": "admin1", "email": "admin1@traffiq.local", "password": "StrongPassword!9"},
            )

        # Reject invalid non-image executable payload
        bad_up = self.client.post(
            "/api/admin/news",
            headers={"X-CSRF-Token": csrf},
            data={
                "city_id": "bengaluru",
                "title": "Bad Upload Test",
                "category": "Road Construction",
                "affected_area": "Hebbal",
                "description": "Test",
                "severity": "MEDIUM",
                "start_datetime": start_str,
                "end_datetime": end_str,
                "image": (io.BytesIO(b"#!/bin/sh\necho hack\n"), "exploit.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_up.status_code, 400)

        # Reject expiry <= start
        bad_dt = self.client.post(
            "/api/admin/news",
            headers={"X-CSRF-Token": csrf},
            json={
                "city_id": "bengaluru", "title": "Invalid Dates", "category": "Road Construction",
                "affected_area": "Hebbal", "description": "Test", "severity": "MEDIUM",
                "start_datetime": end_str, "end_datetime": start_str,
            },
        )
        self.assertEqual(bad_dt.status_code, 400)

        # Valid PNG image upload + temporary news with start=10:00 IST, expiry=12:00 IST
        img_buf = io.BytesIO()
        Image.new("RGB", (40, 40), color=(23, 107, 135)).save(img_buf, format="PNG")
        img_buf.seek(0)

        ok_up = self.client.post(
            "/api/admin/news",
            headers={"X-CSRF-Token": csrf},
            data={
                "city_id": "bengaluru",
                "title": "Temporary Flyover Inspection",
                "category": "Road Construction",
                "affected_area": "Hebbal",
                "affected_road": "Hebbal Flyover",
                "description": "Scheduled 2-hour inspection.",
                "severity": "MEDIUM",
                "start_datetime": start_str,
                "end_datetime": end_str,
                "source_name": "BTP Advisory",
                "source_url": "https://btp.gov.in/",
                "recommended_alt_route": "Use Outer Ring Road service lane",
                "image": (img_buf, "flyover.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_up.status_code, 201)
        inc = ok_up.get_json()["incident"]
        img_rel = inc["image_path"]
        self.assertTrue(img_rel and img_rel.startswith("uploads/news/"))
        img_disk = Path(self.app.config["NEWS_UPLOAD_DIR"]).parent.parent / img_rel
        self.assertTrue(img_disk.exists())

        with self.app.app_context():
            # 1) Before start (09:00 IST): scheduled, not active
            before = list_incidents(city_id="bengaluru", status="active", now_dt=(start_ist - timedelta(hours=1)).astimezone(timezone.utc))
            self.assertFalse(any(i["id"] == inc["id"] for i in before))

            # 2) During active window (11:00 IST): visible as active
            during = list_incidents(city_id="bengaluru", status="active", now_dt=(start_ist + timedelta(hours=1)).astimezone(timezone.utc))
            self.assertTrue(any(i["id"] == inc["id"] for i in during))

            # 3) At expiry (12:00 IST): excluded & cleaned up from DB + orphaned image deleted
            res_clean = cleanup_expired_news(now_dt=end_ist.astimezone(timezone.utc))
            self.assertGreaterEqual(res_clean["deleted_expired_count"], 1)
            after = list_incidents(city_id="bengaluru", include_non_public=True, now_dt=end_ist.astimezone(timezone.utc))
            self.assertFalse(any(i["id"] == inc["id"] for i in after))
            self.assertFalse(img_disk.exists())

        self.client.post("/api/admin/logout", headers={"X-CSRF-Token": csrf})


if __name__ == "__main__":
    unittest.main()
