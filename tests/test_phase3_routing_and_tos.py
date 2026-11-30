"""Phase 3 tests: TTI(congestion) calibration, overlap & detour filtering, savings gate, Metro & departure shift, Google ToS lock."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.providers.routing import fetch_road_routes
from app.services.corridor_routing_service import compute_better_route_options, load_bengaluru_corridors
from ml.tti_calibration import score_to_tti_range


class TestPhase3RoutingAndTos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_phase3.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_tti_calibration_monotone_and_empirical(self):
        t_low = score_to_tti_range(40.0)
        t_mid = score_to_tti_range(75.0)
        t_high = score_to_tti_range(95.0)
        self.assertGreater(t_low["n_samples"], 8000)
        self.assertGreater(t_low["r2"], 0.5)
        self.assertLessEqual(t_low["tti_mid"], t_mid["tti_mid"])
        self.assertLessEqual(t_mid["tti_mid"], t_high["tti_mid"])
        self.assertGreaterEqual(t_low["tti_low"], 1.0)
        self.assertLessEqual(t_high["tti_high"], 1.7)

    def test_16_corridors_present_and_google_tos_lock(self):
        corrs = load_bengaluru_corridors()
        self.assertEqual(len(corrs), 16)
        cfg = self.client.get("/api/map/config").get_json()
        self.assertNotIn("google_traffic_available", cfg)
        self.assertEqual(cfg["provider"], "leaflet_osm")
        self.assertFalse(cfg["google_routes_configured"])

        # Google Routes MUST NOT be called when MAP_PROVIDER is leaflet_osm even if GOOGLE_MAPS_SERVER_KEY is present
        with self.app.app_context():
            self.app.config["MAP_PROVIDER"] = "leaflet_osm"
            self.app.config["GOOGLE_MAPS_SERVER_KEY"] = "fake-server-key"
            with patch("app.providers.routing._fetch_google_routes") as mock_g, \
                 patch("app.providers.routing.http_get_json", return_value=(False, None, "offline")):
                res = fetch_road_routes(12.9716, 77.5946, 12.9352, 77.6245, mode="car")
                mock_g.assert_not_called()
                self.assertEqual(res["status"], "unavailable")
            self.app.config["GOOGLE_MAPS_SERVER_KEY"] = ""

    def test_detour_overlap_and_savings_gate(self):
        # Main route 10 km, 25 min free-flow; Alt 1 overlaps 95% (filtered); Alt 2 detours 1.6x (>1.4x filtered); Alt 3 genuinely parallel & fast
        main_coords = [[77.600 + i * 0.005, 12.970] for i in range(10)]
        dup_coords = [[77.600 + i * 0.005, 12.9702] for i in range(10)]  # within ~22 m
        detour_coords = [[77.600 + i * 0.005, 12.990] for i in range(10)]
        parallel_fast = [[77.600 + i * 0.005, 12.945] for i in range(10)]  # distinct parallel (~2.7 km offset)

        fake_osrm = {
            "status": "ok",
            "mode": "car",
            "routes": [
                {"route_index": 0, "distance_km": 10.0, "duration_min": 25.0, "free_flow_duration_min": 25.0, "geometry": {"type": "LineString", "coordinates": main_coords}, "data_source": "Mock OSRM"},
                {"route_index": 1, "distance_km": 9.0, "duration_min": 14.0, "free_flow_duration_min": 14.0, "geometry": {"type": "LineString", "coordinates": dup_coords}, "data_source": "Mock OSRM"},
                {"route_index": 2, "distance_km": 16.0, "duration_min": 15.0, "free_flow_duration_min": 15.0, "geometry": {"type": "LineString", "coordinates": detour_coords}, "data_source": "Mock OSRM"},
                {"route_index": 3, "distance_km": 11.0, "duration_min": 13.0, "free_flow_duration_min": 13.0, "geometry": {"type": "LineString", "coordinates": parallel_fast}, "data_source": "Mock OSRM"},
            ],
        }
        with self.app.app_context():
            with patch("app.services.corridor_routing_service.fetch_road_routes", return_value=fake_osrm), \
                 patch("app.services.corridor_routing_service.search_bmrcl_metro_route", return_value={"status": "ok", "journeys": [{"duration_min": 22.0, "distance_km": 9.5, "fare_info": "Rs 30"}]}):
                out = compute_better_route_options(
                    12.970, 77.600, 12.970, 77.645,
                    date_str="2026-12-08", hour=18, corridor_area="Indiranagar", corridor_road="CMH Road",
                )
                self.assertEqual(out["status"], "ok")
                kinds = [o["kind"] for o in out["options"]]
                self.assertLessEqual(len(out["options"]), 3)
                self.assertIn("road_alternative", kinds)
                # Neither near-duplicate nor >1.4x detour passed
                dists = [o["distance_km"] for o in out["options"] if o["kind"] == "road_alternative"]
                self.assertEqual(dists, [11.0])
                for o in out["options"]:
                    self.assertGreaterEqual(o["savings_min"], max(3.0, 0.10 * out["main_route"]["duration_min"]))
                    self.assertIn(o["saving_confidence"], {"likely", "possible"})

            # Case where NO option saves >= max(3 min, 10%) -> honest "already the best option"
            slow_only = {
                "status": "ok",
                "mode": "car",
                "routes": [
                    {"route_index": 0, "distance_km": 4.0, "duration_min": 10.0, "free_flow_duration_min": 10.0, "geometry": {"type": "LineString", "coordinates": main_coords}, "data_source": "Mock OSRM"},
                ],
            }
            with patch("app.services.corridor_routing_service.fetch_road_routes", return_value=slow_only), \
                 patch("app.services.corridor_routing_service._fetch_via_waypoint_osrm", return_value=None), \
                 patch("app.services.corridor_routing_service.search_bmrcl_metro_route", return_value={"status": "unsupported", "journeys": []}):
                out_none = compute_better_route_options(
                    12.970, 77.600, 12.970, 77.630,
                    date_str="2026-12-08", hour=3, corridor_area="Indiranagar", corridor_road="CMH Road",
                )
                self.assertEqual(out_none["options"], [])
                self.assertIn("already the best option", out_none["best_option_message"])

        # HTTP endpoint check
        bad = self.client.get("/api/routes/alternatives?area=Atlantis")
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
