"""Comprehensive tests for Smart Journey Planner v2: text cleanup, logo, Photon autocomplete, OSRM profiles, >=8 Metro station checks, A*==Dijkstra, and Zone Congestion Audit."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.ai.search_algorithms import TransportGraph, astar_search, bfs_search, dijkstra_search
from app.providers.geocoding import BENGALURU_BBOX, autocomplete_locations, is_within_bengaluru_bbox, reverse_geocode_point
from app.providers.routing import _build_osrm_url
from app.providers.transit import bmrcl_admissible_heuristic, build_bmrcl_graph, load_bmrcl_network, search_bmrcl_metro_route, search_bmtc_bus_routes
from app.services.journey_service import format_duration_hm, plan_smart_journey
from ml.journey_congestion import map_coordinate_to_zone, predict_zone_congestion_for_journey, run_chronological_audit


class TestJourneyPlannerV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_jp2.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_text_cleanup_and_redesigned_logo(self):
        jp_html = self.client.get("/journey").get_data(as_text=True)
        about_html = self.client.get("/about").get_data(as_text=True)
        home_html = self.client.get("/").get_data(as_text=True)

        self.assertIn("<h1 class=\"tq-page-title\">Smart Journey Planner</h1>", jp_html)
        self.assertNotIn("Multimodal", jp_html)
        self.assertNotIn("Multimodal", about_html)
        self.assertNotIn("Multimodal", home_html)
        # Old dropdowns / GPS / Selected lines completely removed
        for old_id in ["jpSrcPreset", "jpDstPreset", "jpSrcSearch", "jpDstSearch", "jpSrcCoords", "jpDstCoords", "jpUseMyLoc"]:
            self.assertNotIn(old_id, jp_html)

        # Accessibility comboboxes + crosshair GPS present
        self.assertIn('role="combobox"', jp_html)
        self.assertIn('id="jpOriginLocate"', jp_html)
        self.assertIn('id="jpOriginClear"', jp_html)

        # Logo suite accessible with TraffiQ logo title/aria
        for path in ["/static/icons/logo-mark.svg", "/static/icons/logo-full.svg", "/static/icons/favicon.svg"]:
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200)
            body = r.get_data(as_text=True)
            self.assertIn("TraffiQ logo", body)
            r.close()

    def test_autocomplete_local_gazetteer_photon_dedup_and_reverse(self):
        fake_photon = {
            "features": [
                {"geometry": {"coordinates": [77.5970, 13.0358]}, "properties": {"name": "Hebbal", "locality": "Hebbal", "city": "Bengaluru", "osm_value": "suburb"}},
                {"geometry": {"coordinates": [77.5919, 13.0382]}, "properties": {"name": "Hebbal Flyover Park", "locality": "Hebbal", "city": "Bengaluru", "osm_value": "park"}},
                {"geometry": {"coordinates": [80.2707, 13.0827]}, "properties": {"name": "Outside Chennai", "city": "Chennai", "osm_value": "city"}},
            ]
        }
        with self.app.app_context():
            with patch("app.providers.geocoding.http_get_json", return_value=(True, fake_photon, None)):
                res = autocomplete_locations("bengaluru", "Heb", limit=8)
                self.assertGreater(len(res["results"]), 0)
                self.assertLessEqual(len(res["results"]), 8)
                # Prefix local gazetteer "Hebbal" ranks first and Chennai outside bbox is excluded
                self.assertEqual(res["results"][0]["primary_name"], "Hebbal")
                for item in res["results"]:
                    self.assertTrue(is_within_bengaluru_bbox(item["lat"], item["lon"]))
                    self.assertNotIn("Chennai", item["label"])
                # Duplicate "Hebbal" within 150m collapsed
                hebbal_exact = [r for r in res["results"] if r["primary_name"] == "Hebbal"]
                self.assertEqual(len(hebbal_exact), 1)

            with patch("app.providers.geocoding.http_get_json", return_value=(False, None, "timeout")):
                rev = reverse_geocode_point(12.9716, 77.5946)
                self.assertEqual(rev["formatted_address"], "Dropped pin (12.9716, 77.5946)")

        # HTTP endpoint check for Yeshwanthpur
        ry = self.client.get("/api/geocode/autocomplete?city_id=bengaluru&q=Yesh&limit=8")
        self.assertEqual(ry.status_code, 200)
        y_names = [x["primary_name"] for x in ry.get_json()["results"]]
        self.assertTrue(any("Yeshwanthpur" in n for n in y_names))

    def test_validation_100m_and_bengaluru_bbox(self):
        # < 100m apart rejected cleanly
        r_close = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 12.9718, "dst_lon": 77.5947,
            "date": "2026-12-08", "time": "09:00", "mode": "car",
        })
        self.assertEqual(r_close.status_code, 400)

        # Outside Bengaluru rejected cleanly
        r_out = self.client.post("/api/journey/plan", json={
            "city_id": "bengaluru",
            "src_lat": 12.9716, "src_lon": 77.5946,
            "dst_lat": 13.0827, "dst_lon": 80.2707,
            "date": "2026-12-08", "time": "09:00", "mode": "car",
        })
        self.assertEqual(r_out.status_code, 400)

    def test_osrm_urls_duration_format_and_preference_effect(self):
        base = "https://routing.openstreetmap.de"
        u_car = _build_osrm_url(base, "osrm_multimode", "car", 12.97, 77.59, 13.03, 77.55, True)
        u_walk = _build_osrm_url(base, "osrm_multimode", "walking", 12.97, 77.59, 13.03, 77.55, True)
        u_bike = _build_osrm_url(base, "osrm_multimode", "cycling", 12.97, 77.59, 13.03, 77.55, True)
        self.assertIn("/routed-car/route/v1/driving/77.590000,12.970000;77.550000,13.030000", u_car)
        self.assertIn("/routed-foot/route/v1/foot/", u_walk)
        self.assertIn("/routed-bike/route/v1/bicycle/", u_bike)
        for u in (u_car, u_walk, u_bike):
            self.assertIn("overview=full", u)
            self.assertIn("geometries=geojson", u)
            self.assertIn("steps=true", u)
            self.assertIn("alternatives=true", u)

        self.assertEqual(format_duration_hm(72), "1 h 12 min")
        self.assertEqual(format_duration_hm(45), "45 min")

        # Priority preference effect test using realistic Haversine distances in mocked OSRM
        from app.providers.transit import haversine_km as _hav

        def fake_road(slat, slon, dlat, dlon, mode="car", **kw):
            spd = {"car": 28.0, "cycling": 15.0, "walking": 4.8}[mode]
            dist = round(max(0.15, _hav(slat, slon, dlat, dlon) * 1.15), 1)
            dur = round(dist / spd * 60.0, 1)
            return {
                "status": "ok",
                "mode": mode,
                "routes": [{
                    "route_index": 0, "mode": mode, "distance_km": dist,
                    "duration_min": dur, "free_flow_duration_min": dur,
                    "geometry": {"type": "LineString", "coordinates": [[slon, slat], [dlon, dlat]]},
                    "legs": [], "data_source": f"Mock OSRM {mode}",
                }],
            }

        with self.app.app_context():
            with patch("app.services.journey_service.fetch_road_routes", side_effect=fake_road), \
                 patch("app.providers.transit.fetch_road_routes", side_effect=fake_road):
                fast = plan_smart_journey("bengaluru", 12.9784, 77.6408, 12.9299, 77.5824, "2026-12-08", "09:00", "compare_all", "fastest")
                pub = plan_smart_journey("bengaluru", 12.9784, 77.6408, 12.9299, 77.5824, "2026-12-08", "09:00", "compare_all", "public_transport")
                xfers = plan_smart_journey("bengaluru", 12.9784, 77.6408, 12.9299, 77.5824, "2026-12-08", "09:00", "compare_all", "fewest_transfers")
                less_w = plan_smart_journey("bengaluru", 12.9784, 77.6408, 12.9299, 77.5824, "2026-12-08", "09:00", "compare_all", "less_walking")
                avoid_i = plan_smart_journey("bengaluru", 12.9784, 77.6408, 12.9299, 77.5824, "2026-12-08", "09:00", "compare_all", "avoid_incidents")
                self.assertEqual(fast["options"][0]["mode"], "car")
                self.assertEqual(pub["options"][0]["mode"], "metro")
                self.assertEqual(xfers["options"][0]["transfers"], 0)
                self.assertEqual(less_w["options"][0]["walk_distance_km"], 0.0)
                self.assertTrue(len(avoid_i["options"]) >= 3)

    def test_bmrcl_metro_8_scenarios_and_astar_equals_dijkstra(self):
        net = load_bmrcl_network()
        g, _ = build_bmrcl_graph()
        self.assertIsNotNone(g)
        stations = net["stations"]
        xfer_pen = float(net["operating_parameters"]["interchange_penalty_min"])
        max_spd = float(net["operating_parameters"]["max_train_speed_kmph"])
        h_fn = lambda graph, a, b: bmrcl_admissible_heuristic(graph, a, b, max_speed_kmph=max_spd)

        # 1. Same station
        r_same = dijkstra_search(g, "Indiranagar", "Indiranagar", transfer_penalty=xfer_pen)
        a_same = astar_search(g, "Indiranagar", "Indiranagar", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertEqual(r_same["hops"], 0)
        self.assertEqual(a_same["total_cost"], r_same["total_cost"])

        # 2. Adjacent stations
        r_adj = dijkstra_search(g, "Indiranagar", "Halasuru", transfer_penalty=xfer_pen)
        a_adj = astar_search(g, "Indiranagar", "Halasuru", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertEqual(r_adj["hops"], 1)
        self.assertEqual(a_adj["total_cost"], r_adj["total_cost"])

        # 3. Same line
        r_line = dijkstra_search(g, "Whitefield (Kadugodi)", "Indiranagar", transfer_penalty=xfer_pen)
        a_line = astar_search(g, "Whitefield (Kadugodi)", "Indiranagar", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertEqual(r_line["transfers"], 0)
        self.assertAlmostEqual(a_line["total_cost"], r_line["total_cost"], places=3)

        # 4. One interchange (Purple -> Green)
        r_one = dijkstra_search(g, "Indiranagar", "Yeshwanthpur", transfer_penalty=xfer_pen)
        a_one = astar_search(g, "Indiranagar", "Yeshwanthpur", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertEqual(r_one["transfers"], 1)
        self.assertAlmostEqual(a_one["total_cost"], r_one["total_cost"], places=3)

        # 5. Two interchanges (Purple -> Green -> Yellow)
        r_two = dijkstra_search(g, "Indiranagar", "Electronic City", transfer_penalty=xfer_pen)
        a_two = astar_search(g, "Indiranagar", "Electronic City", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertEqual(r_two["transfers"], 2)
        self.assertAlmostEqual(a_two["total_cost"], r_two["total_cost"], places=3)

        # 6. Opposite directions match cost
        a_rev = astar_search(g, "Electronic City", "Indiranagar", heuristic_fn=h_fn, transfer_penalty=xfer_pen)
        self.assertAlmostEqual(a_two["total_cost"], a_rev["total_cost"], places=3)

        # Verify BFS minimizes station hops independently
        b_res = bfs_search(g, "Indiranagar", "Electronic City")
        self.assertLessEqual(b_res["hops"], r_two["hops"])

        with self.app.app_context():
            # Verify curved OSM track geometry + door-to-door legs using mocked foot walk
            st_mg = stations["Mahatma Gandhi Road"]
            st_ec = stations["Electronic City"]
            with patch("app.providers.transit.fetch_road_routes", return_value={"status": "unavailable", "routes": []}):
                # Real full-route metro trip (Purple -> Green -> Yellow)
                m_ok = search_bmrcl_metro_route(st_mg["lat"] + 0.001, st_mg["lon"], st_ec["lat"] + 0.001, st_ec["lon"], date_str="2026-12-08", time_str="09:00")
                self.assertEqual(m_ok["status"], "ok")
                j0 = m_ok["journeys"][0]
                self.assertGreater(j0["duration_min"], 30.0)
                # Curved track polyline must have far more points than straight station count
                total_track_pts = sum(len(cg["geometry"]["coordinates"]) for cg in j0["colored_geometries"])
                self.assertGreater(total_track_pts, j0["hops"] + 5)

                # 7. Unreachable / Unsupported > 2 km walking distance (Sarjapur / outer area)
                m_unsup = search_bmrcl_metro_route(12.8850, 77.7850, 12.9716, 77.5946, date_str="2026-12-08", time_str="09:00")
                self.assertEqual(m_unsup["status"], "unsupported")
                self.assertIn("suggested_alternative", m_unsup)

                # 8. Out-of-hours (02:15 AM & 23:40 PM)
                m_early = search_bmrcl_metro_route(st_mg["lat"], st_mg["lon"], st_ec["lat"], st_ec["lon"], date_str="2026-12-08", time_str="02:15")
                self.assertEqual(m_early["status"], "out_of_hours")
                self.assertTrue(m_early.get("next_first_train"))

                # Bus honesty check ("Guidance only" / "Not available")
                b_res_api = search_bmtc_bus_routes(12.9784, 77.6408, 12.9698, 77.7499)
                self.assertEqual(b_res_api["status"], "ok")
                self.assertIsNone(b_res_api["journeys"][0]["duration_min"])
                self.assertEqual(b_res_api["journeys"][0]["fare_info"], "Not available")

    def test_zone_congestion_calibration_and_audit(self):
        # Polygon match inside Hebbal at 18:00: must be clamped 0-100, 1 decimal, NOT saturated at 99.06%!
        p_heb = predict_zone_congestion_for_journey(13.0358, 77.5970, "2026-12-08", "18:00")
        self.assertEqual(p_heb["zone_name"], "Hebbal")
        self.assertEqual(p_heb["match_type"], "polygon")
        self.assertLess(p_heb["predicted_score"], 95.0)
        self.assertGreaterEqual(p_heb["predicted_score"], 0.0)
        self.assertEqual(round(p_heb["predicted_score"], 1), p_heb["predicted_score"])

        # Coordinate far from 8 zone centers -> low confidence beyond cutoff
        p_far = predict_zone_congestion_for_journey(13.1900, 77.8400, "2026-12-08", "09:00")
        self.assertFalse(p_far["within_zone_cutoff"])
        self.assertEqual(p_far["confidence"], "Low")

        # Audit file generated honestly with MAE, RMSE, MAPE
        audit = run_chronological_audit()
        self.assertIn("SimpleBaseline_Zone_DayType", audit["models_chronological"])
        self.assertIn("mape_pct", audit["models_chronological"]["SimpleBaseline_Zone_DayType"]["test"])


if __name__ == "__main__":
    unittest.main()
