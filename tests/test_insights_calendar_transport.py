"""Tests for Traffic Insights grouping/relevance, 5-mode Daily Travel Outlook Calendar, and Bengaluru transport layers."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestInsightsCalendarTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_ict.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_traffic_insights_grouping_reasons_and_corridor_specificity(self):
        # Verify Koramangala and Electronic City produce distinct insights & contributing factors
        r_km = self.client.get("/api/peak-hours/upcoming?area=Koramangala&days=7&time_filter=all")
        self.assertEqual(r_km.status_code, 200)
        d_km = r_km.get_json()
        self.assertIn("insight_cards", d_km)
        self.assertGreater(len(d_km["insight_cards"]), 0)
        # Grouping reduces 7 daily rows into fewer consolidated cards when conditions repeat cleanly
        self.assertLess(len(d_km["insight_cards"]), 7)
        c0 = d_km["insight_cards"][0]
        self.assertTrue(c0["contributing_factors"])
        # Distant BMRCL Phase 2A ORR work must NOT be presented as a direct Koramangala corridor construction alert
        self.assertFalse(any("Phase 2A" in str(a.get("title")) for a in c0.get("alerts", [])))

        r_ec = self.client.get("/api/peak-hours/upcoming?area=Electronic%20City&days=7&time_filter=all")
        d_ec = r_ec.get_json()
        self.assertNotEqual(
            d_km["insight_cards"][0]["band"],
            d_ec["insight_cards"][0]["band"],
        )

        # Band filter HIGH should exclude LOW cards
        r_hi = self.client.get("/api/peak-hours/upcoming?area=Electronic%20City&days=7&band_filter=HIGH")
        self.assertEqual(r_hi.status_code, 200)
        for card in r_hi.get_json()["insight_cards"]:
            self.assertEqual(card["band"], "HIGH")

    def test_calendar_default_daily_outlook_and_five_modes(self):
        # Default mode without ?mode= must be daily_outlook (not midnight hour=2 LOW everywhere!)
        cal_def = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Koramangala&year=2026&month=12&hour=2").get_json()
        self.assertEqual(cal_def["mode"], "daily_outlook")
        self.assertIn("Daily Travel Outlook", cal_def["cell_definition"])
        self.assertEqual(len(cal_def["days"]), 31)
        d0 = cal_def["days"][0]
        for key in ["morning_category", "afternoon_category", "evening_category", "dominant_influences", "horizon_label"]:
            self.assertIn(key, d0)
        self.assertEqual(d0["category"], "HIGH")
        self.assertIn("upcoming_events_feed", cal_def)
        self.assertTrue(any("Christmas" in str(x["title"]) for x in cal_def["upcoming_events_feed"]))

        # Electronic City at Morning/Afternoon/Evening vs explicit 2:00 AM mode
        cal_2am = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Electronic%20City&year=2026&month=12&mode=hour&hour=2").get_json()
        self.assertEqual(cal_2am["mode"], "hour")
        self.assertIn("Traffic expected at 2:00 AM", cal_2am["cell_definition"])
        self.assertTrue(all(d["category"] == "LOW" for d in cal_2am["days"]))

        cal_eve = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Electronic%20City&year=2026&month=12&mode=evening").get_json()
        self.assertEqual(cal_eve["mode"], "evening")
        self.assertIn("NEUTRAL", {d["category"] for d in cal_eve["days"]})

        cal_aft = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Koramangala&year=2026&month=12&mode=afternoon").get_json()
        self.assertEqual(cal_aft["mode"], "afternoon")

        ec_outlook = self.client.get("/api/calendar/month?city_id=bengaluru&area_name=Electronic%20City&year=2026&month=12&mode=daily_outlook").get_json()
        self.assertEqual(ec_outlook["days"][0]["evening_category"], "NEUTRAL")
        self.assertIn("Evening MODERATE peak", str(ec_outlook["days"][0].get("peak_warning")))

    def test_transport_network_layers_and_upcoming_exclusion(self):
        res = self.client.get("/api/map/transport-layers")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        op = data["operational_metro"]
        self.assertTrue(op["routable"])
        colours = {l["line_key"]: l["colour"] for l in op["lines"]}
        self.assertEqual(colours["Purple"], "#7E3F98")
        self.assertEqual(colours["Green"], "#00A651")
        self.assertEqual(colours["Yellow"], "#D4A017")
        self.assertEqual(colours["Pink"], "#D81B60")
        self.assertTrue(all(len(l["coordinates"]) >= 6 for l in op["lines"]))

        up = data["upcoming_metro"]
        self.assertFalse(up["routable"])
        self.assertIn("Not available for current journeys", up["notice"])
        self.assertGreaterEqual(len(up["corridors"]), 3)
        self.assertGreaterEqual(len(up["stations"]), 25)

        rwy = data["railways"]
        self.assertFalse(rwy["routable"])
        self.assertGreaterEqual(len(rwy["corridors"]), 4)
        codes = {s["code"] for s in data["railway_stations"] if s.get("code")}
        for major_code in ["SBC", "YPR", "SMVB", "BNC", "KJM", "YNK"]:
            self.assertIn(major_code, codes)

        sub = data["suburban_rail"]
        self.assertFalse(sub["routable"])
        self.assertEqual(len(sub["corridors"]), 4)
        corridor_names = " ".join(c["name"] for c in sub["corridors"])
        for cname in ["Sampige", "Mallige", "Parijaata", "Kanaka"]:
            self.assertIn(cname, corridor_names)

        bus = data["bus_stations"]
        self.assertGreaterEqual(len(bus), 10)
        for b in bus:
            self.assertTrue(12.75 <= b["lat"] <= 13.25 and 77.35 <= b["lon"] <= 77.85)

        # Verify unopened airport Blue Line station is NOT in the routable Journey Planner graph
        with self.app.app_context():
            from app.providers.transit import build_bmrcl_graph
            _g, net = build_bmrcl_graph()
            self.assertNotIn("KIAL Terminals (Airport)", net["stations"])
            self.assertNotIn("Dairy Circle", net["stations"])


if __name__ == "__main__":
    unittest.main()
