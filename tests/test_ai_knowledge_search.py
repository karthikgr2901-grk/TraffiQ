"""Comprehensive tests for AI Knowledge Base, Forward/Backward Chaining, Graph Search, and BMTC/BMRCL routing."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app
from app.ai.facts import ActiveIncidentFact, HolidayFact, TrafficPredictionFact
from app.ai.inference_engine import BackwardChainingEngine, ForwardChainingEngine
from app.ai.knowledge_base import TrafficKnowledgeBase
from app.ai.search_algorithms import TransportGraph, astar_search, bfs_search, dijkstra_search
from app.providers.transit import build_bmrcl_graph, search_bmrcl_metro_route, search_bmtc_bus_routes


class TestAIKnowledgeAndSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp_dir.name) / "test_ai.db"
        cls.app = create_app({"TESTING": True, "DATABASE_PATH": cls.db_path})

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_forward_chaining_closure_overrides_low_traffic(self):
        kb = TrafficKnowledgeBase()
        kb.populate_from_query(
            city_id="bengaluru",
            city_name="Bengaluru",
            area_name="Indiranagar",
            road_name="CMH Road",
            prediction=TrafficPredictionFact("Bengaluru", "Indiranagar", "2026-11-30 09:00", "LOW", 35.0, "%", "Test", "v1"),
            holiday=HolidayFact("2026-11-30", None, "KA", False, False),
            incidents=[
                ActiveIncidentFact(1, "Indiranagar", "CMH Road", "Road Closure", "HIGH", "2026-11-29T00:00Z", "2026-12-02T00:00Z")
            ],
            alternative_road_available=True,
        )
        trace = ForwardChainingEngine().run(kb)
        self.assertIn("R12", trace["rules_fired"])
        self.assertIn("R04", trace["rules_fired"])
        self.assertNotIn("R09", trace["rules_fired"])  # Favourable LOW advisory suppressed by active closure
        self.assertEqual(trace["primary_conclusion"]["priority"], 1)

    def test_backward_chaining_goal_verification(self):
        kb = TrafficKnowledgeBase()
        kb.populate_from_query(
            city_id="bengaluru",
            city_name="Bengaluru",
            area_name="Koramangala",
            road_name="Sarjapur Road",
            prediction=TrafficPredictionFact("Bengaluru", "Koramangala", "2026-11-30 09:00", "HIGH", 94.0, "%", "Test", "v1"),
            holiday=HolidayFact("2026-11-30", None, "KA", False, False),
            incidents=[],
            metro_available=True,
            alternative_road_available=True,
        )
        bc_alt = BackwardChainingEngine().prove(kb, "is_suitable_alternative_available")
        self.assertTrue(bc_alt["proven"])
        bc_safe = BackwardChainingEngine().prove(kb, "is_route_safe_from_closures")
        self.assertTrue(bc_safe["proven"])

    def test_toy_graph_bfs_dijkstra_astar_and_edge_cases(self):
        g = TransportGraph()
        g.add_node("A", lat=12.97, lon=77.59)
        g.add_node("B", lat=12.98, lon=77.60)
        g.add_node("C", lat=12.99, lon=77.61)
        g.add_node("ISOLATED", lat=13.05, lon=77.70)
        g.add_edge("A", "B", cost=1.5, line="L1")
        g.add_edge("B", "C", cost=1.5, line="L1")
        g.add_edge("A", "C", cost=5.0, line="L2")

        b = bfs_search(g, "A", "C")
        d = dijkstra_search(g, "A", "C")
        a = astar_search(g, "A", "C")
        self.assertEqual(b["hops"], 1)  # Direct hop A->C
        self.assertEqual(d["total_cost"], 3.0)  # Cheaper via B
        self.assertEqual(a["total_cost"], d["total_cost"])  # Admissible heuristic matches Dijkstra

        self.assertFalse(dijkstra_search(g, "A", "ISOLATED")["found"])
        self.assertFalse(astar_search(g, "A", "UNKNOWN")["found"])
        same = bfs_search(g, "A", "A")
        self.assertTrue(same["found"])
        self.assertEqual(same["hops"], 0)

    def test_verified_bmrcl_metro_multi_interchange_search(self):
        g, net = build_bmrcl_graph()
        self.assertIsNotNone(g)
        self.assertGreaterEqual(len(net["stations"]), 85)
        res = astar_search(g, "Indiranagar", "Electronic City")
        self.assertTrue(res["found"])
        self.assertIn("Nadaprabhu Kempegowda Station (Majestic)", res["path"])
        self.assertIn("Rashtreeya Vidyalaya Road (RV Road)", res["path"])

        with self.app.app_context():
            # Indiranagar (12.9784, 77.6408) -> Electronic City (12.8452, 77.6602)
            m = search_bmrcl_metro_route(12.9784, 77.6408, 12.8452, 77.6602, algorithm="astar")
            self.assertEqual(m["status"], "ok")
            j = m["journeys"][0]
            self.assertEqual(j["boarding_station"], "Indiranagar")
            self.assertGreaterEqual(j["transfers"], 2)
            self.assertIsNotNone(j["duration_min"])
            self.assertGreater(j["duration_min"], 20.0)

    def test_verified_bmtc_bus_route_lookup(self):
        with self.app.app_context():
            # Indiranagar (12.9784, 77.6408) -> Whitefield (12.9698, 77.7499)
            b = search_bmtc_bus_routes(12.9784, 77.6408, 12.9698, 77.7499)
            self.assertEqual(b["status"], "ok")
            self.assertGreater(len(b["journeys"]), 0)
            self.assertTrue(b["journeys"][0]["route_no"])
            self.assertIsNone(b["journeys"][0]["duration_min"])


if __name__ == "__main__":
    unittest.main()
