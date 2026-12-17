# TraffiQ Journey Planner Regression & Transport Network Isolation Report

**Date**: 2026-12-17  
**Branch**: `feature/traffic-intelligence-transport-map`

---

## 1. Preserved Functionality Guarantee
All routing engines, transit graphs, autocomplete modules, and coordinate validation checks inside **Smart Journey Planner (`/journey`)** remain completely intact across the Transport Map & Liquid Glass UI upgrade:
- **Local Gazetteer + Photon Komoot Autocomplete (`/api/journey/suggest`)**: Instant prefix > word-prefix > substring matching + Bengaluru bbox (`[77.35..77.85, 12.75..13.20]`) deduplicated at `150 m`.
- **Mode-Specific Road Routing (`app/providers/routing.py`)**: Dedicated FOSSGIS endpoints (`routed-car`, `routed-foot`, `routed-bike`) with GeoJSON `overview=full`, speed-sanity validation (`walk <= 9 km/h`), congestion-adjusted Car duration range via empirical Isotonic TTI (`ml/tti_calibration.py`), and `motorcycle` honestly flagged `unsupported`.
- **Verified BMRCL Namma Metro Graph Search (`app/ai/metro_graph.py`)**: Admissible `A*` (`haversine / max_speed`) matching `Dijkstra` optimal cost, `BFS` hop-count option, real curved OSM track geometry (`Purple`, `Green`, `Yellow`, `Pink` Elevated), `<= 2 km` foot-walk access legs, and operating-hour schedules.
- **Unopened Infrastructure Routing Isolation**: Verified by test that upcoming extensions (`KIAL Terminals (Airport)` Blue Line, `Dairy Circle` Pink Underground, and all 4 K-RIDE `BSRP` Suburban Rail corridors) are excluded from `build_bmrcl_graph()` and never included in Journey Planner routes.

---

## 2. Live HTTP & Automated Regression Results
Verified against live `http://127.0.0.1:5000/api/journey/plan` (`compare_all`, `2026-12-18 09:00 IST`) + `/api/map/transport-layers`:
- **Indiranagar -> Electronic City** (`HTTP 200`):
  - `car`: `20.8 km`, `27–35 min`, `0` transfers
  - `cycling`: `17.6 km`, `1 h 17 min`, `0` transfers
  - `metro`: `28.7 km`, `1 h 38 min`, `2` transfers
  - `walking`: `17.5 km`, `3 h 53 min`, `0` transfers
  - `bus`: `16.5 km`, `Guidance only`, `1` transfer
- **Hebbal -> Yeshwanthpur** (`HTTP 200`):
  - `car`: `8.3 km`, `13–17 min`
  - `cycling`: `11.8 km`, `51 min`
  - `walking`: `11.1 km`, `2 h 28 min`
  - `bus`: `8.1 km`, `Guidance only`
  - `metro`: cleanly flagged `unsupported` (`>2 km` walking limit)
  - `motorcycle`: cleanly flagged `unsupported` (`Car route not relabelled`)
- **Automated Journey Tests**: All 6 test suites in `tests/test_journey_planner_v2.py` + `tests/test_routing_feed_incidents.py` + `tests/test_insights_calendar_transport.py::test_transport_network_layers_and_upcoming_exclusion` pass inside **`63 / 63` `unittest` OK**.
