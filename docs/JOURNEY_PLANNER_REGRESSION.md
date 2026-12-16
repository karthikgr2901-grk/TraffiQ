# TraffiQ Journey Planner Regression & Isolation Verification

**Date**: 2026-12-17  
**Branch**: `feature/weather-aware-liquid-glass`

---

## 1. Preserved Functionality Guarantee
All routing engines, transit graphs, autocomplete modules, and coordinate validation checks inside **Smart Journey Planner (`/journey`)** remain completely intact across the UI/prediction upgrade:
- **Local Gazetteer + Photon Komoot Autocomplete (`/api/journey/suggest`)**: Instant prefix > word-prefix > substring matching across all monitored areas & BMRCL stations + Bengaluru bbox (`[77.35..77.85, 12.75..13.20]`) deduplicated at `150 m`.
- **Mode-Specific Road Routing (`app/providers/routing.py`)**: Dedicated FOSSGIS endpoints (`routed-car`, `routed-foot`, `routed-bike`) with GeoJSON `overview=full`, speed-sanity validation (`walk <= 9 km/h`), congestion-adjusted Car duration range via empirical Isotonic TTI (`ml/tti_calibration.py`), and `motorcycle` honestly flagged `unsupported`.
- **Verified BMRCL Namma Metro Graph Search (`app/ai/metro_graph.py`)**: Admissible `A*` (`haversine / max_speed`) matching `Dijkstra` optimal cost, `BFS` hop-count option, real curved OSM track geometry (`Purple`, `Green`, `Yellow`, `Pink`), `<= 2 km` foot-walk access legs, and operating-hour schedules.
- **Verified BMTC Guidance (`app/providers/transit.py`)**: Real route lookups from verified GTFS/route store without fabricated timetables or fares.
- **Public UI Terminology Cleanup**: Removed prominent `"OSRM"` technical acronyms from primary commuter card headings and comparison labels in `app/templates/journey.html` and `app/services/journey_service.py` while retaining required OpenStreetMap / FOSSGIS map & API attribution cleanly.

---

## 2. Deep-Link Integration from Simplified Pages
The redesigned **Control Map** (`/`), **Upcoming Peak Hours** (`/peak-hours`), and **Traffic Calendar** (`/calendar`) now link directly into Smart Journey Planner via:
- `/journey?to_area=<area>&date=<YYYY-MM-DD>&time=<HH:00>` (e.g., `Find Alternative Route` on Control Map and `Plan Route` inside Calendar day drawer).
- `journey.html` automatically parses query parameters on load, selects matching Destination gazetteer coordinates, and pre-populates Departure Date/Time cleanly without breaking manual Origin selection or Geolocation.

---

## 3. Automated Regression Results
All Journey Planner tests in `tests/test_journey_planner_v2.py` and `tests/test_routing_feed_incidents.py` pass inside the `60 / 60 OK` suite:
- `test_text_cleanup_and_redesigned_logo`: PASS
- `test_autocomplete_local_gazetteer_photon_dedup_and_reverse`: PASS
- `test_validation_100m_and_bengaluru_bbox`: PASS
- `test_osrm_urls_duration_format_and_preference_effect`: PASS
- `test_bmrcl_metro_8_scenarios_and_astar_equals_dijkstra`: PASS
- `test_zone_congestion_calibration_and_audit`: PASS
- `test_bengaluru_metro_works_while_other_cities_isolated`: PASS
- `test_walking_speed_sanity_rejects_driving_speed_mislabel`: PASS
- `test_motorcycle_not_relabelled_under_osrm`: PASS
