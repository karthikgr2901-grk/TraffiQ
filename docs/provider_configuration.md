# External Provider Configuration Guide

TraffiQ isolates every external dependency behind configurable provider adapters in `app/providers/`.

1. **Map Tiles**:
   - Standard map uses `MAP_TILE_URL` (default `https://tile.openstreetmap.org/{z}/{x}/{y}.png`) or `GOOGLE_MAPS_BROWSER_KEY` when configured. Satellite layer is permanently disabled.
2. **Geocoding (`app/providers/geocoding.py`)**:
   - Queries instant Bengaluru Local Gazetteer first (areas, corridors, operational BMRCL stations), then Komoot Photon (`PHOTON_GEOCODER_URL`, Bengaluru bbox `77.35,12.75,77.85,13.20`) with timeout and caching. Public Nominatim is never used for autocomplete.
3. **Road Routing (`app/providers/routing.py`)**:
   - Configured for FOSSGIS OSRM (`ROAD_ROUTING_API_URL=https://routing.openstreetmap.de`) supporting `car` (`routed-car`), `walking` (`routed-foot`), and `cycling` (`routed-bike`).
   - `motorcycle` is marked unsupported under OSRM unless `ROAD_ROUTING_PROVIDER` is configured with `valhalla` or `graphhopper`.
4. **Public Transport (`app/providers/transit.py`)**:
   - Supports BMRCL Namma Metro graph search (real OSM track alignments, operating hours, headways, OSRM foot walks within `METRO_MAX_WALK_KM=2.0`) and BMTC GTFS stop sequences (`Guidance only`), plus optional OpenTripPlanner (`TRANSIT_ROUTING_API_URL`) or GTFS files (`Data/transit/<city_id>/`).
   - When neither is present, `bus`, `metro`, and `combined_transit` return an explicit `unavailable` status rather than fabricated schedules.
5. **Official Traffic Feeds (`app/providers/social.py`)**:
   - Pre-seeded with verified official agency portals. Supports SSRF-checked RSS/Atom URLs, administrator-curated post links, and optional `X_BEARER_TOKEN` / `SOCIAL_FEED_API_KEY`.
