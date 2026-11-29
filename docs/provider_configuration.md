# External Provider Configuration Guide

TraffiQ isolates every external dependency behind configurable provider adapters in `app/providers/`.

1. **Map Tiles & Satellite Imagery**:
   - Standard map uses `MAP_TILE_URL` (default `https://tile.openstreetmap.org/{z}/{x}/{y}.png`).
   - Satellite layer remains disabled unless a licensed `SATELLITE_TILE_URL` and `SATELLITE_TILE_ATTRIBUTION` are configured.
2. **Geocoding (`app/providers/geocoding.py`)**:
   - Queries verified local `traffic_locations` first, then optional Nominatim (`GEOCODING_API_URL`) with timeout and caching.
3. **Road Routing (`app/providers/routing.py`)**:
   - Configured for OSRM (`ROAD_ROUTING_API_URL=https://router.project-osrm.org`) supporting `car` (`driving`), `walking` (`foot`), and `cycling` (`bicycle`).
   - `motorcycle` is marked unsupported under OSRM unless `ROAD_ROUTING_PROVIDER` is configured with `valhalla` or `graphhopper`.
4. **Public Transport (`app/providers/transit.py`)**:
   - Supports OpenTripPlanner (`TRANSIT_ROUTING_API_URL`) or local GTFS files placed in `Data/transit/<city_id>/` (`stops.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`).
   - When neither is present, `bus`, `metro`, and `multimodal` return an explicit `unavailable` status rather than fabricated schedules.
5. **Official Traffic Feeds (`app/providers/social.py`)**:
   - Pre-seeded with verified official agency portals. Supports SSRF-checked RSS/Atom URLs, administrator-curated post links, and optional `X_BEARER_TOKEN` / `SOCIAL_FEED_API_KEY`.
