# TraffiQ REST API Documentation

All API routes are implemented in `app/routes/api_public.py`, `app/routes/api_mobility.py`, and `app/routes/api_admin.py`.

## Public Endpoints
- `GET /api/health`, `GET /api/status`, `GET /api/capabilities`
- `GET /api/cities`, `GET /api/cities/<city_id>`, `GET /api/cities/<city_id>/capabilities`, `GET /api/cities/<city_id>/locations`
- `GET /api/datasets/<city_id>/info`, `GET /api/datasets/<city_id>/summary`
- `GET /api/map/config`, `GET /api/map/locations`, `GET /api/map/hotspots`, `GET /api/map/incidents`, `GET /api/map/transport`
- `POST /api/predict`, `POST /api/predict/batch`, `POST /api/predict/hourly`, `POST /api/predict/best-time`
- `POST /api/geocode`, `GET /api/transport/modes`, `POST /api/routes`, `POST /api/routes/alternatives`, `POST /api/journey/plan`, `POST /api/journey/compare`
- `GET /api/calendar/month`, `GET /api/calendar/holidays`, `GET /api/calendar/events`, `POST /api/calendar/predict`
- `GET /api/feed/sources`, `GET /api/feed/items`, `GET /api/feed/status`
- `GET /api/incidents`, `GET /api/incidents/active`, `GET /api/incidents/upcoming`, `GET /api/incidents/<id>`
- `GET /api/analytics/summary`, `GET /api/analytics/hourly`, `GET /api/analytics/daily`, `GET /api/analytics/monthly`, `GET /api/analytics/locations`, `GET /api/analytics/holidays`, `GET /api/analytics/heatmap`, `GET /api/analytics/export`
- `POST /api/advisor`, `POST /api/advisor/query`
- `GET /api/models/info`, `GET /api/models/metrics`

## Protected Administrator Endpoints (`/api/admin/*`)
All mutating requests require `X-CSRF-Token` matching the session token, and all management routes require an authenticated administrator session (`@admin_required`):
- `GET /api/admin/csrf`, `POST /api/admin/enroll`, `POST /api/admin/login`, `POST /api/admin/logout`, `GET /api/admin/me`
- `GET /api/admin/overview`, `POST /api/admin/cities`, `POST /api/admin/datasets/upload`, `POST /api/admin/models/activate`
- `POST /api/admin/incidents`, `PATCH /api/admin/incidents/<id>/status`
- `POST /api/admin/feed/sources`, `POST /api/admin/feed/sources/<id>/refresh`, `POST /api/admin/feed/items`, `POST /api/admin/feed/items/<id>/convert-incident`
- `POST /api/admin/holidays`, `GET /api/admin/audit-logs`
