# TraffiQ — System Integration Architecture

1. **Data Layer**: Kaggle Bengaluru CSV (`8,936` rows), BTP Hotspots GeoJSON (`558` junctions), 5 city speed GeoJSONs, Karnataka DPAR 2026 holidays, BMRCL 88-station operational Metro graph, BMTC 5,236-stop / 8,428-route network, SQLite database (`11` tables).
2. **ML & Analytics Layer**: `ml/preprocessing.py` -> `ml/feature_engineering.py` -> `ml/train.py` -> versioned `.joblib` artifacts loaded via `ml/inference.py`.
3. **Knowledge & Reasoning Layer**: `app/services/advisor_service.py` populates `TrafficKnowledgeBase` with ML predictions, holiday context, active non-expired incidents, and transit availability, then runs `ForwardChainingEngine` + `BackwardChainingEngine`.
4. **Routing & Search Layer**: `app/providers/routing.py` uses FOSSGIS OSRM (`routed-car`, `routed-foot`, `routed-bike`) with speed sanity validation; `app/providers/transit.py` runs local BFS/Dijkstra/A* on BMRCL Namma Metro and directional stop-sequence search on BMTC routes.
5. **Presentation & Admin Layer**: Flask REST APIs -> Liquid Glass frontend templates with request-sequence/abort guards, Traffic News auto-expiry + image upload, and `/advisor` live AI Reasoning & Search lab.
