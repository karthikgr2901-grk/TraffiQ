# TraffiQ — AI Algorithms & Techniques Implemented

1. **Supervised Learning (Regression & Classification — `ml/train.py`)**:
   - **Baselines**: `GroupMeanRegressor` (`RoadMeanBaseline` per area/road, `HourOfWeekMeanBaseline`, `HourMeanBaseline`) and `Ridge` regression.
   - **Ensemble & Tree Models**: `RandomForestRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `RandomForestClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`.
   - **Validation & Hyperparameter Search**: Chronological 70/15/15 splitting with `TimeSeriesSplit` + `RandomizedSearchCV` for Bengaluru daily data, and `GroupShuffleSplit` by junction/segment ID for spatial generalization on GeoJSON profiles.
2. **Unsupervised Learning (`ml/hotspot_clustering.py`)**:
   - `KMeans` (`k = 2..7`) over standardized 6-dimensional Bengaluru Traffic Police junction metrics, evaluated via Silhouette Score (`k = 2`, Silhouette `0.4711`).
3. **Informed & Uninformed AI Search (`app/ai/search_algorithms.py`)**:
   - **Breadth-First Search (`bfs_search`)**: Unweighted minimum-hop baseline on the 88-station BMRCL Namma Metro graph.
   - **Dijkstra's Algorithm (`dijkstra_search`)**: Minimum non-negative distance-cost path search (`km`) across lines and interchanges.
   - **A\* Search (`astar_search`)**: Informed shortest-path search using an admissible Haversine great-circle heuristic `h(n) <= actual_track_distance(n, goal)` to reduce node expansions while preserving optimality.
4. **Symbolic AI & Rule-Based Inference (`app/ai/`)**:
   - Forward-chaining production system (`R01`–`R13`) with priority conflict resolution and backward-chaining goal verification (`BackwardChainingEngine`).
