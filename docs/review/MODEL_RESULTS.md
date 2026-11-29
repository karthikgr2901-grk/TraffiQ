# TraffiQ — Model Evaluation Results (Review Summary)

See [docs/MODEL_EVALUATION.md](../MODEL_EVALUATION.md) for the complete benchmark tables and diagnostic plots:
- **Bengaluru Daily Congestion**: `RoadMeanBaseline` selected over `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, and `HistGradientBoostingRegressor` (Test MAE `16.0641`, RMSE `20.6234`, R² `0.2533`, WAPE `19.98%`; inference `1.611 ms` per `1,341` test rows).
- **Bengaluru Daily Classification (`LOW`/`NEUTRAL`/`HIGH`)**: `RandomForestClassifier` (Val Macro F1 `0.5153`, Test Macro F1 `0.4978`, Test HIGH Recall `0.6840`, HIGH Precision `0.8212`).
- **Bengaluru Hourly BTP Junctions**: `RandomForestRegressor` across 558 junctions × 168 hrs (Test MAE `7.1790%`, R² `0.2467`).
- **K-Means Hotspot Clustering**: `k = 2` (Silhouette Score `0.4711`: 125 Severe Recurring Hotspots, 433 Lower-Intensity Junctions).
- **Multi-City Corridor Speed Models**: `HistGradientBoostingRegressor` (Chennai R² `0.8552`, Hyderabad R² `0.8337`, Pune R² `0.7873`, Mumbai R² `0.7625`, Delhi R² `0.7150`).

Diagnostic plots generated in `docs/review/charts/`:
- `bengaluru_actual_vs_pred.png`
- `bengaluru_residuals.png`
- `bengaluru_area_congestion.png`
- `multi_city_model_r2.png`
