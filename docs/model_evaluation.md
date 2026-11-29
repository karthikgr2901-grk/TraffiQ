# TraffiQ Machine Learning Model Evaluation Report

All models were trained and evaluated by `ml/train.py` without target leakage. Chronological splitting (`70%` train / `15%` validation / `15%` untouched test) was used for Bengaluru daily CSV data, and `GroupShuffleSplit` by junction/segment ID (`70/15/15`) was used for spatial generalization on hourly GeoJSON datasets.

## 1. Bengaluru Daily Congestion Model (`bengaluru_daily`, v1.0.0)
- **Dataset Split**: 6,255 train (`2022-01-01` to `2023-10-30`), 1,340 validation (`2023-10-30` to `2024-03-18`), 1,341 test (`2024-03-18` to `2024-08-09`).
- **Selected Regression Model**: `RoadMeanBaseline` (selected over `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, and `HistGradientBoostingRegressor` because it achieved the lowest validation MAE/RMSE without overfitting day-to-day noise).
  - **Validation Metrics**: MAE `15.7562`, RMSE `20.1111`, R2 `0.2379`, WAPE `19.33%`
  - **Test Metrics**: MAE `16.0641`, RMSE `20.6234`, R2 `0.2533`, WAPE `19.98%`
  - **P80 Residual Interval**: `23.35` percentage points
- **Selected Congestion Classifier (`LOW`/`NEUTRAL`/`HIGH`)**: `RandomForestClassifier` (Val Macro F1 `0.5153`, Test Macro F1 `0.4978`, Test HIGH Recall `0.684`, Test HIGH Precision `0.8212`).
- **Auxiliary Volume Regressor (`Ridge`)**: Test MAE `8495.10`, RMSE `10451.90`, R2 `0.3369`, WAPE `29.3%`.

## 2. Bengaluru Hourly BTP Junction Model (`bengaluru_hourly_junctions`, v1.0.0)
- **Selected Model**: `RandomForestRegressor` across 558 junctions × 168 hour-of-week slots.
- **Test Metrics (Held-out Junctions)**: MAE `7.179`, RMSE `13.3548`, R2 `0.2467`.

## 3. Multi-City Hourly Corridor Speed Models (`v1.0.0`)
| City | Selected Model | Test MAE (km/h) | Test RMSE (km/h) | Test R2 | Test WAPE (%) |
|---|---|---:|---:|---:|---:|
| **Chennai** | `HistGradientBoostingRegressor` | 2.0583 | 2.9596 | 0.8552 | 9.11 |
| **Delhi** | `HistGradientBoostingRegressor` | 2.8567 | 3.8547 | 0.7150 | 12.71 |
| **Hyderabad** | `HistGradientBoostingRegressor` | 3.4675 | 5.0667 | 0.8337 | 13.47 |
| **Mumbai** | `HistGradientBoostingRegressor` | 2.1805 | 3.0489 | 0.7625 | 12.92 |
| **Pune** | `HistGradientBoostingRegressor` | 3.1928 | 4.4415 | 0.7873 | 13.46 |

## 4. Bengaluru Congestion Hotspot Clustering (`ml/hotspot_clustering.py`)
- **Total Junctions**: 558 BTP measured junctions
- **Optimal Cluster Count**: `k = 2` (Silhouette Score `0.4711`)
- **Clusters**:
  - Cluster 0 (*Lower-Intensity Junction*): 433 junctions, mean jam share `1.62%`, mean peak `33.45%`
  - Cluster 1 (*Severe Recurring Hotspot*): 125 junctions, mean jam share `17.77%`, mean peak `82.1%`
