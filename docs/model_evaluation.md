# TraffiQ Machine Learning Model Evaluation Report

All models were trained with `ml/train.py` using leak-free feature sets (excluding simultaneous targets such as `Average Speed`, `Travel Time Index`, `Road Capacity Utilization`, and `Environmental Impact`).

## 1. Bengaluru Daily Model Comparison (`bengaluru_daily`, v1.0.0)
- **Dataset Split (Chronological)**: Train `6,255` (`2022-01-01`–`2023-10-30`), Validation `1,340` (`2023-10-30`–`2024-03-18`), Test `1,341` (`2024-03-18`–`2024-08-09`).
- **Target**: Daily `Congestion Level` (`0–100%`).
- **Inference Latency (Measured)**: `1.611 ms` for all `1,341` test rows (`0.0012 ms` per row).

| Candidate / Baseline | Val MAE | Val RMSE | Test MAE | Test RMSE | Test R² | Test WAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`RoadMeanBaseline` (Selected)** | **15.7562** | **20.1111** | **16.0641** | **20.6234** | **0.2533** | **19.98%** |
| `Ridge` (`alpha=15.0`) | 15.8909 | 20.1954 | 16.0714 | 20.6396 | 0.2521 | 19.99% |
| `RandomForestRegressor` (`n=60, d=6`) | 15.8366 | 20.1420 | 16.1171 | 20.6399 | 0.2521 | 20.04% |
| `GradientBoostingRegressor` (`n=100, d=4`) | 16.0969 | 20.1938 | 16.2828 | 20.6627 | 0.2504 | 20.25% |
| `HistGradientBoostingRegressor` (`iter=80, d=5`) | 16.0998 | 20.3566 | 16.2236 | 20.8345 | 0.2379 | 20.18% |

### Reason for Selecting `RoadMeanBaseline` for Daily Target
Within each `(area_name, road_name)` series in `Banglore_traffic_Dataset.csv`, lag-1 and lag-7 autocorrelations are near zero (`-0.06` to `+0.05`) and permutation importance confirms `road_name` (`0.2141`) and `area_name` (`0.2139`) carry virtually all predictable daily signal. Complex tree ensembles slightly overfit training noise, whereas `RoadMeanBaseline` achieved the lowest validation MAE (`15.7562`), lowest test MAE (`16.0641`), and highest test R² (`0.2533`).

### Classification Evaluation (`LOW < 50%`, `NEUTRAL 50%–79%`, `HIGH >= 80%`)
| Classifier | Val Macro F1 | Test Accuracy | Test Balanced Acc | Test Macro F1 | Test HIGH Recall | Test HIGH Precision |
|---|---:|---:|---:|---:|---:|---:|
| **`RandomForestClassifier` (Selected)** | **0.5153** | 0.5899 | **0.5056** | **0.4978** | 0.6840 | **0.8212** |
| `HistGradientBoostingClassifier` | 0.4345 | 0.6458 | 0.4411 | 0.4402 | 0.9044 | 0.7121 |
| `GradientBoostingClassifier` | 0.4226 | 0.6503 | 0.4372 | 0.4321 | 0.9177 | 0.7111 |
| `RegressionDerivedClassifier` | 0.4120 | 0.6122 | 0.4755 | 0.4161 | 0.7300 | 0.7913 |

## 2. Hourly Junction & Multi-City Corridor Speed Models (`v1.0.0`)

| Model Key | Selected Algorithm | Test MAE | Test RMSE | Test R² | Test WAPE |
|---|---|---:|---:|---:|---:|
| `bengaluru_hourly_junctions` | `RandomForestRegressor` | `7.1790` % | `13.3548` % | `0.2467` | `105.13%` |
| `chennai_hourly_speeds` | `HistGradientBoostingRegressor` | `2.0583` km/h | `2.9596` km/h | `0.8552` | `9.11%` |
| `delhi_hourly_speeds` | `HistGradientBoostingRegressor` | `2.8567` km/h | `3.8547` km/h | `0.7150` | `12.71%` |
| `hyderabad_hourly_speeds` | `HistGradientBoostingRegressor` | `3.4675` km/h | `5.0667` km/h | `0.8337` | `13.47%` |
| `mumbai_hourly_speeds` | `HistGradientBoostingRegressor` | `2.1805` km/h | `3.0489` km/h | `0.7625` | `12.92%` |
| `pune_hourly_speeds` | `HistGradientBoostingRegressor` | `3.1928` km/h | `4.4415` km/h | `0.7873` | `13.46%` |

## 3. Diagnostic Visualizations
- ![Bengaluru Actual vs Predicted](review/charts/bengaluru_actual_vs_pred.png)
- ![Bengaluru Residual Distribution](review/charts/bengaluru_residuals.png)
- ![Bengaluru Area Mean Congestion](review/charts/bengaluru_area_congestion.png)
- ![Multi-City Test R2 Comparison](review/charts/multi_city_model_r2.png)

## 4. Documented Limitations & Historical Data Age
- The Bengaluru CSV covers `2022-01-01` to `2024-08-09`. Forecasts for `2026` dates are **recurring historical-pattern estimates** rather than validated `2026` observations.
- Residual mean on the test set is `-0.094` percentage points (`std = 20.623`, `P80 absolute error = 23.35` pp).
