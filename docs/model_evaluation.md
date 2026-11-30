# TraffiQ Machine Learning Model Evaluation Report

All models were trained with `ml/train.py` using leak-free feature sets (excluding simultaneous targets such as `Average Speed`, `Travel Time Index`, `Road Capacity Utilization`, and `Environmental Impact`). Both `v1.0.0` and `v1.1.0` artifacts are preserved under `ml/artifacts/bengaluru/`.

## 1. Bengaluru Daily Model Comparison (`bengaluru_daily`, v1.1.0 Active)
- **Dataset Split (Chronological)**: Train `6,255` (`2022-01-01`–`2023-10-30`), Validation `1,340` (`2023-10-30`–`2024-03-18`), Test `1,341` (`2024-03-18`–`2024-08-09`).
- **Target**: Daily `Congestion Level` (`0–100%`).
- **Inference Latency (Measured on `v1.1.0`)**: `1.542 ms` for all `1,341` test rows (`0.0011 ms` per row).

| Candidate / Baseline | Val MAE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| **`RoadMeanBaseline` (Selected Overall)** | **15.7562** | **0.2379** | **16.0641** | **20.6234** | **0.2533** |
| **`ExtraTreesRegressor` (Best Parametric ML)** | **15.8229** | **0.2362** | **16.1252** | **20.7052** | **0.2473** |
| `RandomForestRegressor` | 15.8398 | 0.2357 | 16.1202 | 20.6372 | 0.2523 |
| `Ridge` | 15.8909 | 0.2315 | 16.0714 | 20.6396 | 0.2521 |
| `GradientBoostingRegressor` | 16.0969 | 0.2316 | 16.2828 | 20.6627 | 0.2504 |
| `HistGradientBoostingRegressor` | 16.0998 | 0.2191 | 16.2236 | 20.8345 | 0.2379 |

### Holiday-Feature Ablation (`is_holiday`, `is_pre_holiday`, `is_post_holiday`, `is_long_weekend`)
| Variant | Val MAE | Test MAE | Test Holiday-Slice MAE | Test Holiday R² |
|---|---:|---:|---:|---:|
| `ExtraTreesRegressor` (with holidays) | `15.8229` | `16.1252` | **`13.7440`** | **`0.3831`** |
| `ExtraTreesRegressor` (without holidays) | `15.8397` | `16.1386` | `13.7568` | `0.3811` |
| `Ridge` (without holidays) | `15.9066` | `16.0610` | `13.5801` | `0.3981` |

*Interpretation*: Within each `(area_name, road_name)` series in `Banglore_traffic_Dataset.csv`, day-of-week (`79.5–81.7`) and holiday (`79.84` vs `80.88`) means differ only modestly relative to within-road daily dispersion (`std ≈ 15–24`). Therefore `RoadMeanBaseline` has the lowest overall validation MAE (`15.7562`), `ExtraTreesRegressor` is the best parametric ML regressor (`Val MAE = 15.8229`), and runtime holiday adjustment is explicitly supplemented via verified Karnataka DPAR holiday rules (`ml/inference.py` + `app/ai/rules.py`).

### Classification Evaluation (`LOW < 50%`, `NEUTRAL 50%–79%`, `HIGH >= 80%`)
| Classifier | Val Macro F1 | Test Macro F1 | Test HIGH Recall |
|---|---:|---:|---:|
| **`ExtraTreesClassifier` (Selected v1.1.0)** | **0.5186** | 0.4919 | 0.6840 |
| `RandomForestClassifier` (Selected v1.0.0) | 0.5153 | **0.4978** | 0.6840 |
| `HistGradientBoostingClassifier` | 0.4345 | 0.4402 | 0.9044 |
| `GradientBoostingClassifier` | 0.4226 | 0.4321 | **0.9177** |
| `RegressionDerivedClassifier` | 0.4120 | 0.4161 | 0.7300 |

## 2. Bengaluru Hourly Junction Model (`bengaluru_hourly_junctions`, v1.1.0 Active)
Spatial group holdout across 558 BTP junctions (`GroupShuffleSplit` by `junction_id`; 93,744 hourly rows) with non-leaky coordinates & CBD geometry (`dist_cbd_km`, `angle_cbd`):

| Candidate / Baseline | Val MAE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| **`HistGradientBoostingRegressor` (Selected v1.1.0)** | **8.0678** | **0.1894** | 7.5327 | 13.4638 | 0.2343 |
| `RandomForestRegressor` | 8.1018 | 0.1610 | 7.1521 | **13.1701** | **0.2674** |
| `GradientBoostingRegressor` | 8.1164 | **0.2295** | 7.4950 | 13.2418 | 0.2594 |
| `HourOfWeekMeanBaseline` | 8.2172 | 0.1702 | 7.4629 | 13.9109 | 0.1826 |
| `ExtraTreesRegressor` | 8.5270 | 0.0537 | **7.1154** | 13.4924 | 0.2311 |
| `Ridge` | 9.0886 | 0.1623 | 8.5162 | 14.0483 | 0.1664 |

At area-level runtime inference (`ml/inference.py`), `k=5` inverse-distance weighting smooths single-junction outliers across each neighbourhood's nearest measured BTP junctions.

## 3. Diagnostic Visualizations
- ![Bengaluru Actual vs Predicted](review/charts/bengaluru_actual_vs_pred.png)
- ![Bengaluru Residual Distribution](review/charts/bengaluru_residuals.png)
- ![Bengaluru Area Mean Congestion](review/charts/bengaluru_area_congestion.png)
- ![Multi-City Test R2 Comparison](review/charts/multi_city_model_r2.png)

## 4. Documented Limitations & Historical Data Age
- The Bengaluru Kaggle CSV covers `2022-01-01` to `2024-08-09`. Forecasts for `2026` dates are **recurring historical-pattern estimates** rather than validated `2026` sensor observations.
- Residual mean on the `v1.1.0` daily test set is `-0.094` percentage points (`std = 20.623`, `P80 absolute error = 23.35` pp).
