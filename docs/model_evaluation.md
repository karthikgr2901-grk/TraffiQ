# TraffiQ Machine Learning Model Evaluation Report

All models were trained with `ml/train.py` using leak-free feature sets (excluding simultaneous targets such as `Average Speed`, `Travel Time Index`, `Road Capacity Utilization`, and `Environmental Impact`). Historical versions `v1.0.0`, `v1.1.0`, and active `v1.2.0` artifacts are preserved under `ml/artifacts/bengaluru/`.

## 1. Bengaluru Daily Model Comparison (`bengaluru_daily`, `v1.2.0` Active)
- **Dataset Split (Chronological)**: Train `6,255` (`2022-01-01`–`2023-10-30`), Validation `1,340` (`2023-10-30`–`2024-03-18`), Test `1,341` (`2024-03-18`–`2024-08-09`).
- **Expanded Feature Schema (`26` features)**: Adds `season`, `festival_category`, `week_of_year`, `is_working_day`, `is_pre_festival_window` (`1–3d` prior), `is_post_festival_window` (`1–3d` after), `days_until_next_holiday`, `days_since_prev_holiday`, `consecutive_off_days`, and `is_first_working_day_after_holiday`.
- **Target**: Daily `Congestion Level` (`0–100%`) and `Traffic Volume` (`vehicles/day`).
- **Inference Latency & Error Bounds (`v1.2.0`)**: `2.84 ms` batch for `1,341` test rows (`0.0021 ms` per row); residual mean `-0.094` pp, residual std `20.623`, P80 absolute interval `23.35` pp.

| Candidate / Baseline | Val MAE | Val R² | Test MAE | Test RMSE | Test R² | Test WAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`RoadMeanBaseline` (Selected Overall)** | **15.7562** | **0.2379** | 16.0641 | 20.6234 | 0.2533 | 19.98% |
| `AreaDayOfWeekBaseline` | 15.8262 | 0.2310 | **15.9648** | **20.5069** | **0.2617** | **19.86%** |
| **`HistGradientBoostingRegressor` (Best Parametric ML on Val MAE)** | **15.8375** | 0.2216 | 16.2295 | 20.7544 | 0.2438 | 20.18% |
| `RandomForestRegressor` | 15.8571 | 0.2326 | 16.0618 | 20.5855 | 0.2560 | 19.98% |
| `Ridge` | 15.8701 | **0.2338** | 16.0703 | 20.6621 | 0.2505 | 19.99% |
| `ExtraTreesRegressor` | 15.8716 | 0.2324 | 16.0961 | 20.6709 | 0.2498 | 20.02% |
| `GradientBoostingRegressor` | 16.1179 | 0.2269 | 16.2866 | 20.6597 | 0.2506 | 20.26% |
| `GlobalMeanBaseline` | 19.6720 | -0.0011 | 20.2266 | 23.8686 | -0.0002 | 25.16% |

### Regime Subgroup Evaluation (`RoadMeanBaseline` Test Split, `v1.2.0`)
| Regime Slice | Test MAE | Test RMSE | Test R² | Test WAPE |
|---|---:|---:|---:|---:|
| `weekday` | 15.7970 | 20.1529 | 0.2790 | 19.59% |
| `weekend` | 16.7947 | 21.8589 | 0.1851 | 21.04% |
| `holiday` | **13.6273** | **17.1786** | **0.3943** | **16.45%** |
| `pre_festival` | 17.2558 | 21.9286 | 0.2273 | 21.67% |
| `post_festival` | 15.6655 | 19.5068 | 0.2831 | 19.09% |

### Holiday-Feature Ablation (`v1.2.0`)
| Variant | Val MAE | Test MAE | Test Holiday-Slice MAE | Test Holiday R² |
|---|---:|---:|---:|---:|
| `HistGradientBoostingRegressor` (with expanded holiday/festival features) | **`15.8375`** | `16.2295` | `14.0077` | **`0.3919`** |
| `ExtraTreesRegressor` (without holidays) | `15.8814` | `16.1263` | `13.8485` | `0.3798` |
| `Ridge` (without holidays) | `15.9096` | `16.0638` | `13.8790` | `0.3847` |

*Interpretation*: Within each `(area_name, road_name)` series in `Banglore_traffic_Dataset.csv`, historical daily variance (`std ≈ 15–24`) exceeds calendar regime shifts, so `RoadMeanBaseline` achieves the lowest overall validation MAE (`15.7562`) while `HistGradientBoostingRegressor` is the best parametric ML regressor (`Val MAE = 15.8375`, `Holiday R² = 0.3919`). At runtime (`ml/inference.py`), daily area baselines are fused with per-area normalized BTP 168-hour junction curves (`Approach B`) plus verified Karnataka DPAR holiday / pre-festival / post-festival rules so hourly forecasts and calendar cells reflect real morning/evening/midnight diurnal shape.

### Classification Evaluation (`LOW < 50%`, `NEUTRAL 50%–79%`, `HIGH >= 80%`)
| Classifier (`v1.2.0`) | Val Macro F1 | Test Macro F1 | Test HIGH Recall |
|---|---:|---:|---:|
| **`ExtraTreesClassifier` (Selected)** | **0.5129** | 0.4972 | 0.6840 |
| `RandomForestClassifier` | 0.5057 | **0.5023** | 0.6840 |
| `GradientBoostingClassifier` | 0.4374 | 0.4533 | **0.9225** |
| `HistGradientBoostingClassifier` | 0.4290 | 0.4506 | 0.9116 |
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
