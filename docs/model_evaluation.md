# TraffiQ Machine Learning Model Evaluation Report

All models were trained with leak-free feature sets (excluding simultaneous outcomes such as `Average Speed`, `Travel Time Index`, `Road Capacity Utilization`, and `Environmental Impact`). Historical versions `v1.0.0`, `v1.1.0`, `v1.2.0`, `v2.0.0`, and active **`v2.1.0`** artifacts are preserved under `ml/artifacts/bengaluru/`.

## 0. Active Bengaluru Daily Model (`v2.1.0` — Tuned Shrinkage, Multi-Model Ablation & Ship Gate)
- **Dataset & Thresholds (`ml/train_v2.py`, `ml/config.py`)**: `8,936` daily rows (`2022-01-01`–`2024-08-09`, `43.48%` right-censored at exact `100.0`). Thresholds calibrated to quantiles: `LOW < 60.0`, `MODERATE (NEUTRAL) 60.0–84.9`, `HIGH >= 85.0`.
- **Chronological Protocol**: 4 expanding walk-forward CV folds (`2023-01`..`2024-03`) + untouched holdout (`2024-04-01`–`2024-08-09`, `1,225` rows, `131` unique dates) + paired date-clustered bootstrap ship gate (`B=1,000`). Batch inference latency: **`3.069 ms`** per `1,225` holdout rows (`0.0025 ms/row`).

| Candidate / Baseline (`v2.1.0`) | 4-Fold CV MAE (±std) | Holdout MAE | Holdout RMSE | Holdout Band Acc | Holdout Macro F1 |
|---|---:|---:|---:|---:|---:|
| **`AreaRoadWeekdayMonthBaseline` (Shipped, `smoothing=24.0`)** | `16.0793 ± 0.3667` | `15.9307` | `20.5729` | `0.5649` | `0.4856` |
| `AreaRoadWeekdayBaseline` | `16.1692 ± 0.3821` | `16.0264` | `20.6487` | `0.5600` | `0.4828` |
| `Ridge (alpha=15.0)` | `16.0816 ± 0.4851` | `16.1414` | `20.5776` | `0.5657` | `0.4823` |
| `RandomForestRegressor` | `16.1618 ± 0.3829` | `16.0439` | **`20.5083`** | `0.5682` | **`0.4887`** |
| `ExtraTreesRegressor` | `16.1756 ± 0.3411` | `16.0585` | `20.6173` | `0.5665` | `0.4871` |
| `HistGradientBoosting_Mean` | `16.2127 ± 0.4664` | `16.2061` | `20.6011` | `0.5527` | `0.4654` |
| `HistGradientBoosting_Median` (Rejected by RMSE Ship Gate) | **`14.4781 ± 0.4269`** | **`14.2782`** | `21.8490` | **`0.5918`** | `0.4805` |
| `TwoPartCensored_HGB` | `16.2754 ± 0.5784` | `16.1762` | `20.5871` | `0.5600` | `0.4809` |
| `GlobalMeanBaseline` | `20.0238 ± 0.4442` | `20.1930` | `23.8143` | `0.2008` | `0.1115` |

### Feature-Set Ablation Experiments (`v2.1.0` Holdout)
| Feature Set Experiment | `Ridge` MAE | `HGB` MAE | `RandomForest` MAE | `ExtraTrees` MAE |
|---|---:|---:|---:|---:|
| **Exp A — Location & Day of Week** | **15.9606** | **16.0074** | **16.0167** | 16.0228 |
| **Exp B — Exp A + Karnataka Calendar / Festivals** | 16.1512 | 16.1950 | 16.0228 | **15.9951** |
| **Exp C — Exp B + Historical Weather & Roadwork** | 16.1414 | 16.2061 | 16.0439 | 16.0540 |
| **Simpler Location Baselines** (`AreaMean` / `AreaWeekday`) | — | — | `15.9287` / `15.9099` | (`RMSE 20.4064` / `20.4173`) |

- **Uncertainty, Calibration & Ship Decision (`v2.1.0`)**:
  - **Paired Bootstrap (`B=1,000`)**: `HistGradientBoosting_Median` lowered MAE (`-1.6526`, 95% CI `[-2.0739, -1.2516]`) solely by pinning ceiling-saturated corridors to `100.0`, degrading RMSE by `+1.2761` (`21.8490` vs `20.5729`, CI `[+0.8978, +1.6453]`). Expected-value ML candidates did not beat baseline, so `AreaRoadWeekdayMonthBaseline(smoothing=24.0)` shipped (`ship_ml=False`).
  - **Kaggle Weather & Roadwork Residual Audit (`N=8,936`)**: Within-corridor demeaned residuals showed near-zero effects (`Rain` `-0.751 pp`, `Fog` `+0.762 pp`, `Overcast` `-0.387 pp`, `Windy` `+0.960 pp`, `has_roadwork=1` `-0.709 pp`), confirming Exp C's finding. Live Open-Meteo forecasts are surfaced as qualitative advisories without synthetic congestion inflation.
  - **80% Split-CQR Quantiles (`0.15 / 0.50 / 0.85`)**: `84.65%` holdout empirical coverage (`conformal_pad=0.0`, mean interval width `38.01` pts, pinball losses `q10=4.7454`, `q50=7.1478`, `q90=1.9548`).
  - **Isotonic `P(HIGH >= 85.0)` Classifier**: Holdout **Brier score `0.1857`**.
  - **Holdout Subgroup MAE**: Best in `Koramangala` (`9.225`), `M.G. Road` (`11.959`), and `holiday` (`13.231`), higher in `Hebbal` (`20.405`), `Whitefield` (`20.308`), `Jayanagar` (`20.180`), and `unsaturated < 99.5` (`18.371` vs `12.875` for `saturated >= 99.5`).

![v2.1.0 Walk-Forward CV & Holdout Benchmark](review/charts/v2_cv_and_holdout_comparison.png)
![v2.1.0 Calibration Reliability & Subgroup MAE](review/charts/v2_calibration_and_subgroups.png)
![3-Band Confusion Matrix & K-Means Clustering](review/charts/v2_confusion_matrix_and_clustering.png)

*Earlier Milestone (`v2.0.0`, `smoothing=8.0`)*: Holdout MAE `15.9500`, RMSE `20.7112`, latency `4.674 ms`. Retraining `v2.1.0` improved both holdout MAE (`15.9307`) and RMSE (`20.5729`).

---

## 1. Historical Benchmark Archive (`bengaluru_daily`, `v1.2.0`)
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

*Interpretation*: Within each `(area_name, road_name)` series in `Banglore_traffic_Dataset.csv`, historical daily variance (`std ≈ 15–24`) exceeds calendar regime shifts, so `RoadMeanBaseline` achieved the lowest validation MAE in `v1.2.0` (`15.7562`), while `AreaRoadWeekdayMonthBaseline(smoothing=24.0)` achieved the cleanest overall holdout MAE (`15.9307`) and RMSE (`20.5729`) in `v2.1.0`. At runtime (`ml/inference.py`), daily corridor baselines are anchored on active daytime hours (`08:00–21:00`) via normalized BTP 168-hour junction curves (`Approach B`) plus verified Karnataka DPAR holiday / pre-festival / post-festival rules.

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

## 4. Journey Planner Congestion Model Audit & Chronological Baseline Benchmark ([`ml/journey_congestion.py`](file:///D:/TraffiQ%201/ml/journey_congestion.py))
- **Audit Weaknesses Identified Before Modification**:
  1. Raw Kaggle `Congestion Level` hits a `100.0%` saturation cap in `43.46%` of rows (Hebbal mean `80.09%`, median `90.8%`).
  2. Kaggle CSV has daily granularity only, whereas BTP 558-junction GeoJSON lacks calendar dates and weather.
  3. An uncalibrated multiplier could inflate high-mean zones (`80.14 * 1.236 = 99.06%` on Hebbal at `18:00`) near `100%`.
- **Chronological Evaluation (Train `6,255` `2022-01-01`–`2023-10-30`, Val `1,340`, Test `1,341` `2024-03-18`–`2024-08-09`)**:

| Model (`Journey Congestion Audit`) | Val MAE | Val RMSE | Val MAPE | Test MAE | Test RMSE | Test MAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`SimpleBaseline_Zone_DayType` (Selected)** | `15.8107` | `20.1734` | `27.95%` | **`16.0025`** | **`20.5335`** | **`30.31%`** |
| `Candidate_Ridge` (`zone+weather+roadwork+dow+holiday`) | `15.7696` | `20.1403` | `27.90%` | `16.0374` | `20.5359` | `30.42%` |
| `CurrentProduction_RoadMean_v1_2_0` | **`15.7562`** | **`20.1111`** | **`27.83%`** | `16.0641` | `20.6234` | `30.48%` |
| `Candidate_HistGradientBoosting` | `15.8911` | `20.1574` | `28.08%` | `16.1523` | `20.6099` | `30.66%` |

- **Honest Result**: On the held-out chronological test set, neither tuned ML model (`Ridge`, `HistGradientBoosting`) nor `RoadMean_v1_2_0` beat `SimpleBaseline_Zone_DayType` (`MAE 16.0025`, `RMSE 20.5335`, `MAPE 30.31%`). Therefore the Smart Journey Planner uses `SimpleBaseline_Zone_DayType` fused with dampened BTP `Zone + Hour + DayType` diurnal adjustment (`ml/journey_congestion.py`), polygon + `12 km` cutoff zone mapping (`ml/config.py`), `1 decimal` clamped (`0–100`) output (`Hebbal 18:00` = `85.9% HIGH` instead of saturated `99.06%`), and congestion-adjusted car time ranges.

## 5. Documented Limitations & Historical Data Age
- The Bengaluru Kaggle CSV covers `2022-01-01` to `2024-08-09`. Forecasts for `2026` dates are **recurring historical-pattern estimates** rather than validated `2026` sensor observations.
- BTP junction `Zone + Hour + DayType` spatial holdout (`80/20` across junctions) achieves `MAE = 8.4605`, `RMSE = 15.1802`, `MAPE = 100.89%` (inflated due to near-zero 03:00 AM jam shares).
- Residual mean on the `v1.1.0` daily test set is `-0.094` percentage points (`std = 20.623`, `P80 absolute error = 23.35` pp).
