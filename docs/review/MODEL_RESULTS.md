# TraffiQ — Model Evaluation Results & Analysis (Review 3 Summary)

See [docs/model_evaluation.md](../model_evaluation.md) and [ml/artifacts/bengaluru/v2.0.0/MODEL_CARD.md](../../ml/artifacts/bengaluru/v2.0.0/MODEL_CARD.md) for the complete training audit, calibration bins, and subgroup error tables.

## 1. Active Bengaluru Daily Model (`v2.0.0`, Censored-Aware Walk-Forward Pipeline)
- **Dataset**: `Data/Banglore_traffic_Dataset.csv` (`8,936` daily rows, `2022-01-01` to `2024-08-09`, 8 areas / 16 corridors; `43.48%` right-censored at exact `100.0`).
- **Thresholds (`ml/config.py`)**: Empirically calibrated bands `LOW < 60.0`, `NEUTRAL 60.0–84.9`, `HIGH >= 85.0`.
- **Validation Strategy**: 4-fold expanding chronological CV (`2023-01`–`2024-03`) + untouched chronological holdout (`2024-04-01`–`2024-08-09`, `1,225` rows across `131` dates) + paired date-clustered bootstrap ship gate (`B=1,000`).
- **Shipped Point Forecast Model**: **`AreaRoadWeekdayMonthBaseline` (`HierarchicalGroupBaseline(smoothing=8.0)`)**:
  - **Holdout MAE**: `15.9500` | **RMSE**: `20.7112` | **Band Accuracy**: `56.00%` | **Macro F1**: `0.4769`
  - **4-Fold CV Mean MAE**: `16.1497 ± 0.4287` | **Inference Latency**: `4.674 ms` per `1,225` holdout rows (`0.0038 ms/row`).
  - **Ship-Gate Decision (`ship_ml = False`)**: `HistGradientBoosting_Median` achieved `14.2782` MAE (95% bootstrap diff CI `[-2.1399, -1.2319]`) solely by pinning ceiling-saturated medians at `100.0`, which worsened Holdout RMSE from `20.7112` to `21.8490` (`+1.1378`, CI `[+0.6944, +1.5825]`). Expected-value ML candidates (`Ridge` `16.1414`, `TwoPartCensored_HGB` `16.1762`, `HGB_Mean` `16.2061`) did not beat the empirical shrinkage baseline, so the strongest baseline was honestly shipped.
- **Uncertainty & Probability Calibration (`v2.0.0`)**:
  - **80% Split-Conformalized Quantile Regression (`q15/q50/q85`)**: `84.65%` holdout empirical coverage (mean interval width `38.01` pts, conformal pad `0.00`, pinball losses `q10=4.7454`, `q50=7.1478`, `q90=1.9548`).
  - **Isotonic High-Risk Classifier (`P(HIGH >= 85.0)`)**: Holdout **Brier Score = `0.1857`** across 10 calibration bins.

## 2. Companion Bengaluru Models & Analytics
- **Hourly BTP Junction Model (`v1.1.0`, Active)**: `HistGradientBoostingRegressor` trained with spatial `GroupShuffleSplit(junction_id)` across 558 BTP junctions × 168 hrs (`65,520` train / `14,112` val / `14,112` test): **Val MAE `8.0678`**, **Test MAE `7.5327`**, **Test RMSE `13.4638`**, **Test R² `0.2343`**, fused via `k=5` IDW and mean-constrained 24h logit curves (`ml/inference.py`).
- **3-Band Classification Benchmark (`v1.2.0`)**: `ExtraTreesClassifier` (`Val Macro F1 = 0.5129`, `Val Acc = 59.63%`, `Test Acc = 58.91%`, `Test HIGH Recall = 68.40%`, `HIGH Precision = 82.12%`).
- **K-Means Hotspot Clustering**: `StandardScaler + KMeans` (`k=2..7`) selected **`k = 2`** by peak Silhouette Score (**`0.4711`**): `125` Severe Recurring Hotspots vs `433` Lower-Intensity Junctions.
- **Empirical TTI Delay Curve (`ml/tti_calibration.py`)**: Monotone `IsotonicRegression` constrained to `[1.0, 1.55]` fitted on `8,936` Bengaluru rows.
- **Multi-City Speed Profiles (`ml/artifacts/`)**: `HistGradientBoostingRegressor` spatial holdout (`Chennai R² = 0.8552`, `Hyderabad R² = 0.8337`, `Pune R² = 0.7873`, `Mumbai R² = 0.7625`, `Delhi R² = 0.7150`).

## 3. Diagnostic Visualizations (`docs/review/charts/`)
- ![v2.0.0 Walk-Forward CV & Holdout Benchmark](charts/v2_cv_and_holdout_comparison.png)
- ![v2.0.0 Calibration Reliability & Subgroup MAE](charts/v2_calibration_and_subgroups.png)
- ![3-Band Confusion Matrix & K-Means Clustering](charts/v2_confusion_matrix_and_clustering.png)
- ![Bengaluru Daily Actual vs Predicted](charts/bengaluru_actual_vs_pred.png)
- ![Bengaluru Daily Holdout Residuals](charts/bengaluru_residuals.png)
- ![Bengaluru Area Mean Congestion](charts/bengaluru_area_congestion.png)
