# TraffiQ — Model Evaluation Results & Analysis (Review 3 Summary)

See [docs/model_evaluation.md](../model_evaluation.md) and [ml/artifacts/bengaluru/v2.1.0/MODEL_CARD.md](../../ml/artifacts/bengaluru/v2.1.0/MODEL_CARD.md) for the complete training audit, Experiment A/B/C ablations, calibration bins, and subgroup error tables.

## 1. Active Bengaluru Daily Model (`v2.1.0`, Censored-Aware Walk-Forward Pipeline)
- **Dataset**: `Data/Banglore_traffic_Dataset.csv` (`8,936` daily rows, `2022-01-01` to `2024-08-09`, 8 areas / 16 corridors; `43.48%` right-censored at exact `100.0`).
- **Thresholds (`ml/config.py`)**: Empirically calibrated bands `LOW < 60.0`, `MODERATE (NEUTRAL) 60.0–84.9`, `HIGH >= 85.0`.
- **Validation Strategy**: 4-fold expanding chronological CV (`2023-01`–`2024-03`) + untouched chronological holdout (`2024-04-01`–`2024-08-09`, `1,225` rows across `131` dates) + paired date-clustered bootstrap ship gate (`B=1,000`).
- **Shipped Point Forecast Model**: **`AreaRoadWeekdayMonthBaseline` (`HierarchicalGroupBaseline(smoothing=24.0)`)**:
  - **Holdout MAE**: `15.9307` | **RMSE**: `20.5729` | **Band Accuracy**: `56.49%` | **Macro F1**: `0.4856`
  - **4-Fold CV Mean MAE**: `16.0793 ± 0.3667` | **Inference Latency**: `3.069 ms` per `1,225` holdout rows (`0.0025 ms/row`).
  - **Ship-Gate Decision (`ship_ml = False`)**: `HistGradientBoosting_Median` achieved `14.2782` MAE (95% bootstrap diff CI `[-2.0739, -1.2516]`) solely by pinning ceiling-saturated medians at `100.0`, worsening Holdout RMSE from `20.5729` to `21.8490` (`+1.2761`, CI `[+0.8978, +1.6453]`). All expected-value ML candidates (`RandomForest` `16.0439`, `ExtraTrees` `16.0585`, `Ridge` `16.1414`, `TwoPartCensored_HGB` `16.1762`, `HGB_Mean` `16.2061`) did not beat the tuned empirical baseline significantly.
- **Ablation & Weather Signal Proof**: Across Exp A (Location+DOW) -> Exp B (+Calendar) -> Exp C (+Historical Weather/Roadwork), Kaggle weather/roadwork columns added zero holdout improvement (`Rain -0.751 pp`, `Roadwork -0.709 pp`). Open-Meteo `16-day` weather forecasts therefore power qualitative advisories without hardcoded congestion inflation.
- **Uncertainty & Probability Calibration (`v2.1.0`)**:
  - **80% Split-Conformalized Quantile Regression (`q15/q50/q85`)**: `84.65%` holdout empirical coverage (mean interval width `38.01` pts, conformal pad `0.00`, pinball losses `q10=4.7454`, `q50=7.1478`, `q90=1.9548`).
  - **Isotonic High-Risk Classifier (`P(HIGH >= 85.0)`)**: Holdout **Brier Score = `0.1857`** across 10 calibration bins.

## 2. Companion Bengaluru Models & Analytics
- **Hourly BTP Junction Model (`v1.1.0`, Active)**: `HistGradientBoostingRegressor` trained with spatial `GroupShuffleSplit(junction_id)` across 558 BTP junctions × 168 hrs (`65,520` train / `14,112` val / `14,112` test): **Val MAE `8.0678`**, **Test MAE `7.5327`**, **Test RMSE `13.4638`**, **Test R² `0.2343`**, fused via `k=5` IDW and daytime-anchored 24h logit curves (`ml/inference.py`).
- **3-Band Classification Benchmark (`v1.2.0`)**: `ExtraTreesClassifier` (`Val Macro F1 = 0.5129`, `Val Acc = 59.63%`, `Test Acc = 58.91%`, `Test HIGH Recall = 68.40%`, `HIGH Precision = 82.12%`).
- **K-Means Hotspot Clustering**: `StandardScaler + KMeans` (`k=2..7`) selected **`k = 2`** by peak Silhouette Score (**`0.4711`**): `125` Severe Recurring Hotspots vs `433` Lower-Intensity Junctions.
- **Empirical TTI Delay Curve (`ml/tti_calibration.py`)**: Monotone `IsotonicRegression` constrained to `[1.0, 1.55]` fitted on `8,936` Bengaluru rows.

## 3. Diagnostic Visualizations (`docs/review/charts/`)
- ![v2.1.0 Walk-Forward CV & Holdout Benchmark](charts/v2_cv_and_holdout_comparison.png)
- ![v2.1.0 Calibration Reliability & Subgroup MAE](charts/v2_calibration_and_subgroups.png)
- ![3-Band Confusion Matrix & K-Means Clustering](charts/v2_confusion_matrix_and_clustering.png)
- ![Bengaluru Daily Actual vs Predicted](charts/bengaluru_actual_vs_pred.png)
- ![Bengaluru Daily Holdout Residuals](charts/bengaluru_residuals.png)
- ![Bengaluru Area Mean Congestion](charts/bengaluru_area_congestion.png)
