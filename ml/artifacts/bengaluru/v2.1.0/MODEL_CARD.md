# TraffiQ Bengaluru Model Card (v2.1.0)

- **Trained (UTC)**: 2026-12-16T19:16:49.811181+00:00
- **Dataset Coverage**: 2022-01-01 to 2024-08-09 (8936 rows, 8 areas / 16 corridors)
- **Target Censoring**: `43.48%` of raw Kaggle observations reach exact `100.0` saturation.
- **Thresholds**: `LOW < 60.0`, `MODERATE 60.0–84.9`, `HIGH >= 85.0`

## Ship Decision
- **Shipped Model**: `AreaRoadWeekdayMonthBaseline` (`ship_ml=False`)
- **Rationale**: Shipped strongest baseline 'AreaRoadWeekdayMonthBaseline' cleanly because 'HistGradientBoosting_Median' traded RMSE (21.849 vs 20.5729, +1.276) via ceiling-median pinning at 100.0 and expected-value ML models did not beat baseline significantly on holdout.

## Holdout Evaluation (2024-04-01 to 2024-08-09)
| Model | CV MAE (4-fold) | Holdout MAE | Holdout RMSE | Band Acc | Macro F1 |
|---|---:|---:|---:|---:|---:|
| GlobalMeanBaseline | 20.024±0.444 | 20.193 | 23.814 | 0.201 | 0.112 |
| AreaRoadWeekdayBaseline | 16.169±0.382 | 16.026 | 20.649 | 0.560 | 0.483 |
| AreaRoadWeekdayMonthBaseline | 16.079±0.367 | 15.931 | 20.573 | 0.565 | 0.486 |
| Ridge | 16.082±0.485 | 16.141 | 20.578 | 0.566 | 0.482 |
| HistGradientBoosting_Mean | 16.213±0.466 | 16.206 | 20.601 | 0.553 | 0.465 |
| HistGradientBoosting_Median | 14.478±0.427 | 14.278 | 21.849 | 0.592 | 0.480 |
| RandomForest | 16.162±0.383 | 16.044 | 20.508 | 0.568 | 0.489 |
| ExtraTrees | 16.176±0.341 | 16.058 | 20.617 | 0.567 | 0.487 |
| TwoPartCensored_HGB | 16.275±0.578 | 16.176 | 20.587 | 0.560 | 0.481 |

## Calibration & Uncertainty (80% Split-Conformalized Quantile Regression)
- **Conformal Pad**: `±0.000` pts around Q10–Q90
- **Holdout Empirical Coverage**: `84.7%` (target nominal `80.0%`, mean width `38.0` pts)
- **P(HIGH >= 85.0) Brier Score**: `0.1857` (isotonic calibration)

## Known Limitations
- Training dataset ends 2024-08-09; forecasts further ahead carry Low data confidence beyond 6 months.
- Kaggle target exhibits 43.48% right-censoring at 100.0; intervals reflect heteroscedastic CQR quantiles clipped at [0, 100].
- Hourly 00:00–23:00 estimates anchor active daytime hours (08:00–21:00) via normalized BTP 168-hour junction profiles rather than constraining midnight to daytime bottlenecks.
- Historical Kaggle weather conditions (Clear/Rain/Fog/Overcast/Windy) showed zero predictive improvement in Experiment C, so live weather forecasts are surfaced as advisories without hardcoded congestion inflation.