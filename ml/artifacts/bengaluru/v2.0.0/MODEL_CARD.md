# TraffiQ Bengaluru Model Card (v2.0.0)

- **Trained (UTC)**: 2026-11-30T16:42:06.841012+00:00
- **Dataset Coverage**: 2022-01-01 to 2024-08-09 (8936 rows, 8 areas / 16 corridors)
- **Target Censoring**: `43.48%` of raw Kaggle observations reach exact `100.0` saturation.
- **Thresholds**: `LOW < 60.0`, `MODERATE 60.0–84.9`, `HIGH >= 85.0`

## Ship Decision
- **Shipped Model**: `AreaRoadWeekdayMonthBaseline` (`ship_ml=False`)
- **Rationale**: Shipped strongest baseline 'AreaRoadWeekdayMonthBaseline' cleanly because 'HistGradientBoosting_Median' traded RMSE (21.849 vs 20.7112, +1.138) via ceiling-median pinning at 100.0 and expected-value ML models did not beat baseline significantly on holdout.

## Holdout Evaluation (2024-04-01 to 2024-08-09)
| Model | CV MAE (4-fold) | Holdout MAE | Holdout RMSE | Band Acc | Macro F1 |
|---|---:|---:|---:|---:|---:|
| GlobalMeanBaseline | 20.024±0.444 | 20.193 | 23.814 | 0.201 | 0.112 |
| AreaRoadWeekdayBaseline | 16.169±0.382 | 16.026 | 20.649 | 0.560 | 0.483 |
| AreaRoadWeekdayMonthBaseline | 16.150±0.429 | 15.950 | 20.711 | 0.560 | 0.477 |
| Ridge | 16.082±0.485 | 16.141 | 20.578 | 0.566 | 0.482 |
| HistGradientBoosting_Mean | 16.213±0.466 | 16.206 | 20.601 | 0.553 | 0.465 |
| HistGradientBoosting_Median | 14.478±0.427 | 14.278 | 21.849 | 0.592 | 0.480 |
| TwoPartCensored_HGB | 16.275±0.578 | 16.176 | 20.587 | 0.560 | 0.481 |

## Calibration & Uncertainty (80% Split-Conformalized Quantile Regression)
- **Conformal Pad**: `±0.000` pts around Q10–Q90
- **Holdout Empirical Coverage**: `84.7%` (target nominal `80.0%`, mean width `38.0` pts)
- **P(HIGH >= 85.0) Brier Score**: `0.1857` (isotonic calibration)

## Known Limitations
- Training dataset ends 2024-08-09; forecasts further ahead carry Low data confidence beyond 6 months.
- Kaggle target exhibits 43.48% right-censoring at 100.0; intervals reflect heteroscedastic CQR quantiles clipped at [0, 100].
- Hourly 00:00–23:00 breakdown uses normalized BTP 168-hour junction jam-share curves constrained to match the daily forecast.