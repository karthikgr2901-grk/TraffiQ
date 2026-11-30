# TraffiQ Dataset Validation & Inventory Report

All raw datasets in `Data/` are preserved without modification. Inspection metadata is generated into `Data/metadata/dataset_inspection_report.json` and cleaned canonical tables into `Data/processed/`.

## 1. Dataset Inventory & Verified Dimensions

| City / Dataset | Filename | Records | Columns / Format | Date Coverage | Granularity |
|---|---|---:|---|---|---|
| **Bengaluru (Daily)** | `Data/Banglore_traffic_Dataset.csv` | 8,936 | 16 columns (CSV) | `2022-01-01` to `2024-08-09` | Daily (no hour column) |
| **Bengaluru (BTP Hotspots)** | `Data/bengaluru_hotspots.geojson` | 558 junctions (93,744 hourly obs.) | GeoJSON Points + 168-hr array | Recurring weekly profile | Hour-of-week (`0..167`) |
| **Chennai** | `Data/chennai_speeds.geojson` | 5,000 segments (85,067 hourly obs.) | GeoJSON LineStrings | Typical 24-hr profile | Hourly (`0..23`) |
| **Delhi** | `Data/delhi_speeds.geojson` | 4,993 clean / 5,000 raw (86,523 hourly obs.) | GeoJSON LineStrings | Typical 24-hr profile | Hourly (`0..23`) |
| **Hyderabad** | `Data/hyderabad_speeds.geojson` | 5,000 segments (94,971 hourly obs.) | GeoJSON LineStrings | Typical 24-hr profile | Hourly (`0..23`) |
| **Mumbai** | `Data/mumbai_speeds.geojson` | 2,671 segments (27,783 hourly obs.) | GeoJSON LineStrings | Typical 24-hr profile | Hourly (`0..23`) |
| **Pune** | `Data/pune_speeds.geojson` | 3,264 clean / 3,269 raw (39,911 hourly obs.) | GeoJSON LineStrings | Typical 24-hr profile | Hourly (`0..23`) |

## 2. Daily vs Hourly Granularity ("Daily + BTP 168h")
- **`Banglore_traffic_Dataset.csv`** contains **daily** observations across 8 Bengaluru areas (`Indiranagar`, `Whitefield`, `Koramangala`, `M.G. Road`, `Jayanagar`, `Hebbal`, `Yeshwanthpur`, `Electronic City`) and 16 intersections. It does not contain hour-of-day timestamps, and `Congestion Level` is capped at `100.0` in `43.46%` of rows (`Environmental Impact` correlates `r > 0.999` linearly with `Traffic Volume` and is excluded from predictors to avoid leakage).
- **`bengaluru_hotspots.geojson`** contains **558 Bengaluru Traffic Police (BTP) measured junctions** with `jam_share_pct_by_hour_of_week` (168 hourly slots: Monday 00:00 to Sunday 23:00).
- **Modelling Justification**: Daily records are **never** artificially expanded into hourly labels. Instead, TraffiQ maintains two independent, complementary estimators:
  1. `bengaluru_daily`: Daily area/road congestion & volume model trained on the 8,936 daily CSV rows (`2022-01-01` to `2024-08-09`).
  2. `bengaluru_hourly_junctions`: Spatial hour-of-week profile model trained on the 93,744 real BTP hourly junction observations (`558` junctions), queried at each area's verified coordinates and clearly labelled as a recurring weekly junction profile.

## 3. Historical Statistical Verification (`Banglore_traffic_Dataset.csv`, 2022–2024)
- **Overall Daily Distribution (`8,936` rows)**: Mean daily Congestion Level `80.82%`, mean speed `39.45 km/h`.
- **Festival & Holiday Regime Averages (2022–2024)**:
  - Ordinary working/non-festival days: `80.79%`
  - Pre-festival window (`1–3` days prior): `81.10%`
  - Public Holiday / Festival days: `79.84%`
  - Post-festival window (`1–3` days after): `80.98%`
- **Area Class Distribution Example (`Electronic City`)**: `43.1%` `LOW`, `44.0%` `NEUTRAL`, `12.9%` `HIGH`. Combined with multi-corridor `BENGALURU_ROAD_COORDS` (`Hosur Road`, `Silk Board Junction`) and per-area 65th-percentile BTP normalization, hourly predictions accurately reflect midnight/early-morning `LOW` drops vs office-hour `NEUTRAL`/`HIGH` peaks instead of collapsing flatly to `LOW`.

## 4. Data Quality Cleaning Actions
- Preserved genuine congestion peaks (`Congestion Level` up to 100.0, `Traffic Volume` up to 72,039) without trimming legitimate extremes.
- Removed 7 invalid corridor segments in Delhi and 5 invalid segments in Pune with zero/missing speed or length.
- Standardized area/road names and attached verified coordinates for Bengaluru's 8 areas and 16 roads from BTP junctions (`Data/bengaluru_hotspots.geojson`), plus `Silk Board Junction` / `Electronic City` multi-corridor probing.
- Imputed missing `free_flow_kmph` values in GeoJSON speed segments using training-split median imputation inside Scikit-learn pipelines.
