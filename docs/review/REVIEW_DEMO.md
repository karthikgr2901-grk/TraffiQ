# TraffiQ — Review 3 Live System Demonstration Guide

## 1. Startup Command (Windows PowerShell)
```powershell
cd "D:\TraffiQ 1"
python run.py
```
Open `http://127.0.0.1:5000` in your browser (all 5 public tabs run offline-safe on OpenStreetMap + Leaflet + FOSSGIS OSRM, with optional Google Maps JS + Routes v2 via `.env`).

---

## 2. Step-by-Step Live Walkthrough Across All 5 Tabs

1. **Tab 1 — Control Map (`/`)**:
   - Observe the streamlined Liquid Glass 3-panel workspace (`Control Map`, `Forecast & Calendar`, `Journey Planner`, `Alerts & Feeds`, `About TraffiQ`) and custom Gauge-Q SVG branding.
   - Click **GPS / Use My Location** (or test with Bengaluru coordinates) to match the nearest monitored Bengaluru area via Haversine (`/api/location/nearest`).
   - Select **Electronic City** (or **Hebbal**) with IST 12-hour AM/PM slot selection (`e.g. 9:00 AM - 10:00 AM`), click **Run Prediction** and **Best Time**:
     - Highlight the unified verdict card (`LOW < 60`, `NEUTRAL 60–84.9`, `HIGH >= 85`), **80% Split-Conformal Uncertainty Range** (`e.g. [lo–hi]`), calibrated `P(HIGH)`, **Why Traffic Is Expected** (`<=4` additive factors reconciling strictly to the prediction), **Alternate Routes & Departure Times**, the **24h Profile Chart**, and the **Data & Model** collapsible section showing `v2.0.0` (`Model trained on data through Aug 2024`).

2. **Tab 2 — Forecast & Calendar (`/prediction`, `/peak-hours`, `/calendar`)**:
   - **ML Prediction (`/prediction`)**: Compare **Auto** weather (Open-Meteo live forecast for <=16 days, IMD climatology beyond) + Roadwork overrides, and point out that values match the Control Map identically because both consume the single canonical `/api/forecast` contract.
   - **Peak Hours (`/peak-hours`)**: Toggle between Travel Periods (`Daytime 8 AM - 9 PM`, `Full Day`, `Morning`, `Afternoon`, `Evening`, `Night`) to inspect contiguous hour-bucket recommendations and edge-of-period hints.
   - **Traffic Calendar (`/calendar`)**: Navigate across **2026 / 2027**, switch between `Selected Hour Forecast` and `Daily Average Regime`, and click a **Karnataka DPAR Public Holiday / Long Weekend** date (`e.g. Republic Day` or `Kanakadasa Jayanti`) or Bengaluru venue/marathon event (`"Context (impact not quantified)"` when no empirical multiplier exists).

3. **Tab 3 — Smart Journey Planner (`/journey`)**:
   - Type `Heb` in **Origin** and `Yesh` in **Destination** to demonstrate accessible WAI-ARIA autocomplete (instant local Gazetteer + Photon Komoot search, Bengaluru bbox & `>=100 m` validation).
   - Run **Compare All Supported** (`Car`, `Walking`, `Cycling`, `Namma Metro (BMRCL)`, `BMTC Bus`) and show:
     - Distinct mode-specific FOSSGIS OSRM geometries (`routed-car`, `routed-foot`, `routed-bike`) + congestion-adjusted Car duration range (`"min–max"` via isotonic TTI curve) + Priority Preference re-ranking.
     - **Namma Metro**: Real curved OSM track alignment colored by line (`Purple`, `Green`, `Yellow`, `Pink`), OSRM walk legs (`<= 2 km` cutoff), operating hours check, and **A\*** optimality matching **Dijkstra** (`bmrcl_admissible_heuristic`).
     - **Motorcycle**: Honestly marked `unsupported` rather than relabelling car routes.

4. **Tab 4 — Alerts & Feeds (`/news`, `/feed`)**:
   - Click any incident image to open the full-screen uncropped lightbox (`#nwLightbox`) with zoom/pan, verify 5 deduplicated official Bengaluru agencies (`BTP`, `BMTC`, `BMRCL`, `BBMP`, `KSRTC`), and review active advisories.

5. **Tab 5 — About TraffiQ & Admin Portal (`/about`, `/admin/login`)**:
   - Show documented dataset coverage (`2022–2024`, `43.48%` ceiling censoring), model card honesty, Privacy & Terms.
   - Optionally sign in at `/admin/login`, publish a short-window Bengaluru advisory with an image, confirm immediate Control Map/Forecast cache invalidation, and explain IST auto-expiry cleanup.

---

## 3. Evidence Slides / Charts to Show for Review 3 Evaluation & Result Analysis
Show the freshly generated plots in `docs/review/charts/` alongside [MODEL_RESULTS.md](MODEL_RESULTS.md):
1. [v2_cv_and_holdout_comparison.png](charts/v2_cv_and_holdout_comparison.png) — Explains walk-forward CV + holdout benchmark and why the ship gate rejected `HGB_Median` (`RMSE +1.138` degradation from `100.0` ceiling pinning) in favor of `AreaRoadWeekdayMonthBaseline`.
2. [v2_calibration_and_subgroups.png](charts/v2_calibration_and_subgroups.png) — Shows `P(HIGH)` Isotonic reliability curve (`Brier = 0.1857`), `84.65%` Split-CQR coverage, and subgroup MAE across 8 areas, day types, and `saturated >=99.5` vs `unsaturated` rows.
3. [v2_confusion_matrix_and_clustering.png](charts/v2_confusion_matrix_and_clustering.png) — Shows 3-band `ExtraTreesClassifier` confusion matrix (`n=1,341`) and `KMeans` (`k=2`, Silhouette `0.4711`) hotspot discovery on 558 BTP junctions.
4. Run `python -m unittest discover -s tests -v` (`58 / 58 OK`) live if the panel requests test proof.
