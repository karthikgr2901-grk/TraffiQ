"""Multi-city Machine Learning training, baseline benchmarking, hyperparameter tuning, and versioning."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.baselines import GlobalMeanRegressor, GroupMeanRegressor
from ml.feature_engineering import build_bengaluru_daily_features, build_hourly_cyclical_features
from ml.preprocessing import classify_congestion_from_score, classify_congestion_ratio


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MSE, R2, and WAPE safely."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(y_t)))
    wape = float(np.sum(np.abs(y_t - y_p)) / denom * 100.0) if denom > 1e-9 else 0.0
    return {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 4),
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 4),
        "mse": round(float(mean_squared_error(y_t, y_p)), 4),
        "r2": round(float(r2_score(y_t, y_p)), 4),
        "wape_pct": round(wape, 2),
    }


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute Accuracy, Balanced Accuracy, Macro F1, HIGH-class Recall, and Confusion Matrix."""
    labels = ["LOW", "NEUTRAL", "HIGH"]
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    high_recall = recall_score(y_true, y_pred, labels=["HIGH"], average=None, zero_division=0)[0]
    high_prec = precision_score(y_true, y_pred, labels=["HIGH"], average=None, zero_division=0)[0]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "high_precision": round(float(high_prec), 4),
        "high_recall": round(float(high_recall), 4),
        "labels": labels,
        "confusion_matrix": cm,
    }


def _save_versioned_artifact(
    artifacts_root: Path,
    city_id: str,
    model_key: str,
    version: str,
    bundle: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    """Save versioned model artifact and update latest pointer (supports rollback)."""
    ver_dir = artifacts_root / city_id / version
    ver_dir.mkdir(parents=True, exist_ok=True)
    model_path = ver_dir / f"{model_key}.joblib"
    meta_path = ver_dir / f"{model_key}_metadata.json"
    joblib.dump(bundle, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Update registry index for this city
    index_path = artifacts_root / city_id / "registry.json"
    if index_path.exists():
        reg = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        reg = {"city_id": city_id, "models": {}}
    reg.setdefault("models", {}).setdefault(model_key, {"active_version": version, "versions": []})
    entry = reg["models"][model_key]
    entry["active_version"] = version
    if version not in entry["versions"]:
        entry["versions"].append(version)
    entry["latest_metadata"] = str(meta_path)
    index_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return model_path


def train_bengaluru_daily_model(
    processed_csv: Path,
    artifacts_root: Path,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Train, benchmark, tune, and version the Bengaluru daily congestion & volume models."""
    raw = pd.read_csv(processed_csv)
    df = build_bengaluru_daily_features(raw, subdiv="KA")
    df = df.sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)

    cat_cols = ["area_name", "road_name", "weather", "season", "festival_category"]
    num_cols = [
        "day_of_week",
        "day_of_month",
        "month",
        "week_of_year",
        "is_weekend",
        "is_working_day",
        "sin_dow",
        "cos_dow",
        "sin_month",
        "cos_month",
        "is_holiday",
        "is_pre_holiday",
        "is_post_holiday",
        "is_pre_festival_window",
        "is_post_festival_window",
        "days_until_next_holiday",
        "days_since_prev_holiday",
        "is_long_weekend",
        "consecutive_off_days",
        "is_first_working_day_after_holiday",
        "has_roadwork",
    ]
    feature_cols = cat_cols + num_cols

    # Chronological split: 70% train, 15% validation, 15% untouched test
    n = len(df)
    i_train = int(n * 0.70)
    i_val = int(n * 0.85)
    train_df = df.iloc[:i_train].copy()
    val_df = df.iloc[i_train:i_val].copy()
    test_df = df.iloc[i_val:].copy()

    def make_preprocessor():
        return ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_cols),
            ]
        )

    # Target 1: Congestion Level (0..100)
    target = "congestion_level"
    y_tr, y_val, y_te = train_df[target].to_numpy(), val_df[target].to_numpy(), test_df[target].to_numpy()

    candidates: dict[str, Any] = {}

    # Baseline 0: Global Mean
    base_global = GlobalMeanRegressor().fit(train_df[feature_cols], y_tr)
    candidates["GlobalMeanBaseline"] = {
        "model": base_global,
        "val": regression_metrics(y_val, base_global.predict(val_df[feature_cols])),
        "test": regression_metrics(y_te, base_global.predict(test_df[feature_cols])),
    }

    # Baseline 1: Road Mean
    base_road = GroupMeanRegressor(["area_name", "road_name"]).fit(train_df[feature_cols], y_tr)
    candidates["RoadMeanBaseline"] = {
        "model": base_road,
        "val": regression_metrics(y_val, base_road.predict(val_df[feature_cols])),
        "test": regression_metrics(y_te, base_road.predict(test_df[feature_cols])),
    }

    # Baseline 2: Day-of-Week Mean
    base_dow = GroupMeanRegressor(["area_name", "day_of_week"]).fit(train_df[feature_cols], y_tr)
    candidates["AreaDayOfWeekBaseline"] = {
        "model": base_dow,
        "val": regression_metrics(y_val, base_dow.predict(val_df[feature_cols])),
        "test": regression_metrics(y_te, base_dow.predict(test_df[feature_cols])),
    }

    # Candidate 1: Ridge with alpha tuning
    ridge_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", Ridge())])
    tscv = TimeSeriesSplit(n_splits=4)
    ridge_search = RandomizedSearchCV(
        ridge_pipe,
        param_distributions={"mdl__alpha": [0.1, 1.0, 5.0, 15.0, 50.0, 150.0]},
        n_iter=6,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    ridge_search.fit(train_df[feature_cols], y_tr)
    best_ridge = ridge_search.best_estimator_
    candidates["Ridge"] = {
        "model": best_ridge,
        "best_params": ridge_search.best_params_,
        "val": regression_metrics(y_val, np.clip(best_ridge.predict(val_df[feature_cols]), 0, 100)),
        "test": regression_metrics(y_te, np.clip(best_ridge.predict(test_df[feature_cols]), 0, 100)),
    }

    # Candidate 2: Gradient Boosting Regressor (tuned)
    gbr_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", GradientBoostingRegressor(random_state=42))])
    gbr_search = RandomizedSearchCV(
        gbr_pipe,
        param_distributions={
            "mdl__n_estimators": [60, 100, 150],
            "mdl__max_depth": [2, 3, 4],
            "mdl__learning_rate": [0.03, 0.05, 0.1],
            "mdl__min_samples_leaf": [10, 25, 50],
        },
        n_iter=6,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    gbr_search.fit(train_df[feature_cols], y_tr)
    best_gbr = gbr_search.best_estimator_
    candidates["GradientBoostingRegressor"] = {
        "model": best_gbr,
        "best_params": gbr_search.best_params_,
        "val": regression_metrics(y_val, np.clip(best_gbr.predict(val_df[feature_cols]), 0, 100)),
        "test": regression_metrics(y_te, np.clip(best_gbr.predict(test_df[feature_cols]), 0, 100)),
    }

    # Candidate 3: HistGradientBoosting Regressor
    hgb_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", HistGradientBoostingRegressor(random_state=42))])
    hgb_search = RandomizedSearchCV(
        hgb_pipe,
        param_distributions={
            "mdl__max_iter": [80, 120],
            "mdl__max_depth": [3, 5, 7],
            "mdl__learning_rate": [0.03, 0.06, 0.1],
            "mdl__min_samples_leaf": [20, 40, 80],
        },
        n_iter=6,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    hgb_search.fit(train_df[feature_cols], y_tr)
    best_hgb = hgb_search.best_estimator_
    candidates["HistGradientBoostingRegressor"] = {
        "model": best_hgb,
        "best_params": hgb_search.best_params_,
        "val": regression_metrics(y_val, np.clip(best_hgb.predict(val_df[feature_cols]), 0, 100)),
        "test": regression_metrics(y_te, np.clip(best_hgb.predict(test_df[feature_cols]), 0, 100)),
    }

    # Candidate 4: Random Forest Regressor
    rf_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", RandomForestRegressor(random_state=42, n_jobs=-1))])
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions={
            "mdl__n_estimators": [80, 120],
            "mdl__max_depth": [4, 6, 8],
            "mdl__min_samples_leaf": [15, 30, 60],
        },
        n_iter=5,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    rf_search.fit(train_df[feature_cols], y_tr)
    best_rf = rf_search.best_estimator_
    candidates["RandomForestRegressor"] = {
        "model": best_rf,
        "best_params": rf_search.best_params_,
        "val": regression_metrics(y_val, np.clip(best_rf.predict(val_df[feature_cols]), 0, 100)),
        "test": regression_metrics(y_te, np.clip(best_rf.predict(test_df[feature_cols]), 0, 100)),
    }

    # Candidate 5: Extra Trees Regressor (randomized splits reduce variance on noisy daily series)
    et_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", ExtraTreesRegressor(random_state=42, n_jobs=-1))])
    et_search = RandomizedSearchCV(
        et_pipe,
        param_distributions={
            "mdl__n_estimators": [80, 150],
            "mdl__max_depth": [4, 6, 8],
            "mdl__min_samples_leaf": [15, 30, 50],
        },
        n_iter=5,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    et_search.fit(train_df[feature_cols], y_tr)
    best_et = et_search.best_estimator_
    candidates["ExtraTreesRegressor"] = {
        "model": best_et,
        "best_params": et_search.best_params_,
        "val": regression_metrics(y_val, np.clip(best_et.predict(val_df[feature_cols]), 0, 100)),
        "test": regression_metrics(y_te, np.clip(best_et.predict(test_df[feature_cols]), 0, 100)),
    }

    # Select best validated ML model by lowest validation MAE (tie-break by RMSE)
    # Include RoadMeanBaseline in comparison, and pick lowest MAE model
    best_name = min(candidates.keys(), key=lambda k: (candidates[k]["val"]["mae"], candidates[k]["val"]["rmse"]))
    selected_cong_model = candidates[best_name]["model"]

    # Also track best parametric/ensemble ML model explicitly alongside baseline
    ml_only_keys = [k for k in candidates.keys() if not k.endswith("Baseline")]
    best_ml_name = min(ml_only_keys, key=lambda k: (candidates[k]["val"]["mae"], candidates[k]["val"]["rmse"]))

    # Holiday & Festival Feature Ablation: compare best ML family with vs without calendar/festival flags
    holiday_cols = {
        "is_holiday", "is_pre_holiday", "is_post_holiday", "is_long_weekend",
        "is_pre_festival_window", "is_post_festival_window", "days_until_next_holiday",
        "days_since_prev_holiday", "consecutive_off_days", "is_first_working_day_after_holiday",
    }
    no_hol_cat = [c for c in cat_cols if c != "festival_category"]
    no_hol_num = [c for c in num_cols if c not in holiday_cols]
    no_hol_feats = no_hol_cat + no_hol_num
    no_hol_pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), no_hol_cat),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), no_hol_num),
        ]
    )
    abl_ridge = Pipeline([("pre", no_hol_pre), ("mdl", Ridge(alpha=15.0))])
    abl_ridge.fit(train_df[no_hol_feats], y_tr)
    abl_et = Pipeline([("pre", no_hol_pre), ("mdl", ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_leaf=25, random_state=42, n_jobs=-1))])
    abl_et.fit(train_df[no_hol_feats], y_tr)
    holiday_mask_te = (test_df["is_holiday"] == 1).to_numpy()
    lw_mask_te = (test_df["is_long_weekend"] == 1).to_numpy()
    best_ml_test_preds = np.clip(candidates[best_ml_name]["model"].predict(test_df[feature_cols]), 0, 100)
    abl_ridge_preds = np.clip(abl_ridge.predict(test_df[no_hol_feats]), 0, 100)
    abl_et_preds = np.clip(abl_et.predict(test_df[no_hol_feats]), 0, 100)
    holiday_ablation = {
        "best_ml_with_holidays": {
            "model_name": best_ml_name,
            "val": candidates[best_ml_name]["val"],
            "test": candidates[best_ml_name]["test"],
            "test_holiday_slice": regression_metrics(y_te[holiday_mask_te], best_ml_test_preds[holiday_mask_te]) if holiday_mask_te.any() else None,
            "test_long_weekend_slice": regression_metrics(y_te[lw_mask_te], best_ml_test_preds[lw_mask_te]) if lw_mask_te.any() else None,
        },
        "ridge_without_holidays": {
            "val": regression_metrics(y_val, np.clip(abl_ridge.predict(val_df[no_hol_feats]), 0, 100)),
            "test": regression_metrics(y_te, abl_ridge_preds),
            "test_holiday_slice": regression_metrics(y_te[holiday_mask_te], abl_ridge_preds[holiday_mask_te]) if holiday_mask_te.any() else None,
        },
        "extratrees_without_holidays": {
            "val": regression_metrics(y_val, np.clip(abl_et.predict(val_df[no_hol_feats]), 0, 100)),
            "test": regression_metrics(y_te, abl_et_preds),
            "test_holiday_slice": regression_metrics(y_te[holiday_mask_te], abl_et_preds[holiday_mask_te]) if holiday_mask_te.any() else None,
        },
    }

    # Auxiliary Volume Predictor (using the same winning Ridge/GBR family)
    vol_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", Ridge(alpha=15.0))])
    vol_pipe.fit(train_df[feature_cols], train_df["traffic_volume"].to_numpy())
    vol_val_metrics = regression_metrics(val_df["traffic_volume"].to_numpy(), np.clip(vol_pipe.predict(val_df[feature_cols]), 0, None))
    vol_test_metrics = regression_metrics(test_df["traffic_volume"].to_numpy(), np.clip(vol_pipe.predict(test_df[feature_cols]), 0, None))

    # Dedicated Congestion Classifier comparison (LOW / NEUTRAL / HIGH)
    y_cls_tr = train_df["congestion_category"].tolist()
    y_cls_val = val_df["congestion_category"].tolist()
    y_cls_te = test_df["congestion_category"].tolist()

    clf_candidates: dict[str, Any] = {}
    # Derived from regression output
    reg_val_cls = [classify_congestion_from_score(v) for v in np.clip(selected_cong_model.predict(val_df[feature_cols]), 0, 100)]
    reg_te_cls = [classify_congestion_from_score(v) for v in np.clip(selected_cong_model.predict(test_df[feature_cols]), 0, 100)]
    clf_candidates["RegressionDerivedClassifier"] = {
        "val": classification_metrics(y_cls_val, reg_val_cls),
        "test": classification_metrics(y_cls_te, reg_te_cls),
    }

    for cname, clf in [
        ("RandomForestClassifier", RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("ExtraTreesClassifier", ExtraTreesClassifier(n_estimators=100, max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("GradientBoostingClassifier", GradientBoostingClassifier(n_estimators=80, max_depth=3, min_samples_leaf=25, random_state=42)),
        ("HistGradientBoostingClassifier", HistGradientBoostingClassifier(max_iter=80, max_depth=4, min_samples_leaf=30, random_state=42)),
    ]:
        c_pipe = Pipeline([("pre", make_preprocessor()), ("mdl", clf)])
        c_pipe.fit(train_df[feature_cols], y_cls_tr)
        clf_candidates[cname] = {
            "model": c_pipe,
            "val": classification_metrics(y_cls_val, c_pipe.predict(val_df[feature_cols]).tolist()),
            "test": classification_metrics(y_cls_te, c_pipe.predict(test_df[feature_cols]).tolist()),
        }

    best_clf_name = max(clf_candidates.keys(), key=lambda k: clf_candidates[k]["val"]["macro_f1"])
    best_clf_model = clf_candidates[best_clf_name].get("model")

    # Compute permutation importance on validation set for explainability
    perm = permutation_importance(selected_cong_model, val_df[feature_cols], y_val, n_repeats=5, random_state=42, n_jobs=-1)
    feat_imp = sorted(
        [
            {"feature": col, "importance_mean": round(float(m), 4), "importance_std": round(float(s), 4)}
            for col, m, s in zip(feature_cols, perm.importances_mean, perm.importances_std)
        ],
        key=lambda x: -x["importance_mean"],
    )

    # Prediction uncertainty: empirical residual quantiles per road on validation set
    val_preds = np.clip(selected_cong_model.predict(val_df[feature_cols]), 0, 100)
    resids = np.abs(y_val - val_preds)
    residual_p80 = round(float(np.quantile(resids, 0.80)), 2)

    # Slice evaluation (weekday vs weekend, holiday, pre/post-festival, per-area)
    test_preds = np.clip(selected_cong_model.predict(test_df[feature_cols]), 0, 100)
    slice_eval = {
        "weekday": regression_metrics(y_te[test_df["is_weekend"] == 0], test_preds[test_df["is_weekend"] == 0]),
        "weekend": regression_metrics(y_te[test_df["is_weekend"] == 1], test_preds[test_df["is_weekend"] == 1]),
        "holiday": regression_metrics(y_te[test_df["is_holiday"] == 1], test_preds[test_df["is_holiday"] == 1]) if (test_df["is_holiday"] == 1).any() else None,
        "pre_festival": regression_metrics(y_te[test_df["is_pre_festival_window"] == 1], test_preds[test_df["is_pre_festival_window"] == 1]) if (test_df["is_pre_festival_window"] == 1).any() else None,
        "post_festival": regression_metrics(y_te[test_df["is_post_festival_window"] == 1], test_preds[test_df["is_post_festival_window"] == 1]) if (test_df["is_post_festival_window"] == 1).any() else None,
        "by_area": {},
    }
    for area, g in test_df.groupby("area_name"):
        idx = g.index
        # Align positions inside test_df
        pos = test_df.index.get_indexer(idx)
        slice_eval["by_area"][str(area)] = regression_metrics(y_te[pos], test_preds[pos])

    bundle = {
        "city_id": "bengaluru",
        "model_key": "bengaluru_daily",
        "version": version,
        "congestion_model": selected_cong_model,
        "volume_model": vol_pipe,
        "classifier_model": best_clf_model,
        "classifier_name": best_clf_name,
        "feature_cols": feature_cols,
        "residual_p80": residual_p80,
        "supported_areas": sorted(df["area_name"].unique().tolist()),
        "supported_roads": {
            a: sorted(g["road_name"].unique().tolist()) for a, g in df.groupby("area_name")
        },
    }

    metadata = {
        "city_id": "bengaluru",
        "model_key": "bengaluru_daily",
        "model_name": best_name,
        "version": version,
        "dataset_version": "Banglore_traffic_Dataset_v1",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_period": f"{train_df['date'].min()} to {train_df['date'].max()}",
        "validation_period": f"{val_df['date'].min()} to {val_df['date'].max()}",
        "test_period": f"{test_df['date'].min()} to {test_df['date'].max()}",
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "target_definition": "Daily Congestion Level (0-100%) and Traffic Volume (vehicles/day)",
        "classification_thresholds": "LOW (<50%), NEUTRAL (50%-80%), HIGH (>=80%)",
        "feature_schema": feature_cols,
        "candidate_comparison": {
            k: {"val": v["val"], "test": v["test"], "best_params": v.get("best_params", {})}
            for k, v in candidates.items()
        },
        "classifier_comparison": {
            k: {"val": v["val"], "test": v["test"]}
            for k, v in clf_candidates.items()
        },
        "selected_classifier": best_clf_name,
        "best_ml_regressor": best_ml_name,
        "holiday_ablation": holiday_ablation,
        "volume_model_metrics": {"val": vol_val_metrics, "test": vol_test_metrics},
        "evaluation_metrics": candidates[best_name]["test"],
        "validation_metrics": candidates[best_name]["val"],
        "slice_evaluation": slice_eval,
        "permutation_importance": feat_imp,
        "prediction_interval_p80": residual_p80,
        "supported_locations": bundle["supported_areas"],
        "supported_roads": bundle["supported_roads"],
        "forecast_horizon": "Daily area/road level (historical pattern 2022-01-01 to 2024-08-09)",
        "known_limitations": [
            "Daily dataset without hour-of-day timestamps; hourly Bengaluru patterns come separately from BTP 168-hr junction profiles.",
            "Congestion Level is capped at 100.0 in 43.5% of historical rows.",
            "Within-road day-of-week and holiday variance in this Kaggle dataset is modest; predictions primarily capture location & road capacity baselines.",
        ],
    }

    _save_versioned_artifact(artifacts_root, "bengaluru", "bengaluru_daily", version, bundle, metadata)
    return metadata


def train_bengaluru_hourly_junction_model(
    hourly_csv: Path,
    artifacts_root: Path,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Train and evaluate hourly junction jam-share model on BTP 558 junctions (spatial holdout)."""
    raw = pd.read_csv(hourly_csv)
    df = build_hourly_cyclical_features(raw, has_dow=True)
    dlat = df["lat"] - 12.9716
    dlon = df["lon"] - 77.5946
    df["dist_cbd_km"] = np.hypot(dlat * 111.0, dlon * 108.0)
    df["angle_cbd"] = np.arctan2(dlat, dlon)
    feature_cols = [
        "corridor", "police_station", "lat", "lon", "dist_cbd_km", "angle_cbd",
        "day_of_week", "hour", "is_weekend", "is_morning_peak", "is_evening_peak",
        "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    ]
    cat_cols = ["corridor", "police_station"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, rest_idx = next(gss1.split(df, groups=df["junction_id"]))
    train_df = df.iloc[tr_idx].copy()
    rest_df = df.iloc[rest_idx].copy()
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, te_idx = next(gss2.split(rest_df, groups=rest_df["junction_id"]))
    val_df = rest_df.iloc[val_idx].copy()
    test_df = rest_df.iloc[te_idx].copy()

    y_tr = train_df["jam_share_pct"].to_numpy()
    y_val = val_df["jam_share_pct"].to_numpy()
    y_te = test_df["jam_share_pct"].to_numpy()

    def make_pre():
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ])

    candidates: dict[str, Any] = {}
    base = GroupMeanRegressor(["day_of_week", "hour"]).fit(train_df[feature_cols], y_tr)
    candidates["HourOfWeekMeanBaseline"] = {
        "model": base,
        "val": regression_metrics(y_val, base.predict(val_df[feature_cols])),
        "test": regression_metrics(y_te, base.predict(test_df[feature_cols])),
    }

    for name, est in [
        ("Ridge", Ridge(alpha=10.0)),
        ("GradientBoostingRegressor", GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, min_samples_leaf=20, random_state=42)),
        ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(max_iter=120, max_depth=6, learning_rate=0.05, min_samples_leaf=25, random_state=42)),
        ("RandomForestRegressor", RandomForestRegressor(n_estimators=50, max_depth=12, min_samples_leaf=15, random_state=42, n_jobs=-1)),
        ("ExtraTreesRegressor", ExtraTreesRegressor(n_estimators=50, max_depth=14, min_samples_leaf=12, random_state=42, n_jobs=-1)),
    ]:
        pipe = Pipeline([("pre", make_pre()), ("mdl", est)])
        pipe.fit(train_df[feature_cols], y_tr)
        candidates[name] = {
            "model": pipe,
            "val": regression_metrics(y_val, np.clip(pipe.predict(val_df[feature_cols]), 0, 100)),
            "test": regression_metrics(y_te, np.clip(pipe.predict(test_df[feature_cols]), 0, 100)),
        }

    best_name = min(candidates.keys(), key=lambda k: candidates[k]["val"]["mae"])
    best_model = candidates[best_name]["model"]
    val_preds = np.clip(best_model.predict(val_df[feature_cols]), 0, 100)
    residual_p80 = round(float(np.quantile(np.abs(y_val - val_preds), 0.80)), 2)

    bundle = {
        "city_id": "bengaluru",
        "model_key": "bengaluru_hourly_junctions",
        "version": version,
        "model": best_model,
        "feature_cols": feature_cols,
        "residual_p80": residual_p80,
    }
    metadata = {
        "city_id": "bengaluru",
        "model_key": "bengaluru_hourly_junctions",
        "model_name": best_name,
        "version": version,
        "dataset_version": "bengaluru_hotspots_v1",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "target_definition": "Hourly Junction Jam Share (%) across 168 hours of week",
        "feature_schema": feature_cols,
        "candidate_comparison": {k: {"val": v["val"], "test": v["test"]} for k, v in candidates.items()},
        "evaluation_metrics": candidates[best_name]["test"],
        "validation_metrics": candidates[best_name]["val"],
        "prediction_interval_p80": residual_p80,
        "forecast_horizon": "Hour-of-week junction congestion profile (0-167)",
        "known_limitations": [
            "Models recurring weekly jam-share patterns from BTP junction profiles; does not contain specific calendar dates or holiday observations."
        ],
    }
    _save_versioned_artifact(artifacts_root, "bengaluru", "bengaluru_hourly_junctions", version, bundle, metadata)
    return metadata


def train_city_segment_speed_model(
    city_id: str,
    hourly_csv: Path,
    artifacts_root: Path,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Train and evaluate hourly segment speed & congestion model for GeoJSON speed cities."""
    raw = pd.read_csv(hourly_csv)
    df = build_hourly_cyclical_features(raw, has_dow=False)
    feature_cols = [
        "length_m", "free_flow_kmph", "lat", "lon",
        "hour", "is_morning_peak", "is_evening_peak", "sin_hour", "cos_hour",
    ]

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, rest_idx = next(gss1.split(df, groups=df["segment_id"]))
    train_df = df.iloc[tr_idx].copy()
    rest_df = df.iloc[rest_idx].copy()
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, te_idx = next(gss2.split(rest_df, groups=rest_df["segment_id"]))
    val_df = rest_df.iloc[val_idx].copy()
    test_df = rest_df.iloc[te_idx].copy()

    y_tr = train_df["speed_kmph"].to_numpy()
    y_val = val_df["speed_kmph"].to_numpy()
    y_te = test_df["speed_kmph"].to_numpy()

    candidates: dict[str, Any] = {}
    base = GroupMeanRegressor(["hour"]).fit(train_df[feature_cols], y_tr)
    candidates["HourMeanBaseline"] = {
        "model": base,
        "val": regression_metrics(y_val, base.predict(val_df[feature_cols])),
        "test": regression_metrics(y_te, base.predict(test_df[feature_cols])),
    }

    for name, est in [
        ("Ridge", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()), ("mdl", Ridge(alpha=5.0))])),
        ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(max_iter=100, max_depth=6, min_samples_leaf=30, random_state=42)),
        ("RandomForestRegressor", Pipeline([("imp", SimpleImputer(strategy="median")), ("mdl", RandomForestRegressor(n_estimators=40, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1))])),
    ]:
        est.fit(train_df[feature_cols], y_tr)
        candidates[name] = {
            "model": est,
            "val": regression_metrics(y_val, np.clip(est.predict(val_df[feature_cols]), 1.0, 120.0)),
            "test": regression_metrics(y_te, np.clip(est.predict(test_df[feature_cols]), 1.0, 120.0)),
        }

    best_name = min(candidates.keys(), key=lambda k: candidates[k]["val"]["mae"])
    best_model = candidates[best_name]["model"]

    # Evaluate derived LOW / NEUTRAL / HIGH congestion classification on test segments
    test_spd_pred = np.clip(best_model.predict(test_df[feature_cols]), 1.0, 120.0)
    ff = np.maximum(test_df["free_flow_kmph"].to_numpy(), 1.0)
    pred_ratios = np.clip(1.0 - test_spd_pred / ff, 0.0, 1.0)
    pred_cats = [classify_congestion_ratio(r) for r in pred_ratios]
    cls_eval = classification_metrics(test_df["congestion_category"].tolist(), pred_cats)

    val_preds = np.clip(best_model.predict(val_df[feature_cols]), 1.0, 120.0)
    residual_p80 = round(float(np.quantile(np.abs(y_val - val_preds), 0.80)), 2)

    bundle = {
        "city_id": city_id,
        "model_key": f"{city_id}_hourly_speeds",
        "version": version,
        "model": best_model,
        "feature_cols": feature_cols,
        "residual_p80": residual_p80,
    }
    metadata = {
        "city_id": city_id,
        "model_key": f"{city_id}_hourly_speeds",
        "model_name": best_name,
        "version": version,
        "dataset_version": f"{city_id}_speeds_geojson_v1",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "target_definition": "Hourly Corridor Speed (km/h) and derived congestion ratio (1 - speed/free_flow)",
        "classification_thresholds": "LOW (<0.25), NEUTRAL (0.25-0.50), HIGH (>=0.50)",
        "feature_schema": feature_cols,
        "candidate_comparison": {k: {"val": v["val"], "test": v["test"]} for k, v in candidates.items()},
        "evaluation_metrics": candidates[best_name]["test"],
        "validation_metrics": candidates[best_name]["val"],
        "derived_classification_test": cls_eval,
        "prediction_interval_p80": residual_p80,
        "forecast_horizon": "Typical 24-hour corridor profile (00:00-23:00)",
        "known_limitations": [
            "Trained on aggregated typical 24-hour bus-corridor speeds; lacks calendar date or holiday variation.",
            "Does not distinguish weekday vs weekend because source GeoJSON contains a single 24-hour typical array per segment.",
        ],
    }
    _save_versioned_artifact(artifacts_root, city_id, f"{city_id}_hourly_speeds", version, bundle, metadata)
    return metadata


def train_all_cities(data_dir: Path, artifacts_root: Path, version: str = "v1.0.0") -> dict[str, Any]:
    """Train and evaluate models for Bengaluru and all GeoJSON speed cities."""
    processed = data_dir / "processed"
    results: dict[str, Any] = {}

    b_daily = processed / "bengaluru" / "bengaluru_daily_clean.csv"
    if b_daily.exists():
        results["bengaluru_daily"] = train_bengaluru_daily_model(b_daily, artifacts_root, version=version)

    b_hr = processed / "bengaluru" / "bengaluru_junctions_hourly.csv"
    if b_hr.exists():
        results["bengaluru_hourly_junctions"] = train_bengaluru_hourly_junction_model(b_hr, artifacts_root, version=version)

    for cid in ["chennai", "delhi", "hyderabad", "mumbai", "pune"]:
        sp_csv = processed / cid / f"{cid}_hourly_speeds.csv"
        if sp_csv.exists():
            results[cid] = train_city_segment_speed_model(cid, sp_csv, artifacts_root, version=version)

    summary_path = artifacts_root / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    res = train_all_cities(base / "Data", base / "ml" / "artifacts")
    for k, meta in res.items():
        print(k, "->", meta["model_name"], "test metrics:", meta["evaluation_metrics"])
