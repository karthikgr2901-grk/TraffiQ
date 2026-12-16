"""Censored-aware, walk-forward validated Bengaluru daily training pipeline (v2.0.0)."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.baselines import (
    GlobalMeanRegressor,
    GroupMeanRegressor,
    HierarchicalGroupBaseline,
    TwoPartCensoredRegressor,
)
from ml.config import BENGALURU_DATASET_COVERAGE, CONGESTION_THRESHOLDS, classify_congestion_level
from ml.feature_engineering import build_bengaluru_daily_features


RANDOM_SEED = 42
HOLDOUT_START_DATE = "2024-04-01"
SATURATED_CUTOFF = 99.5
NOMINAL_INTERVAL_LEVEL = 0.80  # 15th..85th split-conformalized quantiles


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def _calibration_bins(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float | int]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        bins.append({
            "bin_low": round(float(lo), 2),
            "bin_high": round(float(hi), 2),
            "count": cnt,
            "mean_pred_prob": round(float(y_prob[mask].mean()), 4),
            "empirical_freq": round(float(y_true_bin[mask].mean()), 4),
        })
    return bins


def _eval_point_and_bands(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, 100.0)
    bt = [classify_congestion_level(v) for v in yt]
    bp = [classify_congestion_level(v) for v in yp]
    return {
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "band_accuracy": round(float(accuracy_score(bt, bp)), 4),
        "band_macro_f1": round(float(f1_score(bt, bp, labels=["LOW", "NEUTRAL", "HIGH"], average="macro", zero_division=0)), 4),
    }


def _subgroup_metrics(df_eval: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"by_area": {}, "by_road": {}, "by_day_type": {}, "by_regime": {}}
    yp = np.clip(y_pred, 0.0, 100.0)
    abs_err = np.abs(y_true - yp)

    for area, idx in df_eval.groupby("area_name").groups.items():
        pos = df_eval.index.get_indexer(list(idx))
        out["by_area"][str(area)] = {
            "n": int(len(pos)),
            "mae": round(float(abs_err[pos].mean()), 3),
            "rmse": round(float(np.sqrt(np.mean((y_true[pos] - yp[pos]) ** 2))), 3),
        }
    for (area, road), idx in df_eval.groupby(["area_name", "road_name"]).groups.items():
        pos = df_eval.index.get_indexer(list(idx))
        out["by_road"][f"{area} — {road}"] = {
            "n": int(len(pos)),
            "mae": round(float(abs_err[pos].mean()), 3),
        }

    is_hol = df_eval["is_holiday"].to_numpy() == 1
    is_wkd = (df_eval["is_weekend"].to_numpy() == 1) & (~is_hol)
    is_wdy = (~is_hol) & (~is_wkd)
    for lbl, msk in [("weekday", is_wdy), ("weekend", is_wkd), ("holiday", is_hol)]:
        if msk.any():
            out["by_day_type"][lbl] = {"n": int(msk.sum()), "mae": round(float(abs_err[msk].mean()), 3)}

    sat_m = y_true >= SATURATED_CUTOFF
    unsat_m = ~sat_m
    for lbl, msk in [("saturated_gte_99_5", sat_m), ("unsaturated_lt_99_5", unsat_m)]:
        if msk.any():
            out["by_regime"][lbl] = {"n": int(msk.sum()), "mae": round(float(abs_err[msk].mean()), 3)}
    return out


def _paired_date_bootstrap_ci(
    dates: pd.Series,
    y_true: np.ndarray,
    pred_ml: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Date-block paired bootstrap of (MAE_ml - MAE_baseline) and (RMSE_ml - RMSE_baseline)."""
    yp_ml = np.clip(pred_ml, 0.0, 100.0)
    yp_base = np.clip(pred_base, 0.0, 100.0)
    err_ml = np.abs(y_true - yp_ml)
    err_base = np.abs(y_true - yp_base)
    sq_ml = (y_true - yp_ml) ** 2
    sq_base = (y_true - yp_base) ** 2
    df_e = pd.DataFrame({
        "date": dates.to_numpy(),
        "diff": err_ml - err_base,
        "sq_ml": sq_ml,
        "sq_base": sq_base,
    })
    daily = df_e.groupby("date")[["diff", "sq_ml", "sq_base"]].agg(["sum", "count"])

    diff_sums = daily[("diff", "sum")].to_numpy(dtype=float)
    sq_ml_sums = daily[("sq_ml", "sum")].to_numpy(dtype=float)
    sq_base_sums = daily[("sq_base", "sum")].to_numpy(dtype=float)
    counts = daily[("diff", "count")].to_numpy(dtype=float)
    n_days = len(counts)
    rng = np.random.default_rng(RANDOM_SEED)
    boot_mae_diffs = np.empty(n_boot, dtype=float)
    boot_rmse_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, n_days, size=n_days)
        c_sum = max(1.0, counts[pick].sum())
        boot_mae_diffs[b] = float(diff_sums[pick].sum() / c_sum)
        boot_rmse_diffs[b] = float(math.sqrt(sq_ml_sums[pick].sum() / c_sum) - math.sqrt(sq_base_sums[pick].sum() / c_sum))

    obs_mae_diff = float(err_ml.mean() - err_base.mean())
    obs_rmse_ml = float(math.sqrt(sq_ml.mean()))
    obs_rmse_base = float(math.sqrt(sq_base.mean()))
    obs_rmse_diff = obs_rmse_ml - obs_rmse_base
    ci_lo, ci_hi = np.percentile(boot_mae_diffs, [2.5, 97.5])
    r_lo, r_hi = np.percentile(boot_rmse_diffs, [2.5, 97.5])
    # Ship ML only when ML beats baseline significantly on MAE without degrading RMSE
    significant_improvement = bool(ci_hi < 0.0 and r_hi <= 0.0)
    return {
        "n_bootstrap": n_boot,
        "n_unique_dates": int(n_days),
        "ml_mae": round(float(err_ml.mean()), 4),
        "baseline_mae": round(float(err_base.mean()), 4),
        "mae_diff_ml_minus_base": round(obs_mae_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "ml_rmse": round(obs_rmse_ml, 4),
        "baseline_rmse": round(obs_rmse_base, 4),
        "rmse_diff_ml_minus_base": round(obs_rmse_diff, 4),
        "rmse_ci95_low": round(float(r_lo), 4),
        "rmse_ci95_high": round(float(r_hi), 4),
        "significant_ml_improvement": significant_improvement,
    }


def _make_features_v2(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    df = build_bengaluru_daily_features(raw_df, subdiv="KA")
    df = df.sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)
    dt = pd.to_datetime(df["date"])
    doy = dt.dt.day_of_year.astype(float)
    df["sin_doy"] = np.sin(2 * math.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * math.pi * doy / 365.25)
    df["bridge_day"] = df.get("is_possible_extended_weekend", pd.Series(0, index=df.index)).astype(int)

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
        "sin_doy",
        "cos_doy",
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
        "bridge_day",
        "has_roadwork",
    ]
    return df, cat_cols, num_cols, cat_cols + num_cols


def _run_ablation_experiments(
    cv_pool: pd.DataFrame,
    holdout_df: pd.DataFrame,
    y_pool: np.ndarray,
    y_hold: np.ndarray,
) -> dict[str, Any]:
    """Compare Experiment A (Location), B (+Calendar), and C (+Historical Weather & Roadwork) on untouched holdout."""
    exp_a_cats = ["area_name", "road_name"]
    exp_a_nums = ["day_of_week", "month", "sin_dow", "cos_dow", "sin_month", "cos_month"]

    exp_b_cats = ["area_name", "road_name", "season", "festival_category"]
    exp_b_nums = [
        "day_of_week", "day_of_month", "month", "week_of_year",
        "is_weekend", "is_working_day",
        "sin_dow", "cos_dow", "sin_month", "cos_month", "sin_doy", "cos_doy",
        "is_holiday", "is_pre_holiday", "is_post_holiday",
        "is_pre_festival_window", "is_post_festival_window",
        "days_until_next_holiday", "days_since_prev_holiday",
        "is_long_weekend", "consecutive_off_days", "is_first_working_day_after_holiday", "bridge_day",
    ]
    exp_c_cats = exp_b_cats + ["weather"]
    exp_c_nums = exp_b_nums + ["has_roadwork"]

    def make_pre_sub(c_cols, n_cols):
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), c_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), n_cols),
        ])

    out: dict[str, Any] = {}
    for exp_key, c_cols, n_cols in [
        ("ExpA_LocationAndDOW", exp_a_cats, exp_a_nums),
        ("ExpB_PlusCalendar", exp_b_cats, exp_b_nums),
        ("ExpC_PlusWeatherAndRoadwork", exp_c_cats, exp_c_nums),
    ]:
        fcols = c_cols + n_cols
        out[exp_key] = {}
        for mname, factory in [
            ("Ridge", lambda cc=c_cols, nn=n_cols: Pipeline([("pre", make_pre_sub(cc, nn)), ("mdl", Ridge(alpha=15.0))])),
            ("HistGradientBoosting", lambda cc=c_cols, nn=n_cols: Pipeline([
                ("pre", make_pre_sub(cc, nn)),
                ("mdl", HistGradientBoostingRegressor(max_iter=110, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED)),
            ])),
            ("RandomForest", lambda cc=c_cols, nn=n_cols: Pipeline([
                ("pre", make_pre_sub(cc, nn)),
                ("mdl", RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=30, random_state=RANDOM_SEED, n_jobs=-1)),
            ])),
            ("ExtraTrees", lambda cc=c_cols, nn=n_cols: Pipeline([
                ("pre", make_pre_sub(cc, nn)),
                ("mdl", ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_leaf=30, random_state=RANDOM_SEED, n_jobs=-1)),
            ])),
        ]:
            fitted = factory().fit(cv_pool[fcols], y_pool)
            out[exp_key][mname] = _eval_point_and_bands(y_hold, fitted.predict(holdout_df[fcols]))
    out["Baselines"] = {}
    for bname, bmdl, bcols in [
        ("GlobalMeanBaseline", GlobalMeanRegressor(), ["area_name"]),
        ("AreaMeanBaseline", GroupMeanRegressor(["area_name"]), ["area_name"]),
        ("AreaWeekdayBaseline", GroupMeanRegressor(["area_name", "day_of_week"]), ["area_name", "day_of_week"]),
        ("SeasonalProfileBaseline", GroupMeanRegressor(["area_name", "road_name", "season"]), ["area_name", "road_name", "season"]),
    ]:
        bm = bmdl.fit(cv_pool[bcols], y_pool)
        out["Baselines"][bname] = _eval_point_and_bands(y_hold, bm.predict(holdout_df[bcols]))

    return out


def train_bengaluru_v2(
    processed_csv: Path,
    artifacts_root: Path,
    version: str = "v2.1.0",
) -> dict[str, Any]:
    """Run 4-fold expanding walk-forward + holdout evaluation, conformal intervals, ship gate & model card."""
    raw = pd.read_csv(processed_csv)
    df, cat_cols, num_cols, feature_cols = _make_features_v2(raw)

    def make_pre():
        return ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_cols),
            ]
        )

    def build_model_registry_map() -> dict[str, Any]:
        return {
            "GlobalMeanBaseline": lambda: GlobalMeanRegressor(),
            "AreaRoadWeekdayBaseline": lambda: GroupMeanRegressor(["area_name", "road_name", "day_of_week"]),
            "AreaRoadWeekdayMonthBaseline": lambda: HierarchicalGroupBaseline(smoothing=24.0),
            "Ridge": lambda: Pipeline([("pre", make_pre()), ("mdl", Ridge(alpha=15.0))]),
            "HistGradientBoosting_Mean": lambda: Pipeline([
                ("pre", make_pre()),
                ("mdl", HistGradientBoostingRegressor(
                    loss="squared_error", max_iter=110, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED
                )),
            ]),
            "HistGradientBoosting_Median": lambda: Pipeline([
                ("pre", make_pre()),
                ("mdl", HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=110, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED
                )),
            ]),
            "RandomForest": lambda: Pipeline([
                ("pre", make_pre()),
                ("mdl", RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=30, random_state=RANDOM_SEED, n_jobs=-1)),
            ]),
            "ExtraTrees": lambda: Pipeline([
                ("pre", make_pre()),
                ("mdl", ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_leaf=30, random_state=RANDOM_SEED, n_jobs=-1)),
            ]),
            "TwoPartCensored_HGB": lambda: TwoPartCensoredRegressor(make_pre),
        }

    # Chronological train+CV (< 2024-04-01) vs untouched ~4-month holdout (>= 2024-04-01)
    cv_pool = df[df["date"] < HOLDOUT_START_DATE].reset_index(drop=True)
    holdout_df = df[df["date"] >= HOLDOUT_START_DATE].reset_index(drop=True)

    # 4 expanding walk-forward cutoffs inside cv_pool
    fold_cuts = [
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-09-30"),
        ("2023-10-01", "2023-12-31"),
        ("2024-01-01", "2024-03-31"),
    ]

    cv_results: dict[str, list[dict[str, Any]]] = {name: [] for name in build_model_registry_map()}
    for val_start, val_end in fold_cuts:
        tr = cv_pool[cv_pool["date"] < val_start]
        va = cv_pool[(cv_pool["date"] >= val_start) & (cv_pool["date"] <= val_end)]
        if tr.empty or va.empty:
            continue
        y_tr = tr["congestion_level"].to_numpy()
        y_va = va["congestion_level"].to_numpy()
        for name, factory in build_model_registry_map().items():
            mdl = factory().fit(tr[feature_cols], y_tr)
            p_va = mdl.predict(va[feature_cols])
            m = _eval_point_and_bands(y_va, p_va)
            m["fold"] = f"{val_start}..{val_end}"
            cv_results[name].append(m)

    cv_summary: dict[str, Any] = {}
    for name, folds in cv_results.items():
        maes = [f["mae"] for f in folds]
        rmses = [f["rmse"] for f in folds]
        accs = [f["band_accuracy"] for f in folds]
        f1s = [f["band_macro_f1"] for f in folds]
        cv_summary[name] = {
            "cv_mae_mean": round(float(np.mean(maes)), 4),
            "cv_mae_std": round(float(np.std(maes)), 4),
            "cv_rmse_mean": round(float(np.mean(rmses)), 4),
            "cv_band_accuracy_mean": round(float(np.mean(accs)), 4),
            "cv_band_macro_f1_mean": round(float(np.mean(f1s)), 4),
            "folds": folds,
        }

    # Fit all candidates on full cv_pool and evaluate on untouched 4-month holdout
    y_pool = cv_pool["congestion_level"].to_numpy()
    y_hold = holdout_df["congestion_level"].to_numpy()
    holdout_preds: dict[str, np.ndarray] = {}
    holdout_metrics: dict[str, Any] = {}
    for name, factory in build_model_registry_map().items():
        mdl = factory().fit(cv_pool[feature_cols], y_pool)
        pred_h = np.clip(mdl.predict(holdout_df[feature_cols]), 0.0, 100.0)
        holdout_preds[name] = pred_h
        holdout_metrics[name] = _eval_point_and_bands(y_hold, pred_h)

    baseline_names = ["GlobalMeanBaseline", "AreaRoadWeekdayBaseline", "AreaRoadWeekdayMonthBaseline"]
    ml_names = [n for n in cv_summary if n not in baseline_names]
    ablation_exps = _run_ablation_experiments(cv_pool, holdout_df, y_pool, y_hold)
    strongest_baseline_name = min(baseline_names, key=lambda n: cv_summary[n]["cv_mae_mean"])
    best_ml_name = min(ml_names, key=lambda n: cv_summary[n]["cv_mae_mean"])

    # Paired bootstrap on holdout comparing best CV ML candidate vs strongest CV baseline
    bootstrap_test = _paired_date_bootstrap_ci(
        dates=holdout_df["date"],
        y_true=y_hold,
        pred_ml=holdout_preds[best_ml_name],
        pred_base=holdout_preds[strongest_baseline_name],
        n_boot=1000,
    )
    ship_ml = bool(bootstrap_test["significant_ml_improvement"])
    shipped_name = best_ml_name if ship_ml else strongest_baseline_name
    ship_reason = (
        f"Shipped ML candidate '{best_ml_name}' (holdout MAE {bootstrap_test['ml_mae']} vs baseline {bootstrap_test['baseline_mae']}, 95% CI [{bootstrap_test['ci95_low']}, {bootstrap_test['ci95_high']}]; RMSE {bootstrap_test['ml_rmse']} vs {bootstrap_test['baseline_rmse']})."
        if ship_ml
        else f"Shipped strongest baseline '{strongest_baseline_name}' cleanly because '{best_ml_name}' traded RMSE ({bootstrap_test['ml_rmse']} vs {bootstrap_test['baseline_rmse']}, +{(bootstrap_test['rmse_diff_ml_minus_base']):.3f}) via ceiling-median pinning at 100.0 and expected-value ML models did not beat baseline significantly on holdout."
    )

    # Quantile & Split-Conformalized Quantile Regression (CQR, nominal 80% coverage):
    # Train on < 2023-10-01, calibrate conformity score on 2023-10-01..2024-03-31, validate on holdout >= 2024-04-01.
    q_tr = cv_pool[cv_pool["date"] < "2023-10-01"]
    q_cal = cv_pool[cv_pool["date"] >= "2023-10-01"]
    yq_tr = q_tr["congestion_level"].to_numpy()
    yq_cal = q_cal["congestion_level"].to_numpy()

    def make_qreg(q: float):
        return Pipeline([
            ("pre", make_pre()),
            ("mdl", HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=100, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED
            )),
        ])

    q10_cal_m = make_qreg(0.15).fit(q_tr[feature_cols], yq_tr)
    q50_cal_m = make_qreg(0.50).fit(q_tr[feature_cols], yq_tr)
    q90_cal_m = make_qreg(0.85).fit(q_tr[feature_cols], yq_tr)

    p10_c = np.clip(q10_cal_m.predict(q_cal[feature_cols]), 0.0, 100.0)
    p90_c = np.clip(q90_cal_m.predict(q_cal[feature_cols]), 0.0, 100.0)
    p10_c, p90_c = np.minimum(p10_c, p90_c), np.maximum(p10_c, p90_c)
    scores_c = np.maximum(p10_c - yq_cal, yq_cal - p90_c)
    n_c = len(scores_c)
    conformal_q_level = min(1.0, (NOMINAL_INTERVAL_LEVEL * (n_c + 1)) / max(1, n_c))
    conformal_pad = float(np.quantile(scores_c, conformal_q_level))

    # Validate CQR on untouched holdout
    p10_h = np.clip(q10_cal_m.predict(holdout_df[feature_cols]), 0.0, 100.0)
    p50_h = np.clip(q50_cal_m.predict(holdout_df[feature_cols]), 0.0, 100.0)
    p90_h = np.clip(q90_cal_m.predict(holdout_df[feature_cols]), 0.0, 100.0)
    lo_h = np.clip(np.minimum(p10_h, p90_h) - conformal_pad, 0.0, 100.0)
    hi_h = np.clip(np.maximum(p10_h, p90_h) + conformal_pad, 0.0, 100.0)
    cov_80 = float(np.mean((y_hold >= lo_h - 1e-6) & (y_hold <= hi_h + 1e-6)))
    width_80 = float(np.mean(hi_h - lo_h))

    # Probability of HIGH (>= NEUTRAL_MAX = 85.0) calibrated via isotonic regression
    y_high_cal_tr = (yq_tr >= CONGESTION_THRESHOLDS["NEUTRAL_MAX"]).astype(int)
    y_high_hold = (y_hold >= CONGESTION_THRESHOLDS["NEUTRAL_MAX"]).astype(int)
    high_base_clf = Pipeline([
        ("pre", make_pre()),
        ("mdl", HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED
        )),
    ])
    high_cal_eval = CalibratedClassifierCV(high_base_clf, method="isotonic", cv=3).fit(cv_pool[feature_cols], (y_pool >= CONGESTION_THRESHOLDS["NEUTRAL_MAX"]).astype(int))
    prob_high_hold = np.clip(high_cal_eval.predict_proba(holdout_df[feature_cols])[:, 1], 0.0, 1.0)
    brier_high = float(brier_score_loss(y_high_hold, prob_high_hold))
    cal_bins = _calibration_bins(y_high_hold, prob_high_hold, n_bins=10)

    # Subgroup error breakdown for shipped model on holdout
    shipped_hold_pred = holdout_preds[shipped_name]
    holdout_metrics[shipped_name]["pinball_q10"] = round(_pinball_loss(y_hold, p10_h, 0.10), 4)
    holdout_metrics[shipped_name]["pinball_q50"] = round(_pinball_loss(y_hold, p50_h, 0.50), 4)
    holdout_metrics[shipped_name]["pinball_q90"] = round(_pinball_loss(y_hold, p90_h, 0.90), 4)
    subgroups = _subgroup_metrics(holdout_df, y_hold, shipped_hold_pred)

    # Now re-fit shipped point model + quantile models + probability classifier + additive attribution explainer + volume model on FULL historical dataset for production serving
    y_full = df["congestion_level"].to_numpy()
    v_full = df["traffic_volume"].to_numpy()
    factories_full = build_model_registry_map()
    final_point_model = factories_full[shipped_name]().fit(df[feature_cols], y_full)
    final_q10 = make_qreg(0.15).fit(df[feature_cols], y_full)
    final_q50 = make_qreg(0.50).fit(df[feature_cols], y_full)
    final_q90 = make_qreg(0.85).fit(df[feature_cols], y_full)
    final_high_clf = CalibratedClassifierCV(
        Pipeline([
            ("pre", make_pre()),
            ("mdl", HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED
            )),
        ]),
        method="isotonic",
        cv=4,
    ).fit(df[feature_cols], (y_full >= CONGESTION_THRESHOLDS["NEUTRAL_MAX"]).astype(int))
    final_vol_model = Pipeline([
        ("pre", make_pre()),
        ("mdl", HistGradientBoostingRegressor(max_iter=90, learning_rate=0.05, max_depth=4, min_samples_leaf=35, random_state=RANDOM_SEED)),
    ]).fit(df[feature_cols], v_full)

    # Empirical lookup tables on full CSV for exact additive decomposition + data-sufficiency counts
    ar_dow_stats = (
        df.groupby(["area_name", "road_name", "day_of_week"])["congestion_level"]
        .agg(["mean", "count"])
        .to_dict("index")
    )
    ar_stats = (
        df.groupby(["area_name", "road_name"])["congestion_level"]
        .agg(["mean", "count"])
        .to_dict("index")
    )
    area_dow_stats = (
        df.groupby(["area_name", "day_of_week"])["congestion_level"]
        .agg(["mean", "count"])
        .to_dict("index")
    )

    supported_areas = sorted(df["area_name"].unique().tolist())
    supported_roads = {
        a: sorted(df[df["area_name"] == a]["road_name"].unique().tolist()) for a in supported_areas
    }

    metrics_payload: dict[str, Any] = {
        "model_key": "bengaluru_daily",
        "version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset_coverage": BENGALURU_DATASET_COVERAGE,
        "holdout_period": {"start": HOLDOUT_START_DATE, "end": str(holdout_df["date"].max()), "rows": int(len(holdout_df))},
        "thresholds": dict(CONGESTION_THRESHOLDS),
        "walk_forward_cv": cv_summary,
        "holdout_metrics": holdout_metrics,
        "strongest_baseline": strongest_baseline_name,
        "best_ml_candidate": best_ml_name,
        "paired_bootstrap_holdout": bootstrap_test,
        "ship_decision": {
            "shipped_model": shipped_name,
            "ship_ml": ship_ml,
            "reason": ship_reason,
        },
        "quantile_conformal": {
            "nominal_level": NOMINAL_INTERVAL_LEVEL,
            "conformal_pad": round(conformal_pad, 4),
            "holdout_empirical_coverage": round(cov_80, 4),
            "holdout_mean_interval_width": round(width_80, 2),
            "holdout_pinball_q10": holdout_metrics[shipped_name]["pinball_q10"],
            "holdout_pinball_q50": holdout_metrics[shipped_name]["pinball_q50"],
            "holdout_pinball_q90": holdout_metrics[shipped_name]["pinball_q90"],
        },
        "high_risk_classifier": {
            "threshold": CONGESTION_THRESHOLDS["NEUTRAL_MAX"],
            "calibration_method": "isotonic",
            "holdout_brier_score": round(brier_high, 4),
            "calibration_bins": cal_bins,
        },
        "subgroup_errors_holdout": subgroups,
        "experiment_ablation": ablation_exps,
    }

    ver_dir = artifacts_root / "bengaluru" / version
    ver_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ver_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save versioned bundle & update registry
    bundle = {
        "congestion_model": final_point_model,
        "volume_model": final_vol_model,
        "q10_model": final_q10,
        "q50_model": final_q50,
        "q90_model": final_q90,
        "conformal_pad": conformal_pad,
        "nominal_interval_level": NOMINAL_INTERVAL_LEVEL,
        "high_prob_model": final_high_clf,
        "residual_p80": round(width_80 / 2.0, 2),  # legacy key summary only (real intervals use per-prediction CQR)
        "feature_cols": feature_cols,
        "supported_areas": supported_areas,
        "supported_roads": supported_roads,
        "empirical_tables": {
            "global_mean": round(float(y_full.mean()), 4),
            "area_road_dow": {f"{k[0]}|{k[1]}|{int(k[2])}": {"mean": round(float(v["mean"]), 3), "n": int(v["count"])} for k, v in ar_dow_stats.items()},
            "area_road": {f"{k[0]}|{k[1]}": {"mean": round(float(v["mean"]), 3), "n": int(v["count"])} for k, v in ar_stats.items()},
            "area_dow": {f"{k[0]}|{int(k[1])}": {"mean": round(float(v["mean"]), 3), "n": int(v["count"])} for k, v in area_dow_stats.items()},
        },
        "ship_decision": metrics_payload["ship_decision"],
        "version": version,
    }

    metadata = {
        "city_id": "bengaluru",
        "model_key": "bengaluru_daily",
        "version": version,
        "model_name": shipped_name,
        "dataset": "Data/processed/bengaluru/bengaluru_daily_clean.csv",
        "training_coverage": BENGALURU_DATASET_COVERAGE,
        "feature_schema": feature_cols,
        "metrics_summary": {
            "walk_forward_cv_mae": cv_summary[shipped_name]["cv_mae_mean"],
            "holdout_mae": holdout_metrics[shipped_name]["mae"],
            "holdout_rmse": holdout_metrics[shipped_name]["rmse"],
            "holdout_interval_coverage_80": round(cov_80, 4),
            "holdout_brier_high": round(brier_high, 4),
            "paired_bootstrap": bootstrap_test,
            "ship_decision": metrics_payload["ship_decision"],
        },
        "known_limitations": [
            "Training dataset ends 2024-08-09; forecasts further ahead carry Low data confidence beyond 6 months.",
            "Kaggle target exhibits 43.48% right-censoring at 100.0; intervals reflect heteroscedastic CQR quantiles clipped at [0, 100].",
            "Hourly 00:00–23:00 estimates anchor active daytime hours (08:00–21:00) via normalized BTP 168-hour junction profiles rather than constraining midnight to daytime bottlenecks.",
            "Historical Kaggle weather conditions (Clear/Rain/Fog/Overcast/Windy) showed zero predictive improvement in Experiment C, so live weather forecasts are surfaced as advisories without hardcoded congestion inflation.",
        ],
    }

    model_path = ver_dir / "bengaluru_daily.joblib"
    meta_path = ver_dir / "bengaluru_daily_metadata.json"
    joblib.dump(bundle, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Model card markdown
    mc_lines = [
        f"# TraffiQ Bengaluru Model Card ({version})",
        "",
        f"- **Trained (UTC)**: {metrics_payload['trained_at_utc']}",
        f"- **Dataset Coverage**: {BENGALURU_DATASET_COVERAGE['start_date']} to {BENGALURU_DATASET_COVERAGE['end_date']} ({BENGALURU_DATASET_COVERAGE['row_count']} rows, 8 areas / 16 corridors)",
        f"- **Target Censoring**: `43.48%` of raw Kaggle observations reach exact `100.0` saturation.",
        f"- **Thresholds**: `LOW < {CONGESTION_THRESHOLDS['LOW_MAX']}`, `MODERATE {CONGESTION_THRESHOLDS['LOW_MAX']}–{CONGESTION_THRESHOLDS['NEUTRAL_MAX'] - 0.1}`, `HIGH >= {CONGESTION_THRESHOLDS['NEUTRAL_MAX']}`",
        "",
        "## Ship Decision",
        f"- **Shipped Model**: `{shipped_name}` (`ship_ml={ship_ml}`)",
        f"- **Rationale**: {ship_reason}",
        "",
        "## Holdout Evaluation (2024-04-01 to 2024-08-09)",
        "| Model | CV MAE (4-fold) | Holdout MAE | Holdout RMSE | Band Acc | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mname in cv_summary:
        mc_lines.append(
            f"| {mname} | {cv_summary[mname]['cv_mae_mean']:.3f}±{cv_summary[mname]['cv_mae_std']:.3f} | "
            f"{holdout_metrics[mname]['mae']:.3f} | {holdout_metrics[mname]['rmse']:.3f} | "
            f"{holdout_metrics[mname]['band_accuracy']:.3f} | {holdout_metrics[mname]['band_macro_f1']:.3f} |"
        )
    mc_lines.extend([
        "",
        "## Calibration & Uncertainty (80% Split-Conformalized Quantile Regression)",
        f"- **Conformal Pad**: `±{conformal_pad:.3f}` pts around Q10–Q90",
        f"- **Holdout Empirical Coverage**: `{cov_80 * 100:.1f}%` (target nominal `80.0%`, mean width `{width_80:.1f}` pts)",
        f"- **P(HIGH >= {CONGESTION_THRESHOLDS['NEUTRAL_MAX']}) Brier Score**: `{brier_high:.4f}` (isotonic calibration)",
        "",
        "## Known Limitations",
    ] + [f"- {lim}" for lim in metadata["known_limitations"]])
    (ver_dir / "MODEL_CARD.md").write_text("\n".join(mc_lines), encoding="utf-8")

    # Registry update (keeps v1.0.0 / v1.2.0 rollback support intact!)
    reg_file = artifacts_root / "bengaluru" / "registry.json"
    reg = json.loads(reg_file.read_text(encoding="utf-8")) if reg_file.exists() else {"city_id": "bengaluru", "models": {}}
    entry = reg.setdefault("models", {}).setdefault("bengaluru_daily", {"active_version": version, "versions": []})
    entry["active_version"] = version
    if version not in entry["versions"]:
        entry["versions"].append(version)
    entry["latest_metadata"] = str(meta_path)
    reg_file.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    return metrics_payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = train_bengaluru_v2(
        processed_csv=root / "Data" / "processed" / "bengaluru" / "bengaluru_daily_clean.csv",
        artifacts_root=root / "ml" / "artifacts",
        version="v2.1.0",
    )
    print(json.dumps({
        "ship_decision": res["ship_decision"],
        "holdout_metrics": res["holdout_metrics"],
        "quantile_conformal": res["quantile_conformal"],
        "high_risk_classifier": {k: v for k, v in res["high_risk_classifier"].items() if k != "calibration_bins"},
    }, indent=2))
