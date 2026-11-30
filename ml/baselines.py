"""Baseline estimators stored in a dedicated importable module for safe joblib serialization."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class GlobalMeanRegressor(BaseEstimator, RegressorMixin):
    """Global mean baseline regressor."""

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.global_mean_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.global_mean_, dtype=float)


class GroupMeanRegressor(BaseEstimator, RegressorMixin):
    """Simple baseline regressor predicting the historical mean per group key."""

    def __init__(self, group_cols: list[str]):
        self.group_cols = group_cols

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = X[self.group_cols].copy()
        df["_y"] = np.asarray(y, dtype=float)
        self.global_mean_ = float(df["_y"].mean())
        self.group_means_ = df.groupby(self.group_cols)["_y"].mean().to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(self.group_cols) == 1:
            keys = X[self.group_cols[0]].tolist()
        else:
            keys = list(zip(*(X[c].tolist() for c in self.group_cols)))
        return np.array([self.group_means_.get(k, self.global_mean_) for k in keys], dtype=float)


from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline


class HierarchicalGroupBaseline(BaseEstimator, RegressorMixin):
    """Empirical hierarchical shrinkage baseline backing off through group levels."""

    def __init__(self, smoothing: float = 8.0):
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        df = X.copy()
        df["_y"] = np.asarray(y, dtype=float)
        self.global_mean_ = float(df["_y"].mean())
        self.l1_ = df.groupby(["area_name", "road_name"])["_y"].agg(["mean", "count"]).to_dict("index")
        self.l2_ = df.groupby(["area_name", "road_name", "day_of_week"])["_y"].agg(["mean", "count"]).to_dict("index")
        self.l3_ = (
            df.groupby(["area_name", "road_name", "day_of_week", "month"])["_y"]
            .agg(["mean", "count"])
            .to_dict("index")
        )
        return self

    def _lookup_one(self, area: str, road: str, dow: int, month: int) -> float:
        s = self.smoothing
        l1_info = self.l1_.get((area, road))
        prior1 = float(l1_info["mean"]) if l1_info else self.global_mean_
        l2_info = self.l2_.get((area, road, dow))
        if l2_info:
            n2 = float(l2_info["count"])
            prior2 = (n2 * float(l2_info["mean"]) + s * prior1) / (n2 + s)
        else:
            prior2 = prior1
        l3_info = self.l3_.get((area, road, dow, month))
        if l3_info:
            n3 = float(l3_info["count"])
            return (n3 * float(l3_info["mean"]) + s * prior2) / (n3 + s)
        return prior2

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [
            self._lookup_one(str(a), str(r), int(d), int(m))
            for a, r, d, m in zip(X["area_name"], X["road_name"], X["day_of_week"], X["month"])
        ]
        return np.clip(np.asarray(preds, dtype=float), 0.0, 100.0)


class TwoPartCensoredRegressor(BaseEstimator, RegressorMixin):
    """Models P(saturated >= 99.5) via calibrated classifier + unsaturated conditional mean E[Y | Y < 99.5]."""

    def __init__(self, preprocessor_fn, max_iter: int = 100, learning_rate: float = 0.05, min_samples_leaf: int = 35, seed: int = 42):
        self.preprocessor_fn = preprocessor_fn
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y_arr = np.asarray(y, dtype=float)
        is_sat = (y_arr >= 99.5).astype(int)
        base_clf = Pipeline([
            ("pre", self.preprocessor_fn()),
            ("mdl", HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_depth=4,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.seed,
            )),
        ])
        self.sat_clf_ = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
        self.sat_clf_.fit(X, is_sat)

        mask_unsat = y_arr < 99.5
        X_u = X.loc[mask_unsat] if hasattr(X, "loc") else X[mask_unsat]
        y_u = y_arr[mask_unsat]
        self.unsat_reg_ = Pipeline([
            ("pre", self.preprocessor_fn()),
            ("mdl", HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_depth=4,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.seed,
            )),
        ])
        self.unsat_reg_.fit(X_u, y_u)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_sat = np.clip(self.sat_clf_.predict_proba(X)[:, 1], 0.0, 1.0)
        e_unsat = np.clip(self.unsat_reg_.predict(X), 0.0, 99.5)
        return np.clip(p_sat * 100.0 + (1.0 - p_sat) * e_unsat, 0.0, 100.0)
