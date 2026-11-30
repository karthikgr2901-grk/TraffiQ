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
