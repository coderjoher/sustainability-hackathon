"""Model definition, model selection and evaluation.

The classifier has two branches:

* primary  - used when PM10 is measured. Inputs: weather + NDVI + PM10 + governorate.
* fallback - used when PM10 is missing. Inputs: weather + NDVI + governorate only.

PM10 separates the two classes almost perfectly, so filling a missing PM10 with
the median (a "storm-like" value) would mislabel calm days. Routing those rows to
a model that never relied on PM10 is safer, and the same fallback model lets the
dashboard forecast from weather alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from . import config as C
from .features import ENGINEERED_COLS, make_preprocessor

# Feature sets tried for each branch (governorate is always added, one-hot encoded).
FEATURE_SETS = {
    "primary": {
        "base": C.WEATHER_COLS + [C.PM10],
        "base+engineered": C.WEATHER_COLS + [C.PM10] + ENGINEERED_COLS,
    },
    "fallback": {
        "base": C.WEATHER_COLS,
        "base+engineered": C.WEATHER_COLS + ENGINEERED_COLS,
        "base+engineered+month": C.WEATHER_COLS + ENGINEERED_COLS + ["Month"],
    },
}


def candidate_estimators() -> dict:
    """Algorithms compared, ordered from simplest to most complex (ties go to the simpler)."""
    rs = C.RANDOM_STATE
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=rs),
    }
    try:   # XGBoost is only needed for the comparison, not to run the selected model
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, random_state=rs)
    except ImportError:
        pass
    return models


def make_pipeline_for(estimator, numeric_cols: list[str]) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(numeric_cols)), ("clf", clone(estimator))])


class HybridDustClassifier(ClassifierMixin, BaseEstimator):
    """Routes each row to the primary (PM10 known) or fallback (PM10 missing) pipeline."""

    def __init__(self, primary=None, fallback=None):
        self.primary = primary
        self.fallback = fallback

    @staticmethod
    def uses_fallback(X: pd.DataFrame) -> np.ndarray:
        return X[C.PM10].isna().to_numpy()

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        has_pm10 = ~self.uses_fallback(X)
        self.primary_ = clone(self.primary).fit(X[has_pm10], y[has_pm10])
        self.fallback_ = clone(self.fallback).fit(X, y)   # every row, PM10 column unused
        self.classes_ = self.fallback_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = np.zeros((len(X), 2))
        fb = self.uses_fallback(X)
        if (~fb).any():
            proba[~fb] = self.primary_.predict_proba(X[~fb])
        if fb.any():
            proba[fb] = self.fallback_.predict_proba(X[fb])
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def score(y_true, y_pred, y_proba=None) -> dict:
    """Accuracy, F1 and friends for one set of predictions."""
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_proba is not None and len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out


def cross_validate_model(model, X, y, n_splits=5, n_repeats=3) -> dict:
    """Repeated stratified k-fold. Preprocessing is refitted inside every fold."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=C.RANDOM_STATE)
    res = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"])
    return {m: {"mean": float(res[f"test_{m}"].mean()), "std": float(res[f"test_{m}"].std())}
            for m in ["accuracy", "f1", "roc_auc"]}


def compare_candidates(X: pd.DataFrame, y, branch: str) -> pd.DataFrame:
    """Cross-validate every algorithm x feature set for one branch.

    The primary branch is scored on rows where PM10 is known (the rows it will
    serve); the fallback branch on all rows, with PM10 withheld from it.
    """
    if branch == "primary":
        keep = X[C.PM10].notna().to_numpy()
        X, y = X[keep], np.asarray(y)[keep]
    rows = []
    for order, (model_name, est) in enumerate(candidate_estimators().items()):
        for fs_order, (fs_name, cols) in enumerate(FEATURE_SETS[branch].items()):
            cv = cross_validate_model(make_pipeline_for(est, cols), X, y)
            rows.append({"branch": branch, "model": model_name, "features": fs_name,
                         "cv_accuracy": cv["accuracy"]["mean"], "cv_f1": cv["f1"]["mean"],
                         "cv_f1_std": cv["f1"]["std"], "cv_roc_auc": cv["roc_auc"]["mean"],
                         "_order": fs_order * 10 + order})
    return pd.DataFrame(rows)


def pick_best(table: pd.DataFrame) -> pd.Series:
    """Highest CV F1 (3 decimals); ties go to the smaller feature set, then the simpler model."""
    ranked = table.assign(_f1=table["cv_f1"].round(3)).sort_values(["_f1", "_order"], ascending=[False, True])
    return ranked.iloc[0]


def build_hybrid(primary_choice: pd.Series, fallback_choice: pd.Series) -> HybridDustClassifier:
    est = candidate_estimators()
    return HybridDustClassifier(
        primary=make_pipeline_for(est[primary_choice["model"]],
                                  FEATURE_SETS["primary"][primary_choice["features"]]),
        fallback=make_pipeline_for(est[fallback_choice["model"]],
                                   FEATURE_SETS["fallback"][fallback_choice["features"]]),
    )
