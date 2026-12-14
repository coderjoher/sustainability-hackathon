"""Inference API. This is what the submission script and the UI call."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from . import config as C
from .cleaning import clean
from .features import add_features


@lru_cache(maxsize=1)
def load_bundle(path: str | None = None) -> dict:
    """Load the trained model and its metadata (cached). Refit it if the file cannot be read."""
    try:
        return joblib.load(path or C.MODEL_PATH)
    except Exception:
        from .pipeline import refit_from_metrics
        return refit_from_metrics()


def risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "High"
    if probability >= 0.40:
        return "Moderate"
    return "Low"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> model-ready rows (same cleaning and features as training, no rows dropped)."""
    df = df.copy()
    for col in [C.GOV_COL] + C.NUMERIC_COLS:
        if col not in df.columns:
            df[col] = None
    cleaned, _ = clean(df, drop_duplicates=False)
    return add_features(cleaned)


def predict(records: pd.DataFrame | list[dict] | dict, bundle: dict | None = None) -> pd.DataFrame:
    """Predict dust storms for raw records.

    Accepts a DataFrame, a list of dicts or one dict with any of the dataset
    columns. Missing or impossible values are handled; without PM10 the
    weather-only model is used.

    Returns one row per input with: Dust_Storm (0/1), Probability, Risk_Level,
    Model_Used ('primary' | 'fallback').
    """
    if isinstance(records, dict):
        records = [records]
    raw = pd.DataFrame(records)
    bundle = bundle or load_bundle()
    model = bundle["model"]

    X = prepare(raw)
    proba = model.predict_proba(X)[:, 1]
    out = pd.DataFrame({
        C.TARGET: (proba >= 0.5).astype(int),
        "Probability": proba.round(4),
        "Risk_Level": [risk_level(p) for p in proba],
        "Model_Used": ["fallback" if fb else "primary" for fb in model.uses_fallback(X)],
    }, index=raw.index)
    if C.ID_COL in raw.columns:
        out.insert(0, C.ID_COL, raw[C.ID_COL])
    return out
