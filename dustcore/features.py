"""Feature engineering and the encoding / scaling step."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

ENGINEERED_COLS = ["Dust_Lift_Index", "Aridity_Index"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated features. Row-wise only, so no leakage is possible.

    Dust_Lift_Index: strong wind over bare soil lifts dust -> wind * (1 - NDVI).
    Aridity_Index:   hot and dry air                      -> temperature - humidity.
    Month:           calendar month, for seasonality analysis.
    """
    out = df.copy()
    out["Dust_Lift_Index"] = out["Wind_Speed_kmh"] * (1.0 - out["NDVI_Index"])
    out["Aridity_Index"] = out["Temperature_C"] - out["Humidity_Pct"]
    if C.DATE_COL in out.columns:
        out["Month"] = pd.to_datetime(out[C.DATE_COL], errors="coerce").dt.month
    return out


def make_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    """Median imputation + StandardScaler for numbers, One-Hot for the governorate.

    The transformer is fitted inside a Pipeline, i.e. on training rows only.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("gov", OneHotEncoder(categories=[C.GOVERNORATES], handle_unknown="ignore"), [C.GOV_COL]),
    ])
