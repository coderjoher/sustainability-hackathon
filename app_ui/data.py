"""Cached access to the model, its metrics and the datasets."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dustcore import config as C
from dustcore.cleaning import clean
from dustcore.features import add_features
from dustcore.predict import load_bundle, predict

# Label, unit, slider min, slider max, step - for every model input.
INPUTS = {
    "Temperature_C": ("Temperature", "°C", 0.0, 60.0, 0.5),
    "Humidity_Pct": ("Humidity", "%", 0.0, 100.0, 1.0),
    "Wind_Speed_kmh": ("Wind speed", "km/h", 0.0, 80.0, 0.5),
    "Pressure_hPa": ("Pressure", "hPa", 980.0, 1030.0, 0.5),
    "NDVI_Index": ("Vegetation (NDVI)", "", 0.0, 1.0, 0.01),
    "PM10_ug_m3": ("PM10 dust", "µg/m³", 0.0, 1200.0, 5.0),
}
GOVERNORATES = C.GOVERNORATES
# Capital city coordinates, for maps.
GOV_COORDS = {"Anbar": (33.42, 43.30), "Baghdad": (33.31, 44.37), "Basra": (30.51, 47.78),
              "Dhi Qar": (31.04, 46.26), "Nineveh": (36.34, 43.13)}


@st.cache_resource
def bundle() -> dict:
    """{'model': fitted HybridDustClassifier, 'metrics': dict from reports/metrics.json}."""
    return load_bundle()


def metrics() -> dict:
    return bundle()["metrics"]


@st.cache_data
def train_raw() -> pd.DataFrame:
    return pd.read_csv(C.TRAIN_CSV)


@st.cache_data
def train_clean() -> pd.DataFrame:
    """Cleaned training data with engineered features and Month (500 rows, has Dust_Storm)."""
    cleaned, _ = clean(train_raw(), drop_duplicates=True)
    return add_features(cleaned)


@st.cache_data
def test_raw() -> pd.DataFrame:
    return pd.read_csv(C.TEST_CSV)


def run_predict(records) -> pd.DataFrame:
    """Raw rows (DataFrame / list of dicts / dict) -> Dust_Storm, Probability, Risk_Level, Model_Used."""
    return predict(records, bundle=bundle())
