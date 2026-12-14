import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dustcore import config as C  # noqa: E402
from dustcore import clean, normalize_governorate, predict  # noqa: E402


@pytest.mark.parametrize("raw,expected", [
    ("Basra ", "Basra"), ("BASRA", "Basra"), ("البصرة", "Basra"),
    ("Dhi_Qar", "Dhi Qar"), ("dhi qar", "Dhi Qar"), ("ذي قار", "Dhi Qar"),
    ("نينوى", "Nineveh"), ("الأنبار", "Anbar"), ("بغداد", "Baghdad"),
    ("Atlantis", "Unknown"), (None, "Unknown"),
])
def test_normalize_governorate(raw, expected):
    assert normalize_governorate(raw) == expected


def test_clean_training_file():
    raw = pd.read_csv(C.TRAIN_CSV)
    df, report = clean(raw)
    assert report["duplicates_removed"] == 12
    assert df[C.ID_COL].is_unique
    assert set(df[C.GOV_COL]) == set(C.GOVERNORATES)
    for col, (low, high) in C.VALID_RANGES.items():
        assert df[col].dropna().between(low, high).all()
    # the label is never touched by cleaning
    assert df[C.TARGET].isin([0, 1]).all()


def test_clean_keeps_every_test_row():
    raw = pd.read_csv(C.TEST_CSV)
    df, _ = clean(raw, drop_duplicates=False)
    assert len(df) == len(raw)
    assert list(df[C.ID_COL]) == list(raw[C.ID_COL])


def test_impossible_values_become_nan():
    row = {C.ID_COL: "X", C.GOV_COL: "Basra", "Temperature_C": 210, "Humidity_Pct": -10,
           "Wind_Speed_kmh": 620, "Pressure_hPa": 1005, "NDVI_Index": 0.2, C.PM10: 100}
    df, report = clean(pd.DataFrame([row]), drop_duplicates=False)
    assert df.loc[0, ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh"]].isna().all()
    assert df.loc[0, "Pressure_hPa"] == 1005
    assert sum(report["outliers_set_to_nan"].values()) == 3


def test_submission_file_format():
    sub = pd.read_csv(C.SUBMISSION_PATH)
    test = pd.read_csv(C.TEST_CSV)
    assert list(sub.columns) == [C.ID_COL, C.TARGET]
    assert list(sub[C.ID_COL]) == list(test[C.ID_COL])
    assert sub[C.TARGET].isin([0, 1]).all() and sub[C.TARGET].notna().all()
    assert sub.equals(pd.read_csv(C.PREDICTIONS_PATH))


def test_predict_ignores_pm10():
    base = {C.GOV_COL: "Anbar", "Temperature_C": 40, "Humidity_Pct": 15,
            "Wind_Speed_kmh": 35, "Pressure_hPa": 1004, "NDVI_Index": 0.08}
    out = predict([{**base, C.PM10: 900}, {**base, C.PM10: 80}, base])
    assert out["Probability"].nunique() == 1
    assert out["Probability"].between(0, 1).all()
    calm = predict({C.GOV_COL: "Nineveh", "Temperature_C": 25, "Humidity_Pct": 45,
                    "Wind_Speed_kmh": 8, "Pressure_hPa": 1012, "NDVI_Index": 0.45})
    assert out.loc[0, C.TARGET] == 1 and calm.loc[0, C.TARGET] == 0


def test_predict_handles_sparse_and_dirty_input():
    out = predict({C.GOV_COL: "somewhere", "Temperature_C": 999})
    assert len(out) == 1 and not np.isnan(out.loc[0, "Probability"])
