"""Shared constants: column names, physical limits, governorate spellings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TRAIN_CSV = DATA_DIR / "iraq_dust_train.csv"
TEST_CSV = DATA_DIR / "iraq_dust_test.csv"
MODEL_PATH = MODEL_DIR / "dust_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
SUBMISSION_PATH = ROOT / "submission_track1.csv"   # name required by the track guide (PDF)
PREDICTIONS_PATH = ROOT / "predictions.csv"        # name mentioned on the hackathon website

ID_COL = "Record_ID"
DATE_COL = "Date"
GOV_COL = "Governorate"
TARGET = "Dust_Storm"
PM10 = "PM10_ug_m3"

WEATHER_COLS = ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "Pressure_hPa", "NDVI_Index"]
NUMERIC_COLS = WEATHER_COLS + [PM10]

# Physically plausible range of each measurement. A value outside its range is a
# sensor / data-entry error: it is replaced by NaN and imputed later.
VALID_RANGES = {
    "Temperature_C": (-10.0, 60.0),    # Iraq's record high is about 54 °C
    "Humidity_Pct": (0.0, 100.0),      # a percentage
    "Wind_Speed_kmh": (0.0, 150.0),    # 480-620 km/h is beyond any hurricane
    "Pressure_hPa": (900.0, 1100.0),
    "NDVI_Index": (0.0, 1.0),          # range given in the track guide
    PM10: (0.0, 5000.0),
}

GOVERNORATES = ["Anbar", "Baghdad", "Basra", "Dhi Qar", "Nineveh"]

# Every spelling seen in the data (after lower-casing and collapsing separators),
# plus common Arabic variants, mapped to one canonical English name.
GOVERNORATE_ALIASES = {
    "anbar": "Anbar", "al anbar": "Anbar", "الأنبار": "Anbar", "الانبار": "Anbar", "انبار": "Anbar",
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "basra": "Basra", "basrah": "Basra", "البصرة": "Basra", "البصره": "Basra", "بصرة": "Basra",
    "dhi qar": "Dhi Qar", "thi qar": "Dhi Qar", "ذي قار": "Dhi Qar", "ذى قار": "Dhi Qar",
    "nineveh": "Nineveh", "ninawa": "Nineveh", "نينوى": "Nineveh", "نينوي": "Nineveh",
}

RANDOM_STATE = 42
