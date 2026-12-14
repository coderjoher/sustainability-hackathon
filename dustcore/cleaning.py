"""Data cleaning: duplicates, governorate names, impossible values.

Missing values are *not* filled here. Imputation is learned inside the model
pipeline from the training fold only, so validation rows never influence it.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C


def normalize_governorate(name) -> str:
    """'  BASRA ', 'Dhi_Qar', 'البصرة' -> 'Basra', 'Dhi Qar', 'Basra'."""
    if pd.isna(name):
        return "Unknown"
    key = re.sub(r"[\s_\-]+", " ", str(name)).strip().lower()
    return C.GOVERNORATE_ALIASES.get(key, "Unknown")


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy of ``df`` and a report of what was changed.

    ``drop_duplicates`` is for training data. Keep it False for the test file
    and for live predictions, where every input row must produce an output row.
    """
    out = df.copy()
    report: dict = {"rows_in": int(len(out))}

    # 1. Duplicated records (the same station-day exported twice).
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates().drop_duplicates(subset=C.ID_COL).reset_index(drop=True)
        report["duplicates_removed"] = int(before - len(out))

    # 2. One spelling per governorate.
    raw = out[C.GOV_COL]
    out[C.GOV_COL] = raw.map(normalize_governorate)
    report["governorate_spellings_before"] = int(raw.nunique())
    report["governorate_spellings_after"] = int(out[C.GOV_COL].nunique())
    report["governorate_values_fixed"] = int((raw != out[C.GOV_COL]).sum())
    report["governorate_unknown"] = int((out[C.GOV_COL] == "Unknown").sum())

    # 3. Numeric columns: force numeric type, then blank out impossible values.
    report["missing_before"] = {}
    report["outliers_set_to_nan"] = {}
    for col in C.NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        report["missing_before"][col] = int(out[col].isna().sum())
        low, high = C.VALID_RANGES[col]
        bad = (out[col] < low) | (out[col] > high)
        report["outliers_set_to_nan"][col] = int(bad.sum())
        out.loc[bad, col] = np.nan
    report["missing_after_outlier_removal"] = {c: int(out[c].isna().sum()) for c in C.NUMERIC_COLS}

    # 4. Dates as real dates (kept for analysis and the dashboard).
    if C.DATE_COL in out.columns:
        out[C.DATE_COL] = pd.to_datetime(out[C.DATE_COL], errors="coerce")

    report["rows_out"] = int(len(out))
    return out, report
