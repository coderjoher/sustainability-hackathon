"""End-to-end training run: clean -> features -> select -> evaluate -> refit -> submit."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from . import config as C
from .cleaning import clean
from .features import add_features
from .modeling import (build_hybrid, compare_candidates, cross_validate_model,
                       pick_best, score)
from .predict import predict


def load_training_data() -> tuple[pd.DataFrame, pd.Series, dict]:
    raw = pd.read_csv(C.TRAIN_CSV)
    cleaned, report = clean(raw, drop_duplicates=True)
    X = add_features(cleaned)
    return X, X[C.TARGET].astype(int), report


def split(X, y, test_size=0.2):
    """Stratified hold-out. Duplicates are already removed, so no record sits on both sides."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=C.RANDOM_STATE)


def evaluate_holdout(model, X_val, y_val) -> dict:
    """Hold-out metrics: overall, per branch, and with PM10 hidden from every row."""
    proba = model.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fb = model.uses_fallback(X_val)
    y = np.asarray(y_val)
    hidden = X_val.assign(**{C.PM10: np.nan})
    hidden_proba = model.predict_proba(hidden)[:, 1]
    return {
        "overall": score(y, pred, proba),
        "pm10_measured_rows": score(y[~fb], pred[~fb]),
        "pm10_missing_rows": score(y[fb], pred[fb]),
        "weather_only_all_rows": score(y, (hidden_proba >= 0.5).astype(int), hidden_proba),
    }


def weather_importance(model, X_val, y_val) -> dict:
    """Permutation importance of the weather-only model (drop in F1 when a column is shuffled)."""
    cols = C.WEATHER_COLS + [C.GOV_COL]
    def f1_weather_only(est, X, y):
        return score(y, est.predict(X.assign(**{C.PM10: np.nan})))["f1"]
    res = permutation_importance(model, X_val, y_val, scoring=f1_weather_only,
                                 n_repeats=30, random_state=C.RANDOM_STATE)
    all_cols = list(X_val.columns)
    return {c: float(res.importances_mean[all_cols.index(c)]) for c in cols}


def reference_stats(X: pd.DataFrame) -> dict:
    """Numbers the dashboard needs: typical values and storm rate per governorate."""
    by_gov = X.groupby(C.GOV_COL)
    return {
        "storm_rate_overall": float(X[C.TARGET].mean()),
        "storm_rate_by_governorate": by_gov[C.TARGET].mean().round(4).to_dict(),
        "records_by_governorate": by_gov.size().to_dict(),
        "medians_by_governorate": by_gov[C.NUMERIC_COLS].median().round(3).to_dict(orient="index"),
        "observed_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in C.NUMERIC_COLS},
        "valid_ranges": {c: list(r) for c, r in C.VALID_RANGES.items()},
        "governorates": C.GOVERNORATES,
    }


def write_submission(bundle: dict) -> pd.DataFrame:
    """Predict the test file and write the two-column submission (plus a copy as predictions.csv)."""
    test = pd.read_csv(C.TEST_CSV)
    result = predict(test, bundle=bundle)
    submission = result[[C.ID_COL, C.TARGET]]
    assert len(submission) == len(test) and submission[C.ID_COL].is_unique
    submission.to_csv(C.SUBMISSION_PATH, index=False)
    submission.to_csv(C.PREDICTIONS_PATH, index=False)
    return result


def refit_from_metrics() -> dict:
    """Rebuild the final model from the choices saved in reports/metrics.json (about a second).

    Used when the saved model file is missing or was written by other library versions.
    """
    metrics = json.loads(C.METRICS_PATH.read_text())
    X, y, _ = load_training_data()
    sel = metrics["selected"]
    model = build_hybrid(pd.Series(sel["primary"]), pd.Series(sel["fallback"])).fit(X, y)
    return {"model": model, "metrics": metrics}


def run(verbose: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)

    X, y, cleaning_report = load_training_data()
    say(f"Clean training rows: {len(X)}  (storm rate {y.mean():.1%})")

    X_tr, X_val, y_tr, y_val = split(X, y)

    # Model selection uses the training part only; the hold-out stays untouched.
    tables = {b: compare_candidates(X_tr, y_tr, b) for b in ["primary", "fallback"]}
    best = {b: pick_best(t) for b, t in tables.items()}
    for b in tables:
        say(f"\n[{b}] 5-fold x3 CV on the training split")
        say(tables[b].drop(columns="_order").round(4).to_string(index=False))
        say(f"-> selected: {best[b]['model']} / {best[b]['features']}")

    model = build_hybrid(best["primary"], best["fallback"]).fit(X_tr, y_tr)
    holdout = evaluate_holdout(model, X_val, y_val)
    say("\nHold-out (20%):", json.dumps({k: {m: round(v, 4) for m, v in s.items() if isinstance(v, float)}
                                           for k, s in holdout.items()}, indent=1))
    importance = weather_importance(model, X_val, y_val)

    cv = cross_validate_model(build_hybrid(best["primary"], best["fallback"]), X, y, n_repeats=5)
    say("5-fold x5 CV, all training data:", {k: f"{v['mean']:.4f} ± {v['std']:.4f}" for k, v in cv.items()})

    # Final model: refit on every training row.
    final = build_hybrid(best["primary"], best["fallback"]).fit(X, y)
    selected = {b: {"model": best[b]["model"], "features": best[b]["features"],
                    "cv_f1": float(best[b]["cv_f1"]), "cv_accuracy": float(best[b]["cv_accuracy"])}
                for b in best}
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cleaning": cleaning_report,
        "selected": selected,
        "candidates": {b: t.drop(columns="_order").round(4).to_dict(orient="records") for b, t in tables.items()},
        "holdout": holdout,
        "cross_validation": cv,
        "weather_only_permutation_importance": importance,
        "reference": reference_stats(X),
    }
    bundle = {"model": final, "metrics": metrics}

    C.MODEL_DIR.mkdir(exist_ok=True)
    C.REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, C.MODEL_PATH)

    result = write_submission(bundle)
    metrics["test_predictions"] = {
        "rows": int(len(result)),
        "predicted_storms": int(result[C.TARGET].sum()),
        "rows_using_fallback": int((result["Model_Used"] == "fallback").sum()),
    }
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    say(f"\nTest predictions: {metrics['test_predictions']}")
    say(f"Saved: {C.MODEL_PATH.name}, {C.METRICS_PATH.name}, {C.SUBMISSION_PATH.name}, {C.PREDICTIONS_PATH.name}")
    return bundle
