# Iraq Dust Watch

**Track 1: Dust storm prediction and vegetation degradation in Iraq**
Data & AI Hackathon, Environment and Climate Sustainability (SDGs). Binary classification.

A machine learning model that predicts whether a dust storm occurs in an Iraqi governorate
from weather and environmental readings, with an interactive app to try it.

| | |
|---|---|
| Live app | _add the Streamlit link here after deploying (see [Deploy](#deploy-the-app))_ |
| Notebook | [`track1_dust_storm.ipynb`](track1_dust_storm.ipynb) |
| Predictions | [`submission_track1.csv`](submission_track1.csv) |
| Team | _team name and members_ |

## Results

| Evaluation | Rows | Accuracy | F1-Score |
|---|---|---|---|
| Hold-out validation (20 %, never used for training or model selection) | 100 | **1.000** | **1.000** |
| Cross-validation of the full model (5 folds × 5 repeats) | 500 | **0.997** ± 0.005 | **0.997** ± 0.004 |
| Stress test: PM10 hidden from every validation row (weather only) | 100 | 0.900 | 0.922 |

The first two rows describe the submitted model. The third row shows how well the
weather-only branch forecasts when no PM10 reading exists.

## The data

`data/iraq_dust_train.csv` (512 rows, with the `Dust_Storm` label) and
`data/iraq_dust_test.csv` (100 rows, no label). Columns: `Record_ID`, `Date`, `Governorate`,
`Temperature_C`, `Humidity_Pct`, `Wind_Speed_kmh`, `Pressure_hPa`, `NDVI_Index`, `PM10_ug_m3`.

## 1. Data cleaning

| Problem found | How many | What we did |
|---|---|---|
| Duplicated records | 12 rows | Removed, **before** splitting, so a record can never be in both training and validation |
| Governorate spellings (`BASRA`, `Basra `, `Dhi_Qar`, `بغداد` …) | 24 spellings | Mapped to 5 canonical names; 70 cells fixed |
| Impossible values (210 °C, −45 °C, humidity 250 % or −10 %, wind 620 km/h) | 20 in train, 6 in test | Replaced by missing, using physical limits per column. The row is kept because its other readings are valid, and test rows can never be dropped |
| Missing values | about 4 to 6 % per column | Filled with the **median**, computed inside the model pipeline from training rows only |

Extreme but possible values (for example 59.7 °C in Basra) are kept. The limits are in
[`dustcore/config.py`](dustcore/config.py) and the logic in [`dustcore/cleaning.py`](dustcore/cleaning.py).

## 2. Features, encoding and scaling

- `Governorate` → **One-Hot Encoding** (5 columns).
- Numeric columns → median imputation → **StandardScaler**.
- Both are one scikit-learn `ColumnTransformer` inside a `Pipeline`, refitted in every training fold.
- `Record_ID` is not a feature.
- Three engineered features were tested (`Dust_Lift_Index` = wind × (1 − NDVI), `Aridity_Index` = temperature − humidity, `Month`).
  They did not improve the cross-validated F1, so the final model uses the original measurements.

## 3. Model

**Key finding of the EDA:** in this dataset `PM10` separates the classes completely
(every calm record ≤ 289.8 µg/m³, every storm record ≥ 325.1 µg/m³). So the hard records are the
ones where PM10 is **missing**. Filling a missing PM10 with the median (about 490, a storm-like
value) would label almost all of them as storms.

The classifier therefore has two branches:

| Branch | Used when | Inputs | Algorithm (selected by CV) | CV F1 |
|---|---|---|---|---|
| Primary | PM10 is measured | weather + NDVI + PM10 + governorate | Random Forest | 1.000 |
| Fallback | PM10 is missing | weather + NDVI + governorate | Logistic Regression | 0.930 |

Four algorithms were compared for each branch (Logistic Regression, KNN, Random Forest, XGBoost)
with 5-fold cross-validation repeated 3 times on the training split:

| Algorithm | Primary branch F1 | Fallback branch F1 |
|---|---|---|
| Logistic Regression | 0.991 | **0.930** |
| KNN | 0.979 | 0.905 |
| Random Forest | **1.000** | 0.897 |
| XGBoost | 0.998 | 0.906 |

**Leakage controls:** duplicates removed before the split, stratified 80/20 split, model selection on
the training part only, hold-out used once, all preprocessing fitted inside the folds.

## 4. Predictions file

[`submission_track1.csv`](submission_track1.csv) has exactly two columns, `Record_ID` and `Dust_Storm`,
one row per test record (100 rows, 65 predicted storms). The track guide asks for this file name;
the hackathon website mentions `predictions.csv`, so an identical copy is provided under that name.

## The app

A Streamlit app with light and dark mode:

- **Forecast**: pick a governorate, set the readings, see the storm risk and the reasons.
- **Governorates**: compare the five governorates, seasonality, vegetation and dust.
- **Data quality**: what was wrong in the raw data and how it was cleaned.
- **Model**: scores, algorithm comparison, confusion matrices.
- **Batch predict**: upload a CSV and download predictions.

Run it locally:

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

### Deploy the app

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns this repository.
2. Choose **Create app**, select this repository and branch, and set the main file to `streamlit_app.py`.
3. In **Advanced settings** choose Python 3.13, then deploy.
4. Paste the app link into the table at the top of this file.

## Reproduce the results

```bash
pip install -r requirements-dev.txt
```

```bash
python scripts/train.py
```

```bash
python -m pytest -q
```

`scripts/train.py` cleans the data, compares the models, evaluates, refits on all training rows and
writes `submission_track1.csv`, `predictions.csv`, `models/dust_model.joblib` and `reports/metrics.json`.
All random seeds are fixed, so the numbers above are reproducible.

## Repository layout

```
track1_dust_storm.ipynb   Notebook: EDA, cleaning, features, modeling, submission (with outputs)
submission_track1.csv     Final predictions (Record_ID, Dust_Storm)
predictions.csv           Same file, name used on the hackathon website
streamlit_app.py          App entry point
app_ui/                   App pages, theme and components
dustcore/                 Core package shared by the notebook, the script and the app
  config.py               Column names, valid ranges, governorate spellings
  cleaning.py             Duplicates, names, impossible values
  features.py             Engineered features, encoding and scaling
  modeling.py             Two-branch classifier, model comparison, metrics
  pipeline.py             End-to-end training run
  predict.py              Prediction API for raw records
scripts/train.py          Train, evaluate and write the submission
tests/                    Unit tests for cleaning, prediction and the submission format
data/                     Training and test CSV files
models/, reports/         Saved model and metrics
```

## ملخص بالعربية

**المسار الأول: التنبؤ بموجات الغبار وتدهور الغطاء النباتي في العراق**

- **تنظيف البيانات:** حذف 12 سجلاً مكرراً، توحيد 24 صيغة لكتابة أسماء المحافظات إلى 5 أسماء، تحويل القيم غير المنطقية (مثل حرارة 210 درجة أو رطوبة سالبة) إلى قيم مفقودة، ثم تعويض القيم المفقودة بالوسيط داخل مسار النموذج لمنع تسرب البيانات.
- **هندسة الميزات:** ترميز المحافظة بطريقة One-Hot Encoding وتوحيد المقاييس باستخدام StandardScaler.
- **النموذج:** نموذج بفرعين. Random Forest عند توفر قراءة PM10، و Logistic Regression يعتمد على الطقس والغطاء النباتي والمحافظة عند غياب قراءة PM10.
- **النتائج:** الدقة (Accuracy) 100% و F1-Score 100% على بيانات التحقق (20%)، و 99.7% في التحقق المتقاطع. عند إخفاء PM10 تماماً: الدقة 90% و F1 92%.
- **ملف التوقعات:** `submission_track1.csv` يحتوي على العمودين `Record_ID` و `Dust_Storm`.
- **الواجهة التفاعلية:** تطبيق Streamlit بالوضعين الفاتح والداكن لتجربة النموذج وعرض النتائج.
