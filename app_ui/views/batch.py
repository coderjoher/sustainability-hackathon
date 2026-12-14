"""Batch predict page: upload a CSV of readings, get a prediction for every row."""
from __future__ import annotations

import io
import re
import time
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_ui import components as ui
from app_ui import illustrations as art
from app_ui import data, theme
from dustcore import config as C
from dustcore.cleaning import clean, normalize_governorate

STATE = "batch_current"        # dict describing the file whose results are shown
LAST_FILE = "batch_last_file"  # file_id of the last upload we processed
ERROR = "batch_error"          # message for an upload we could not use

ID, DATE, GOV, PM10 = C.ID_COL, C.DATE_COL, C.GOV_COL, C.PM10
MODEL_INPUTS = [c for c in data.INPUTS if c != PM10]   # what the model reads (PM10 is not used)
EXPECTED = [ID, DATE, GOV] + MODEL_INPUTS + [PM10]
PRED_COLS = ["Dust_Storm", "Probability", "Risk_Level"]
RISK_ORDER = ["High", "Moderate", "Low"]

# Lower-case, letters-and-digits-only header -> canonical column name.
_ALIASES = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in EXPECTED}
_ALIASES.update({
    "id": ID, "recordid": ID, "record": ID, "date": DATE, "day": DATE,
    "governorate": GOV, "province": GOV, "gov": GOV, "region": GOV,
    "temperature": "Temperature_C", "temp": "Temperature_C", "temperaturec": "Temperature_C",
    "humidity": "Humidity_Pct", "humiditypct": "Humidity_Pct", "humidity%": "Humidity_Pct",
    "windspeed": "Wind_Speed_kmh", "wind": "Wind_Speed_kmh", "windspeedkmh": "Wind_Speed_kmh",
    "pressure": "Pressure_hPa", "pressurehpa": "Pressure_hPa",
    "ndvi": "NDVI_Index", "ndviindex": "NDVI_Index",
    "pm10": PM10, "pm10ugm3": PM10,
})

_CSS = """<style>
.dw-cols td:first-child{font-weight:600;white-space:nowrap}
.dw-cols td{font-size:.86rem;padding:.42rem .5rem}
.dw-cols th{padding:.4rem .5rem}
.dw-fixed{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}
.dw-source{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.dw-source .t{font-size:1rem;color:var(--ink);margin:0}
.dw-source .t b{font-weight:600}
.dw-risk .l{display:block;margin-bottom:.15rem}
</style>"""


# ---------------------------------------------------------------- loading and validation

class UploadProblem(Exception):
    """A file we cannot use. The message is shown to the person as-is."""


def _read_csv(raw: bytes) -> pd.DataFrame:
    if not raw or not raw.strip():
        raise UploadProblem("The file is empty. Export your readings as a CSV with a header row and try again.")
    last = None
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError as e:
            last = e
        except pd.errors.EmptyDataError:
            raise UploadProblem("The file has no rows. Add a header row and at least one row of readings.")
        except Exception as e:  # parser errors, binary files renamed to .csv, ...
            last = e
            break
    raise UploadProblem(
        "This file could not be read as a CSV table. Make sure it is a plain CSV (comma separated, "
        "one row per reading), not an Excel or zipped file. In Excel use File > Save As > CSV."
        + (f" (Details: {str(last)[:140]})" if last else ""))


def _label(col: str) -> str:
    return data.INPUTS.get(col, ("PM10 dust",) if col == PM10 else (col,))[0]


def _chance(p: float) -> str:
    """Storm probability as text that never claims certainty."""
    if pd.isna(p):
        return ""
    if p >= 0.995:
        return ">99%"
    if p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def _match_columns(df: pd.DataFrame) -> tuple[dict, list]:
    """Map the file's headers to the columns the model knows. Returns (mapping, ignored)."""
    mapping, ignored = {}, []
    for col in df.columns:
        key = re.sub(r"[^a-z0-9%]", "", str(col).lower())
        canon = _ALIASES.get(key) or _ALIASES.get(key.replace("%", ""))
        if canon and canon not in mapping.values():
            mapping[col] = canon
        else:
            ignored.append(str(col))
    return mapping, ignored


def _prepare(raw: pd.DataFrame, source: str) -> dict:
    """Validate a raw table and run the model. Raises UploadProblem with a helpful message."""
    raw = raw.dropna(how="all").reset_index(drop=True)
    mapping, ignored = _match_columns(raw)
    if not mapping:
        raise UploadProblem(
            "None of the columns in this file are ones the model reads. Found: "
            + ", ".join(map(str, raw.columns[:8])) + ("..." if len(raw.columns) > 8 else "")
            + ". Use the column names in the table on the right, or start from the template CSV.")
    if GOV not in mapping.values():
        raise UploadProblem(
            "The file has no Governorate column, so the model cannot tell where each reading is from. "
            "Add a column named Governorate with one of: " + ", ".join(C.GOVERNORATES)
            + " (English or Arabic spelling).")
    if raw.empty:
        raise UploadProblem("The file has a header but no rows of readings. Add at least one row.")

    inputs = raw[list(mapping)].rename(columns=mapping)
    missing = [c for c in MODEL_INPUTS if c not in inputs.columns]
    for c in [GOV] + MODEL_INPUTS + [PM10]:
        if c not in inputs.columns:
            inputs[c] = None
    _, report = clean(inputs, drop_duplicates=False)
    result = data.run_predict(inputs)

    # Results table: what the person sent (known columns) + the prediction.
    shown = [c for c in EXPECTED if c in mapping.values()]
    table = inputs[shown].copy()
    for c in MODEL_INPUTS + [PM10]:
        if c in table:
            table[c] = pd.to_numeric(table[c], errors="coerce")
    table.insert(table.columns.get_loc(GOV) + 1, "Governorate (matched)",
                 inputs[GOV].map(normalize_governorate).replace("Unknown", "Not recognised"))
    full = raw.copy()
    for c in PRED_COLS:
        table[c] = result[c].to_numpy()
        full[c] = result[c].to_numpy()

    return {"source": source, "rows": len(raw), "table": table, "full": full, "report": report,
            "missing": missing, "ignored": ignored, "has_id": ID in mapping.values(),
            "id_col": next((k for k, v in mapping.items() if v == ID), None)}


def _load_test_file() -> None:
    st.session_state[STATE] = _prepare(data.test_raw(), "the hackathon test file")
    st.session_state[ERROR] = None


def _use_test_file() -> None:
    """Button callback: load the test file and give the uploader a fresh, empty slot."""
    _load_test_file()
    st.session_state["batch_upload_n"] = st.session_state.get("batch_upload_n", 0) + 1


def _handle_upload(upload) -> None:
    if upload is None or st.session_state.get(LAST_FILE) == upload.file_id:
        return
    st.session_state[LAST_FILE] = upload.file_id
    try:
        with st.status(f"Analysing {upload.name}", expanded=True) as status:
            steps = ["Reading the file", "Matching governorate names", "Checking for impossible values",
                     "Forecasting every row"]
            for step in steps[:-1]:
                st.write(step)
                time.sleep(0.35)
            st.write(steps[-1])
            result = _prepare(_read_csv(upload.getvalue()), upload.name)
            status.update(label=f"Done: {result['rows']} rows forecast", state="complete", expanded=False)
        st.session_state[STATE] = result
        st.session_state[ERROR] = None
    except UploadProblem as e:
        st.session_state[ERROR] = (upload.name, str(e))
    except Exception as e:  # never show a traceback
        st.session_state[ERROR] = (upload.name, "Something in this file stopped the model from running. "
                                   f"Check that numbers are plain numbers and try again. (Details: {str(e)[:160]})")


def _template_csv() -> bytes:
    sample = data.test_raw().head(2).copy()
    return sample.reindex(columns=EXPECTED).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------- display pieces

def _columns_table() -> str:
    desc = {
        ID: ("Your own row label, copied to the results", "Optional"),
        DATE: ("Day of the reading, e.g. 2025-06-14", "Optional"),
        GOV: ("Anbar, Baghdad, Basra, Dhi Qar or Nineveh (Arabic is fine)", "Required"),
    }
    for c in MODEL_INPUTS:
        label, unit = data.INPUTS[c][0], data.INPUTS[c][1]
        desc[c] = (f"{label} ({unit})" if unit else label, "Recommended")
    desc[PM10] = ("PM10 dust (µg/m³). Kept in your results; PM10 is not used by the model",
                  "Not used")
    rows = "".join(
        f"<tr><td>{escape(c)}</td><td>{escape(d)}</td><td>"
        + (ui.pill("Required", "warning") if need == "Required" else ui.chip(need))
        + "</td></tr>"
        for c, (d, need) in desc.items())
    return (f'<div class="dw-scroll"><table class="dw-table dw-cols"><thead><tr><th>Column</th><th>What it holds</th>'
            f'<th>Needed?</th></tr></thead><tbody>{rows}</tbody></table></div>')


def _storms_chart(table: pd.DataFrame) -> go.Figure:
    t = theme.tokens()
    g = (table.groupby("Governorate (matched)")["Dust_Storm"].agg(["sum", "count"])
         .rename(columns={"sum": "storms", "count": "rows"}).sort_values(["storms", "rows"]))
    labels = [f"{int(s)} of {int(n)}  (" + ("all" if s == n else "none" if s == 0 else _chance(s / n)) + ")"
              for s, n in zip(g["storms"], g["rows"])]
    fig = go.Figure(go.Bar(
        x=g["storms"], y=g.index, orientation="h", marker=dict(color=t["storm"], line_width=0),
        text=labels, textposition="outside", cliponaxis=False, textfont=dict(color=t["ink"], size=12),
        hovertemplate="%{y}<br>%{x} storms predicted<extra></extra>",
    ))
    layout = theme.plotly_layout(height=70 + 42 * len(g), bargap=0.4, showlegend=False,
                                 margin=dict(l=8, r=8, t=8, b=36))
    layout["xaxis"] = dict(layout["xaxis"], range=[0, max(1, g["storms"].max()) * 1.45],
                           title=dict(text="Rows predicted as dust storm"), rangemode="tozero",
                           tickformat="d", dtick=1 if g["storms"].max() <= 8 else None, fixedrange=True)
    layout["yaxis"] = dict(layout["yaxis"], showgrid=False, automargin=True, tickfont=dict(color=t["ink"], size=13))
    fig.update_layout(**layout)
    return fig



def _insights(table: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Up to three plain-language findings: (illustration, label, headline, detail)."""
    out = []
    known = table[table["Governorate (matched)"] != "Not recognised"]
    g = known.groupby("Governorate (matched)")["Dust_Storm"].agg(["sum", "count"])
    if len(g):
        g["share"] = g["sum"] / g["count"]
        hot = g.sort_values(["share", "count"], ascending=[False, False]).iloc[0]
        out.append((art.icon_hotspot(), "Most at risk", hot.name,
                    f"{int(hot['sum'])} of {int(hot['count'])} rows predicted as a storm."))
        if len(g) > 1:
            calm = g.sort_values(["share", "count"], ascending=[True, False]).iloc[0]
            out.append((art.icon_calm(), "Calmest", calm.name,
                        f"{int(calm['sum'])} of {int(calm['count'])} rows predicted as a storm."))
    storm, calm_rows = table[table["Dust_Storm"] == 1], table[table["Dust_Storm"] == 0]
    if len(storm) and len(calm_rows):
        diffs = []
        for c, unit in [("Wind_Speed_kmh", "km/h"), ("Humidity_Pct", "%"), ("NDVI_Index", ""), ("Temperature_C", "°C")]:
            if c in table and table[c].notna().any():
                a, b = storm[c].median(), calm_rows[c].median()
                spread = table[c].std() or 1
                if pd.notna(a) and pd.notna(b):
                    diffs.append((abs(a - b) / spread, c, a, b, unit))
        if diffs:
            _, c, a, b, unit = max(diffs)
            fmt = (lambda v: f"{v:.2f}") if c == "NDVI_Index" else (lambda v: f"{v:.0f}")
            u = f" {unit}" if unit else ""
            out.append((art.icon_signal(), "Clearest signal", data.INPUTS[c][0],
                        f"Typical {fmt(a)}{u} on storm rows, {fmt(b)}{u} on calm rows."))
    return out


def _legend(counts: dict, total: int) -> str:
    rows = []
    for level in RISK_ORDER:
        n = int(counts.get(level, 0))
        pct = n / total * 100 if total else 0
        color = {"High": "var(--critical)", "Moderate": "var(--warning)", "Low": "var(--good)"}[level]
        rows.append(f'<div class="row">{ui.risk_pill(level)}<div class="meter"><i style="width:{pct:.1f}%;background:{color}"></i></div>'
                    f'<span class="n">{n}<small>{pct:.0f}%</small></span></div>')
    return '<div class="dw-legend">' + "".join(rows) + "</div>"


def _chance_chart(table: pd.DataFrame) -> go.Figure:
    """How many rows fall in each 10-point band of storm chance, coloured by risk level."""
    t = theme.tokens()
    edges = [i / 10 for i in range(11)]
    bands = pd.cut(table["Probability"].clip(0, 0.9999), bins=edges, right=False, labels=False)
    counts = bands.value_counts().reindex(range(10), fill_value=0)
    labels = [f"{i * 10}–{i * 10 + 10}" if i < 9 else "90+" for i in range(10)]
    colors = [t["good"] if (i + .5) / 10 < .4 else t["warning"] if (i + .5) / 10 < .75 else t["critical"] for i in range(10)]
    fig = go.Figure(go.Bar(x=labels, y=counts.values, marker=dict(color=colors, line_width=0),
                           text=[str(v) if v else "" for v in counts.values], textposition="outside",
                           cliponaxis=False, textfont=dict(color=t["ink"], size=12),
                           hovertemplate="%{x}% storm chance<br>%{y} rows<extra></extra>"))
    layout = theme.plotly_layout(height=300, bargap=0.25, showlegend=False, margin=dict(l=48, r=8, t=20, b=40))
    layout["yaxis"] = dict(layout["yaxis"], title=dict(text="Rows"), rangemode="tozero", tickformat="d", automargin=True,
                           range=[0, max(1, counts.max()) * 1.2], fixedrange=True)
    layout["xaxis"] = dict(layout["xaxis"], title=dict(text="Storm chance (%)"), showgrid=False, fixedrange=True,
                           tickangle=0, tickfont=dict(color=t["muted"], size=11))
    fig.update_layout(**layout)
    return fig


def _fixed_line(cur: dict) -> str:
    r = cur["report"]
    n_gov = r.get("governorate_values_fixed", 0) - r.get("governorate_unknown", 0)
    n_bad = sum(v for k, v in r.get("outliers_set_to_nan", {}).items() if k != PM10)
    present = [c for c in MODEL_INPUTS if c not in cur["missing"]]
    n_fill = sum(r.get("missing_after_outlier_removal", {}).get(c, 0) for c in present)
    n_unknown = r.get("governorate_unknown", 0)
    chips = [
        ui.chip(f"{max(n_gov, 0)} governorate names matched to a standard spelling"),
        ui.chip(f"{n_bad} impossible values ignored"),
        ui.chip(f"{n_fill} blank or ignored weather values filled with typical values"),
    ]
    out = ('<div class="dw-fixed"><span class="dw-sub" style="margin:0;color:var(--ink)"><b>What was fixed in your file</b></span>'
           + "".join(chips) + "</div>")
    if n_unknown:
        out += ('<div class="dw-fixed">' + ui.pill(f"{n_unknown} row{'s have' if n_unknown != 1 else ' has'} a governorate we do not recognise", "warning")
                + '<span class="dw-sub" style="margin:0">They are still predicted, using weather only for location.</span></div>')
    return out


# ---------------------------------------------------------------- page

def render() -> None:
    st.html(_CSS)
    if STATE not in st.session_state:
        _load_test_file()

    st.html(art.CSS)
    with st.container(key="hero_batch_intro"):
        text, picture = st.columns([1, 1.15], gap="large", vertical_alignment="center")
        with text:
            ui.show(
                '<p class="dw-eyebrow">Batch predict</p>'
                '<p class="dw-hero-title">Forecast dust storms for a whole file at once</p>'
                '<p class="dw-hero-sub">Upload a CSV with one weather reading per row and get a storm risk '
                'for every row. The hackathon test file is already loaded, so you can see the results below.</p>'
                '<div class="dw-hero-chips">'
                + ui.chip("CSV in, forecast out") + ui.chip("English or Arabic names")
                + ui.chip("No row is dropped") + "</div>"
            )
        with picture:
            ui.show(art.hero_scene())

    st.space("small")
    ui.show(
        '<div class="dw-steps">'
        f'<div class="dw-step"><div class="art">{art.step_upload()}</div>'
        '<h4><span class="n">1</span>Upload your readings</h4>'
        '<p>A CSV file with a governorate and the weather for each row.</p></div>'
        f'<div class="dw-step"><div class="art">{art.step_clean()}</div>'
        '<h4><span class="n">2</span>We tidy the data</h4>'
        '<p>Names are matched, impossible values ignored and gaps filled.</p></div>'
        f'<div class="dw-step"><div class="art">{art.step_forecast()}</div>'
        '<h4><span class="n">3</span>Get a risk for every row</h4>'
        '<p>Low, Moderate or High, ready to filter and download.</p></div>'
        '</div>'
    )
    st.space("small")

    left, right = st.columns([1, 1.15], gap="medium")
    with left, st.container(key="card_batch_start"):
        ui.show(ui.heading("Choose your data", "Upload your own file, or go back to the hackathon test file."))
        upload = st.file_uploader("Upload a CSV file of readings", type=["csv"], key=f"batch_upload_{st.session_state.get('batch_upload_n', 0)}",
                                  help="One row per reading. Extra columns are ignored.")
        _handle_upload(upload)
        st.button("Use the hackathon test file", icon=":material/dataset:", key="batch_use_test",
                  width="stretch", on_click=_use_test_file)
        st.download_button("Download a template CSV", _template_csv(), file_name="dust_watch_template.csv",
                           mime="text/csv", icon=":material/download:", key="batch_template", width="stretch",
                           help="The column header plus two example rows. Fill it in and upload it.")
        ui.show('<div class="dw-inset" style="margin-top:4px"><p class="dw-sub" style="margin:0">'
                '<b style="color:var(--ink)">What happens to your file:</b> governorate names are matched '
                '(English or Arabic, any case), impossible values such as 70 °C are ignored, and blanks are '
                'filled with typical values. Every row gets a prediction; no row is dropped. The file stays '
                'in this browser session only.</p></div>')
    with right, st.container(key="card_batch_columns"):
        ui.show(ui.heading("Columns we read", "Names are matched loosely (case and spaces do not matter). "
                           "Missing values are fine.") + _columns_table())

    err = st.session_state.get(ERROR)
    cur = st.session_state[STATE]
    if err:
        st.error(f"**We could not use {err[0]}.** {err[1]}\n\nThe results below are still from "
                 f"{cur['source']}.", icon=":material/error:")

    st.space("small")

    # ---- where the results come from
    with st.container(key="card_batch_source"):
        ui.show(
            '<div class="dw-source"><p class="t">Showing predictions for <b>'
            f'{escape(cur["source"])}</b> ({cur["rows"]} rows).'
            + (" Upload your own CSV above to replace it." if cur["source"] == "the hackathon test file" else "")
            + "</p>"
            + (ui.pill("Sample data", "neutral")
               if cur["source"] == "the hackathon test file" else ui.pill("Your file", "good"))
            + "</div>" + _fixed_line(cur)
        )
        notes = []
        if cur["missing"]:
            names = ", ".join(_label(c) for c in cur["missing"])
            notes.append(f"Not found in your file: {names}. These are treated as missing and filled "
                         "with typical values, so predictions are less certain.")
        if cur["ignored"]:
            notes.append("Ignored columns (not used by the model): " + ", ".join(cur["ignored"][:10])
                         + ("..." if len(cur["ignored"]) > 10 else "") + ".")
        for n in notes:
            ui.show(f'<p class="dw-sub">{escape(n)}</p>')

    table = cur["table"]
    total = len(table)
    storms = int(table["Dust_Storm"].sum())
    risk = table["Risk_Level"].value_counts()

    st.space("small")
    st.html(art.ANALYTICS_CSS)
    avg = _chance(table["Probability"].mean()) if total else "–"
    with st.container(key="hero_batch_results"):
        ring, summary = st.columns([1, 1.7], gap="large", vertical_alignment="center")
        with ring:
            ui.show(art.risk_ring({k: int(risk.get(k, 0)) for k in RISK_ORDER}, total, storms))
        with summary:
            share = f"{storms / total:.0%}" if total else "0%"
            ui.show(
                '<p class="dw-eyebrow">Results</p>'
                f'<p class="dw-summary">{storms} of {total} rows ({share}) look like dust storm days.</p>'
                '<p class="dw-sub">Each row is placed in a risk level by its storm chance: '
                'Low under 40%, Moderate 40 to 75%, High 75% or more.</p>'
                + '<div style="height:12px"></div>' + _legend(risk, total)
                + '<div class="dw-minis">'
                f'<div class="dw-mini"><p class="l">Rows analysed</p><p class="v">{total}</p></div>'
                f'<div class="dw-mini"><p class="l">Average storm chance</p><p class="v">{avg}</p></div>'
                '</div>'
            )

    found = _insights(table)
    if found:
        st.space("small")
        ui.show('<div class="dw-insights">' + "".join(
            f'<div class="dw-insight">{img}<div><p class="k">{escape(k)}</p><p class="v">{escape(v)}</p>'
            f'<p class="d">{escape(d)}</p></div></div>' for img, k, v, d in found) + "</div>")

    st.space("small")

    # ---- charts
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_batch_chart"):
        ui.show(ui.heading("Predicted dust storms by governorate",
                           "Rows predicted as a storm, out of the rows from that governorate."))
        st.plotly_chart(_storms_chart(table), theme=None, config=theme.PLOTLY_CONFIG, key="batch_chart")
    with c2, st.container(key="card_batch_chance"):
        ui.show(ui.heading("How sure the forecasts are",
                           "Rows grouped by storm chance. Bars near the edges are confident calls."))
        st.plotly_chart(_chance_chart(table), theme=None, config=theme.PLOTLY_CONFIG, key="batch_chance")

    st.space("small")

    # ---- downloads
    with st.container(key="card_batch_download"):
        d0, d1, d2 = st.columns([1.3, 1, 1], gap="medium", vertical_alignment="center")
        with d0:
            ui.show(ui.heading("Download the results", "Every column of your file plus the forecast."))
        with d1:
            st.download_button("Download full results (CSV)", cur["full"].to_csv(index=False).encode("utf-8"),
                               file_name="dust_predictions_full.csv", mime="text/csv", icon=":material/download:",
                               key="batch_dl_full", width="stretch", type="primary",
                               help="Every column of your file plus Dust_Storm, Probability, Risk_Level.")
        with d2:
            if cur["has_id"]:
                sub = pd.DataFrame({ID: cur["full"][cur["id_col"]], "Dust_Storm": cur["full"]["Dust_Storm"]})
                st.download_button("Download submission format", sub.to_csv(index=False).encode("utf-8"),
                                   file_name="submission_track1.csv", mime="text/csv", icon=":material/download:",
                                   key="batch_dl_sub", width="stretch",
                                   help="Two columns, Record_ID and Dust_Storm, as the hackathon submission asks for.")
            else:
                ui.show('<p class="dw-sub">Add a Record_ID column to also get the two-column submission format.</p>')

    st.space("small")

    # ---- results table
    with st.container(key="card_batch_table"):
        ui.show(ui.heading("Every row", "Filter by risk level or governorate. Click a column header to sort."))
        f1, f2 = st.columns([1, 1.3], gap="medium")
        with f1:
            levels = st.pills("Risk level", RISK_ORDER, selection_mode="multi", default=RISK_ORDER,
                              key="batch_f_risk")
        with f2:
            govs = sorted(table["Governorate (matched)"].dropna().unique())
            chosen = st.multiselect("Governorate", govs, default=[], key="batch_f_gov",
                                    placeholder="All governorates")
        view = table[table["Risk_Level"].isin(levels or [])]
        if chosen:
            view = view[view["Governorate (matched)"].isin(chosen)]
        view = (view.sort_values("Probability", ascending=False)
                .assign(Dust_Storm=view["Dust_Storm"].map({1: "Dust storm", 0: "No storm"}),
                        Probability=view["Probability"].map(_chance)))
        st.caption(f"{len(view)} of {total} rows shown")
        config = {
            "Dust_Storm": st.column_config.TextColumn("Prediction"),
            "Probability": st.column_config.TextColumn("Storm chance",
                                                       help="Predicted probability of a dust storm. Rows are "
                                                            "sorted from most to least likely."),
            "Risk_Level": st.column_config.TextColumn("Risk level"),
            PM10: st.column_config.NumberColumn("PM10 (not used)"),
        }
        for c in MODEL_INPUTS:
            label, unit = data.INPUTS[c][0], data.INPUTS[c][1]
            config[c] = st.column_config.NumberColumn(f"{label} ({unit})" if unit else label)
        config[GOV] = st.column_config.TextColumn("Governorate (as written)")
        config["Governorate (matched)"] = st.column_config.TextColumn("Governorate")
        order = [c for c in [ID, "Governorate (matched)", "Dust_Storm", "Probability", "Risk_Level", DATE]
                 + MODEL_INPUTS + [PM10, GOV] if c in view.columns]
        st.dataframe(view, hide_index=True, width="stretch", height=min(560, 38 + 35 * max(len(view), 1)),
                     column_config=config, column_order=order, placeholder="–")
