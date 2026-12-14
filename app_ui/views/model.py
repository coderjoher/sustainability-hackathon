"""Model page: how good the weather-only model is, how it was chosen, and what the numbers mean."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_ui import components as ui
from app_ui import data, theme

FEATURE_SET_NAMES = {
    "base": "Readings only",
    "base+engineered": "Readings + 2 derived features",
    "base+engineered+month": "Readings + derived features + month",
}
COLUMN_NAMES = {
    "Temperature_C": "Temperature",
    "Humidity_Pct": "Humidity",
    "Wind_Speed_kmh": "Wind speed",
    "Pressure_hPa": "Pressure",
    "NDVI_Index": "Vegetation (NDVI)",
    "PM10_ug_m3": "PM10 dust",
    "Governorate": "Governorate",
    "Dust_Lift_Index": "Dust lift index",
    "Aridity_Index": "Aridity index",
    "Month": "Month",
}
USED_INPUTS = [
    ("Temperature", "°C", "Hot air rises and stirs up loose soil."),
    ("Humidity", "%", "Dry ground gives up dust more easily."),
    ("Wind speed", "km/h", "Strong wind lifts dust into the air."),
    ("Pressure", "hPa", "Pressure changes come with storm fronts."),
    ("Vegetation (NDVI)", "", "Plants hold soil in place; bare ground does not."),
    ("Governorate", "", "Some regions are far more dust-prone than others."),
]

_CSS = """<style>
.dw-uses{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:14px}
.dw-uses .dw-inset b{display:block;font-size:1rem;font-weight:600;color:var(--ink)}
.dw-uses .dw-inset b small{font-weight:500;color:var(--muted);font-size:.8rem;margin-left:.3rem}
.dw-uses .dw-inset span{display:block;font-size:.85rem;color:var(--muted);margin-top:.2rem;line-height:1.4}
.dw-why{border-left:5px solid var(--storm);height:100%;box-sizing:border-box}
.dw-why>p,.dw-note>p{color:var(--ink);font-size:.95rem;line-height:1.55;margin:.55rem 0 0}
.dw-cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;margin-top:12px}
.dw-cm .hd{font-size:.8rem;color:var(--muted);font-weight:500;text-align:center;align-self:end;padding:2px 4px}
.dw-cm .rh{font-size:.8rem;color:var(--muted);font-weight:500;display:flex;align-items:center;justify-content:flex-end;
  text-align:right;padding-right:6px;line-height:1.25}
.dw-cm .c{border-radius:14px;padding:16px 8px;text-align:center;border:1px solid var(--line)}
.dw-cm .c b{display:block;font-size:2.4rem;font-weight:600;line-height:1.05;color:var(--ink)}
.dw-cm .c span{font-size:.8rem;color:var(--ink);opacity:.8}
.dw-note{border-left:5px solid var(--calm)}
</style>"""


def _pct(x: float | None, digits: int = 1) -> str:
    """Percentage that never claims certainty: extremes read '>99%' / '<1%'."""
    if x is None:
        return "–"
    if x >= 0.995:
        return ">99%"
    if 0 < x <= 0.005:
        return "<1%"
    s = f"{x * 100:.{digits}f}"
    if digits and s.endswith("." + "0" * digits):
        s = s[: -(digits + 1)]
    return f"{s}%"


def _num(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "–"
    return ">0.999" if x >= 0.9995 else f"{x:.{digits}f}"


# ---------------------------------------------------------------- metrics (tolerant of a file mid-change)

def _metrics() -> dict:
    m = data.metrics() or {}
    sel = m.get("selected") or {}
    if "model" not in sel:                      # older two-branch layout
        sel = sel.get("fallback") or {}
    cands = m.get("candidates") or []
    if isinstance(cands, dict):
        cands = cands.get("fallback") or []
    ho = m.get("holdout") or {}
    if "confusion_matrix" not in ho:
        ho = ho.get("weather_only_all_rows") or ho.get("overall") or {}
    imp = m.get("permutation_importance") or m.get("weather_only_permutation_importance") or {}
    return {"selected": sel, "candidates": cands, "holdout": ho, "cv": m.get("cross_validation") or {},
            "importance": imp}


# ---------------------------------------------------------------- charts

def _comparison_chart(candidates: list[dict], selected: dict) -> go.Figure | None:
    t = theme.tokens()
    df = pd.DataFrame(candidates)
    if df.empty or "cv_f1" not in df or "model" not in df:
        return None
    # One bar per algorithm, using the feature set the selected model uses.
    fs = selected.get("features", "base")
    if "features" in df and (df["features"] == fs).any():
        df = df[df["features"] == fs]
    df = df.drop_duplicates("model").sort_values("cv_f1", ascending=True)
    std = df["cv_f1_std"].fillna(0) if "cv_f1_std" in df else pd.Series(0.0, index=df.index)
    is_sel = (df["model"] == selected.get("model")).tolist()
    fig = go.Figure(go.Bar(
        x=df["cv_f1"], y=df["model"], orientation="h",
        marker=dict(color=t["calm"], opacity=[1.0 if s else 0.45 for s in is_sel], line_width=0),
        error_x=dict(type="data", array=std, color=t["muted"], thickness=1.5, width=4),
        customdata=std, hovertemplate="%{y}<br>F1 %{x:.3f} ± %{customdata:.3f}<extra></extra>",
    ))
    for (_, r), sd, sel in zip(df.iterrows(), std, is_sel):
        label = f"{r['cv_f1']:.3f}"
        fig.add_annotation(x=1.04, y=r["model"], xref="x", yref="y", xanchor="left", showarrow=False,
                           text=f"<b>{label}</b>" if sel else label,
                           font=dict(color=t["ink"] if sel else t["muted"], size=12))
    layout = theme.plotly_layout(height=70 + 48 * len(df), bargap=0.4, showlegend=False,
                                 margin=dict(l=8, r=8, t=8, b=36))
    layout["xaxis"] = dict(layout["xaxis"], range=[0, 1.2], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                           title=dict(text="Cross-validated F1 (1.0 = perfect)"), fixedrange=True)
    layout["yaxis"] = dict(layout["yaxis"], showgrid=False, automargin=True, fixedrange=True,
                           tickfont=dict(color=t["ink"], size=13), tickvals=df["model"].tolist(),
                           ticktext=[f"<b>{n}</b>" if s else n for n, s in zip(df["model"], is_sel)])
    fig.update_layout(**layout)
    return fig


def _importance_chart(importance: dict) -> go.Figure:
    t = theme.tokens()
    df = pd.DataFrame({"col": list(importance), "v": [float(v) for v in importance.values()]})
    df["name"] = df["col"].map(lambda c: COLUMN_NAMES.get(c, c))
    df = df.sort_values("v", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["v"], y=df["name"], orientation="h",
        marker=dict(color=t["calm"], line_width=0),
        text=[f"{v:+.3f}" for v in df["v"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t["ink"], size=12),
        hovertemplate="%{y}<br>F1 drops by %{x:.3f} when scrambled<extra></extra>",
    ))
    lo, hi = float(df["v"].min()), float(df["v"].max())
    layout = theme.plotly_layout(height=70 + 38 * len(df), bargap=0.4, showlegend=False,
                                 margin=dict(l=8, r=8, t=8, b=36))
    layout["xaxis"] = dict(layout["xaxis"], range=[(lo - 0.04) if lo < 0 else -0.005, max(hi, 0.01) * 1.25 + 0.01],
                           title=dict(text="Drop in F1 when this input is scrambled"),
                           zeroline=True, zerolinecolor=t["muted"], fixedrange=True)
    layout["yaxis"] = dict(layout["yaxis"], showgrid=False, automargin=True, fixedrange=True,
                           tickfont=dict(color=t["ink"], size=13))
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------- HTML blocks

def _confusion(cm: list[list[int]]) -> str:
    """2x2 grid: rows = actual, columns = predicted. Shading is one hue scaled by count."""
    (tn, fp), (fn, tp) = cm
    top = max(tn, fp, fn, tp) or 1

    def cell(n: int, note: str) -> str:
        share = 8 + round(42 * n / top)
        bg = f"color-mix(in srgb, var(--calm) {share}%, var(--surface))"
        return f'<div class="c" style="background:{bg}"><b>{n}</b><span>{escape(note)}</span></div>'

    return (
        '<div class="dw-cm">'
        '<div></div><div class="hd">Predicted<br><b>No storm</b></div><div class="hd">Predicted<br><b>Dust storm</b></div>'
        '<div class="rh">Actually<br>no storm</div>' + cell(tn, "correct") + cell(fp, "false alarm")
        + '<div class="rh">Actually<br>dust storm</div>' + cell(fn, "missed storm") + cell(tp, "correct")
        + '</div>'
    )


# ---------------------------------------------------------------- page

def render() -> None:
    st.html(_CSS)
    m = _metrics()
    ho, cv, sel = m["holdout"], m["cv"], m["selected"]
    n_hold = ho.get("n")
    cv_acc, cv_f1 = cv.get("accuracy") or {}, cv.get("f1") or {}

    ui.show(ui.heading(
        "How good is the forecast, and can you trust it?",
        "Scores on readings the model never trained on, how the algorithm was chosen, and what drives its answers.",
        eyebrow="Model",
    ))

    # ---- headline tiles
    ui.show(ui.tiles(
        ui.tile("Accuracy", _pct(ho.get("accuracy")),
                hint=f"Right on {n_hold or 'the'} hold-out rows the model never saw"),
        ui.tile("F1 score", _num(ho.get("f1")),
                hint="Balances catching storms with avoiding false alarms (1 = perfect)"),
        ui.tile("Precision", _pct(ho.get("precision")),
                hint="When it warns of a storm, how often one really came"),
        ui.tile("Recall", _pct(ho.get("recall")),
                hint="Of the real storms, how many it caught"),
        ui.tile("Average accuracy", _pct(cv_acc.get("mean")),
                unit=f"± {cv_acc['std'] * 100:.1f}" if "std" in cv_acc else "",
                hint="Cross-validation: 25 different train/test splits; ± is the spread"),
        ui.tile("Average F1", _num(cv_f1.get("mean")),
                unit=f"± {cv_f1['std']:.3f}" if "std" in cv_f1 else "",
                hint="Same 25 splits; a small ± means stable results"),
    ))
    st.space("small")

    # ---- what the model uses + why PM10 is left out
    c1, c2 = st.columns([1.6, 1], gap="medium")
    with c1, st.container(key="card_model_inputs"):
        algo = sel.get("model", "The model")
        ui.show(
            ui.heading("What the model uses",
                       f"{algo} looks at six things about each day and place, and gives the chance of a dust storm.",
                       eyebrow="Inputs")
            + '<div class="dw-uses">'
            + "".join(f'<div class="dw-inset"><b>{escape(n)}{f"<small>{escape(u)}</small>" if u else ""}</b>'
                      f'<span>{escape(d)}</span></div>' for n, u, d in USED_INPUTS)
            + "</div>"
        )
    with c2:
        ui.show(
            '<div class="dw-card dw-why">'
            + ui.heading("Why PM10 is left out", eyebrow="Design choice")
            + "<p>PM10 measures the dust already in the air, so it is almost the answer itself. In the training "
              "data it separates storm days from calm days completely.</p>"
              "<p>An early warning has to work <b>before</b> the dust arrives, and in places with no dust sensor. "
              "So the model forecasts from weather, vegetation and location only.</p>"
            + "</div>"
        )

    st.space("small")

    # ---- algorithm comparison + confusion matrix
    c1, c2 = st.columns([1.15, 1], gap="medium")
    with c1, st.container(key="card_model_compare"):
        head = ui.heading(
            "How the algorithm was chosen",
            "Four algorithms, each tested with repeated 5-fold cross-validation on the training data "
            "(train on 4/5, test on the other 1/5, rotate, repeat). Highest F1 wins; ties go to the simpler one. "
            "Whiskers show ± one standard deviation.",
            eyebrow="Algorithm comparison")
        pill = ui.pill(f"Selected: {sel['model']}", "good") if sel.get("model") else ""
        ui.show(f'<div style="display:flex;flex-direction:column;gap:10px;align-items:flex-start">{head}{pill}</div>')
        fig = _comparison_chart(m["candidates"], sel)
        if fig is None:
            st.caption("The comparison results are being updated. Refresh in a moment.")
        else:
            st.plotly_chart(fig, theme=None, config=theme.PLOTLY_CONFIG, key="model_compare")
    with c2, st.container(key="card_model_cm"):
        ui.show(ui.heading(
            "Right and wrong answers",
            f"{n_hold or 'The'} hold-out rows (20% of the data), set aside before any training and scored once at the end.",
            eyebrow="Hold-out test"))
        cm = ho.get("confusion_matrix")
        if cm:
            ui.show(_confusion(cm))
            (tn, fp), (fn, tp) = cm
            ui.show(f'<p class="dw-sub" style="margin-top:12px">{tn + tp} right, {fp} false alarms and '
                    f'{fn} missed storms. A missed storm is the costlier mistake for a warning service.</p>')
        else:
            st.caption("The hold-out results are being updated. Refresh in a moment.")

    with st.expander("See every algorithm and feature-set combination"):
        rows = pd.DataFrame(m["candidates"])
        if rows.empty:
            st.caption("No comparison results available yet.")
        else:
            if "features" in rows:
                rows["Feature set"] = rows["features"].map(lambda x: FEATURE_SET_NAMES.get(x, x))
            rows["Selected"] = ["Yes" if (r.get("model") == sel.get("model") and r.get("features") == sel.get("features"))
                                else "" for _, r in rows.iterrows()]
            keep = [c for c in ["model", "Feature set", "cv_f1", "cv_f1_std", "cv_accuracy", "cv_roc_auc", "Selected"]
                    if c in rows]
            st.dataframe(
                rows[keep].sort_values("cv_f1", ascending=False) if "cv_f1" in keep else rows[keep],
                hide_index=True, width="stretch",
                column_config={
                    "model": st.column_config.TextColumn("Algorithm"),
                    "cv_f1": st.column_config.NumberColumn("F1", format="%.3f"),
                    "cv_f1_std": st.column_config.NumberColumn("F1 ± std", format="%.3f"),
                    "cv_accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                    "cv_roc_auc": st.column_config.NumberColumn(
                        "ROC AUC", format="%.3f", help="How well it ranks storm days above calm days (1 = perfect)"),
                },
            )
            st.caption("Derived features: dust lift index (wind × bare ground) and aridity (temperature minus "
                       "humidity). Month is the calendar month of the reading.")

    st.space("small")

    # ---- permutation importance
    imp = m["importance"]
    if imp:
        ranked = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)
        top, top_v = ranked[0]
        reading = f"{COLUMN_NAMES.get(top, top)} matters most: scrambling it lowers F1 by {top_v:.3f}"
        if len(ranked) > 1:
            second, second_v = ranked[1]
            ratio = top_v / second_v if second_v > 0 else None
            nm = COLUMN_NAMES.get(second, second).lower()
            reading += (f", about {ratio:.0f} times as much as {nm}, the next most useful input."
                        if ratio and ratio >= 1.5 else f", followed closely by {nm}.")
        reading += " Values near zero mean the forecast barely uses that input."
        with st.container(key="card_model_importance"):
            ui.show(ui.heading(
                "What drives the forecast",
                "Each input was scrambled in turn on the hold-out rows. The bigger the drop in F1, "
                "the more the model relies on it.",
                eyebrow="Permutation importance"))
            st.plotly_chart(_importance_chart(imp), theme=None, config=theme.PLOTLY_CONFIG, key="model_importance")
            ui.show(f'<p class="dw-sub" style="color:var(--ink)">{escape(reading)}</p>')

    st.space("small")

    # ---- honest note
    ui.show(
        '<div class="dw-card dw-note">'
        + ui.heading("How to read these numbers", eyebrow="An honest note")
        + f"<p>The model is right about {_pct(ho.get('accuracy'), 0)} of the time on days it never saw. "
          "Adding PM10 would push that close to perfect, but only because PM10 measures the dust itself, "
          "so it would no longer be a forecast.</p>"
          "<p>The data set is small (a few hundred readings from five governorates), so treat these scores "
          "as estimates. The cross-validated ± shows how much they move when the data is split differently.</p>"
        + "</div>"
    )
