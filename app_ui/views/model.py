"""Model page: how good the model is, how it was chosen, and what the numbers mean."""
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
}

_CSS = """<style>
.dw-paths{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-top:14px}
.dw-path{background:var(--surface2);border-radius:18px;padding:16px 18px;border-left:5px solid var(--calm)}
.dw-path.weather{border-left-color:var(--storm)}
.dw-path .q{font-size:.8rem;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin:0}
.dw-path .a{font-size:1.2rem;font-weight:600;color:var(--ink);margin:.35rem 0 .2rem}
.dw-path p{font-size:.92rem;color:var(--muted);margin:.2rem 0 0;line-height:1.45}
.dw-path .chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.dw-why{margin-top:14px;font-size:.95rem;color:var(--ink);line-height:1.5}
.dw-cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;margin-top:12px}
.dw-cm .hd{font-size:.8rem;color:var(--muted);font-weight:500;text-align:center;align-self:end;padding:2px 4px}
.dw-cm .rh{font-size:.8rem;color:var(--muted);font-weight:500;display:flex;align-items:center;justify-content:flex-end;
  text-align:right;padding-right:6px;line-height:1.25}
.dw-cm .c{border-radius:14px;padding:14px 8px;text-align:center;border:1px solid var(--line)}
.dw-cm .c b{display:block;font-size:2.2rem;font-weight:600;line-height:1.05;color:var(--ink)}
.dw-cm .c span{font-size:.78rem;color:var(--ink);opacity:.8}
.dw-pr{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.dw-pr .dw-inset .l{font-size:.8rem;color:var(--muted);margin:0}
.dw-pr .dw-inset .v{font-size:1.35rem;font-weight:600;color:var(--ink);margin:.1rem 0}
.dw-pr .dw-inset .h{font-size:.8rem;color:var(--muted);margin:0;line-height:1.35}
.dw-note{border-left:5px solid var(--calm)}
.dw-note p{color:var(--ink);font-size:.95rem;line-height:1.55;margin:.5rem 0 0}
</style>"""


def _pct(x: float, digits: int = 1) -> str:
    s = f"{x * 100:.{digits}f}"
    if digits and s.endswith("0" * digits):
        s = s[: -(digits + 1)]
    return f"{s}%"


# ---------------------------------------------------------------- charts

def _comparison_chart(candidates: list[dict], selected_model: str) -> go.Figure:
    t = theme.tokens()
    df = pd.DataFrame(candidates)
    df = df[df["features"] == "base"].sort_values("cv_f1", ascending=True)
    is_sel = (df["model"] == selected_model).tolist()
    fig = go.Figure(go.Bar(
        x=df["cv_f1"], y=df["model"], orientation="h",
        marker=dict(color=t["calm"], opacity=[1.0 if s else 0.45 for s in is_sel], line_width=0),
        error_x=dict(type="data", array=df["cv_f1_std"], color=t["muted"], thickness=1.5, width=4),
        hovertemplate="%{y}<br>F1 %{x:.3f}<extra></extra>",
    ))
    for (_, r), sel in zip(df.iterrows(), is_sel):
        label = f"{r['cv_f1']:.3f} ± {r['cv_f1_std']:.3f}"
        fig.add_annotation(x=1.06, y=r["model"], xref="x", yref="y", xanchor="left", showarrow=False,
                           text=f"<b>{label}</b>  · selected" if sel else label,
                           font=dict(color=t["ink"] if sel else t["muted"], size=12))
    layout = theme.plotly_layout(
        height=60 + 46 * len(df), bargap=0.4, showlegend=False,
        margin=dict(l=8, r=8, t=8, b=36),
    )
    layout["xaxis"] = dict(layout["xaxis"], range=[0, 1.42], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                           title=dict(text="Cross-validated F1 (1.0 = perfect)"), showgrid=True)
    layout["yaxis"] = dict(layout["yaxis"], showgrid=False,
                           tickfont=dict(color=t["ink"], size=13))
    fig.update_layout(**layout)
    return fig


def _importance_chart(importance: dict) -> go.Figure:
    t = theme.tokens()
    df = pd.DataFrame({"col": list(importance), "v": list(importance.values())})
    df["name"] = df["col"].map(lambda c: COLUMN_NAMES.get(c, c))
    df = df.sort_values("v", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["v"], y=df["name"], orientation="h",
        marker=dict(color=t["calm"], line_width=0),
        text=[f"{v:+.3f}" for v in df["v"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t["ink"], size=12),
        hovertemplate="%{y}<br>F1 drops by %{x:.3f} when shuffled<extra></extra>",
    ))
    lo, hi = float(df["v"].min()), float(df["v"].max())
    layout = theme.plotly_layout(height=60 + 40 * len(df), bargap=0.4, showlegend=False,
                                 margin=dict(l=8, r=8, t=8, b=36))
    layout["xaxis"] = dict(layout["xaxis"], range=[min(0, lo) - 0.02, hi * 1.25 + 0.01],
                           title=dict(text="Drop in F1 when this input is scrambled"), zeroline=True,
                           zerolinecolor=t["muted"])
    layout["yaxis"] = dict(layout["yaxis"], showgrid=False, tickfont=dict(color=t["ink"], size=13))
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


def _pr_block(s: dict) -> str:
    def box(label: str, value: float, hint: str) -> str:
        return (f'<div class="dw-inset"><p class="l">{escape(label)}</p><p class="v">{_pct(value)}</p>'
                f'<p class="h">{escape(hint)}</p></div>')

    return ('<div class="dw-pr">'
            + box("Accuracy", s["accuracy"], "Share of all rows labelled correctly.")
            + box("Precision", s["precision"], "When it warns of a storm, how often a storm really came.")
            + box("Recall", s["recall"], "Of the real storms, how many it caught.")
            + "</div>")


# ---------------------------------------------------------------- page

def render() -> None:
    m = data.metrics()
    st.html(_CSS)
    ho = m["holdout"]
    final, weather = ho["overall"], ho["weather_only_all_rows"]
    cv = m["cross_validation"]
    sel = m["selected"]
    n_train = m.get("cleaning", {}).get("rows_out")

    ui.show(ui.heading(
        "How good is the model, and can you trust it?",
        "Scores on data the model never trained on, how the algorithm was chosen, "
        "and what it can still do when the dust reading is missing.",
        eyebrow="Model",
    ))

    # ---- headline tiles
    ui.show(ui.tiles(
        ui.tile("Hold-out accuracy", _pct(final["accuracy"]),
                hint=f"{final['n']} rows the model never saw"),
        ui.tile("Hold-out F1", f"{final['f1']:.3f}",
                hint="Balance of catching storms and avoiding false alarms (1 = perfect)"),
        ui.tile("Cross-validated accuracy", _pct(cv["accuracy"]["mean"]),
                unit=f"± {cv['accuracy']['std'] * 100:.1f}",
                hint=f"Average over 25 train/test splits of {n_train or 'all'} rows"),
        ui.tile("Cross-validated F1", f"{cv['f1']['mean']:.3f}", unit=f"± {cv['f1']['std']:.3f}",
                hint="Same 25 splits; the ± shows how much it varies"),
        ui.tile("Weather-only accuracy", _pct(weather["accuracy"]),
                hint="Stress test: PM10 dust reading hidden from every row"),
        ui.tile("Weather-only F1", f"{weather['f1']:.3f}",
                hint="Forecast from temperature, humidity, wind, pressure, vegetation"),
    ))
    st.space("small")

    # ---- how the model decides
    with st.container(key="card_model_paths"):
        p, f = sel["primary"], sel["fallback"]
        ui.show(
            ui.heading("How the model decides",
                       "Every reading takes one of two paths, depending on whether a PM10 dust reading is present.",
                       eyebrow="Two paths")
            + '<div class="dw-paths">'
            f'<div class="dw-path"><p class="q">PM10 reading available</p>'
            f'<p class="a">{escape(p["model"])}</p>'
            '<p>Uses the dust reading plus weather, vegetation and governorate. '
            'Dust in the air is the clearest sign of a dust storm.</p>'
            f'<div class="chips">{ui.chip(f"Cross-validated F1 {p["cv_f1"]:.3f}")}{ui.chip("Main path")}</div></div>'
            f'<div class="dw-path weather"><p class="q">No PM10 reading</p>'
            f'<p class="a">{escape(f["model"])}</p>'
            '<p>Uses weather only: temperature, humidity, wind speed, pressure, vegetation (NDVI) and governorate.</p>'
            f'<div class="chips">{ui.chip(f"Cross-validated F1 {f["cv_f1"]:.3f}")}{ui.chip("Weather-only path")}</div></div>'
            '</div>'
            '<p class="dw-why"><b>Why two paths?</b> Filling a missing PM10 with the typical value would make '
            'every such row look like a storm, so those rows go to a model that never relied on PM10.</p>'
        )

    st.space("small")

    # ---- algorithm comparison
    ui.show(ui.heading(
        "How the algorithm was chosen",
        "Four algorithms were tested on each path with repeated 5-fold cross-validation on the training data "
        "(train on 4/5, test on the other 1/5, rotate, repeat). The highest F1 won; ties went to the simpler model.",
        eyebrow="Algorithm comparison",
    ))
    cols = st.columns(2, gap="medium")
    for col, branch, title in [(cols[0], "primary", "Path with PM10"), (cols[1], "fallback", "Weather-only path")]:
        with col, st.container(key=f"card_model_cmp_{branch}"):
            s = sel[branch]
            ui.show(
                '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap">'
                + ui.heading(title, "F1 per algorithm, readings-only features. Whiskers show ± one standard deviation.")
                + ui.pill(f"Selected: {s['model']}", "good") + "</div>"
            )
            st.plotly_chart(_comparison_chart(m["candidates"][branch], s["model"]),
                            theme=None, config=theme.PLOTLY_CONFIG, key=f"model_cmp_{branch}")

    with st.expander("See every algorithm and feature-set combination"):
        rows = pd.DataFrame(m["candidates"]["primary"] + m["candidates"]["fallback"])
        rows["Path"] = rows["branch"].map({"primary": "With PM10", "fallback": "Weather only"})
        rows["Feature set"] = rows["features"].map(lambda x: FEATURE_SET_NAMES.get(x, x))
        rows["Selected"] = [
            "Yes" if (r["model"] == sel[r["branch"]]["model"] and r["features"] == sel[r["branch"]]["features"]) else ""
            for _, r in rows.iterrows()
        ]
        table = rows[["Path", "model", "Feature set", "cv_f1", "cv_f1_std", "cv_accuracy", "cv_roc_auc", "Selected"]]
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "model": st.column_config.TextColumn("Algorithm"),
                "cv_f1": st.column_config.NumberColumn("F1", format="%.3f"),
                "cv_f1_std": st.column_config.NumberColumn("F1 ± std", format="%.3f"),
                "cv_accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                "cv_roc_auc": st.column_config.NumberColumn("ROC AUC", format="%.3f",
                                                            help="How well it ranks storms above calm days (1 = perfect)"),
            },
        )
        st.caption("Derived features: dust lift index (wind × bare ground) and aridity (temperature minus humidity). "
                   "Readings-only won or tied, so the simpler feature set was kept.")

    st.space("small")

    # ---- confusion matrices
    ui.show(ui.heading(
        "Right and wrong answers on the hold-out set",
        f"{final['n']} rows (20% of the data) were set aside before any training and scored once at the end.",
        eyebrow="Hold-out test",
    ))
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_model_cm_final"):
        ui.show(ui.heading("Final model", "PM10 used whenever it was present.")
                + _confusion(final["confusion_matrix"]) + _pr_block(final))
    with c2, st.container(key="card_model_cm_weather"):
        ui.show(ui.heading("Stress test: weather only", "Same rows, with the PM10 dust reading hidden from every one.")
                + _confusion(weather["confusion_matrix"]) + _pr_block(weather))

    st.space("small")

    # ---- permutation importance
    imp = m.get("weather_only_permutation_importance", {})
    if imp:
        ranked = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)
        (top, top_v), (second, second_v) = ranked[0], ranked[1]
        ratio = top_v / second_v if second_v > 0 else None
        reading = (f"{COLUMN_NAMES.get(top, top)} matters most: scrambling it lowers F1 by {top_v:.3f}"
                   + (f", about {ratio:.0f}x more than {COLUMN_NAMES.get(second, second).lower()}, the next most useful input."
                      if ratio and ratio >= 1.5 else f", followed by {COLUMN_NAMES.get(second, second).lower()}.")
                   + " Values near zero mean the forecast barely uses that input.")
        with st.container(key="card_model_importance"):
            ui.show(ui.heading(
                "What drives the weather-only forecast",
                "Each input was scrambled in turn on the hold-out rows; the bigger the drop in F1, the more the model relies on it.",
                eyebrow="Permutation importance",
            ))
            st.plotly_chart(_importance_chart(imp), theme=None, config=theme.PLOTLY_CONFIG, key="model_importance")
            ui.show(f'<p class="dw-sub" style="color:var(--ink)">{escape(reading)}</p>')

    st.space("small")

    # ---- honest note
    measured = ho.get("pm10_measured_rows", {})
    ui.show(
        '<div class="dw-card dw-note">'
        + ui.heading("An honest note on these scores", eyebrow="Read this before the 100%")
        + "<p>PM10 is a measurement of dust in the air, so it is close to measuring the answer directly. "
        f"In the training data every calm day had a lower PM10 than every storm day, which is why the path with PM10 "
        f"scores {_pct(measured.get('accuracy', final['accuracy']))} on the hold-out set. That is expected, not a sign of a leak or a trick.</p>"
        f"<p>The weather-only numbers are the real test of forecasting skill: with no dust reading at all, the model is right "
        f"{_pct(weather['accuracy'])} of the time (F1 {weather['f1']:.3f}). That is the score to expect for a forecast "
        "made before dust is measured, or where no sensor exists.</p>"
        "<p>The data set is small (a few hundred rows, five governorates), so treat these as estimates, not guarantees.</p>"
        "</div>"
    )
