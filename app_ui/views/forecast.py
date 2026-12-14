"""Forecast page: pick a governorate, set today's readings, see the dust storm risk and why."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_ui import components as ui
from app_ui import data, theme
from dustcore import config as C
from dustcore.features import add_features

WEATHER = C.WEATHER_COLS                      # the five weather / vegetation inputs
SS = st.session_state
# Friendly names for engineered model columns, in case the model uses them.
EXTRA_LABELS = {"Dust_Lift_Index": "Dust lift (wind over bare soil)",
                "Aridity_Index": "Dryness (temperature minus humidity)", "Month": "Month"}

SCENARIOS = {   # key -> (button label, icon, which training rows to take the median of)
    "calm": ("Calm day", ":material/wb_sunny:", 0),
    "typical": ("Typical day", ":material/partly_cloudy_day:", None),
    "storm": ("Storm day", ":material/storm:", 1),
}

ADVICE = {
    "Low": "Normal day. Outdoor work, travel and field work can go ahead as planned.",
    "Moderate": ("Stay alert. People with asthma should keep a mask close, drivers should check "
                 "visibility before long trips, and farmers can cover stored grain and seedlings."),
    "High": ("Limit time outdoors and wear a mask. Expect poor visibility on the roads. "
             "Bring livestock under shelter and protect crops and equipment."),
}
VERDICT = {"Low": "unlikely", "Moderate": "possible", "High": "likely"}

CSS = """<style>
.fc-hero-top{display:flex;justify-content:space-between;align-items:flex-start;gap:.6rem;flex-wrap:wrap}
.fc-hero-main{display:flex;align-items:flex-end;gap:1rem;flex-wrap:wrap;margin:.7rem 0 .2rem}
.fc-hero-main .cap{font-size:.95rem;color:var(--muted);margin:0 0 .45rem}
.fc-say{font-size:1.2rem;font-weight:600;color:var(--ink);margin:.6rem 0 .5rem;line-height:1.35;text-wrap:balance}
.fc-advice{display:flex;gap:.6rem;align-items:flex-start;font-size:.93rem;color:var(--ink);line-height:1.45;
  background:color-mix(in srgb,var(--surface) 70%,transparent)}
.fc-advice b{font-weight:600;white-space:nowrap}
.fc-scale{position:relative;margin:1.4rem 0 .3rem}
.fc-scale .track{position:relative;height:12px;border-radius:999px;background:var(--surface2);overflow:hidden}
.fc-scale .fill{position:absolute;inset:0 auto 0 0;border-radius:999px;background:var(--storm)}
.fc-scale .zone{position:absolute;top:0;bottom:0}
.fc-scale .tick{position:absolute;top:-5px;height:22px;width:2px;background:var(--ink);opacity:.55;transform:translateX(-50%)}
.fc-scale .dot{position:absolute;top:6px;width:20px;height:20px;border-radius:50%;background:var(--surface);
  border:4px solid var(--ink);transform:translate(-50%,-50%);box-shadow:var(--shadow)}
.fc-scale .labels{position:relative;height:2.4rem;margin-top:.35rem;font-size:.78rem;color:var(--muted)}
.fc-scale .labels span{position:absolute;transform:translateX(-50%);white-space:nowrap;text-align:center;line-height:1.25}
.fc-scale .labels span.l{transform:none}
.fc-scale .labels span.r{transform:translateX(-100%)}
.fc-scale .labels b{color:var(--ink);font-weight:600}
.fc-rows{display:flex;flex-direction:column;gap:.2rem}
.fc-row{display:grid;grid-template-columns:minmax(120px,1.1fr) minmax(80px,.7fr) 1.8fr minmax(96px,.8fr);
  gap:.9rem;align-items:center;padding:.6rem 0;border-bottom:1px solid var(--line)}
.fc-row:last-child{border-bottom:none}
.fc-row .n{font-size:.9rem;color:var(--muted)}
.fc-row .v{font-size:1.05rem;font-weight:600;color:var(--ink);text-align:right;white-space:nowrap}
.fc-row .v small{font-size:.8rem;font-weight:500;color:var(--muted);margin-left:.15rem}
.fc-row .t{font-size:.8rem;color:var(--muted);margin:0;white-space:nowrap}
.fc-legend{display:flex;gap:1rem;flex-wrap:wrap;font-size:.8rem;color:var(--muted);margin-top:.2rem}
.fc-legend i{display:inline-block;vertical-align:middle;margin-right:.35rem}
.fc-legend .sw{width:22px;height:8px;border-radius:999px;background:var(--calm)}
.fc-legend .mk{width:4px;height:14px;border-radius:2px;background:var(--ink)}
.fc-note{font-size:.85rem;color:var(--muted);margin:.1rem 0 0;line-height:1.45}
.fc-lead{font-size:.95rem;color:var(--ink);margin:.1rem 0;line-height:1.5}
.st-key-fc_scen button{border-radius:999px;background:var(--surface2);border:1px solid var(--line);color:var(--ink)}
.st-key-fc_scen button:hover{border-color:var(--calm);color:var(--calm)}
.st-key-fc_governorate button{border-radius:999px}
@media (min-width:768px){[data-testid="stColumn"]:has(.st-key-card_fc_inputs){position:sticky;top:1rem;align-self:flex-start}}
@media (max-width:640px){.fc-row{grid-template-columns:1fr auto;gap:.35rem .8rem}.fc-row .m{grid-column:1 / -1}
  .fc-row .t{grid-column:1 / -1;margin-top:-.15rem}}
</style>"""


# ---------------------------------------------------------------- reference values
@st.cache_data
def _scenario_values() -> dict:
    """{governorate: {scenario: {column: value}}} from medians of past records."""
    df = data.train_clean()
    overall = {s: df if cls is None else df[df[C.TARGET] == cls] for s, (_, _, cls) in SCENARIOS.items()}
    out = {}
    for gov in data.GOVERNORATES:
        g = df[df[C.GOV_COL] == gov]
        out[gov] = {}
        for s, (_, _, cls) in SCENARIOS.items():
            rows = g if cls is None else g[g[C.TARGET] == cls]
            if rows.empty:
                rows = overall[s]
            med = rows[WEATHER].median()
            fill = overall[s][WEATHER].median()
            out[gov][s] = {c: _snap(c, med[c] if pd.notna(med[c]) else fill[c]) for c in WEATHER}
    return out


def _snap(col: str, value: float) -> float:
    """Round to the slider step and keep inside the slider range."""
    _, _, lo, hi, step = data.INPUTS[col]
    v = round(round(float(value) / step) * step, 4)
    return float(min(hi, max(lo, v)))


# ---------------------------------------------------------------- state
def _key(col: str) -> str:
    return f"fc_{col}"


def _apply_scenario(name: str) -> None:
    gov = SS.get("fc_governorate") or data.GOVERNORATES[0]
    for col, v in _scenario_values()[gov][name].items():
        SS[_key(col)] = v


def _init_state() -> None:
    if SS.get("fc_governorate") not in data.GOVERNORATES:
        SS["fc_governorate"] = "Baghdad"
    typical = _scenario_values()[SS["fc_governorate"]]["typical"]
    for col in WEATHER:               # first visit: start from that governorate's typical day
        if _key(col) not in SS:
            SS[_key(col)] = typical[col]


# ---------------------------------------------------------------- explanation maths
def _pipeline():
    model = data.bundle()["model"]
    return getattr(model, "fallback_", model)      # tolerate the older two-branch model


def _contributions(record: dict) -> tuple[pd.DataFrame, float] | None:
    """Exact logistic regression terms: coefficient x standardized value, governorate grouped.

    Returns None when the classifier is not linear (no coef_)."""
    pipe = _pipeline()
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    numeric = list(prep.transformers_[0][2])
    X = add_features(pd.DataFrame([record]))
    for col in numeric + [C.GOV_COL]:
        if col not in X.columns:
            X[col] = np.nan
    z = prep.transform(X)
    z = np.asarray(z.toarray() if hasattr(z, "toarray") else z, dtype=float)[0]
    terms = np.asarray(clf.coef_).ravel() * z
    rows = []
    for i, col in enumerate(numeric):           # numeric block comes first in the ColumnTransformer
        if col in data.INPUTS:
            label = f"{data.INPUTS[col][0]}<br><span style='color:{theme.tokens()['muted']}'>{_fmt(col, record[col])}</span>"
        else:
            label = EXTRA_LABELS.get(col, col.replace("_", " "))
        rows.append({"col": col, "label": label, "value": float(terms[i])})
    rows.append({"col": C.GOV_COL, "label": f"Location<br><span style='color:{theme.tokens()['muted']}'>{record[C.GOV_COL]}</span>",
                 "value": float(terms[len(numeric):].sum())})
    return pd.DataFrame(rows), float(np.ravel(clf.intercept_)[0])


def _pct(p: float) -> str:
    """Percentage text that never claims certainty."""
    v = p * 100
    if v > 99:
        return "&gt;99"
    if v < 1:
        return "&lt;1"
    return f"{v:.0f}"


def _fmt(col: str, v: float, unit: bool = True) -> str:
    _, u, *_ = data.INPUTS[col]
    s = f"{v:.2f}" if col == "NDVI_Index" else f"{v:g}"
    return f"{s} {u}" if unit and u else s


# ---------------------------------------------------------------- page
def render() -> None:
    st.html(CSS)
    _init_state()

    left, right = st.columns([5, 7], gap="medium")
    with left:
        record = _inputs_card()
    res = data.run_predict(record).iloc[0]
    with right:
        _hero(record, res)
        _why(record, float(res["Probability"]))
        _compare(record)


def _inputs_card() -> dict:
    with st.container(key="card_fc_inputs"):
        ui.show(ui.heading("Today's conditions",
                           "Pick a place and set today's readings. The result updates as you go."))
        gov = st.pills("Governorate", data.GOVERNORATES, key="fc_governorate", required=True,
                       persist_state="session")
        st.html(f'<p class="fc-note" style="margin:.4rem 0 -.2rem"><b style="color:var(--ink)">Quick fill</b>'
                f' with past readings from {escape(gov)}</p>')
        with st.container(horizontal=True, key="fc_scen", gap="small"):
            for name, (label, icon, _) in SCENARIOS.items():
                st.button(label, icon=icon, key=f"fc_btn_{name}", on_click=_apply_scenario, args=(name,),
                          help=f"Fill every slider with the median of past {label.lower()} records in {gov}")
        st.space("small")

        record = {C.GOV_COL: gov}
        for col in WEATHER:
            label, unit, lo, hi, step = data.INPUTS[col]
            fmt = "%.2f" if col == "NDVI_Index" else ("%.1f" if step < 1 else "%.0f")
            hint = ("How green the ground is, from satellite images. 0 = bare soil or sand, "
                    "1 = dense vegetation." if col == "NDVI_Index" else None)
            record[col] = st.slider(f"{label} ({unit})" if unit else label, lo, hi, step=step,
                                    format=fmt + (f" {unit.replace('%', '%%')}" if unit else ""), key=_key(col), help=hint,
                                    persist_state="session")

    return record


def _hero(record: dict, res: pd.Series) -> None:
    gov, p, level = record[C.GOV_COL], float(res["Probability"]), res["Risk_Level"]
    with st.container(key="hero_fc_result"):
        ui.show(f"""
<div class="fc-hero-top"><p class="dw-eyebrow">Dust storm risk today, {escape(gov)}</p></div>
<div class="fc-hero-main">
  <div><div class="dw-big">{_pct(p)}<small>%</small></div><p class="cap">chance of a dust storm</p></div>
  <div style="margin-bottom:.55rem">{ui.risk_pill(level)}</div>
</div>
<p class="fc-say">A dust storm is {VERDICT[level]} in {escape(gov)} with these conditions.</p>
<div class="dw-inset fc-advice"><b>What to do</b><span>{escape(ADVICE[level])}</span></div>
{_prob_scale(p)}""")


def _prob_scale(p: float) -> str:
    pct = max(0.0, min(100.0, p * 100))
    return f"""
<div class="fc-scale" role="img" aria-label="Chance {_pct(p)} percent. Low below 40, moderate 40 to 75, high from 75.">
  <div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div>
  <div class="tick" style="left:40%"></div><div class="tick" style="left:75%"></div>
  <div class="dot" style="left:{min(98.5, max(1.5, pct)):.1f}%"></div>
  <div class="labels">
    <span class="l" style="left:0">0%<br>Low</span>
    <span style="left:40%"><b>40%</b><br>Moderate from here</span>
    <span style="left:75%"><b>75%</b><br>High</span>
  </div>
</div>"""


def _why(record: dict, p: float) -> None:
    t = theme.tokens()
    result = _contributions(record)
    if result is None:
        with st.container(key="card_fc_why"):
            ui.show(ui.heading("Why this result", "The model combines all five readings and the location. "
                               "Its inner workings cannot be split into simple per-reading effects, so see "
                               "the comparison below for how today differs from a typical day."))
        return
    contrib, intercept = result
    base = 1 / (1 + np.exp(-intercept))
    contrib = contrib.reindex(contrib["value"].abs().sort_values().index)   # biggest at the top
    top = contrib.iloc[-1]
    with st.container(key="card_fc_why"):
        ui.show(ui.heading("Why this result",
                           "How much each reading pushes the risk up or down, compared with an average "
                           "day in all past records."))
        colors = [t["storm"] if v > 0 else t["calm"] for v in contrib["value"]]
        fig = go.Figure(go.Bar(
            x=contrib["value"], y=contrib["label"], orientation="h", marker=dict(color=colors, line_width=0),
            text=[f"{v:+.1f}" for v in contrib["value"]], textposition="outside", cliponaxis=False,
            textfont=dict(color=t["ink"], size=12),
            hovertemplate="%{x:+.2f}<extra></extra>"))
        lim = max(0.5, float(contrib["value"].abs().max())) * 1.45
        fig.update_layout(**theme.plotly_layout(
            height=60 + 48 * len(contrib), margin=dict(l=8, r=8, t=8, b=36), showlegend=False, bargap=0.45,
            xaxis=dict(range=[-lim, lim], zeroline=True, zerolinecolor=t["muted"], zerolinewidth=1,
                       gridcolor=t["line"], tickfont=dict(color=t["muted"], size=11),
                       title=dict(text="← lowers the risk      raises the risk →",
                                  font=dict(color=t["muted"], size=12))),
            yaxis=dict(tickfont=dict(color=t["ink"], size=12.5), automargin=True, showgrid=False)))
        st.plotly_chart(fig, theme=None, config=theme.PLOTLY_CONFIG, key="fc_contrib_chart")
        ui.show(f'<p class="fc-lead">{escape(_driver_sentence(top, record))}</p>'
                f'<p class="fc-note">An average day starts at {_pct(base)}%. Orange bars raise that chance, '
                f'blue bars lower it, and together they bring it to {_pct(p)}%. Each number is the '
                'model\'s weight for that reading times how far the reading is from average.</p>')


def _driver_sentence(top: pd.Series, record: dict) -> str:
    up = top["value"] > 0
    if top["col"] == C.GOV_COL:
        gov = record[C.GOV_COL]
        return (f"The biggest factor is the location: dust storms are {'common' if up else 'less common'} "
                f"in {gov}, which {'raises' if up else 'lowers'} the risk.")
    if top["col"] not in data.INPUTS:
        name = EXTRA_LABELS.get(top["col"], top["col"]).lower()
        return f"The biggest factor is {name}, which {'raises' if up else 'lowers'} the risk the most."
    label = data.INPUTS[top["col"]][0].lower()
    return (f"The biggest factor is {label}: at {_fmt(top['col'], record[top['col']])} it "
            f"{'raises' if up else 'lowers'} the risk the most.")


def _compare(record: dict) -> None:
    gov = record[C.GOV_COL]
    typical = _scenario_values()[gov]["typical"]
    cols = WEATHER
    rows = []
    for col in cols:
        label, unit, lo, hi, _ = data.INPUTS[col]
        v = float(record[col])
        u = f"<small>{escape(unit)}</small>" if unit else ""
        rows.append(f"""<div class="fc-row"><span class="n">{escape(label)}</span>
<span class="v">{escape(_fmt(col, v, unit=False))}{u}</span>
<div class="m">{ui.meter(v, lo, hi, marker=typical[col])}</div>
<p class="t">Typical {escape(_fmt(col, typical[col]))}</p></div>""")
    with st.container(key="card_fc_compare"):
        ui.show(ui.heading(f"Compared with a typical day in {gov}",
                           "Your readings next to the middle value of past records there."))
        ui.show(f"""<div class="fc-rows">{''.join(rows)}</div>
<div class="fc-legend"><span><i class="sw"></i>Your reading, on the slider's full range</span>
<span><i class="mk"></i>Typical day in {escape(gov)} (median of past records)</span></div>""")
