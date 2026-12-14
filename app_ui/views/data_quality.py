"""Data quality: what was wrong with the raw training file and how it was cleaned, step by step."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app_ui import components as ui
from app_ui import data
from app_ui import theme
from dustcore import config as C
from dustcore.cleaning import clean as run_clean, normalize_governorate

_CSS = """<style>
.dq-steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.dq-step{background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:18px 18px 16px;
  box-shadow:var(--shadow);display:flex;flex-direction:column;gap:.5rem;min-width:0}
.dq-step .top{display:flex;align-items:center;gap:.6rem}
.dq-step .num{flex:none;width:30px;height:30px;border-radius:999px;background:var(--ink);color:var(--surface);
  display:flex;align-items:center;justify-content:center;font-weight:600;font-size:.9rem}
.dq-step .name{font-weight:600;color:var(--ink);font-size:1.02rem;line-height:1.25}
.dq-step .count{font-size:2rem;font-weight:600;color:var(--ink);line-height:1;letter-spacing:-.02em}
.dq-step .count small{font-size:.85rem;font-weight:500;color:var(--muted);margin-left:.3rem;letter-spacing:0}
.dq-step p{margin:0;font-size:.88rem;line-height:1.45;color:var(--ink)}
.dq-step p span{color:var(--muted);font-weight:600;font-size:.75rem;letter-spacing:.05em;text-transform:uppercase;display:block}
.dq-raw{display:inline-flex;align-items:center;gap:.3rem;background:var(--surface2);border-radius:999px;
  padding:.15rem .6rem;color:var(--ink);white-space:pre;unicode-bidi:isolate;font-size:.86rem;margin:2px 4px 2px 0}
.dq-raw em{font-style:normal;color:var(--muted);font-size:.78rem}
.dq-raw .sp{color:var(--storm);font-weight:700}
.dq-list{margin:.4rem 0 0;padding:0;list-style:none;display:flex;flex-direction:column;gap:.7rem}
.dq-list li{display:grid;grid-template-columns:26px 1fr;gap:.6rem;font-size:.92rem;line-height:1.45;color:var(--ink)}
.dq-list li i{font-style:normal;width:26px;height:26px;border-radius:999px;background:var(--good-bg);color:var(--good-ink);
  display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.8rem}
.dq-list li span{color:var(--muted)}
.dq-why{font-size:.92rem;color:var(--ink);line-height:1.5;margin:0}
.dq-bad{color:var(--storm);font-weight:600}
</style>"""


def _label(col: str) -> str:
    lab, unit = data.INPUTS[col][0], data.INPUTS[col][1]
    return f"{lab} ({unit})" if unit else lab


def _num(v: float) -> str:
    return f"{v:g}"


def _show_spelling(s) -> str:
    """Raw spelling made visible: spaces become a marked dot, so 'Basra ' is not mistaken for 'Basra'."""
    if pd.isna(s):
        return '<span>(empty)</span>'
    txt = "".join('<span class="sp">·</span>' if ch == " " and (i == 0 or i == len(s) - 1) else escape(ch)
                  for i, ch in enumerate(str(s)))
    return f'<span dir="auto">{txt}</span>'


def _dedup(raw: pd.DataFrame) -> pd.DataFrame:
    """Step 1 exactly as dustcore.cleaning.clean does it."""
    return raw.drop_duplicates().drop_duplicates(subset=C.ID_COL).reset_index(drop=True)


@st.cache_data
def _report() -> dict:
    """Cleaning report recomputed from the raw file, so the page never depends on a half-written metrics.json."""
    return run_clean(data.train_raw(), drop_duplicates=True)[1]


def _cleaning() -> dict:
    rep = dict(_report())
    try:
        saved = data.metrics().get("cleaning") or {}
    except Exception:
        saved = {}
    for k, v in saved.items():   # fill anything the live report lacks
        rep.setdefault(k, v)
    return rep


def _valid_ranges() -> dict:
    try:
        saved = (data.metrics().get("reference") or {}).get("valid_ranges") or {}
    except Exception:
        saved = {}
    return {c: tuple(saved.get(c, C.VALID_RANGES[c])) for c in C.NUMERIC_COLS}


def _strip_chart(df: pd.DataFrame) -> go.Figure:
    """One panel per column, raw values (after step 1) with the impossible ones marked."""
    t = theme.tokens()
    cols = C.NUMERIC_COLS
    ncol = 3
    nrow = -(-len(cols) // ncol)
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[_label(c) for c in cols],
                        horizontal_spacing=0.1, vertical_spacing=0.14)
    rng = np.random.default_rng(7)
    base_axis = theme.plotly_layout()["yaxis"]
    for k, c in enumerate(cols):
        i = k + 1
        pos = dict(row=k // ncol + 1, col=k % ncol + 1)
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        low, high = C.VALID_RANGES[c]
        bad = (v < low) | (v > high)
        jit = rng.uniform(-0.35, 0.35, len(v))
        fig.add_trace(go.Scatter(
            x=jit[~bad.values], y=v[~bad], mode="markers", name="Plausible value",
            marker=dict(size=5, color=t["calm"], opacity=0.45), legendgroup="ok", showlegend=i == 1,
            hovertemplate=f"{escape(data.INPUTS[c][0])}: %{{y}}<extra></extra>"), **pos)
        fig.add_trace(go.Scatter(
            x=jit[bad.values] * 0.4 - 0.2, y=v[bad], mode="markers", name="Impossible value (set to missing)",
            marker=dict(size=10, color=t["storm"], line=dict(color=t["surface"], width=1.5)),
            legendgroup="bad", showlegend=i == 1, cliponaxis=False,
            hovertemplate=f"{escape(data.INPUTS[c][0])}: %{{y}} (outside {_num(low)} to {_num(high)})<extra></extra>"),
            **pos)
        uniq = v[bad].value_counts().sort_index()
        if len(uniq):
            fig.add_trace(go.Scatter(
                x=[0.1] * len(uniq), y=uniq.index.tolist(), mode="text", showlegend=False, hoverinfo="skip",
                text=[_num(x) + (f" ×{n}" if n > 1 else "") for x, n in uniq.items()],
                textposition="middle right", textfont=dict(color=t["ink"], size=11), cliponaxis=False),
                **pos)
        # Edges of the valid range that fall inside the panel, as thin dashed lines.
        top, bottom = max(v.max(), high if bad.any() else v.max()), min(v.min(), low if bad.any() else v.min())
        for edge in (low, high):
            if bottom <= edge <= top:
                fig.add_hline(y=edge, line=dict(color=t["muted"], width=1, dash="dot"), **pos)
        fig.update_xaxes(range=[-0.5, 1.0], visible=False, fixedrange=True, **pos)
        fig.update_yaxes(dict(base_axis), fixedrange=True, automargin=True, **pos)
    fig.update_layout(**theme.plotly_layout(height=640, margin=dict(l=40, r=8, t=80, b=8)))
    fig.update_layout(legend=dict(y=1.08))
    fig.update_annotations(font=dict(color=t["muted"], size=12))
    return fig


def _missing_chart(before: dict, after: dict) -> go.Figure:
    t = theme.tokens()
    cols = C.NUMERIC_COLS
    labels = [data.INPUTS[c][0] for c in cols]
    b = [before.get(c, 0) for c in cols]
    added = [after.get(c, 0) - before.get(c, 0) for c in cols]
    total = [after.get(c, 0) for c in cols]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=b, orientation="h", name="Missing in the raw file",
                         marker=dict(color=t["calm"]), hovertemplate="%{y}: %{x} empty cells<extra></extra>"))
    fig.add_trace(go.Bar(y=labels, x=added, orientation="h", name="Impossible, set to missing in step 3",
                         marker=dict(color=t["storm"]), text=[f"{x}" for x in total],
                         textposition="outside", textfont=dict(color=t["ink"], size=12), cliponaxis=False,
                         hovertemplate="%{y}: %{x} impossible values<extra></extra>"))
    base = theme.plotly_layout()
    fig.update_layout(**theme.plotly_layout(
        barmode="stack", height=320, margin=dict(l=8, r=30, t=40, b=8), bargap=0.4,
        legend=dict(base["legend"], traceorder="normal"),
        xaxis=dict(base["xaxis"], title=dict(text="Missing cells (total shown at the end of each bar)"),
                   range=[0, max(total) * 1.15 if total else 1], fixedrange=True, automargin=True),
        yaxis=dict(base["yaxis"], autorange="reversed", fixedrange=True, showgrid=False, automargin=True),
    ))
    return fig


def render() -> None:
    st.html(_CSS)
    cl = _cleaning()
    valid = _valid_ranges()
    raw = data.train_raw()
    dedup = _dedup(raw)
    clean = data.train_clean()

    impossible = sum(cl["outliers_set_to_nan"].values())
    miss_before = sum(cl["missing_before"].values())
    miss_after = sum(cl["missing_after_outlier_removal"].values())
    weather = [c for c in getattr(C, "WEATHER_COLS", C.NUMERIC_COLS) if c in cl["missing_after_outlier_removal"]]
    miss_model = sum(cl["missing_after_outlier_removal"][c] for c in weather)
    context_only = [c for c in C.NUMERIC_COLS if c not in weather]
    total_cells = cl["rows_out"] * len(C.NUMERIC_COLS)

    # ---------- summary ----------
    ui.show(ui.heading("What was wrong with the raw data, and how we fixed it",
                       "The training file had four kinds of problems. Each was found by a rule, counted, "
                       "and fixed in the same order every time the model is trained.",
                       eyebrow="Data quality"))
    ui.show(ui.tiles(
        ui.tile("Rows", f"{cl['rows_in']} → {cl['rows_out']}", hint="before and after cleaning"),
        ui.tile("Duplicates removed", f"{cl['duplicates_removed']}", hint="repeated records"),
        ui.tile("Governorate spellings", f"{cl['governorate_spellings_before']} → {cl['governorate_spellings_after']}",
                hint=f"{cl['governorate_values_fixed']} cells rewritten"),
        ui.tile("Impossible values", f"{impossible}", hint="turned into missing"),
        ui.tile("Missing cells", f"{miss_after}", hint=f"{miss_after / total_cells:.1%} of all numeric cells"),
    ))
    st.space("small")
    st.html('<div style="display:flex;gap:.5rem;flex-wrap:wrap">'
            + ui.pill(f"{cl.get('governorate_unknown', 0)} unknown governorates left", "good" if not cl.get("governorate_unknown") else "warning")
            + ui.pill("0 impossible values left", "good")
            + ui.pill("No rows lost to bad values", "good") + "</div>")

    # ---------- the four steps ----------
    st.space("medium")
    ui.show(ui.heading("The four cleaning steps, in order", "Each step runs on the output of the one before it."))
    st.space("small")
    worst = {c: n for c, n in cl["outliers_set_to_nan"].items() if n}
    steps = [
        ("Remove duplicates", cl["duplicates_removed"], "rows removed",
         "The same station-day appeared twice. Copies would count twice in training and could land "
         "in both the training and the test part.",
         "Dropped exact copies and repeated Record_IDs, keeping the first."),
        ("Unify governorate names", cl["governorate_values_fixed"], "cells rewritten",
         f"{cl['governorate_spellings_before']} spellings for {cl['governorate_spellings_after']} places: "
         "mixed case, trailing spaces, underscores and Arabic names.",
         "Each spelling is lower-cased, spaces tidied, then looked up in a list of known names."),
        ("Turn impossible values into missing", impossible, "values blanked",
         "Readings no sensor can produce, such as "
         + ", ".join(f"{_label(c).split(' (')[0].lower()}" for c in worst) + " far outside physical limits.",
         "Any value outside its valid range becomes an empty cell. The rest of the row is kept."),
        ("Fill missing values", miss_model, "weather cells filled",
         f"{miss_before} cells were empty in the file, plus the {impossible} blanked in step 3.",
         "Each empty weather cell gets the column median, learned from training rows only, inside the model pipeline."
         + (f" {', '.join(data.INPUTS[c][0] for c in context_only)} is not a model input, so its gaps are just left empty."
            if context_only else "")),
    ]
    cards = "".join(
        f'<div class="dq-step"><div class="top"><div class="num">{i}</div><div class="name">{escape(n)}</div></div>'
        f'<div class="count">{c}<small>{escape(u)}</small></div>'
        f'<p><span>Problem</span>{escape(prob)}</p><p><span>What we did</span>{escape(fix)}</p></div>'
        for i, (n, c, u, prob, fix) in enumerate(steps, start=1))
    ui.show(f'<div class="dq-steps">{cards}</div>')

    # ---------- step 2 detail: spellings ----------
    st.space("medium")
    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(key="card_dq_spellings"):
        ui.show(ui.heading("Step 2: every governorate spelling found",
                           f"{cl['governorate_spellings_before']} spellings after step 1, each mapped to one of "
                           f"{cl['governorate_spellings_after']} names. An orange dot marks a hidden space at the end."))
        counts = dedup[C.GOV_COL].value_counts(dropna=False)
        tab = pd.DataFrame({"raw": counts.index, "n": counts.values})
        tab["canon"] = tab["raw"].map(normalize_governorate)
        tab["exact"] = tab["raw"] == tab["canon"]
        rows = ""
        for canon, g in tab.groupby("canon", sort=True):
            g = g.sort_values(["exact", "n"], ascending=[False, False])
            chips = "".join(f'<span class="dq-raw">{_show_spelling(r.raw)}<em>{r.n}</em></span>'
                            for r in g.itertuples())
            fixed = int(g.loc[~g["exact"], "n"].sum())
            rows += (f'<tr><td><b>{escape(canon)}</b></td><td>{chips}</td>'
                     f'<td class="num">{fixed}</td></tr>')
        ui.show(f'<div class="dw-scroll"><table class="dw-table"><thead><tr><th>Mapped to</th>'
                f'<th>Spellings in the file (rows)</th><th class="num">Rows fixed</th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>')
        st.caption("The first spelling in each row is already correct. Arabic names are matched to the same five names.")

    # ---------- step 3 detail: impossible values ----------
    with right, st.container(key="card_dq_ranges"):
        ui.show(ui.heading("Step 3: valid range of each measurement",
                           "A reading outside its range cannot be real. It is a sensor or typing error."))
        rows = ""
        for c in C.NUMERIC_COLS:
            low, high = valid[c]
            v = pd.to_numeric(dedup[c], errors="coerce")
            bad = sorted(v[(v < low) | (v > high)].tolist())
            found = (f'<span class="dq-bad">{escape(", ".join(_num(x) for x in bad))}</span>'
                     if bad else '<span class="dw-muted">none</span>')
            rows += (f'<tr><td>{escape(_label(c))}</td><td class="num" style="white-space:nowrap">{_num(low)} to {_num(high)}</td>'
                     f'<td>{found}</td><td class="num">{len(bad)}</td></tr>')
        ui.show(f'<div class="dw-scroll"><table class="dw-table"><thead><tr><th>Measurement</th>'
                f'<th class="num">Valid range</th><th>Impossible values found</th><th class="num">Count</th>'
                f'</tr></thead><tbody>{rows}</tbody></table></div>')
        st.space("small")
        ui.show('<div class="dw-inset"><p class="dw-eyebrow">Why blank the value, not delete the row?</p>'
                '<p class="dq-why" style="margin-top:.35rem">Only one reading in the row is broken. The other '
                'readings and the storm label are still good, so deleting the whole row would throw away real '
                'information. The blank cell is then filled in step 4, like any other missing value.</p></div>')

    with st.container(key="card_dq_strip"):
        ui.show(ui.heading("Raw values per measurement",
                           "Every reading in the file after step 1. Each panel has its own scale. "
                           "Dotted lines are the edges of the valid range."))
        st.plotly_chart(_strip_chart(dedup), theme=None, config=theme.PLOTLY_CONFIG, key="dq_strip")

    # ---------- missing values ----------
    st.space("medium")
    miss, leak = st.columns([1.2, 1], gap="medium")
    with miss, st.container(key="card_dq_missing"):
        ui.show(ui.heading("Missing values per measurement",
                           "Empty cells in the file, plus the impossible values blanked in step 3. "
                           "The weather gaps are filled in step 4."))
        st.plotly_chart(_missing_chart(cl["missing_before"], cl["missing_after_outlier_removal"]),
                        theme=None, config=theme.PLOTLY_CONFIG, key="dq_missing")
        st.caption(f"About {miss_before / total_cells:.0%} of each numeric column was empty in the raw file. "
                   "Filling uses the median, the middle value, because it is not pulled around by extreme readings. "
                   "PM10 is shown for context; the forecast does not use it.")
    with leak, st.container(key="card_dq_leak"):
        ui.show(ui.heading("How leakage is avoided",
                           "Leakage means the model sees test information while it learns, "
                           "which makes its scores look better than they really are."))
        items = [
            ("Duplicates are removed before the data is split.",
             "A copy cannot sit in training and in testing at the same time."),
            ("Record_ID is never used as a feature.",
             "It is a label for the row, not a weather reading."),
            ("Median filling, scaling and name encoding are fitted inside each training fold.",
             "Their numbers come from training rows only, never from the rows being scored."),
            ("The split is stratified.",
             "Training and test parts keep the same share of storm days."),
        ]
        lis = "".join(f'<li><i aria-hidden="true">✓</i><div>{escape(a)} <span>{escape(b)}</span></div></li>'
                      for a, b in items)
        ui.show(f'<ul class="dq-list">{lis}</ul>')

    # ---------- before / after peek ----------
    st.space("medium")
    with st.container(key="card_dq_peek"):
        ui.show(ui.heading("Before and after: rows that had problems",
                           "The same records in the raw file and after cleaning. Empty weather cells are filled "
                           "later, inside the model, so they still show as empty here. A dot marks a hidden space. None means empty."))
        r = dedup.copy()
        num = r[C.NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
        bad_name = r[C.GOV_COL].map(normalize_governorate) != r[C.GOV_COL]
        bad_val = pd.concat([(num[c] < valid[c][0]) | (num[c] > valid[c][1]) for c in C.NUMERIC_COLS], axis=1).any(axis=1)
        missing = num.isna().any(axis=1)
        pick = pd.concat([r[bad_val].head(3), r[bad_name & ~bad_val].head(2), r[missing & ~bad_val & ~bad_name].head(1)])
        ids = pick[C.ID_COL].tolist()
        show_cols = [C.ID_COL, C.GOV_COL] + C.NUMERIC_COLS
        before = raw[raw[C.ID_COL].isin(ids)].drop_duplicates(subset=C.ID_COL).set_index(C.ID_COL).loc[ids].reset_index()[show_cols]
        after = clean.set_index(C.ID_COL).loc[ids].reset_index()[show_cols]
        cfg = {c: st.column_config.NumberColumn(_label(c), format="%.3f" if c == "NDVI_Index" else "%.1f")
               for c in C.NUMERIC_COLS}
        cfg[C.ID_COL] = st.column_config.TextColumn("Record")
        cfg[C.GOV_COL] = st.column_config.TextColumn("Governorate")
        t = theme.tokens()
        mark = f"color:{t['storm']};font-weight:600"

        def flag_raw(frame: pd.DataFrame) -> pd.DataFrame:
            out = pd.DataFrame("", index=frame.index, columns=frame.columns)
            out[C.GOV_COL] = np.where(frame[C.GOV_COL].map(normalize_governorate) != frame[C.GOV_COL], mark, "")
            for c in C.NUMERIC_COLS:
                v = pd.to_numeric(frame[c], errors="coerce")
                out[c] = np.where((v < valid[c][0]) | (v > valid[c][1]), mark, "")
            return out

        def flag_clean(frame: pd.DataFrame) -> pd.DataFrame:
            out = pd.DataFrame("", index=frame.index, columns=frame.columns)
            for c in [C.GOV_COL] + C.NUMERIC_COLS:
                changed = before[c].astype(str).values != frame[c].astype(str).values
                out[c] = np.where(changed, mark, "")
            return out

        shown = before.assign(**{C.GOV_COL: before[C.GOV_COL].map(
            lambda v: str(v).replace(" ", "·") if str(v) != str(v).strip() else v)})
        ui.show(ui.pill("Raw file: problems in orange", "critical"))
        st.dataframe(shown.style.apply(flag_raw, axis=None),
                     hide_index=True, column_config=cfg, width="stretch")
        ui.show(ui.pill("After cleaning: changed cells in orange", "good"))
        st.dataframe(after.style.apply(flag_clean, axis=None),
                     hide_index=True, column_config=cfg, width="stretch")
        dup_ids = raw[raw.duplicated(subset=C.ID_COL, keep=False)][C.ID_COL].unique()
        if len(dup_ids):
            st.caption(f"Not shown: {cl['duplicates_removed']} duplicate rows, for example {dup_ids[0]}, "
                       f"which appeared {int((raw[C.ID_COL] == dup_ids[0]).sum())} times and is kept once.")
