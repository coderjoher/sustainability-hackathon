"""Governorates: compare the five governorates, see when storms happen, link vegetation to dust."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_ui import components as ui
from app_ui import data
from app_ui import theme

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CARD_STATS = ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "NDVI_Index", "PM10_ug_m3"]

# Simplified outline of Iraq (lon, lat), only to give the bubbles a sense of place.
# Drawn locally so the chart needs no map tiles or internet access.
IRAQ_OUTLINE = [
    (42.36, 37.11), (43.30, 37.32), (44.30, 37.05), (44.79, 37.15), (45.00, 36.70),
    (45.40, 35.98), (46.10, 35.70), (45.65, 34.80), (45.40, 33.97), (46.10, 33.02),
    (47.40, 32.45), (47.70, 31.40), (47.68, 30.99), (48.00, 30.45), (48.55, 29.93),
    (47.95, 30.02), (47.70, 30.10), (47.10, 29.55), (46.55, 29.10), (44.70, 29.20),
    (42.08, 31.10), (40.40, 31.95), (39.20, 32.16), (38.79, 33.38), (41.00, 34.42),
    (41.22, 34.78), (41.38, 35.62), (41.29, 36.36), (41.84, 36.60), (42.36, 37.11),
]
# Rough middle of each governorate (lat, lon). The capitals in data.GOV_COORDS put Ramadi (Anbar)
# right next to Baghdad, so the bubbles would overlap; the middle of each area reads better.
GOV_CENTRES = {"Anbar": (33.0, 41.9), "Baghdad": (33.3, 44.4), "Basra": (30.4, 47.4),
               "Dhi Qar": (31.2, 46.2), "Nineveh": (36.1, 42.7)}

_CSS = """<style>
.gv-stats{display:grid;grid-template-columns:1fr auto;gap:.35rem .6rem;margin:.2rem 0 0;font-size:.88rem}
.gv-stats span{color:var(--muted)}
.gv-stats b{color:var(--ink);font-weight:600;text-align:right;white-space:nowrap}
.gv-stats b small{color:var(--muted);font-weight:500;margin-left:.15rem}
.gv-share{display:flex;align-items:baseline;gap:.35rem;margin:.35rem 0 .5rem}
.gv-share b{font-size:2.3rem;font-weight:600;color:var(--ink);line-height:1;letter-spacing:-.02em}
.gv-share span{color:var(--muted);font-size:.85rem}
.gv-rank{display:flex;flex-direction:column;gap:.85rem;margin-top:.6rem}
.gv-rank .row{display:grid;grid-template-columns:5.2rem 1fr 3rem;align-items:center;gap:.7rem;font-size:.92rem}
.gv-rank .row span{color:var(--ink)}
.gv-rank .row b{color:var(--ink);font-weight:600;text-align:right}
[class*="st-key-card_gov_p_"]{padding:18px 16px}
[class*="st-key-card_gov_p_"] button p{font-size:.88rem}
.gv-take{font-size:.95rem;color:var(--ink);margin:.2rem 0 0;line-height:1.45}
</style>"""


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def _fmt(col: str, v: float) -> str:
    if pd.isna(v):
        return "n/a"
    if col == "NDVI_Index":
        return f"{v:.2f}"
    if col == "PM10_ug_m3":
        return f"{v:,.0f}"
    return f"{v:.1f}"


def _open_forecast(name: str) -> None:
    st.session_state["fc_governorate"] = name
    st.session_state["nav"] = "Forecast"


def _map(rates: dict, counts: dict) -> go.Figure:
    t = theme.tokens()
    lons, lats = zip(*IRAQ_OUTLINE)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lons, y=lats, mode="lines", fill="toself", fillcolor=t["surface2"],
                             line=dict(color=t["line"], width=1.5), hoverinfo="skip", showlegend=False))
    names = list(data.GOVERNORATES)
    pos = {n: GOV_CENTRES.get(n, data.GOV_COORDS[n]) for n in names}
    xs = [pos[n][1] for n in names]
    ys = [pos[n][0] for n in names]
    shares = [rates.get(n, 0.0) for n in names]
    sizes = [16 + 40 * s for s in shares]
    # Label below for the northern / western cities, above otherwise, so text never collides.
    positions = {"Nineveh": "top center", "Anbar": "bottom center", "Baghdad": "top center",
                 "Basra": "bottom center", "Dhi Qar": "middle left"}
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        marker=dict(size=sizes, color=t["storm"], opacity=0.78, line=dict(color=t["surface"], width=2)),
        text=[f"<b>{n}</b> {s:.0%}" for n, s in zip(names, shares)],
        textposition=[positions.get(n, "top center") for n in names],
        textfont=dict(color=t["ink"], size=13),
        customdata=[[counts.get(n, 0)] for n in names],
        hovertemplate="<b>%{text}</b><br>%{customdata[0]} records<extra></extra>",
        showlegend=False, cliponaxis=False,
    ))
    hidden = dict(visible=False, showgrid=False, zeroline=False, fixedrange=True)
    fig.update_layout(**theme.plotly_layout(
        height=430, margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(hidden, range=[38.3, 49.3], scaleanchor="y", scaleratio=0.84),
        yaxis=dict(hidden, range=[28.6, 37.8]),
    ))
    return fig


def _bar(x, y, n, colour: str, height: int = 300, xtitle: str = "") -> go.Figure:
    t = theme.tokens()
    fig = go.Figure(go.Bar(
        x=x, y=y, marker=dict(color=t[colour], cornerradius=6),
        text=[f"{v:.0%}" if pd.notna(v) else "" for v in y], textposition="outside",
        textfont=dict(color=t["muted"], size=11), cliponaxis=False,
        customdata=n, hovertemplate="%{x}: %{y:.0%} of %{customdata} records<extra></extra>",
    ))
    fig.update_layout(**theme.plotly_layout(
        height=height, margin=dict(l=56, r=8, t=24, b=48), showlegend=False,
        yaxis=dict(theme.plotly_layout()["yaxis"], range=[0, 1.12], tickformat=".0%",
                   title=dict(text="Records with a storm"), fixedrange=True, automargin=True),
        xaxis=dict(theme.plotly_layout()["xaxis"], title=dict(text=xtitle), type="category",
                   fixedrange=True, showgrid=False, automargin=True),
    ))
    return fig


def render() -> None:
    st.html(_CSS)
    df = data.train_clean()
    gov = df.groupby("Governorate")
    rates = gov["Dust_Storm"].mean().reindex(data.GOVERNORATES).to_dict()
    counts = gov.size().reindex(data.GOVERNORATES).fillna(0).astype(int).to_dict()
    medians = gov[CARD_STATS].median()
    overall = df["Dust_Storm"].mean()
    ranked = sorted(data.GOVERNORATES, key=lambda g: rates.get(g, 0), reverse=True)
    most, least = ranked[0], ranked[-1]

    # ---------- summary ----------
    ui.show(ui.heading("Where dust storms hit hardest",
                       "Five governorates compared on the cleaned training records. "
                       "Storm share is the part of records on which a dust storm was observed.",
                       eyebrow="Governorates"))
    dates = pd.to_datetime(df["Date"], errors="coerce")
    period = f"{dates.min():%b %Y} to {dates.max():%b %Y}" if dates.notna().any() else ""
    ui.show(ui.tiles(
        ui.tile("Records analysed", f"{len(df):,}", hint=period),
        ui.tile("Storm share, all Iraq", f"{overall:.0%}", hint=f"{int(df['Dust_Storm'].sum())} storm records"),
        ui.tile("Most affected", most, hint=f"{rates[most]:.0%} of {counts[most]} records"),
        ui.tile("Least affected", least, hint=f"{rates[least]:.0%} of {counts[least]} records"),
    ))
    st.space("small")

    left, right = st.columns([1.45, 1], gap="medium")
    with left, st.container(key="card_gov_map"):
        ui.show(ui.heading("Storm share by governorate",
                           "Bubble size shows the share of records with a dust storm. "
                           "Bubbles sit near the middle of each governorate."))
        st.plotly_chart(_map(rates, counts), theme=None, config=theme.PLOTLY_CONFIG, key="gov_map")
        st.caption("Simplified outline of Iraq, drawn without online map tiles so it works offline.")
    with right, st.container(key="card_gov_rank"):
        ui.show(ui.heading("Ranking", "From most to least storm-prone. The tick marks the Iraq-wide share."))
        rows = "".join(
            f'<div class="row"><span>{escape(g)}</span>{ui.meter(rates[g], 0, 1, marker=overall, storm=True)}'
            f'<b>{rates[g]:.0%}</b></div>' for g in ranked)
        ui.show(f'<div class="gv-rank">{rows}</div>')
        st.space("small")
        south = [g for g in ranked if rates[g] >= 0.9]
        ui.show(f'<div class="dw-inset"><p class="gv-take">'
                f'{escape(" and ".join(south) or most)} see a storm on almost every record, while '
                f'{escape(least)} sees one on about '
                f'{round(rates[least] * 10)} in 10.</p></div>')

    # ---------- one card per governorate ----------
    st.space("medium")
    ui.show(ui.heading("Governorate profiles",
                       "Typical (median) weather on the recorded days. Open a forecast to try your own readings. "
                       "PM10 is shown for context; the forecast does not use it."))
    st.space("small")
    cols = st.columns(len(data.GOVERNORATES), gap="small")
    for col, name in zip(cols, data.GOVERNORATES):
        with col, st.container(key=f"card_gov_p_{_slug(name)}"):
            stats = ""
            for c in CARD_STATS:
                label, unit = data.INPUTS[c][0], data.INPUTS[c][1]
                label = "NDVI" if c == "NDVI_Index" else label
                u = f"<small>{escape(unit)}</small>" if unit else ""
                stats += f"<span>{escape(label)}</span><b>{_fmt(c, medians.loc[name, c])}{u}</b>"
            ui.show(f'<div><p class="dw-title">{escape(name)}</p>'
                    f'<div class="gv-share"><b>{rates[name]:.0%}</b><span>storm share</span></div>'
                    f'{ui.meter(rates[name], 0, 1, storm=True)}'
                    f'<p class="dw-sub" style="margin:.5rem 0 .6rem">{counts[name]} records</p>'
                    f'<div class="gv-stats">{stats}</div></div>')
            st.button(f"Forecast for {name}", key=f"gov_fc_{_slug(name)}", on_click=_open_forecast,
                      args=(name,), width="stretch")

    # ---------- when and why ----------
    st.space("medium")
    season, veg = st.columns(2, gap="medium")
    with season, st.container(key="card_gov_season"):
        ui.show(ui.heading("When storms happen", "Share of records with a storm, by month."))
        choice = st.pills("Governorate", ["All"] + list(data.GOVERNORATES), default="All",
                          key="gov_season_filter", label_visibility="collapsed")
        sub = df if choice in (None, "All") else df[df["Governorate"] == choice]
        by_month = sub.groupby("Month")["Dust_Storm"].agg(["mean", "size"]).reindex(range(1, 13))
        fig = _bar(MONTHS, by_month["mean"].tolist(), by_month["size"].fillna(0).astype(int).tolist(), "storm")
        st.plotly_chart(fig, theme=None, config=theme.PLOTLY_CONFIG, key="gov_season")
        smallest = int(by_month["size"].min()) if by_month["size"].notna().all() else 0
        st.caption(f"Each month holds only {smallest} to {int(by_month['size'].max())} records"
                   f"{' for this governorate' if choice not in (None, 'All') else ''}, "
                   "so treat month-to-month differences as a rough guide.")

    with veg, st.container(key="card_gov_veg"):
        ui.show(ui.heading("Less vegetation, more dust",
                           "Share of records with a storm, grouped by vegetation cover (NDVI). "
                           "NDVI runs from 0 (bare soil) to 1 (dense green plants)."))
        edges = [0, 0.1, 0.2, 0.3, 1.0]
        labels = ["Below 0.10", "0.10 to 0.20", "0.20 to 0.30", "0.30 and up"]
        band = pd.cut(df["NDVI_Index"], edges, labels=labels, right=False)
        by_band = df.groupby(band, observed=False)["Dust_Storm"].agg(["mean", "size"]).reindex(labels)
        fig = _bar(labels, by_band["mean"].tolist(), by_band["size"].fillna(0).astype(int).tolist(),
                   "storm", height=340, xtitle="Vegetation (NDVI)")
        st.plotly_chart(fig, theme=None, config=theme.PLOTLY_CONFIG, key="gov_veg")
        lo, hi = by_band["mean"].iloc[0], by_band["mean"].iloc[-1]
        ui.show(f'<div class="dw-inset"><p class="gv-take">Where the ground is almost bare, '
                f'{lo:.0%} of records had a storm. Where plants cover more ground, only {hi:.0%} did. '
                f'Losing vegetation leaves loose soil for the wind to lift.</p></div>')
        st.caption(f"{int(df['NDVI_Index'].isna().sum())} records with no NDVI reading are left out.")
