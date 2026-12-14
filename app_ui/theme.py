"""Design tokens, global CSS and the light/dark switch.

Every colour used by custom HTML or a Plotly chart comes from `tokens()`, so one
palette change restyles the whole app in both modes.
"""
from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

LIGHT = {
    "mode": "light",
    "bg": "#eef1f6", "surface": "#ffffff", "surface2": "#f4f6fa",
    "ink": "#131820", "muted": "#647084", "line": "#e3e8ef",
    "calm": "#257de0", "storm": "#f47230",                      # the two data series
    "good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d",   # status only
    "good_bg": "#e4f6e7", "warning_bg": "#fdf1d3", "critical_bg": "#fbe3e3",
    "good_ink": "#0b6b1a", "warning_ink": "#7a5200", "critical_ink": "#a11f20",
    "hero_a": "#cfe6fb", "hero_b": "#e3f3ea", "hero_c": "#fbe7c6",
    "shadow": "0 1px 2px rgba(20,30,50,.04), 0 8px 24px rgba(20,30,50,.06)",
}
DARK = {
    "mode": "dark",
    "bg": "#0e131a", "surface": "#171e28", "surface2": "#1e2733",
    "ink": "#eef2f7", "muted": "#97a3b4", "line": "#2a3443",
    "calm": "#338ced", "storm": "#e76624",
    "good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d",
    "good_bg": "#12301a", "warning_bg": "#3a2e0d", "critical_bg": "#3d1a1b",
    "good_ink": "#7fe08f", "warning_ink": "#fcd067", "critical_ink": "#ff9a9a",
    "hero_a": "#17344f", "hero_b": "#1a2c2d", "hero_c": "#3d2b18",
    "shadow": "0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.25)",
}

RISK_STATUS = {"Low": "good", "Moderate": "warning", "High": "critical"}


def mode() -> str:
    """'light' or 'dark' - the theme the viewer is currently using."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> dict:
    return DARK if mode() == "dark" else LIGHT


def inject_css() -> None:
    """Global stylesheet. Call once per run, before any other output."""
    t = tokens()
    variables = ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in t.items() if k != "mode")
    st.html(f"<style>:root{{{variables}}}{_CSS}</style>")


def theme_button() -> None:
    """One clearly labelled button that flips light <-> dark and remembers the choice."""
    dark = mode() == "dark"
    label, icon, target = (("Light mode", ":material/light_mode:", "Light") if dark
                           else ("Dark mode", ":material/dark_mode:", "Dark"))
    if st.button(label, icon=icon, key="theme_switch", help=f"Switch the app to {label.lower()}",
                 width="stretch"):
        # Streamlit keeps the viewer's theme choice in localStorage; set it and reload.
        components.html(
            f"""<script>
            const p = window.parent;
            p.localStorage.setItem(`stActiveTheme-${{p.location.pathname}}-v2`, JSON.stringify("{target}"));
            p.location.reload();
            </script>""", height=0)


def plotly_layout(**overrides) -> dict:
    """Base Plotly layout in the current theme. Use with st.plotly_chart(fig, theme=None)."""
    t = tokens()
    axis = dict(gridcolor=t["line"], zerolinecolor=t["line"], linecolor=t["line"],
                tickfont=dict(color=t["muted"], size=12), title_font=dict(color=t["muted"], size=12))
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color=t["ink"], size=13),
        margin=dict(l=8, r=8, t=8, b=8), xaxis=axis, yaxis=dict(axis),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=t["muted"])),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["line"], font=dict(color=t["ink"], family="Outfit")),
        colorway=[t["calm"], t["storm"]], bargap=0.35,
    )
    layout.update(overrides)
    return layout


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

_CSS = """
/* ---------- page ---------- */
.stApp{background:var(--bg)}
.block-container{max-width:1240px;padding-top:1.4rem;padding-bottom:3rem}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4{letter-spacing:-.01em}
*{font-variant-numeric:tabular-nums}

/* ---------- cards: any st.container(key="card_...") or key="hero_..." ---------- */
[class*="st-key-card_"],[class*="st-key-hero_"]{
  background:var(--surface);border:1px solid var(--line);border-radius:24px;
  padding:22px 24px;box-shadow:var(--shadow)}
[class*="st-key-hero_"]{
  border-color:transparent;
  background:
    radial-gradient(120% 120% at 0% 0%,var(--hero-a) 0%,transparent 55%),
    radial-gradient(110% 110% at 100% 100%,var(--hero-c) 0%,transparent 60%),
    var(--hero-b)}
.dw-card{background:var(--surface);border:1px solid var(--line);border-radius:24px;padding:22px 24px;box-shadow:var(--shadow)}
.dw-inset{background:var(--surface2);border-radius:16px;padding:14px 16px}

/* ---------- text ---------- */
.dw-eyebrow{font-size:.78rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0}
.dw-title{font-size:1.25rem;font-weight:600;color:var(--ink);margin:0;line-height:1.25;text-wrap:balance}
.dw-sub{font-size:.95rem;color:var(--muted);margin:.15rem 0 0;line-height:1.45}
.dw-big{font-size:4.2rem;font-weight:600;line-height:1;color:var(--ink);letter-spacing:-.03em}
.dw-big small{font-size:1.6rem;font-weight:500;color:var(--muted);margin-left:.15rem}
.dw-muted{color:var(--muted)}

/* ---------- brand ---------- */
.dw-brand{display:flex;align-items:center;gap:.7rem}
.dw-logo{flex:none;width:40px;height:40px;border-radius:12px;background:var(--ink);display:flex;flex-direction:column;
  justify-content:center;gap:4px;padding:0 9px}
.dw-logo i{display:block;height:3px;border-radius:3px}
.dw-logo i:nth-child(1){width:62%;background:var(--storm)}
.dw-logo i:nth-child(2){width:100%;background:var(--surface)}
.dw-logo i:nth-child(3){width:42%;background:var(--calm)}
.dw-brand b{font-size:1.25rem;font-weight:600;color:var(--ink);line-height:1.1;display:block}
.dw-brand span{font-size:.8rem;color:var(--muted)}

/* ---------- status pill: colour + icon + word, never colour alone ---------- */
.dw-pill{display:inline-flex;align-items:center;gap:.4rem;padding:.3rem .8rem;border-radius:999px;
  font-size:.88rem;font-weight:600;line-height:1.2;white-space:nowrap}
.dw-pill.good{background:var(--good-bg);color:var(--good-ink)}
.dw-pill.warning{background:var(--warning-bg);color:var(--warning-ink)}
.dw-pill.critical{background:var(--critical-bg);color:var(--critical-ink)}
.dw-pill.neutral{background:var(--surface2);color:var(--muted)}
.dw-chip{display:inline-flex;align-items:center;gap:.35rem;padding:.2rem .65rem;border-radius:999px;
  background:var(--surface2);color:var(--muted);font-size:.8rem;font-weight:500}

/* ---------- stat tile ---------- */
.dw-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.dw-tile{background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:16px 18px;box-shadow:var(--shadow);min-width:0}
.dw-tile .l{font-size:.82rem;color:var(--muted);margin:0}
.dw-tile .v{font-size:1.75rem;font-weight:600;color:var(--ink);line-height:1.15;margin:.2rem 0 0}
.dw-tile .v small{font-size:.9rem;font-weight:500;color:var(--muted);margin-left:.2rem}
.dw-tile .h{font-size:.8rem;color:var(--muted);margin:.25rem 0 0}

/* ---------- meter (track + fill + marker) ---------- */
.dw-meter{position:relative;height:10px;border-radius:999px;background:var(--surface2);overflow:visible}
.dw-meter i{position:absolute;inset:0 auto 0 0;border-radius:999px;background:var(--calm)}
.dw-meter.storm i{background:var(--storm)}
.dw-meter b{position:absolute;top:50%;width:4px;height:18px;border-radius:2px;background:var(--ink);
  transform:translate(-50%,-50%);box-shadow:0 0 0 2px var(--surface)}

/* ---------- simple table ---------- */
.dw-table{width:100%;border-collapse:collapse;font-size:.92rem}
.dw-table th{text-align:left;font-weight:500;color:var(--muted);font-size:.8rem;padding:.5rem .6rem;border-bottom:1px solid var(--line)}
.dw-table td{padding:.6rem .6rem;border-bottom:1px solid var(--line);color:var(--ink)}
.dw-table tr:last-child td{border-bottom:none}
.dw-table .num{text-align:right}
.dw-scroll{overflow-x:auto}

/* ---------- navigation: the segmented control in the header ---------- */
.st-key-nav [data-testid="stButtonGroup"]{background:var(--surface);border:1px solid var(--line);
  border-radius:999px;padding:4px;gap:2px;box-shadow:var(--shadow);flex-wrap:wrap}
.st-key-nav button{border:none!important;border-radius:999px!important;background:transparent;color:var(--muted);
  padding:.45rem 1rem;font-weight:500}
.st-key-nav button[aria-checked="true"],.st-key-nav button[kind="segmented_controlActive"]{
  background:var(--ink)!important;color:var(--surface)!important}
.st-key-nav button[aria-checked="true"] *,.st-key-nav button[kind="segmented_controlActive"] *{color:var(--surface)!important}
.st-key-theme_switch button{background:var(--surface);border:1px solid var(--line);box-shadow:var(--shadow);color:var(--ink)}

:focus-visible{outline:2px solid var(--calm);outline-offset:2px}
@media (max-width:640px){.dw-big{font-size:3.2rem}.block-container{padding-left:1rem;padding-right:1rem}
  .st-key-nav [data-testid="stButtonGroup"],.st-key-nav [data-testid="stButtonGroup"]>div{border-radius:20px;flex-wrap:wrap!important;overflow:visible!important}
  .st-key-nav button{padding:.4rem .7rem;font-size:.9rem}}
"""
