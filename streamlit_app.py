"""Iraq Dust Watch - interactive front end for the Track 1 dust storm model.

Run locally:  streamlit run streamlit_app.py
"""
import importlib

import streamlit as st

from app_ui import components as ui
from app_ui import theme

st.set_page_config(page_title="Iraq Dust Watch", page_icon="🌪️", layout="wide",
                   initial_sidebar_state="collapsed")
theme.inject_css()

# Page name -> module in app_ui/views (imported only when the page is opened).
VIEWS = {
    "Forecast": "forecast",
    "Governorates": "governorates",
    "Data quality": "data_quality",
    "Model": "model",
    "Batch predict": "batch",
}

LOGO = """<svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="12" fill="var(--ink)"/>
<path d="M9 15h15a4 4 0 1 0-4-4" fill="none" stroke="var(--storm)" stroke-width="2.6" stroke-linecap="round"/>
<path d="M9 21h21a4 4 0 1 1-4 4" fill="none" stroke="var(--surface)" stroke-width="2.6" stroke-linecap="round"/>
<path d="M9 27h9" fill="none" stroke="var(--calm)" stroke-width="2.6" stroke-linecap="round"/></svg>"""

brand, nav, switch = st.columns([3, 6, 1.6], vertical_alignment="center")
with brand:
    ui.show(f'<div class="dw-brand">{LOGO}<div><b>Iraq Dust Watch</b>'
            f'<span>Dust storm early warning for Iraqi governorates</span></div></div>')
with nav:
    view = st.segmented_control("Page", list(VIEWS), default="Forecast", key="nav", required=True,
                                label_visibility="collapsed", bind="query-params")
with switch:
    theme.theme_button()

st.space("small")
importlib.import_module(f"app_ui.views.{VIEWS[view or 'Forecast']}").render()
