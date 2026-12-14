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
    "Batch predict": "batch",
    "Forecast": "forecast",
    "Governorates": "governorates",
    "Data quality": "data_quality",
    "Model": "model",
}

LOGO = '<div class="dw-logo" aria-hidden="true"><i></i><i></i><i></i></div>'

brand, nav, switch = st.columns([3, 6, 1.6], vertical_alignment="center")
with brand:
    ui.show(f'<div class="dw-brand">{LOGO}<div><b>Iraq Dust Watch</b>'
            f'<span>Dust storm early warning for Iraqi governorates</span></div></div>')
with nav:
    view = st.segmented_control("Page", list(VIEWS), default="Batch predict", key="nav", required=True,
                                label_visibility="collapsed", bind="query-params")
with switch:
    theme.theme_button()

st.space("small")
importlib.import_module(f"app_ui.views.{VIEWS[view or 'Batch predict']}").render()
