"""Small HTML building blocks. Each returns a string; render with `show(...)` (= st.html)."""
from __future__ import annotations

from html import escape

import streamlit as st

from .theme import RISK_STATUS

_ICONS = {"good": "✓", "warning": "!", "critical": "▲", "neutral": "•"}


def show(html: str) -> None:
    st.html(html)


def heading(title: str, sub: str = "", eyebrow: str = "") -> str:
    """Card or section heading: optional eyebrow, title, optional one-line explanation."""
    e = f'<p class="dw-eyebrow">{escape(eyebrow)}</p>' if eyebrow else ""
    s = f'<p class="dw-sub">{escape(sub)}</p>' if sub else ""
    return f'<div>{e}<p class="dw-title">{escape(title)}</p>{s}</div>'


def pill(text: str, status: str = "neutral") -> str:
    """Status pill. status: good | warning | critical | neutral."""
    return f'<span class="dw-pill {status}"><span aria-hidden="true">{_ICONS[status]}</span>{escape(text)}</span>'


def risk_pill(level: str) -> str:
    """'Low' | 'Moderate' | 'High' -> coloured pill reading 'Low risk' etc."""
    return pill(f"{level} risk", RISK_STATUS.get(level, "neutral"))


def chip(text: str) -> str:
    return f'<span class="dw-chip">{escape(text)}</span>'


def tile(label: str, value: str, unit: str = "", hint: str = "") -> str:
    u = f"<small>{escape(unit)}</small>" if unit else ""
    h = f'<p class="h">{escape(hint)}</p>' if hint else ""
    return f'<div class="dw-tile"><p class="l">{escape(label)}</p><p class="v">{escape(value)}{u}</p>{h}</div>'


def tiles(*items: str) -> str:
    """Responsive row of tiles: tiles(tile(...), tile(...))."""
    return f'<div class="dw-tiles">{"".join(items)}</div>'


def meter(value: float, low: float, high: float, marker: float | None = None, storm: bool = False) -> str:
    """Horizontal bar filled to `value` on a low..high scale, with an optional reference marker."""
    span = (high - low) or 1
    pct = max(0.0, min(100.0, (value - low) / span * 100))
    m = ""
    if marker is not None:
        m = f'<b style="left:{max(0.0, min(100.0, (marker - low) / span * 100)):.1f}%"></b>'
    return f'<div class="dw-meter{" storm" if storm else ""}"><i style="width:{pct:.1f}%"></i>{m}</div>'
