"""Hand-drawn SVG illustrations, recoloured for the current theme.

Each function returns an <img> tag with the SVG inlined as a data URI. (st.html
strips inline <svg>, but keeps images.) Motion is subtle and switched off for
people who ask their system for reduced motion.
"""
from __future__ import annotations

import base64

from .theme import tokens

_MOTION = """<style>
@keyframes drift{0%{transform:translate(0,0);opacity:0}15%{opacity:.9}85%{opacity:.9}100%{transform:translate(70px,-10px);opacity:0}}
@keyframes blow{to{stroke-dashoffset:-60}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
.p{animation:drift 6s linear infinite}
.w{stroke-dasharray:46 14;animation:blow 3s linear infinite}
.bob{animation:bob 5s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.p,.w,.bob{animation:none}.p{opacity:.7}}
</style>"""


def _palette() -> dict:
    t = tokens()
    if t["mode"] == "dark":
        sand = ("#4a3523", "#5e4229", "#77522f", "#8f6337")
        haze, sun = "#3a2c22", "#f0a04b"
    else:
        sand = ("#f6dcb4", "#eec48c", "#e2a866", "#d18d47")
        haze, sun = "#fbe8cc", "#f7b955"
    return {**t, "sand": sand, "haze": haze, "sun": sun}


def _img(svg: str, alt: str, cls: str = "") -> str:
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="dw-illus {cls}" src="{uri}" alt="{alt}">'


def _particles(c: dict, n: int, x0: int, y0: int, w: int, h: int) -> str:
    """Dust specks that drift to the right; positions are fixed, so the picture is stable."""
    out = []
    for i in range(n):
        x = x0 + (i * 37) % w
        y = y0 + (i * 23) % h
        r = 1.6 + (i % 3) * 0.9
        delay = -(i * 0.7) % 6
        out.append(f'<circle class="p" style="animation-delay:{delay:.1f}s" cx="{x}" cy="{y}" r="{r}" '
                   f'fill="{c["storm"]}" opacity=".7"/>')
    return "".join(out)


def hero_scene() -> str:
    """Desert dust storm: dunes, a dust cloud, wind, and a CSV file turning into a forecast."""
    c = _palette()
    s1, s2, s3, s4 = c["sand"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 320" width="560" height="320">
{_MOTION}
<defs>
  <filter id="sh" x="-20%" y="-20%" width="140%" height="150%">
    <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#0b1220" flood-opacity="{'.45' if c['mode']=='dark' else '.12'}"/>
  </filter>
  <radialGradient id="glow" cx="50%" cy="50%" r="50%">
    <stop offset="0" stop-color="{c['sun']}" stop-opacity=".55"/><stop offset="1" stop-color="{c['sun']}" stop-opacity="0"/>
  </radialGradient>
  <clipPath id="clip"><rect width="560" height="320" rx="28"/></clipPath>
</defs>
<g clip-path="url(#clip)">
  <circle cx="455" cy="78" r="78" fill="url(#glow)"/>
  <circle cx="455" cy="78" r="30" fill="{c['sun']}"/>
  <ellipse cx="300" cy="150" rx="230" ry="60" fill="{c['haze']}" opacity=".8"/>
  <path d="M0 215 C90 175 170 190 250 205 S420 170 560 195 V320 H0Z" fill="{s1}"/>
  <path d="M0 245 C80 220 150 228 235 240 S400 215 560 238 V320 H0Z" fill="{s2}"/>
  <path d="M0 275 C110 252 210 262 300 272 S460 255 560 268 V320 H0Z" fill="{s3}"/>
  <path d="M0 300 C120 288 250 296 360 300 S500 292 560 296 V320 H0Z" fill="{s4}"/>
  <g opacity=".55" fill="{c['storm']}">
    <circle cx="250" cy="150" r="40"/><circle cx="295" cy="135" r="48"/><circle cx="345" cy="150" r="38"/>
    <circle cx="215" cy="170" r="30"/><circle cx="385" cy="168" r="28"/><rect x="215" y="150" width="175" height="48" rx="24"/>
  </g>
  <g opacity=".35" fill="{c['storm']}"><circle cx="300" cy="120" r="26"/><circle cx="330" cy="132" r="22"/></g>
  {_particles(c, 22, 150, 90, 300, 120)}
  <g fill="none" stroke="{c['muted']}" stroke-width="3" stroke-linecap="round" opacity=".75">
    <path class="w" d="M120 112 H230 c18 0 18 -24 2 -24"/>
    <path class="w" style="animation-delay:-1s" d="M150 196 H300 c22 0 22 28 2 28"/>
    <path class="w" style="animation-delay:-2s" d="M330 104 H420"/>
  </g>
  <g class="bob" filter="url(#sh)">
    <rect x="34" y="60" width="132" height="168" rx="16" fill="{c['surface']}"/>
    <path d="M136 60 h14 a16 16 0 0 1 16 16 v14 z" fill="{c['surface2']}"/>
    <rect x="52" y="82" width="44" height="18" rx="9" fill="{c['calm']}"/>
    <text x="74" y="95" text-anchor="middle" font-family="Outfit, Segoe UI, Arial, sans-serif" font-size="11" font-weight="700" fill="#ffffff">CSV</text>
    {''.join(f'<rect x="52" y="{116+i*20}" width="{34 if j==0 else 26}" height="8" rx="4" transform="translate({j*36} 0)" fill="{c["line"] if (i+j)%3 else c["muted"]}" opacity="{1 if (i+j)%3 else .45}"/>' for i in range(5) for j in range(3))}
  </g>
  <path d="M176 150 C220 120 250 250 336 214" fill="none" stroke="{c['ink']}" stroke-width="2.5" stroke-dasharray="6 7" stroke-linecap="round" opacity=".55"/>
  <path d="M326 206 L340 213 L328 224" fill="none" stroke="{c['ink']}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity=".55"/>
  <g class="bob" style="animation-delay:-2.5s" filter="url(#sh)">
    <rect x="352" y="168" width="176" height="118" rx="18" fill="{c['surface']}"/>
    <text x="372" y="196" font-family="Outfit, Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="{c['muted']}">STORM RISK</text>
    <rect x="372" y="210" width="136" height="10" rx="5" fill="{c['surface2']}"/><rect x="372" y="210" width="112" height="10" rx="5" fill="{c['critical']}"/>
    <rect x="372" y="230" width="136" height="10" rx="5" fill="{c['surface2']}"/><rect x="372" y="230" width="70" height="10" rx="5" fill="{c['warning']}"/>
    <rect x="372" y="250" width="136" height="10" rx="5" fill="{c['surface2']}"/><rect x="372" y="250" width="34" height="10" rx="5" fill="{c['good']}"/>
    <text x="512" y="219" text-anchor="end" font-family="Outfit, Segoe UI, Arial, sans-serif" font-size="10" fill="{c['muted']}">High</text>
    <text x="512" y="239" text-anchor="end" font-family="Outfit, Segoe UI, Arial, sans-serif" font-size="10" fill="{c['muted']}">Mid</text>
    <text x="512" y="259" text-anchor="end" font-family="Outfit, Segoe UI, Arial, sans-serif" font-size="10" fill="{c['muted']}">Low</text>
  </g>
</g>
</svg>"""
    return _img(svg, "Illustration: a CSV file of weather readings blows through a desert dust storm and comes out as a storm risk forecast", "hero")


def _spot(body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 120" width="200" height="120">{_MOTION}{body}</svg>'


def step_upload() -> str:
    c = _palette()
    body = f"""
<ellipse cx="100" cy="104" rx="70" ry="9" fill="{c['sand'][0]}"/>
<g class="bob">
 <rect x="62" y="18" width="76" height="86" rx="12" fill="{c['surface']}" stroke="{c['line']}" stroke-width="2"/>
 <path d="M118 18 h8 a12 12 0 0 1 12 12 v8 z" fill="{c['surface2']}"/>
 {''.join(f'<rect x="{74+j*20}" y="{44+i*14}" width="14" height="6" rx="3" fill="{c["calm"] if i==0 else c["line"]}"/>' for i in range(4) for j in range(3))}
</g>
<circle cx="138" cy="34" r="17" fill="{c['calm']}"/>
<path d="M138 42 V27 M131 33 L138 26 L145 33" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>"""
    return _img(_spot(body), "Illustration: a spreadsheet file being uploaded")


def step_clean() -> str:
    c = _palette()
    body = f"""
<ellipse cx="100" cy="104" rx="70" ry="9" fill="{c['sand'][0]}"/>
<path d="M48 26 H152 L114 66 V96 L88 104 V66 Z" fill="{c['surface']}" stroke="{c['line']}" stroke-width="2" stroke-linejoin="round"/>
<g>{''.join(f'<circle class="p" style="animation-delay:-{i*0.9:.1f}s" cx="{58+i*12}" cy="{16+(i%2)*6}" r="3.2" fill="{c["storm"] if i%3==0 else c["calm"]}"/>' for i in range(8))}</g>
<circle cx="101" cy="84" r="4" fill="{c['calm']}"/>
<circle cx="150" cy="78" r="17" fill="{c['good']}"/>
<path d="M142 78 l6 6 l11 -12" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>"""
    return _img(_spot(body), "Illustration: messy values pass through a filter and come out clean")


def step_forecast() -> str:
    c = _palette()
    body = f"""
<ellipse cx="100" cy="104" rx="70" ry="9" fill="{c['sand'][0]}"/>
<path d="M44 92 A56 56 0 0 1 72 44" fill="none" stroke="{c['good']}" stroke-width="12" stroke-linecap="round"/>
<path d="M80 39 A56 56 0 0 1 120 39" fill="none" stroke="{c['warning']}" stroke-width="12" stroke-linecap="round"/>
<path d="M128 44 A56 56 0 0 1 156 92" fill="none" stroke="{c['critical']}" stroke-width="12" stroke-linecap="round"/>
<g class="bob"><path d="M100 92 L136 58" stroke="{c['ink']}" stroke-width="5" stroke-linecap="round"/></g>
<circle cx="100" cy="92" r="9" fill="{c['ink']}"/><circle cx="100" cy="92" r="3.5" fill="{c['surface']}"/>
<g fill="none" stroke="{c['muted']}" stroke-width="2.5" stroke-linecap="round" opacity=".7">
 <path class="w" d="M20 30 H52 c8 0 8 -10 0 -10"/><path class="w" style="animation-delay:-1.5s" d="M150 22 H184"/>
</g>"""
    return _img(_spot(body), "Illustration: a risk gauge pointing towards high")


CSS = """<style>
.dw-illus{display:block;width:100%;height:auto;max-width:100%}
.dw-illus.hero{max-width:560px;margin-left:auto}
.dw-steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.dw-step{background:var(--surface);border:1px solid var(--line);border-radius:22px;padding:14px 18px 18px;
  box-shadow:var(--shadow);display:flex;flex-direction:column;gap:6px;min-width:0}
.dw-step .art{background:var(--surface2);border-radius:16px;padding:6px 10px 0}
.dw-step .art img{max-width:220px;margin:0 auto}
.dw-step .n{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;
  background:var(--ink);color:var(--surface);font-size:.85rem;font-weight:600;margin-right:.5rem}
.dw-step h4{margin:.4rem 0 0;font-size:1.05rem;font-weight:600;color:var(--ink);display:flex;align-items:center}
.dw-step p{margin:0;color:var(--muted);font-size:.92rem;line-height:1.45}
.dw-hero-chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.dw-hero-title{font-size:2.1rem;font-weight:600;line-height:1.12;color:var(--ink);margin:.35rem 0 .5rem;letter-spacing:-.02em;text-wrap:balance}
.dw-hero-sub{font-size:1.02rem;color:var(--muted);line-height:1.5;margin:0;max-width:34rem}
@media (max-width:760px){.st-key-hero_batch_intro [data-testid="stHorizontalBlock"]{gap:.75rem!important}.dw-steps{grid-template-columns:1fr}.dw-hero-title{font-size:1.6rem}.dw-illus.hero{margin:0 auto}}
</style>"""


# ---------------------------------------------------------------- analytics

def risk_ring(counts: dict, total: int, storms: int) -> str:
    """Donut of High / Moderate / Low rows, with the number of predicted storms in the middle."""
    c = _palette()
    colors = {"High": c["critical"], "Moderate": c["warning"], "Low": c["good"]}
    r, cx, cy, w = 78, 110, 110, 22
    circ = 2 * 3.14159265 * r
    gap = 3 if sum(1 for v in counts.values() if v) > 1 else 0
    arcs, offset = [], 0.0
    for level in ["High", "Moderate", "Low"]:
        n = counts.get(level, 0)
        if not n or not total:
            continue
        length = circ * n / total
        arcs.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{colors[level]}" stroke-width="{w}" '
                    f'stroke-dasharray="{max(length - gap, 0.1):.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
                    f'transform="rotate(-90 {cx} {cy})"/>')
        offset += length
    font = 'font-family="Outfit, Segoe UI, Arial, sans-serif"'
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 220" width="220" height="220">{_MOTION}
<circle cx="{cx}" cy="{cy}" r="{r + 26}" fill="{c['surface2']}"/>
<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{c['line']}" stroke-width="{w}"/>
{''.join(arcs)}
<circle cx="{cx}" cy="{cy}" r="{r - w / 2 - 6}" fill="{c['surface']}"/>
<text x="{cx}" y="{cy + 10}" text-anchor="middle" {font} font-size="40" font-weight="700" fill="{c['ink']}">{storms}</text>
<text x="{cx}" y="{cy + 32}" text-anchor="middle" {font} font-size="12" fill="{c['muted']}">of {total} rows</text>
<text x="{cx}" y="{cy - 30}" text-anchor="middle" {font} font-size="11" font-weight="600" letter-spacing="1" fill="{c['muted']}">STORMS</text>
</svg>"""
    parts = ", ".join(f"{counts.get(k, 0)} {k.lower()} risk" for k in ["High", "Moderate", "Low"])
    return _img(svg, f"Ring chart: {storms} of {total} rows predicted as dust storms; {parts}", "ring")


def _icon(body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" width="96" height="96">{_MOTION}{body}</svg>'


def icon_hotspot() -> str:
    """Dust cloud over a dune: the governorate most at risk."""
    c = _palette()
    body = f"""<circle cx="48" cy="48" r="46" fill="{c['surface2']}"/>
<path d="M8 74 C26 62 42 66 54 70 S78 64 90 68 V96 H8Z" fill="{c['sand'][1]}"/>
<g fill="{c['storm']}" opacity=".85"><circle cx="38" cy="44" r="14"/><circle cx="54" cy="38" r="17"/><circle cx="66" cy="48" r="12"/>
<rect x="30" y="44" width="44" height="16" rx="8"/></g>
{_particles(c, 6, 22, 30, 50, 34)}
<path class="w" d="M14 30 H34 c6 0 6 -8 0 -8" fill="none" stroke="{c['muted']}" stroke-width="2.5" stroke-linecap="round"/>"""
    return _img(_icon(body), "Illustration: dust cloud", "icon")


def icon_calm() -> str:
    """Sun over green plants: the calmest governorate."""
    c = _palette()
    body = f"""<circle cx="48" cy="48" r="46" fill="{c['surface2']}"/>
<circle cx="62" cy="34" r="12" fill="{c['sun']}"/>
<path d="M8 74 C30 66 54 66 90 72 V96 H8Z" fill="{c['sand'][0]}"/>
<g class="bob"><path d="M36 74 V52" stroke="{c['good']}" stroke-width="3" stroke-linecap="round"/>
<path d="M36 60 C26 58 24 50 26 46 C34 46 38 52 36 60Z" fill="{c['good']}"/>
<path d="M36 56 C44 52 48 46 46 40 C38 42 34 48 36 56Z" fill="{c['good']}" opacity=".8"/></g>
<path d="M56 74 V62" stroke="{c['good']}" stroke-width="3" stroke-linecap="round"/>
<path d="M56 66 C50 64 48 58 50 56 C56 56 58 60 56 66Z" fill="{c['good']}"/>"""
    return _img(_icon(body), "Illustration: sun and green plants", "icon")


def icon_signal() -> str:
    """Wind sock and wind lines: what sets storm rows apart."""
    c = _palette()
    body = f"""<circle cx="48" cy="48" r="46" fill="{c['surface2']}"/>
<path d="M26 80 V22" stroke="{c['ink']}" stroke-width="3.5" stroke-linecap="round"/>
<g class="bob"><path d="M28 24 L70 30 L70 44 L28 48 Z" fill="{c['storm']}"/>
<path d="M42 26 V46 M56 28 V45" stroke="{c['surface']}" stroke-width="4"/></g>
<g fill="none" stroke="{c['calm']}" stroke-width="3" stroke-linecap="round">
<path class="w" d="M44 60 H76 c7 0 7 -9 0 -9"/><path class="w" style="animation-delay:-1.2s" d="M40 70 H66"/></g>"""
    return _img(_icon(body), "Illustration: wind sock in strong wind", "icon")


ANALYTICS_CSS = """<style>
.dw-illus.ring{max-width:220px;margin:0 auto}
.dw-illus.icon{width:64px;height:64px;flex:none}
.dw-legend{display:flex;flex-direction:column;gap:10px;min-width:0}
.dw-legend .row{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:10px}
.dw-legend .row .meter{height:8px;border-radius:999px;background:var(--surface2);overflow:hidden}
.dw-legend .row .meter i{display:block;height:100%;border-radius:999px}
.dw-legend .row .n{font-weight:600;color:var(--ink);min-width:4.5rem;text-align:right}
.dw-legend .row .n small{color:var(--muted);font-weight:400;margin-left:.25rem}
.dw-summary{font-size:1.5rem;line-height:1.3;font-weight:600;color:var(--ink);margin:.2rem 0 .4rem;text-wrap:balance}
.dw-insights{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.dw-insight{background:var(--surface);border:1px solid var(--line);border-radius:22px;padding:18px;box-shadow:var(--shadow);
  display:flex;gap:14px;align-items:flex-start;min-width:0}
.dw-insight .k{font-size:.78rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0}
.dw-insight .v{font-size:1.3rem;font-weight:600;color:var(--ink);margin:.15rem 0 .2rem;line-height:1.2}
.dw-insight .d{font-size:.9rem;color:var(--muted);margin:0;line-height:1.4}
.dw-minis{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:14px}
.dw-mini{background:var(--surface2);border-radius:14px;padding:10px 12px}
.dw-mini .l{font-size:.8rem;color:var(--muted);margin:0}
.dw-mini .v{font-size:1.2rem;font-weight:600;color:var(--ink);margin:0}
@media (max-width:760px){.dw-insights{grid-template-columns:1fr}.dw-summary{font-size:1.25rem}}
</style>"""
