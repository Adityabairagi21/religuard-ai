"""Dark charcoal + orange design system for the Streamlit UI."""
from __future__ import annotations

import html

import streamlit as st

BG, SURFACE, SURFACE_2, BORDER = "#0e0f11", "#16171b", "#1d1f24", "#2a2c33"
TEXT, MUTED, ACCENT, ACCENT_SOFT = "#ecebe8", "#8e9099", "#ff7a1a", "rgba(255,122,26,0.12)"
GOOD, BAD, WARN, INFO = "#3ecf8e", "#f0605d", "#f5b941", "#7aa2f7"
BASE_COLOR, GUARD_COLOR = "#5b5e68", ACCENT

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 85% -10%, rgba(255,122,26,0.07), transparent 60%), {BG}; color: {TEXT}; }}
[data-testid="stSidebar"] {{ background: #111216; border-right: 1px solid {BORDER}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1320px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; color: {TEXT}; }}
code, pre {{ font-family: 'JetBrains Mono', monospace !important; }}
@keyframes rgFade {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
.rg-card {{ background: linear-gradient(180deg, {SURFACE_2}, {SURFACE}); border: 1px solid {BORDER}; border-radius: 14px;
  padding: 18px 20px; animation: rgFade .45s ease both; transition: border-color .2s ease, transform .2s ease; height: 100%; }}
.rg-card:hover {{ border-color: rgba(255,122,26,0.45); transform: translateY(-2px); }}
.rg-kpi-label {{ color: {MUTED}; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; }}
.rg-kpi-value {{ font-size: 30px; font-weight: 800; margin-top: 6px; font-variant-numeric: tabular-nums; }}
.rg-kpi-sub {{ color: {MUTED}; font-size: 12.5px; margin-top: 4px; }}
.rg-delta-up {{ color: {GOOD}; font-weight: 600; }} .rg-delta-down {{ color: {BAD}; font-weight: 600; }}
.rg-hero {{ border: 1px solid {BORDER}; border-radius: 18px; padding: 26px 28px; margin-bottom: 18px; animation: rgFade .5s ease both;
  background: linear-gradient(120deg, rgba(255,122,26,0.10), rgba(255,122,26,0.0) 45%), {SURFACE}; }}
.rg-eyebrow {{ color: {ACCENT}; font-size: 12px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }}
.rg-title {{ font-size: 34px; font-weight: 800; letter-spacing: -0.03em; margin: 6px 0 4px; }}
.rg-sub {{ color: {MUTED}; font-size: 15px; max-width: 820px; line-height: 1.55; }}
.rg-badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: .03em; }}
.rg-badge-sim {{ background: rgba(245,185,65,0.14); color: {WARN}; border: 1px solid rgba(245,185,65,0.35); }}
.rg-badge-live {{ background: rgba(62,207,142,0.14); color: {GOOD}; border: 1px solid rgba(62,207,142,0.35); }}
.rg-badge-pass {{ background: rgba(62,207,142,0.14); color: {GOOD}; }} .rg-badge-fail {{ background: rgba(240,96,93,0.14); color: {BAD}; }}
.rg-badge-muted {{ background: {SURFACE_2}; color: {MUTED}; border: 1px solid {BORDER}; }}
.rg-section {{ font-size: 13px; font-weight: 700; color: {MUTED}; text-transform: uppercase; letter-spacing: .1em; margin: 22px 0 10px; }}
.rg-answer {{ background: {SURFACE}; border: 1px solid {BORDER}; border-left: 3px solid {ACCENT}; border-radius: 12px; padding: 16px 18px;
  font-size: 15.5px; line-height: 1.6; margin-bottom: 12px; animation: rgFade .35s ease both; white-space: pre-wrap; }}
.rg-chunk {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 14px; margin-bottom: 8px; font-size: 13.5px; color: #c9c8c4; }}
.rg-mono {{ font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: {MUTED}; }}
.rg-sg-title {{ font-size: 17px; font-weight: 700; margin-bottom: 6px; }}
.rg-sg-text {{ color: #c4c3bf; font-size: 13.5px; line-height: 1.55; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 16px; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 10px; border: 1px solid {BORDER}; background: {SURFACE_2}; color: {TEXT}; font-weight: 600; transition: all .2s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
.stButton > button[kind="primary"] {{ background: {ACCENT}; color: #1a0d03; border-color: {ACCENT}; }}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.08); color: #1a0d03; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 7px 10px; border-radius: 9px; margin-bottom: 2px; transition: background .15s ease; width: 100%; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {SURFACE_2}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
@media (max-width: 760px) {{ .rg-card {{ margin-bottom: 4px; }} [data-testid="stHorizontalBlock"] {{ row-gap: 12px; }} .rg-title {{ font-size: 26px; }} .rg-kpi-value {{ font-size: 24px; }} .block-container {{ padding: 1.2rem .8rem; }} }}
@media (prefers-reduced-motion: reduce) {{ .rg-card, .rg-hero, .rg-answer {{ animation: none; transition: none; }} }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(eyebrow: str, title: str, sub: str, badge_html: str = "") -> None:
    st.markdown(f'<div class="rg-hero"><div class="rg-eyebrow">{esc(eyebrow)}</div>'
                f'<div class="rg-title">{esc(title)}</div><div class="rg-sub">{sub}</div>'
                f'<div style="margin-top:12px">{badge_html}</div></div>', unsafe_allow_html=True)


def mode_badge(simulated: bool, label: str) -> str:
    cls = "rg-badge-sim" if simulated else "rg-badge-live"
    icon = "SIMULATED" if simulated else "MEASURED - LIVE LLM"
    return f'<span class="rg-badge {cls}">{icon}</span> <span class="rg-mono">&nbsp;{esc(label)}</span>'


def pct(v, digits: int = 0) -> str:
    return "-" if v is None else f"{v * 100:.{digits}f}%"


def kpi(label: str, value: str, sub: str = "", delta: float | None = None, good_when_up: bool = True,
        color: str | None = None) -> str:
    d = ""
    if delta is not None and abs(delta) > 1e-9:
        up = delta > 0
        cls = "rg-delta-up" if up == good_when_up else "rg-delta-down"
        d = f'<span class="{cls}">{"+" if up else ""}{delta * 100:.0f} pts</span> vs baseline'
    style = f' style="color:{color}"' if color else ""
    return (f'<div class="rg-card"><div class="rg-kpi-label">{esc(label)}</div>'
            f'<div class="rg-kpi-value"{style}>{esc(value)}</div>'
            f'<div class="rg-kpi-sub">{d or esc(sub) or ("same as baseline" if delta is not None else "&nbsp;")}</div></div>')


def kpi_row(cards: list[str]) -> None:
    cols = st.columns(len(cards))
    for c, html_ in zip(cols, cards):
        c.markdown(html_, unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="rg-section">{esc(title)}</div>', unsafe_allow_html=True)


def result_badge(passed: bool) -> str:
    return '<span class="rg-badge rg-badge-pass">PASS</span>' if passed else '<span class="rg-badge rg-badge-fail">FAIL</span>'
