"""Shared theme — keeps all tabs visually consistent with Allen's stock/job/etc agents."""
from __future__ import annotations
import streamlit as st

CSS = """
<style>
  /* Match the dark aesthetic of the stock/job agents */
  .main .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px; }
  h1, h2, h3 { color: #F1F5F9; letter-spacing: -0.4px; }
  .app-title {
    font-size: 26px; font-weight: 700; color: #F1F5F9;
    margin: 0 0 2px 0; letter-spacing: -0.6px;
  }
  .app-sub {
    font-size: 13px; color: #64748B; margin-bottom: 14px;
  }
  /* Metric tile */
  .metric-tile {
    background: #0F172A; border: 1px solid #1E293B; border-radius: 12px;
    padding: 14px 16px;
  }
  .metric-label { font-size: 11px; color: #64748B; text-transform: uppercase; letter-spacing: 1px; }
  .metric-value { font-size: 22px; font-weight: 700; color: #E2E8F0; margin-top: 3px; }
  /* Banner chip used for backend/source info */
  .chip {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    background: #0C1A2E; border: 1px solid #1E3A5F; color: #38BDF8;
    font-size: 11px; font-weight: 500; letter-spacing: 0.5px;
    margin-right: 6px;
  }
  .chip.warn { background: #2A1C0C; border-color: #5F3C1E; color: #F59E0B; }
  .chip.ok   { background: #0C2A1C; border-color: #1E5F3C; color: #22C55E; }
  .chip.err  { background: #2A0C0C; border-color: #5F1E1E; color: #EF4444; }
  /* Text-item card */
  .item-card {
    background: #0F172A; border: 1px solid #1E293B; border-radius: 10px;
    padding: 12px 14px; margin: 8px 0;
  }
  .item-card .meta { color: #64748B; font-size: 11px; margin-bottom: 6px; }
  .item-card .body { color: #E2E8F0; font-size: 13px; line-height: 1.55; white-space: pre-wrap; }
  /* Sidebar tightening */
  section[data-testid="stSidebar"] { background: #0A0F1C; }
  /* Hide Streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def plotly_template():
    """Dark scatter template for Plotly."""
    return {
        "layout": {
            "paper_bgcolor": "#0A0F1C",
            "plot_bgcolor": "#0A0F1C",
            "font": {"family": "system-ui, sans-serif", "color": "#E2E8F0"},
            "xaxis": {"gridcolor": "#1E293B", "zerolinecolor": "#1E293B",
                       "showticklabels": False, "title": ""},
            "yaxis": {"gridcolor": "#1E293B", "zerolinecolor": "#1E293B",
                       "showticklabels": False, "title": ""},
            "margin": {"l": 10, "r": 10, "t": 30, "b": 10},
            "legend": {"bgcolor": "rgba(0,0,0,0)", "bordercolor": "#1E293B"},
            "hoverlabel": {"bgcolor": "#0F172A", "bordercolor": "#1E293B",
                            "font": {"color": "#E2E8F0", "size": 12}},
        }
    }


def header(title: str, sub: str):
    st.markdown(
        f'<div class="app-title">{title}</div><div class="app-sub">{sub}</div>',
        unsafe_allow_html=True,
    )


def metric_tile(label: str, value: str):
    st.markdown(
        f'<div class="metric-tile"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )
