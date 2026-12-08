from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analysis import (
    ANOMALY_METHODS,
    COLUMN_ALIASES,
    PARAM_KEYS,
    PARAM_SPECS,
    SAMPLE_DATA_PATH,
    SKLEARN_AVAILABLE,
    STATUS_COLORS,
    STATUS_RANK,
    ParamSpec,
    auto_detect_columns,
    compute_summary_statistics,
    detect_anomalies,
    evaluate_dataframe_conditions,
    evaluate_parameter,
    generate_recommendations,
    prepare_environmental_dataframe,
)


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AirWise - Smart Environment Monitor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

def build_theme_css(day_mode: bool, neon_mode: bool = False) -> str:
    if day_mode:
        app_bg = "#F6F5EF"
        sidebar_bg = "#F0EFE7"
        header_bg = "rgba(246, 245, 239, 0.92)"
        text_primary = "#1B2A22"
        text_secondary = "#5B685F"
        card_bg = "rgba(255, 254, 250, 0.96)"
        card_border = "#DDE2D7"
        card_shadow = "0 10px 28px rgba(28, 45, 34, 0.07)"
        accent_primary = "#14532D"
        accent_mint = "#26734D"
        accent_cyan = "#0F766E"
        pill_normal_bg = "rgba(52, 211, 153, 0.20)"
        pill_normal_fg = "#047857"
        pill_caution_bg = "rgba(245, 158, 11, 0.20)"
        pill_caution_fg = "#B45309"
        pill_warning_bg = "rgba(239, 68, 68, 0.18)"
        pill_warning_fg = "#B91C1C"
        disclaimer_bg = "#EEF2E9"
        btn_bg = "#FFFEFA"
        btn_text = "#1B2A22"
        tab_bg = "#EEEFE8"
        chart_glow_primary = "rgba(20, 83, 45, 0.16)"
        chart_glow_secondary = "rgba(15, 118, 110, 0.12)"
        caution_text = "#B45309"
    else:
        app_bg = (
            "radial-gradient(circle at 12% 8%, rgba(52, 211, 153, 0.12), transparent 38%), "
            "radial-gradient(circle at 88% 14%, rgba(34, 211, 238, 0.10), transparent 35%), "
            "#0D1F1A"
        )
        sidebar_bg = "rgba(10, 26, 22, 0.88)"
        header_bg = "rgba(13, 31, 26, 0.78)"
        text_primary = "#ECFDF5"
        text_secondary = "#A7F3D0"
        card_bg = "rgba(19, 46, 38, 0.58)"
        card_border = "rgba(110, 231, 183, 0.22)"
        card_shadow = "0 10px 28px rgba(0, 0, 0, 0.30)"
        accent_primary = "#34D399"
        accent_mint = "#6EE7B7"
        accent_cyan = "#22D3EE"
        pill_normal_bg = "rgba(52, 211, 153, 0.18)"
        pill_normal_fg = "#6EE7B7"
        pill_caution_bg = "rgba(245, 158, 11, 0.22)"
        pill_caution_fg = "#FCD34D"
        pill_warning_bg = "rgba(239, 68, 68, 0.22)"
        pill_warning_fg = "#FCA5A5"
        disclaimer_bg = "rgba(34, 211, 238, 0.10)"
        btn_bg = "rgba(22, 54, 45, 0.78)"
        btn_text = "#ECFDF5"
        tab_bg = "rgba(19, 46, 38, 0.55)"
        chart_glow_primary = "rgba(52, 211, 153, 0.20)"
        chart_glow_secondary = "rgba(34, 211, 238, 0.14)"
        caution_text = "#FCD34D"

        if neon_mode:
            app_bg = (
                "radial-gradient(circle at 10% 8%, rgba(168, 85, 247, 0.24), transparent 38%), "
                "radial-gradient(circle at 88% 12%, rgba(34, 211, 238, 0.18), transparent 35%), "
                "radial-gradient(circle at 54% 92%, rgba(236, 72, 153, 0.12), transparent 40%), "
                "#0B0B18"
            )
            sidebar_bg = "rgba(12, 12, 30, 0.92)"
            header_bg = "rgba(11, 11, 24, 0.84)"
            text_secondary = "#C4B5FD"
            card_bg = "rgba(25, 24, 48, 0.76)"
            card_border = "rgba(167, 139, 250, 0.34)"
            card_shadow = "0 10px 30px rgba(0, 0, 0, 0.34)"
            accent_primary = "#A78BFA"
            accent_mint = "#22D3EE"
            accent_cyan = "#F472B6"
            disclaimer_bg = "rgba(168, 85, 247, 0.12)"
            btn_bg = "rgba(32, 28, 60, 0.88)"
            tab_bg = "rgba(25, 24, 48, 0.72)"
            chart_glow_primary = "rgba(167, 139, 250, 0.22)"
            chart_glow_secondary = "rgba(244, 114, 182, 0.17)"

    return f"""
    <style>
        {f'''
        /* Warm light-mode readability overrides. */
        .st-key-main_navigation [role="radio"]:not([aria-checked="true"]) {{
            background: #FFFFFF !important;
            color: #1B2A22 !important;
        }}
        .st-key-main_navigation [role="radio"]:not([aria-checked="true"]) > div:first-child {{
            background: #FFFFFF !important;
            border: 1px solid #AAB4AA !important;
        }}
        .st-key-env_context button,
        [data-testid="stSegmentedControl"] button {{
            background: #FFFFFF !important;
            color: #1B2A22 !important;
            border: 1px solid #E2E5DD !important;
        }}
        .st-key-env_context button[aria-checked="true"],
        .st-key-env_context button[aria-pressed="true"],
        .st-key-env_context button[data-selected="true"],
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background: #FFFFFF !important;
            color: {caution_text} !important;
            border: 1px solid {caution_text} !important;
            box-shadow: 0 0 8px rgba(180, 83, 9, 0.16) !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .kpi-card > div:first-child, .kpi-value, .kpi-unit,
        .status-card > div:first-child,
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
        [data-testid="stDataFrame"] {{
            color: {caution_text} !important;
        }}
        [data-testid="stAlert"] {{
            background: #253247 !important;
            border-color: #3B4A61 !important;
        }}
        [data-testid="stDataFrame"] {{
            --gdg-text-dark: {caution_text};
            --gdg-text-medium: {caution_text};
            --gdg-text-light: {caution_text};
            --gdg-bg-cell: #FFFEFA;
            --gdg-bg-header: #FFF3DF;
            --gdg-border-color: #E9C99D;
        }}
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stWidgetLabel"] label {{
            color: {caution_text} !important;
        }}
        .threshold-param-label {{
            color: {caution_text} !important;
            font-weight: 750;
            margin: 0.25rem 0 0.5rem;
        }}
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] span {{
            color: #FFFFFF !important;
        }}
        ''' if day_mode else ''}
        [data-testid="stMainBlockContainer"], .main .block-container {{
            max-width: 1500px;
            padding-top: 5rem !important;
            padding-bottom: 3rem;
        }}
        .brand-header {{
            display: flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.25rem 0 1rem;
            margin-bottom: 1.6rem;
            border-bottom: 1px solid {card_border};
        }}
        /* Left-side page navigation: soft oval selection and hover glow. */
        .st-key-main_navigation [role="radiogroup"] {{
            gap: 0.45rem !important;
        }}
        .st-key-main_navigation [role="radio"] {{
            padding: 0.62rem 0.9rem !important;
            border: 1px solid transparent !important;
            border-radius: 999px !important;
            background: transparent !important;
            transition: transform 180ms ease, box-shadow 180ms ease,
                        background 180ms ease, border-color 180ms ease;
        }}
        .st-key-main_navigation [role="radio"]:hover {{
            transform: scale(1.035);
            border-color: {card_border} !important;
            box-shadow: 0 0 12px {chart_glow_primary}, 0 0 22px {chart_glow_secondary};
        }}
        .st-key-main_navigation [role="radio"][aria-checked="true"] {{
            border-color: {accent_primary} !important;
            background: {tab_bg} !important;
            box-shadow: 0 0 12px {chart_glow_primary}, 0 0 22px {chart_glow_secondary};
        }}
        .st-key-main_navigation [role="radio"]:focus-visible {{
            outline: 2px solid {accent_primary} !important;
            outline-offset: 2px;
        }}
        .brand-mark {{
            width: 42px;
            height: 42px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 14px;
            background: {accent_primary};
            color: #FFFFFF !important;
            font-size: 1.35rem;
            font-weight: 700;
        }}
        .brand-title {{
            color: {text_primary} !important;
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.15;
        }}
        .brand-subtitle {{
            color: {text_secondary} !important;
            font-size: 0.73rem;
            letter-spacing: 0.06em;
            margin-top: 0.16rem;
            text-transform: uppercase;
        }}
        .dashboard-kicker {{
            color: {accent_primary} !important;
            font-size: 0.73rem;
            font-weight: 750;
            letter-spacing: 0.15em;
            margin: 0.15rem 0 0.45rem;
            text-transform: uppercase;
        }}
        [data-testid="stPlotlyChart"] {{
            border: 1px solid {card_border};
            border-radius: 18px;
            background: {card_bg};
            box-shadow: 0 0 14px {chart_glow_primary}, 0 0 28px {chart_glow_secondary}, {card_shadow};
            padding: 0.35rem;
            transition: box-shadow 0.24s ease, transform 0.24s ease;
        }}
        [data-testid="stPlotlyChart"]:hover {{
            box-shadow: 0 0 18px {chart_glow_primary}, 0 0 36px {chart_glow_secondary}, {card_shadow};
            transform: translateY(-2px);
        }}
        /* Strong colored glow on graph marks, pie slices, and bars. */
        [data-testid="stPlotlyChart"] .scatterlayer path.js-line,
        [data-testid="stPlotlyChart"] .scatterlayer .point,
        [data-testid="stPlotlyChart"] .pielayer path,
        [data-testid="stPlotlyChart"] .barlayer path,
        [data-testid="stPlotlyChart"] .treemaplayer path {{
            filter: drop-shadow(0 0 5px {chart_glow_primary})
                    drop-shadow(0 0 10px {chart_glow_secondary});
        }}
        [data-testid="stPlotlyChart"] .heatmaplayer image,
        [data-testid="stPlotlyChart"] .contourlayer image {{
            filter: drop-shadow(0 0 7px {chart_glow_primary});
        }}
        [data-testid="stPlotlyChart"] .scatterlayer .js-line {{
            filter: drop-shadow(0 0 6px {chart_glow_primary})
                    drop-shadow(0 0 12px {chart_glow_secondary});
        }}
        /* App & Sidebar Surfaces */
        .stApp, [data-testid="stAppViewContainer"] {{
            background: {app_bg} !important;
            color: {text_primary} !important;
        }}
        [data-testid="stHeader"] {{
            background: {header_bg} !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
        }}
        [data-testid="stSidebar"] {{
            background: {sidebar_bg} !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-right: 1px solid {card_border} !important;
        }}
        [data-testid="stSidebar"] * ,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp li, .stApp span {{
            color: {text_primary};
        }}
        .stApp [data-testid="stCaptionContainer"] p,
        .stApp small {{
            color: {text_secondary} !important;
        }}

        /* Top Prototype Disclaimer Banner */
        .disclaimer-banner {{
            padding: 0.9rem 1.2rem;
            border-radius: 16px;
            border: 1px solid rgba(34, 211, 238, 0.35);
            border-left: 5px solid {accent_cyan};
            background: {disclaimer_bg};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            margin-bottom: 1rem;
            font-size: 0.94rem;
            color: {text_primary};
            box-shadow: {card_shadow};
            transition: box-shadow 0.22s ease, border-color 0.22s ease;
        }}
        .disclaimer-banner:hover {{
            box-shadow: 0 0 22px rgba(52, 211, 153, 0.24);
            border-color: rgba(110, 231, 183, 0.55);
        }}

        /* Dataset Badges */
        .demo-badge, .custom-badge {{
            display: inline-block;
            padding: 0.28rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            backdrop-filter: blur(10px);
            margin-bottom: 0.45rem;
        }}
        .demo-badge {{
            background: rgba(34, 211, 238, 0.14);
            border: 1px solid rgba(34, 211, 238, 0.48);
            color: {accent_cyan} !important;
        }}
        .custom-badge {{
            background: rgba(52, 211, 153, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.52);
            color: {accent_primary} !important;
        }}

        /* Glassmorphism Cards (16px rounded + soft green glow on hover) */
        .kpi-card, .status-card, .rec-card, [data-testid="stMetric"] {{
            border-radius: 18px !important;
            background: {card_bg} !important;
            border: 1px solid {card_border} !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            box-shadow: {card_shadow};
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }}
        [data-testid="stMetric"] {{
            padding: 0.9rem 1rem !important;
        }}
        .kpi-card {{
            padding: 0.95rem 1.05rem;
            height: 100%;
            cursor: help;
        }}
        .kpi-card:focus-visible {{
            outline: 2px solid {accent_primary};
            outline-offset: 3px;
        }}
        .status-card {{
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .rec-card {{
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.8rem;
        }}
        .kpi-card:hover, .status-card:hover, .rec-card:hover, [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: rgba(110, 231, 183, 0.65) !important;
            box-shadow: 0 0 24px rgba(52, 211, 153, 0.34), 0 10px 26px rgba(52, 211, 153, 0.14) !important;
        }}

        .status-normal {{
            border-left: 6px solid #34D399 !important;
        }}
        .status-caution {{
            border-left: 6px solid #F59E0B !important;
        }}
        .status-warning {{
            border-left: 6px solid #EF4444 !important;
        }}

        /* Secondary Metric Cyan Accents */
        .secondary-cyan {{
            color: {accent_cyan} !important;
            font-weight: 600;
        }}
        [data-testid="stMetricValue"] {{
            color: {accent_cyan} !important;
        }}
        .kpi-value {{
            font-size: 1.68rem;
            font-weight: 800;
            margin: 0.25rem 0;
            color: {accent_primary};
        }}
        .kpi-unit {{
            font-size: 0.95rem;
            font-weight: 500;
            color: {accent_mint};
        }}

        /* Status Pills */
        .pill {{
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 700;
        }}
        .pill-normal {{
            background-color: {pill_normal_bg};
            color: {pill_normal_fg} !important;
            border: 1px solid rgba(52, 211, 153, 0.35);
        }}
        .pill-caution {{
            background-color: {pill_caution_bg};
            color: {pill_caution_fg} !important;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }}
        .pill-warning {{
            background-color: {pill_warning_bg};
            color: {pill_warning_fg} !important;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }}

        /* Bubble Style: Pill-Shaped Buttons, Toggles, Segmented Controls & Tabs */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {{
            border-radius: 12px !important;
            background: {btn_bg} !important;
            color: {btn_text} !important;
            border: 1px solid {card_border} !important;
            padding: 0.45rem 1.25rem !important;
            transition: all 0.2s ease !important;
        }}
        [data-testid="stBaseButton-primary"] {{
            background: {accent_primary} !important;
            color: #FFFFFF !important;
            border-color: {accent_primary} !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: {accent_primary} !important;
            box-shadow: 0 0 18px rgba(52, 211, 153, 0.30) !important;
        }}

        /* Pill-shaped Toggle Switch */
        [data-testid="stCheckbox"] label,
        [data-baseweb="checkbox"] {{
            border-radius: 9999px !important;
        }}
        [data-baseweb="checkbox"] > div:first-child {{
            border-radius: 9999px !important;
        }}

        /* Pill-shaped Segmented Control & Radio Pills */
        [data-testid="stSegmentedControl"] div[role="radiogroup"],
        [data-baseweb="button-group"] {{
            border-radius: 9999px !important;
            background: {card_bg} !important;
            border: 1px solid {card_border} !important;
            padding: 0.2rem !important;
        }}
        [data-testid="stSegmentedControl"] button,
        [data-baseweb="button-group"] button {{
            border-radius: 9999px !important;
            transition: all 0.2s ease !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-baseweb="button-group"] button[aria-checked="true"] {{
            background: linear-gradient(135deg, {accent_primary}, {accent_cyan}) !important;
            color: #06211A !important;
            font-weight: 700 !important;
        }}

        /* Pill-shaped Tabs */
        [data-baseweb="tab-list"] {{
            gap: 0.45rem !important;
        }}
        [data-baseweb="tab"] {{
            border-radius: 9999px !important;
            background: {tab_bg} !important;
            border: 1px solid {card_border} !important;
            padding: 0.4rem 1rem !important;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{
            background: rgba(52, 211, 153, 0.22) !important;
            border-color: {accent_primary} !important;
            box-shadow: 0 0 14px rgba(52, 211, 153, 0.22) !important;
        }}

        /* Expanders rounded glass look */
        [data-testid="stExpander"] {{
            border-radius: 16px !important;
            background: {card_bg} !important;
            border: 1px solid {card_border} !important;
        }}
        {f'''
        /* Keep all environment mode choices white in Warm Light Theme. */
        .st-key-env_context button,
        [data-testid="stSegmentedControl"] button {{
            background: #FFFFFF !important;
            color: #1B2A22 !important;
            border: 1px solid #E2E5DD !important;
        }}
        .st-key-env_context button[aria-checked="true"],
        .st-key-env_context button[aria-pressed="true"],
        .st-key-env_context button[data-selected="true"],
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background: #FFFFFF !important;
            color: {caution_text} !important;
            border: 1px solid {caution_text} !important;
            box-shadow: 0 0 8px rgba(180, 83, 9, 0.16) !important;
        }}
        [data-testid="stDataFrame"] {{
            --gdg-text-dark: {caution_text};
            --gdg-text-medium: {caution_text};
            --gdg-text-light: {caution_text};
            --gdg-bg-cell: #FFFEFA;
            --gdg-bg-header: #FFF3DF;
            --gdg-border-color: #E9C99D;
        }}
        ''' if day_mode else ''}
    </style>
    """


def apply_eco_plotly_theme(fig: go.Figure, day_mode: bool) -> go.Figure:
    font_color = "#B45309" if day_mode else "#ECFDF5"
    grid_color = "rgba(15, 36, 29, 0.10)" if day_mode else "rgba(110, 231, 183, 0.12)"
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=font_color),
    )
    fig.update_xaxes(gridcolor=grid_color, zerolinecolor=grid_color)
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color)
    for trace in fig.data:
        if trace.type in ("scatter", "bar"):
            marker = getattr(trace, "marker", None)
            if marker is not None and getattr(marker, "color", None) is not None:
                marker.line = dict(color=marker.color, width=2)
            if trace.type == "scatter" and getattr(trace, "mode", None) and "lines" in trace.mode:
                trace.line.width = max(float(trace.line.width or 2), 3.2)
        elif trace.type == "pie":
            trace.marker.line = dict(color="#FFFDF8" if day_mode else "#0D1F1A", width=2)
    return fig


# ---------------------------------------------------------------------------
# Data Loading Helper (Cached for Streamlit)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_sample_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    '<div style="font-size:1.1rem;font-weight:800;letter-spacing:.02em">AirWise</div>'
    '<div style="font-size:.68rem;letter-spacing:.14em;opacity:.72;margin:.2rem 0 .9rem">WORKSPACE</div>',
    unsafe_allow_html=True,
)
active_page = st.sidebar.radio(
    "Workspace pages",
    options=[
        "Overview",
        "Actionable Recommendations",
        "Trends & Statistics",
        "Before & After",
        "Project Info",
    ],
    key="main_navigation",
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.subheader("Control Panel")

day_mode = st.sidebar.toggle(
    "Warm Light Theme",
    value=False,
    key="dashboard_light_theme_dark_default",
    help="Switch between the cream-and-forest dashboard and the dark theme.",
)
neon_mode = st.sidebar.toggle(
    "Neon Night Accents",
    value=True,
    key="dashboard_neon_accents_dark_default",
    help="Use violet, cyan, and pink highlights when dark theme is selected.",
)
st.markdown(build_theme_css(day_mode, neon_mode), unsafe_allow_html=True)
st.sidebar.markdown("---")


def show_project_dataframe(data: pd.DataFrame, **kwargs) -> None:
    """Render project tables with a light, readable palette in Warm Light Theme."""
    if day_mode:
        data = data.style.set_properties(
            **{
                "background-color": "#FFFEFA",
                "color": "#B45309",
                "border-color": "#E9C99D",
            }
        ).set_table_styles(
            [
                {
                    "selector": "th.col_heading, th.row_heading",
                    "props": [
                        ("background-color", "#FFF3DF"),
                        ("color", "#B45309"),
                        ("border-color", "#E9C99D"),
                        ("font-weight", "700"),
                    ],
                }
            ],
            overwrite=False,
        )
    st.dataframe(data, **kwargs)

data_source = st.sidebar.radio(
    "Data Source",
    options=["Built-in Sample / Demo Dataset", "Enter Manual Reading", "Upload Custom CSV"],
    index=0,
)

raw_df: Optional[pd.DataFrame] = None
is_demo_data = data_source == "Built-in Sample / Demo Dataset"
is_manual_data = data_source == "Enter Manual Reading"

if is_demo_data:
    if not SAMPLE_DATA_PATH.exists():
        st.error(f"Sample dataset not found at `{SAMPLE_DATA_PATH}`.")
        st.stop()
    raw_df = load_sample_csv(SAMPLE_DATA_PATH)
    st.sidebar.info("Using **sample_data.csv** (48-hour realistic demonstration dataset).")
elif is_manual_data:
    st.sidebar.caption("Choose a preset or enter a reading. Add readings to build a session history and trend charts.")
    manual_defaults = {
        "temperature_c": 23.0,
        "humidity_pct": 45.0,
        "pm25_ugm3": 10.0,
        "pm10_ugm3": 20.0,
        "gas_sensor_au": 100.0,
    }
    manual_presets = {
        "Normal": {
            "temperature_c": 24.0, "humidity_pct": 50.0, "pm25_ugm3": 12.0,
            "pm10_ugm3": 28.0, "gas_sensor_au": 150.0,
        },
        "Caution": {
            "temperature_c": 29.0, "humidity_pct": 68.0, "pm25_ugm3": 32.0,
            "pm10_ugm3": 61.0, "gas_sensor_au": 245.0,
        },
        "Warning": {
            "temperature_c": 32.0, "humidity_pct": 80.0, "pm25_ugm3": 65.0,
            "pm10_ugm3": 120.0, "gas_sensor_au": 400.0,
        },
    }
    preset_cols = st.sidebar.columns(3)
    for col, preset_name in zip(preset_cols, manual_presets):
        if col.button(preset_name, key=f"manual_preset_{preset_name.lower()}", use_container_width=True):
            for key, value in manual_presets[preset_name].items():
                st.session_state[f"manual_{key}"] = value

    manual_values: Dict[str, float] = {}
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        manual_values[key] = st.sidebar.number_input(
            f"{spec.label} ({spec.unit})",
            min_value=float(spec.min_bound),
            max_value=float(spec.max_bound),
            value=manual_defaults[key],
            step=float(spec.step),
            key=f"manual_{key}",
        )
    manual_notes = st.sidebar.text_input("Notes (optional)", key="manual_notes")
    if "manual_readings_history" not in st.session_state:
        st.session_state["manual_readings_history"] = []

    add_col, clear_col = st.sidebar.columns(2)
    if add_col.button("Add reading & analyze", key="add_manual_reading", type="primary", use_container_width=True):
        st.session_state["manual_readings_history"].append(
            {
                "timestamp": pd.Timestamp.now().floor("s"),
                **manual_values,
                "notes": manual_notes,
            }
        )
    if clear_col.button("Clear history", key="clear_manual_history", use_container_width=True):
        st.session_state["manual_readings_history"] = []

    manual_history = st.session_state["manual_readings_history"]
    if manual_history:
        raw_df = pd.DataFrame(manual_history)
        st.sidebar.caption(f"{len(manual_history)} reading(s) saved for this session.")
        st.sidebar.download_button(
            "Download manual readings CSV",
            data=raw_df.to_csv(index=False).encode("utf-8"),
            file_name="manual_readings.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.sidebar.info("Your current values are analyzed live. Click **Add reading & analyze** to save them and build history.")
        raw_df = pd.DataFrame(
            [
                {
                    "timestamp": pd.Timestamp.now().floor("s"),
                    **manual_values,
                    "notes": manual_notes,
                }
            ]
        )
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload Indoor Environment CSV",
        type=["csv"],
        help="CSV should include columns for Temperature (°C), Humidity (%), PM2.5, PM10, and Gas Sensor Response.",
    )
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        st.sidebar.warning("No file uploaded yet. Falling back to Sample / Demo Data until a CSV is uploaded.")
        raw_df = load_sample_csv(SAMPLE_DATA_PATH)
        is_demo_data = True

if SAMPLE_DATA_PATH.exists():
    st.sidebar.download_button(
        label="Download Sample CSV Template",
        data=SAMPLE_DATA_PATH.read_bytes(),
        file_name="sample_data.csv",
        mime="text/csv",
        width="stretch",
    )

# Column mapping (auto-detected + editable for custom CSVs)
auto_map = auto_detect_columns(list(raw_df.columns))
if not is_demo_data and not is_manual_data:
    with st.sidebar.expander("Column Mapping (Custom CSV)", expanded=any(v is None for k, v in auto_map.items() if k != "timestamp")):
        cols_with_none = ["(None - auto-generate)"] + list(raw_df.columns)
        ts_default = auto_map["timestamp"] if auto_map["timestamp"] in raw_df.columns else "(None - auto-generate)"
        selected_ts = st.selectbox(
            "Timestamp column",
            options=cols_with_none,
            index=cols_with_none.index(ts_default),
        )
        auto_map["timestamp"] = None if selected_ts == "(None - auto-generate)" else selected_ts

        for key in PARAM_KEYS:
            spec = PARAM_SPECS[key]
            default_col = auto_map[key] if auto_map[key] in raw_df.columns else raw_df.columns[0]
            auto_map[key] = st.selectbox(
                f"{spec.label} ({spec.unit})",
                options=list(raw_df.columns),
                index=list(raw_df.columns).index(default_col),
            )

try:
    df_clean, prep_warnings = prepare_environmental_dataframe(raw_df, auto_map)
except ValueError as exc:
    st.error(f"Dataset error: {exc}")
    st.stop()

# Threshold Configuration
st.sidebar.markdown("---")
st.sidebar.subheader("Condition Thresholds (Demo)")
st.sidebar.caption(
    "Demonstration thresholds for educational analysis — **not** medical, occupational, or regulatory certification."
)

def _reset_threshold_state(force: bool = False) -> None:
    for k, sp in PARAM_SPECS.items():
        if force or f"th_ch_{k}" not in st.session_state:
            st.session_state[f"th_ch_{k}"] = float(sp.caution_high)
        if force or f"th_wh_{k}" not in st.session_state:
            st.session_state[f"th_wh_{k}"] = float(sp.warning_high)
        if sp.caution_low is not None and (force or f"th_cl_{k}" not in st.session_state):
            st.session_state[f"th_cl_{k}"] = float(sp.caution_low)
        if sp.warning_low is not None and (force or f"th_wl_{k}" not in st.session_state):
            st.session_state[f"th_wl_{k}"] = float(sp.warning_low)


_reset_threshold_state(force=False)

if st.sidebar.button("Reset Demo Thresholds", width="stretch"):
    _reset_threshold_state(force=True)

thresholds: Dict[str, Dict[str, Optional[float]]] = {}
with st.sidebar.expander("Configure Normal / Caution / Warning Limits", expanded=False):
    for key, spec in PARAM_SPECS.items():
        st.markdown(
            f'<div class="threshold-param-label">{spec.label} ({spec.unit})</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        caution_high = c1.number_input(
            "Caution >",
            min_value=float(spec.min_bound),
            max_value=float(spec.max_bound),
            step=float(spec.step),
            key=f"th_ch_{key}",
        )
        if st.session_state[f"th_wh_{key}"] < caution_high:
            st.session_state[f"th_wh_{key}"] = float(caution_high)
        warning_high = c2.number_input(
            "Warning >",
            min_value=float(caution_high),
            max_value=float(spec.max_bound),
            step=float(spec.step),
            key=f"th_wh_{key}",
        )
        caution_low = None
        warning_low = None
        if spec.caution_low is not None and spec.warning_low is not None:
            l1, l2 = st.columns(2)
            if st.session_state[f"th_wl_{key}"] > caution_high:
                st.session_state[f"th_wl_{key}"] = float(caution_high)
            warning_low = l1.number_input(
                "Warning <",
                min_value=float(spec.min_bound),
                max_value=float(caution_high),
                step=float(spec.step),
                key=f"th_wl_{key}",
            )
            if st.session_state[f"th_cl_{key}"] < warning_low:
                st.session_state[f"th_cl_{key}"] = float(warning_low)
            if st.session_state[f"th_cl_{key}"] > caution_high:
                st.session_state[f"th_cl_{key}"] = float(caution_high)
            caution_low = l2.number_input(
                "Caution <",
                min_value=float(warning_low),
                max_value=float(caution_high),
                step=float(spec.step),
                key=f"th_cl_{key}",
            )
        thresholds[key] = {
            "caution_high": caution_high,
            "warning_high": warning_high,
            "caution_low": caution_low,
            "warning_low": warning_low,
        }

# Anomaly Detection Settings
st.sidebar.markdown("---")
st.sidebar.subheader("Anomaly Detection")
anomaly_method = st.sidebar.selectbox(
    "Detection Method",
    options=[
        "Auto (Isolation Forest with Rule Fallback)",
        "Isolation Forest (ML)",
        "Rule-Based Fallback (Z-Score & Spike)",
    ],
    index=0,
)
contamination_rate = st.sidebar.slider(
    "Isolation Forest Contamination",
    min_value=0.02,
    max_value=0.15,
    value=0.05,
    step=0.01,
    help="Expected fraction of anomalous readings in the dataset.",
)
zscore_limit = st.sidebar.slider(
    "Rule-Based Fallback Z-Score Limit",
    min_value=2.0,
    max_value=3.5,
    value=2.5,
    step=0.1,
    help="Used when Rule-Based Fallback is active.",
)

# Run Pipeline
df_eval = evaluate_dataframe_conditions(df_clean, thresholds)
df_eval, anomaly_engine_used, anomaly_fallback_note = detect_anomalies(
    df_eval,
    method_choice=anomaly_method,
    contamination=contamination_rate,
    zscore_threshold=zscore_limit,
)

# Active Reading Selector (defaults to Latest Reading)
st.sidebar.markdown("---")
st.sidebar.subheader("Inspect Reading")
inspect_mode = st.sidebar.radio(
    "Active Time Point",
    options=["Latest Reading", "Peak Warning / Worst Event", "Select Timestamp"],
    index=0,
)

if inspect_mode == "Latest Reading":
    active_idx = len(df_eval) - 1
elif inspect_mode == "Peak Warning / Worst Event":
    severity_scores = (
        df_eval["overall_status"].map(STATUS_RANK) * 100
        + df_eval["pm25_ugm3"] / thresholds["pm25_ugm3"]["warning_high"]
        + df_eval["gas_sensor_au"] / thresholds["gas_sensor_au"]["warning_high"]
        + df_eval["temperature_c"] / thresholds["temperature_c"]["warning_high"]
        + df_eval["humidity_pct"] / thresholds["humidity_pct"]["warning_high"]
    )
    active_idx = int(severity_scores.idxmax())
else:
    ts_options = df_eval["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    chosen_ts = st.sidebar.selectbox("Choose Timestamp", options=ts_options, index=len(ts_options) - 1)
    active_idx = ts_options.index(chosen_ts)

active_row = df_eval.iloc[active_idx]
prev_row = df_eval.iloc[active_idx - 1] if active_idx > 0 else active_row


# ---------------------------------------------------------------------------
# Header, Disclaimer & Environment Selector
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="brand-header">
        <div class="brand-mark">SE</div>
        <div>
            <div class="brand-title">AirWise</div>
            <div class="brand-subtitle">Smart Environment Monitor</div>
        </div>
    </div>
    <div class="dashboard-kicker">Sensor workspace</div>
    """,
    unsafe_allow_html=True,
)
st.title("Environment overview")
st.caption("A clear, student-friendly view of environmental readings and analysis.")

st.markdown(
    """
    <div class="disclaimer-banner">
        <strong>Prototype Disclaimer:</strong> Software analysis of uploaded/simulated data — not a live sensor reading.
        <span style="opacity: 0.85;">Built-in thresholds are demonstration defaults only, not medical or regulatory certification.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

hdr_left, hdr_right = st.columns([1.1, 1.3])
with hdr_left:
    if is_demo_data:
        st.markdown('<span class="demo-badge">SAMPLE / DEMO DATA ACTIVE</span>', unsafe_allow_html=True)
    elif is_manual_data:
        reading_count = len(st.session_state.get("manual_readings_history", []))
        badge_text = f"MANUAL READING ACTIVE · {reading_count} SAVED" if reading_count else "MANUAL READING ACTIVE"
        st.markdown(f'<span class="custom-badge">{badge_text}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="custom-badge">CUSTOM UPLOADED CSV DATA ACTIVE</span>', unsafe_allow_html=True)
with hdr_right:
    if "env_context" not in st.session_state:
        st.session_state["env_context"] = "Indoor"
    env_context = st.segmented_control(
        "Environment Context (Dynamic Recommendations)",
        options=["Indoor", "Outdoor"],
        selection_mode="single",
        required=True,
        key="env_context",
    )
    if env_context is None:
        env_context = "Indoor"

for w in prep_warnings:
    st.warning(w)


# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
# Page navigation is in the left sidebar; each selection renders its page below.


# ===========================================================================
# TAB 1: Overview, Current/Latest Readings, Dataset Status & Anomalies
# ===========================================================================
if active_page == "Overview":
    overall_st = str(active_row["overall_status"])
    st_class = f"status-{overall_st.lower()}"
    ts_str = active_row["timestamp"].strftime("%Y-%m-%d %H:%M")
    note_str = f" — *{active_row['notes']}*" if active_row.get("notes", "") else ""

    anomaly_total = int(df_eval["is_anomaly"].sum())
    anomaly_pct = (anomaly_total / len(df_eval)) * 100.0
    active_anom_badge = (
        f" | **Anomaly Flagged:** Yes ({active_row['anomaly_reason']})"
        if bool(active_row["is_anomaly"])
        else " | **Anomaly Flagged:** No"
    )

    st.markdown(
        f"""
        <div class="status-card {st_class}">
            <div style="font-size: 1.15rem; font-weight: 700;">
                Overall Environmental Condition: {overall_st.upper()}
            </div>
            <div style="margin-top: 0.3rem; font-size: 0.94rem;">
                <strong>Reading Timestamp:</strong> {ts_str}{note_str}<br/>
                <strong>Trigger Summary:</strong> {active_row['triggered_by']}{active_anom_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Current / Selected Readings")
    kpi_cols = st.columns(5)
    sensor_tooltips = {
        "temperature_c": "Temperature: how warm or cool the surrounding air is, measured in °C.",
        "humidity_pct": "Humidity: the amount of moisture in the air, shown as a percentage.",
        "pm25_ugm3": "PM2.5: tiny airborne particles 2.5 micrometers wide or smaller.",
        "pm10_ugm3": "PM10: airborne particles 10 micrometers wide or smaller.",
        "gas_sensor_au": "Gas sensor response: a broad, uncalibrated response to gases and vapors, in arbitrary units.",
    }
    for col, key in zip(kpi_cols, PARAM_KEYS):
        spec = PARAM_SPECS[key]
        val = float(active_row[key])
        prev_val = float(prev_row[key])
        delta = val - prev_val
        p_status = str(active_row[f"{key}_status"])
        p_dir = str(active_row[f"{key}_direction"])
        pill_cls = f"pill-{p_status.lower()}"
        th = thresholds[key]
        low_txt = f"{th['caution_low']:.0f}–" if th["caution_low"] is not None else "≤ "
        range_txt = f"{low_txt}{th['caution_high']:.0f} {spec.unit}"

        delta_sign = "+" if delta > 0 else ""
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" title="{sensor_tooltips[key]}" tabindex="0" role="group" aria-label="{sensor_tooltips[key]}">
                    <div style="font-size: 0.85rem; opacity: 0.85; font-weight: 600;">{spec.label}</div>
                    <div class="kpi-value">
                        {val:.{spec.decimals}f} <span class="kpi-unit">{spec.unit}</span>
                    </div>
                    <div style="margin-bottom: 0.4rem;">
                        <span class="pill {pill_cls}">{p_status} ({p_dir})</span>
                    </div>
                    <div class="secondary-cyan" style="font-size: 0.79rem;">
                        Δ vs prev: {delta_sign}{delta:.{spec.decimals}f} {spec.unit}
                    </div>
                    <div style="font-size: 0.76rem; opacity: 0.78;">
                        Demo Normal: {range_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    summary_left, summary_right = st.columns([1.0, 1.15])
    status_counts = df_eval["overall_status"].value_counts().reindex(
        ["Normal", "Caution", "Warning"], fill_value=0
    )

    with summary_left:
        st.subheader("Dataset Condition Distribution")
        st.metric("Total Readings", f"{len(df_eval)}")
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=status_counts.index,
                    values=status_counts.values,
                    hole=0.55,
                    marker=dict(colors=[STATUS_COLORS[s] for s in status_counts.index]),
                    textinfo="label+percent",
                )
            ]
        )
        fig_donut.update_layout(
            margin=dict(t=15, b=10, l=10, r=10),
            height=280,
            showlegend=False,
        )
        apply_eco_plotly_theme(fig_donut, day_mode)
        st.plotly_chart(fig_donut, width="stretch")

    with summary_right:
        st.subheader("Anomaly Summary")
        m1, m2 = st.columns(2)
        m1.metric("Detected Anomalies", f"{anomaly_total}")
        m2.metric("Anomaly Rate", f"{anomaly_pct:.1f}%")
        st.caption(f"**Anomaly Engine:** {anomaly_engine_used}")
        st.caption(
            f"**Selected reading:** {'Anomaly detected' if bool(active_row['is_anomaly']) else 'No anomaly detected'}"
        )
        if bool(active_row["is_anomaly"]):
            st.warning(f"{active_row['anomaly_reason']} (score {float(active_row['anomaly_score']):.4f})")
        elif anomaly_total:
            st.info("Anomalies were found elsewhere in the dataset. See the Trends & Statistics tab for details.")
        if anomaly_fallback_note:
            st.info(anomaly_fallback_note)

    with st.expander("Preview Dataset Rows (Latest 15 Readings)", expanded=False):
        preview_cols = ["timestamp"] + PARAM_KEYS + ["overall_status", "is_anomaly", "anomaly_reason", "notes"]
        show_project_dataframe(
            df_eval[preview_cols].tail(15).iloc[::-1],
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 2: Context-aware Recommendations for the Selected Reading
# ===========================================================================
if active_page == "Actionable Recommendations":
    st.subheader(f"Actionable Recommendations ({env_context} Mode)")
    st.caption(
        f"Recommendations are based on the selected reading at {active_row['timestamp'].strftime('%Y-%m-%d %H:%M')} "
        f"and the {env_context.lower()} context. Change the context selector on the Overview to update them."
    )
    recs = generate_recommendations(active_row, thresholds, environment_mode=env_context)
    if not recs:
        st.success("No specific corrective action is indicated. Conditions are within the demonstration range.")
    else:
        for rec in recs:
            sev = rec["severity"]
            pill_cls = f"pill-{sev.lower()}"
            st.markdown(
                f"""
                <div class="rec-card">
                    <span class="pill {pill_cls}">{sev.upper()}</span>
                    <strong style="margin-left: 0.45rem;">{rec['title']}</strong>
                    <div style="margin-top: 0.4rem; font-size: 0.93rem;">{rec['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 3: Historical Line Charts, Parameter Comparisons & Summary Statistics
# ===========================================================================
if active_page == "Trends & Statistics":
    st.subheader("Historical Environmental Trends & Anomaly Markers")

    selected_param_key = st.selectbox(
        "Select Parameter for Detailed Threshold & Anomaly View",
        options=PARAM_KEYS,
        format_func=lambda k: f"{PARAM_SPECS[k].label} ({PARAM_SPECS[k].unit})",
    )
    sel_spec = PARAM_SPECS[selected_param_key]
    sel_th = thresholds[selected_param_key]

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Scatter(
            x=df_eval["timestamp"],
            y=df_eval[selected_param_key],
            mode="lines+markers",
            name=f"{sel_spec.label} ({sel_spec.unit})",
            line=dict(color="#34D399", width=2.5),
            marker=dict(size=4, color="#6EE7B7"),
        )
    )

    # Threshold reference lines
    fig_hist.add_hline(
        y=sel_th["caution_high"],
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"Demo Caution ({sel_th['caution_high']} {sel_spec.unit})",
        annotation_position="top left",
    )
    fig_hist.add_hline(
        y=sel_th["warning_high"],
        line_dash="dot",
        line_color="#ef4444",
        annotation_text=f"Demo Warning ({sel_th['warning_high']} {sel_spec.unit})",
        annotation_position="top left",
    )
    if sel_th["caution_low"] is not None:
        fig_hist.add_hline(
            y=sel_th["caution_low"],
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text=f"Low Caution ({sel_th['caution_low']} {sel_spec.unit})",
            annotation_position="bottom left",
        )

    # Overlay anomalies
    anom_df = df_eval[df_eval["is_anomaly"]]
    if not anom_df.empty:
        fig_hist.add_trace(
            go.Scatter(
                x=anom_df["timestamp"],
                y=anom_df[selected_param_key],
                mode="markers",
                name="Detected Anomaly",
                marker=dict(color="#ef4444", size=11, symbol="diamond", line=dict(color="#ffffff", width=1.2)),
                text=anom_df["anomaly_reason"],
                hovertemplate="%{x}<br>Value: %{y}<br>Anomaly: %{text}<extra></extra>",
            )
        )

    # Active reading marker
    fig_hist.add_trace(
        go.Scatter(
            x=[active_row["timestamp"]],
            y=[active_row[selected_param_key]],
            mode="markers",
            name="Inspected Reading",
            marker=dict(color="#10b981", size=12, symbol="star"),
        )
    )

    fig_hist.update_layout(
        height=390,
        margin=dict(t=25, b=20, l=20, r=20),
        xaxis_title="Timestamp",
        yaxis_title=f"{sel_spec.label} ({sel_spec.unit})",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    apply_eco_plotly_theme(fig_hist, day_mode)
    st.plotly_chart(fig_hist, width="stretch")

    # All-parameter stacked timeline
    with st.expander("All 5 Parameters — Synchronized Historical Subplots", expanded=True):
        fig_multi = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=[f"{PARAM_SPECS[k].label} ({PARAM_SPECS[k].unit})" for k in PARAM_KEYS],
        )
        palette = ["#ef4444", "#0ea5e9", "#8b5cf6", "#f97316", "#14b8a6"]
        for i, (key, color) in enumerate(zip(PARAM_KEYS, palette), start=1):
            fig_multi.add_trace(
                go.Scatter(
                    x=df_eval["timestamp"],
                    y=df_eval[key],
                    mode="lines",
                    name=PARAM_SPECS[key].short_label,
                    line=dict(color=color, width=2),
                ),
                row=i,
                col=1,
            )
            fig_multi.add_hline(
                y=thresholds[key]["caution_high"],
                line_dash="dash",
                line_color="rgba(245, 158, 11, 0.7)",
                row=i,
                col=1,
            )
        fig_multi.update_layout(height=720, showlegend=False, margin=dict(t=30, b=20, l=20, r=20))
        apply_eco_plotly_theme(fig_multi, day_mode)
        st.plotly_chart(fig_multi, width="stretch")

    st.markdown("---")
    st.subheader("Parameter Comparison Charts")
    cmp1, cmp2 = st.columns(2)

    with cmp1:
        # Normalized Comparison (% of Warning Threshold)
        norm_df = pd.DataFrame({"timestamp": df_eval["timestamp"]})
        for key in PARAM_KEYS:
            warn_lim = thresholds[key]["warning_high"] or 1.0
            norm_df[PARAM_SPECS[key].short_label] = (df_eval[key] / warn_lim) * 100.0

        norm_long = norm_df.melt(id_vars="timestamp", var_name="Parameter", value_name="% of Demo Warning Limit")
        fig_norm = px.line(
            norm_long,
            x="timestamp",
            y="% of Demo Warning Limit",
            color="Parameter",
            title="Normalized Multi-Parameter Comparison (% of Warning Limit)",
        )
        fig_norm.add_hline(y=100, line_dash="dot", line_color="#ef4444", annotation_text="100% Warning Limit")
        fig_norm.update_layout(height=360, margin=dict(t=45, b=20, l=10, r=10))
        apply_eco_plotly_theme(fig_norm, day_mode)
        st.plotly_chart(fig_norm, width="stretch")

    with cmp2:
        # Correlation Matrix Heatmap
        corr = df_eval[PARAM_KEYS].corr()
        corr.index = [PARAM_SPECS[k].short_label for k in corr.index]
        corr.columns = [PARAM_SPECS[k].short_label for k in corr.columns]
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Inter-Parameter Correlation Heatmap",
        )
        fig_corr.update_layout(height=360, margin=dict(t=45, b=20, l=10, r=10))
        apply_eco_plotly_theme(fig_corr, day_mode)
        st.plotly_chart(fig_corr, width="stretch")

    # Bar comparison: Active vs Mean vs Caution Threshold
    bar_rows = []
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        warn_lim = thresholds[key]["warning_high"] or 1.0
        bar_rows.append(
            {
                "Parameter": spec.short_label,
                "Series": "Selected Reading",
                "Percent of Warning Limit": (float(active_row[key]) / warn_lim) * 100.0,
                "Raw Value": f"{float(active_row[key]):.{spec.decimals}f} {spec.unit}",
            }
        )
        bar_rows.append(
            {
                "Parameter": spec.short_label,
                "Series": "Dataset Mean",
                "Percent of Warning Limit": (float(df_eval[key].mean()) / warn_lim) * 100.0,
                "Raw Value": f"{float(df_eval[key].mean()):.{spec.decimals}f} {spec.unit}",
            }
        )
        bar_rows.append(
            {
                "Parameter": spec.short_label,
                "Series": "Demo Caution Limit",
                "Percent of Warning Limit": (float(thresholds[key]["caution_high"]) / warn_lim) * 100.0,
                "Raw Value": f"{float(thresholds[key]['caution_high']):.{spec.decimals}f} {spec.unit}",
            }
        )
    fig_bar = px.bar(
        pd.DataFrame(bar_rows),
        x="Parameter",
        y="Percent of Warning Limit",
        color="Series",
        barmode="group",
        hover_data=["Raw Value"],
        title="Current Reading vs. Dataset Average vs. Demo Caution Limit (Normalized to Warning = 100%)",
    )
    fig_bar.update_layout(height=350, margin=dict(t=45, b=20, l=10, r=10))
    apply_eco_plotly_theme(fig_bar, day_mode)
    st.plotly_chart(fig_bar, width="stretch")

    st.markdown("---")
    st.subheader("Summary Statistics")
    summary_stats = compute_summary_statistics(df_eval)
    stats_rows = [
        {
            "Parameter": item["parameter"],
            "Min": item["min"],
            "Mean": item["mean"],
            "Median": item["median"],
            "95th %ile": item["p95"],
            "Max": item["max"],
            "Std Dev": item["std_dev"],
            "Caution (%)": item["caution_pct"],
            "Warning (%)": item["warning_pct"],
        }
        for item in summary_stats["parameters"]
    ]
    show_project_dataframe(pd.DataFrame(stats_rows), width="stretch", hide_index=True)

    st.subheader(f"Detected Anomalies ({len(anom_df)} found via {anomaly_engine_used})")
    if anom_df.empty:
        st.success("No anomalies flagged under the current detector settings.")
    else:
        anom_display = anom_df[
            ["timestamp"] + PARAM_KEYS + ["overall_status", "anomaly_score", "anomaly_reason", "notes"]
        ].copy()
        show_project_dataframe(anom_display, width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: Before-and-After Comparison
# ===========================================================================
if active_page == "Before & After":
    st.subheader("Before-and-After Intervention Comparison")
    st.write(
        "Evaluate how indoor environmental parameters change after taking a recommended action—either "
        "by comparing **two measured time windows** in your dataset (e.g., pre-ventilation spike vs. "
        "post-ventilation recovery) or by **simulating a recommended action** on the active reading."
    )

    compare_mode = st.radio(
        "Comparison Mode",
        options=["Compare Time Windows in Dataset", "Simulate Recommended Action on Active Reading"],
        horizontal=True,
        index=1 if is_manual_data else 0,
    )

    before_vals: Dict[str, float] = {}
    after_vals: Dict[str, float] = {}
    before_label = "Before Action"
    after_label = "After Action"

    if compare_mode == "Compare Time Windows in Dataset":
        n_rows = len(df_eval)
        if n_rows < 4:
            st.warning("Need at least 4 rows in the dataset to compare before and after time windows.")
        else:
            ts_labels = df_eval["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
            # Smart defaults: use the cooking peak vs ventilation recovery in sample_data.csv when available
            if is_demo_data and n_rows >= 46:
                def_b_start, def_b_end = 37, 40  # 18:30 to 20:00 Day 1
                def_a_start, def_a_end = 42, 45  # 21:00 to 22:30 Day 1
            else:
                half = n_rows // 2
                def_b_start, def_b_end = 0, max(0, half - 1)
                def_a_start, def_a_end = half, n_rows - 1

            w1, w2 = st.columns(2)
            with w1:
                st.markdown("**Before Action Window (Average)**")
                b_start, b_end = st.select_slider(
                    "Before window range",
                    options=list(range(n_rows)),
                    value=(def_b_start, def_b_end),
                    format_func=lambda idx: ts_labels[idx],
                    key="before_window_slider",
                )
            with w2:
                st.markdown("**After Action Window (Average)**")
                a_start, a_end = st.select_slider(
                    "After window range",
                    options=list(range(n_rows)),
                    value=(def_a_start, def_a_end),
                    format_func=lambda idx: ts_labels[idx],
                    key="after_window_slider",
                )

            before_df = df_eval.iloc[b_start : b_end + 1]
            after_df = df_eval.iloc[a_start : a_end + 1]
            before_label = f"Before ({ts_labels[b_start]} to {ts_labels[b_end]})"
            after_label = f"After ({ts_labels[a_start]} to {ts_labels[a_end]})"
            for key in PARAM_KEYS:
                before_vals[key] = float(before_df[key].mean())
                after_vals[key] = float(after_df[key].mean())

    else:
        st.info(
            "Simulation Mode estimates illustrative post-action values from the currently inspected reading "
            f"({active_row['timestamp'].strftime('%Y-%m-%d %H:%M')}) for educational demonstration."
        )
        action_profiles = {
            "Cross-Ventilation + Exhaust Fan (when outdoor air is clean)": {
                "temperature_c": -2.6,
                "humidity_pct": -7.5,
                "pm25_ugm3": 0.45,  # multiplicative factor
                "pm10_ugm3": 0.48,
                "gas_sensor_au": 0.44,
            },
            "HEPA Air Purifier + Dust Source Reduction": {
                "temperature_c": -0.2,
                "humidity_pct": -1.0,
                "pm25_ugm3": 0.30,
                "pm10_ugm3": 0.34,
                "gas_sensor_au": 0.72,
            },
            "Dehumidifier + Moisture Control": {
                "temperature_c": 0.3,
                "humidity_pct": -16.0,
                "pm25_ugm3": 0.88,
                "pm10_ugm3": 0.90,
                "gas_sensor_au": 0.86,
            },
            "Cooling + Heat-Source Reduction (Shading & Idle Devices Off)": {
                "temperature_c": -4.2,
                "humidity_pct": -4.0,
                "pm25_ugm3": 0.92,
                "pm10_ugm3": 0.93,
                "gas_sensor_au": 0.85,
            },
        }
        chosen_action = st.selectbox("Select Recommended Action to Simulate", options=list(action_profiles.keys()))
        prof = action_profiles[chosen_action]
        before_label = "Before Action (Inspected Reading)"
        after_label = f"Simulated After ({chosen_action.split('(')[0].strip()})"

        for key in PARAM_KEYS:
            b_val = float(active_row[key])
            before_vals[key] = b_val
            if key in ("temperature_c", "humidity_pct"):
                a_val = b_val + prof[key]
                if key == "humidity_pct":
                    a_val = max(25.0, min(95.0, a_val))
            else:
                floor_map = {"pm25_ugm3": 8.0, "pm10_ugm3": 16.0, "gas_sensor_au": 115.0}
                a_val = max(floor_map[key], b_val * prof[key])
            after_vals[key] = a_val

    if before_vals and after_vals:
        b_statuses = {k: evaluate_parameter(before_vals[k], k, thresholds)[0] for k in PARAM_KEYS}
        a_statuses = {k: evaluate_parameter(after_vals[k], k, thresholds)[0] for k in PARAM_KEYS}
        overall_before = max(b_statuses.values(), key=lambda s: STATUS_RANK[s])
        overall_after = max(a_statuses.values(), key=lambda s: STATUS_RANK[s])

        s1, s2 = st.columns(2)
        s1.markdown(
            f'<div class="status-card status-{overall_before.lower()}"><strong>{before_label}</strong><br/>'
            f'Overall Status: <strong>{overall_before.upper()}</strong></div>',
            unsafe_allow_html=True,
        )
        s2.markdown(
            f'<div class="status-card status-{overall_after.lower()}"><strong>{after_label}</strong><br/>'
            f'Overall Status: <strong>{overall_after.upper()}</strong></div>',
            unsafe_allow_html=True,
        )

        m_cols = st.columns(5)
        comp_rows = []
        chart_rows = []
        for col, key in zip(m_cols, PARAM_KEYS):
            spec = PARAM_SPECS[key]
            b = before_vals[key]
            a = after_vals[key]
            diff = a - b
            pct = ((a - b) / b * 100.0) if b != 0 else 0.0
            with col:
                st.metric(
                    label=f"{spec.short_label} ({spec.unit})",
                    value=f"{a:.{spec.decimals}f}",
                    delta=f"{diff:+.{spec.decimals}f} ({pct:+.1f}%)",
                    delta_color="inverse",
                )
                st.caption(f"Before: {b:.{spec.decimals}f} ({b_statuses[key]}) → After: {a_statuses[key]}")

            comp_rows.append(
                {
                    "Parameter": f"{spec.label} ({spec.unit})",
                    "Before": round(b, spec.decimals),
                    "Before Status": b_statuses[key],
                    "After": round(a, spec.decimals),
                    "After Status": a_statuses[key],
                    "Change": round(diff, spec.decimals),
                    "% Change": round(pct, 1),
                }
            )
            warn_lim = thresholds[key]["warning_high"] or 1.0
            chart_rows.append(
                {
                    "Parameter": spec.short_label,
                    "Phase": "Before Action",
                    "% of Warning Limit": (b / warn_lim) * 100.0,
                    "Reading": f"{b:.{spec.decimals}f} {spec.unit}",
                }
            )
            chart_rows.append(
                {
                    "Parameter": spec.short_label,
                    "Phase": "After Action",
                    "% of Warning Limit": (a / warn_lim) * 100.0,
                    "Reading": f"{a:.{spec.decimals}f} {spec.unit}",
                }
            )

        fig_ba = px.bar(
            pd.DataFrame(chart_rows),
            x="Parameter",
            y="% of Warning Limit",
            color="Phase",
            barmode="group",
            hover_data=["Reading"],
            color_discrete_map={"Before Action": "#ef4444", "After Action": "#10b981"},
            title="Before vs. After Environmental Profile (Normalized to Demo Warning Limit = 100%)",
        )
        fig_ba.add_hline(y=100, line_dash="dot", line_color="#ef4444", annotation_text="Warning Limit")
        fig_ba.update_layout(height=360, margin=dict(t=45, b=20, l=10, r=10))
        apply_eco_plotly_theme(fig_ba, day_mode)
        st.plotly_chart(fig_ba, width="stretch")

        show_project_dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: Project Information & ECE Relevance
# ===========================================================================
if active_page == "Project Info":
    st.subheader("Smart Environment Monitoring System Using Software-Based Environmental Data Analysis")
    st.write(
        "An Electronics and Communication Engineering (ECE) software-only mini project demonstrating "
        "how multi-sensor indoor environmental telemetry can be processed, classified, anomaly-checked, "
        "and converted into practical occupant guidance."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 1. Project Objective")
        st.write(
            "Design and validate an interactive analytics dashboard that ingests multi-parameter indoor "
            "environmental datasets (Temperature, Relative Humidity, PM2.5, PM10, and General Gas Sensor "
            "Response), detects potentially unhealthy or abnormal indoor states through configurable "
            "rule-based thresholds and Isolation Forest anomaly detection, and generates practical, "
            "actionable recommendations along with before-and-after impact evaluation."
        )

        st.markdown("### 2. ECE Relevance")
        st.markdown(
            """
            - **Sensor Telemetry Modeling:** Mirrors the output of common embedded indoor sensor nodes
              (e.g., DHT22/BME280 for temperature & humidity, optical laser dust sensors such as PMS5003
              for PM2.5/PM10, and MOX gas sensors such as MQ-135/SGP30 for general gas response).
            - **Signal Conditioning & Data Hygiene:** Handles time-series alignment, missing/noisy sample
              filtering, and normalization across heterogeneous physical units.
            - **Hybrid Decision Logic:** Combines deterministic **threshold comparators** (Normal / Caution /
              Warning) with **unsupervised ML (Isolation Forest)** and a **statistical Z-score/step-spike fallback**,
              directly analogous to edge/cloud alert pipelines in IoT systems.
            - **Closed-Loop Feedback Concept:** Demonstrates the *sense → analyze → recommend → verify*
              feedback loop via the Before-and-After comparison module.
            """
        )

    with c2:
        st.markdown("### 3. Societal Impact")
        st.markdown(
            """
            - **Indoor Air Quality Awareness:** People spend ~80–90% of their time indoors (classrooms,
              hostels, homes, offices), where cooking fumes, dust, and poor ventilation often go unnoticed.
            - **Preventive Comfort & Wellbeing:** Timely alerts help occupants ventilate spaces, control
              excess humidity (reducing mold risk), and curb particulate exposure.
            - **Energy-Conscious Decisions:** Encourages targeted ventilation or fan use only when needed,
              and warns against opening windows when outdoor air is unsuitable.
            """
        )

        st.markdown("### 4. Limitations")
        st.markdown(
            """
            - **No Physical Hardware:** This software-only prototype analyses static/uploaded CSV files and
              cannot measure live room conditions without external sensor hardware.
            - **Demonstration Thresholds:** The built-in Normal/Caution/Warning values are educational
              reference defaults, **not** clinical, occupational, or regulatory compliance standards.
            - **Un-calibrated Gas Index:** A general MOX gas sensor response (in AU) reacts broadly to
              multiple VOCs, temperature, and humidity; it does not identify specific toxic gases like CO.
            """
        )

    st.markdown("### 5. Future Scope")
    st.markdown(
        """
        1. **Hardware Integration:** Connect an ESP32 / STM32 node with BME680, SCD41 (true CO2), and
           PMS5003 sensors streaming live JSON telemetry over MQTT or HTTP.
        2. **Outdoor Air Quality Correlation:** Fetch local outdoor AQI/weather APIs so the recommendation
           engine automatically verifies whether opening windows will actually improve indoor PM2.5.
        3. **Edge TinyML & Automated Actuation:** Deploy lightweight anomaly detection on-device and trigger
           smart relays for exhaust fans, purifiers, or dehumidifiers automatically.
        4. **Calibration & Sensor Drift Compensation:** Apply temperature/humidity compensation curves to
           MOX gas sensor readings over long-term deployments.
        """
    )
