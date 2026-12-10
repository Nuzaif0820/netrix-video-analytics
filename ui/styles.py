"""Dark charcoal/navy theme styling with restrained cyan/teal accents for NETRIX."""

import streamlit as st

from config import THEME_COLORS


def apply_netrix_theme() -> None:
    """Inject custom CSS for a clean dark charcoal/navy analytics dashboard."""
    c = THEME_COLORS
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {c["bg_primary"]};
            color: {c["text_primary"]};
        }}
        header[data-testid="stHeader"] {{
            background-color: {c["bg_primary"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {c["bg_secondary"]};
            border-right: 1px solid {c["border"]};
        }}
        .stButton > button, .stDownloadButton > button {{
            background-color: {c["bg_card"]} !important;
            color: {c["text_primary"]} !important;
            border: 1px solid {c["accent_cyan"]}66 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {c["accent_cyan"]} !important;
            background-color: {c["border"]} !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
            background: linear-gradient(135deg, #0891B2 0%, {c["accent_teal"]} 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid {c["accent_cyan"]} !important;
        }}
        .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{
            background: linear-gradient(135deg, {c["accent_cyan"]} 0%, {c["accent_teal"]} 100%) !important;
            color: #FFFFFF !important;
        }}
        .netrix-header {{
            background: linear-gradient(135deg, {c["bg_secondary"]} 0%, {c["bg_card"]} 100%);
            border: 1px solid {c["border"]};
            border-left: 4px solid {c["accent_cyan"]};
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .netrix-header-title {{
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: {c["text_primary"]};
            margin: 0;
        }}
        .netrix-header-sub {{
            font-size: 0.85rem;
            color: {c["text_muted"]};
            margin-top: 0.25rem;
        }}
        .netrix-kpi {{
            background-color: {c["bg_card"]};
            border: 1px solid {c["border"]};
            border-top: 3px solid {c["accent_teal"]};
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }}
        .netrix-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {c["text_muted"]};
        }}
        .netrix-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {c["text_primary"]};
            margin-top: 0.2rem;
        }}
        .netrix-kpi-sub {{
            font-size: 0.75rem;
            color: {c["accent_cyan"]};
            margin-top: 0.15rem;
        }}
        .netrix-pill {{
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            border: 1px solid {c["border"]};
            background-color: {c["bg_secondary"]};
            color: {c["accent_cyan"]};
            margin-right: 0.4rem;
        }}
        .netrix-legend {{
            background-color: {c["bg_secondary"]};
            border: 1px solid {c["border"]};
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            font-size: 0.8rem;
            color: {c["text_muted"]};
            margin-top: 0.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
