"""Main Streamlit entrypoint for NETRIX Intelligent Video Analytics."""

import pandas as pd  # noqa: F401 - Pre-import before ScriptRunner threads use Plotly
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    AVAILABLE_MODELS,
    COCO_ANALYTICS_CLASSES,
    DEFAULT_CONFIDENCE,
    DEFAULT_MODEL_NAME,
    LOGS_DIR,
)
from database.repository import NetrixRepository
from ui.components import render_sidebar_brand
from ui.dashboard import (
    render_event_history_screen,
    render_overview_dashboard,
    render_settings_about_screen,
    render_video_analysis_screen,
)
from ui.live_monitor import render_live_monitor_screen
from ui.styles import apply_netrix_theme
from utils.helpers import ensure_runtime_dirs
from utils.logging_config import setup_logging


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    ensure_runtime_dirs()
    setup_logging(log_file=LOGS_DIR / "netrix.log")
    apply_netrix_theme()

    repo = NetrixRepository()

    render_sidebar_brand()
    screen = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "Video Analysis", "Live Monitoring", "Event History", "Settings/About"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Detection Settings")
    model_name = st.sidebar.selectbox("YOLO Model", list(AVAILABLE_MODELS), index=0)
    confidence = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, float(DEFAULT_CONFIDENCE), 0.05)
    selected_classes = st.sidebar.multiselect(
        "Class Filter (empty = all)",
        list(COCO_ANALYTICS_CLASSES),
        default=[],
    )
    device = st.sidebar.selectbox("Compute Device", ["auto", "cpu", "cuda:0"], index=0)

    if screen == "Dashboard":
        render_overview_dashboard(repo)
    elif screen == "Video Analysis":
        render_video_analysis_screen(
            repo=repo,
            model_name=model_name,
            confidence=confidence,
            selected_classes=selected_classes,
            device=device,
        )
    elif screen == "Live Monitoring":
        render_live_monitor_screen(
            repo=repo,
            model_name=model_name,
            confidence=confidence,
            selected_classes=selected_classes,
            device=device,
        )
    elif screen == "Event History":
        render_event_history_screen(repo)
    else:
        render_settings_about_screen(repo)


if __name__ == "__main__":
    main()
