"""Reusable Streamlit UI widgets: header, KPI cards, legend, and event table."""

from html import escape
from typing import Any, Dict, List, Optional, Sequence

import streamlit as st

from config import ANALYTICS_DISCLAIMER, LOGO_ICON_PATH, THEME_COLORS
from database.repository import NetrixRepository, export_events_to_csv


def render_app_header(
    screen_title: str,
    source_label: str = "No active source",
    session_state: str = "idle",
    extra_badge: Optional[str] = None,
) -> None:
    """Render top status header displaying active source and session state."""
    badge_html = f'<span class="netrix-pill">{escape(extra_badge)}</span>' if extra_badge else ""
    st.markdown(
        f"""
        <div class="netrix-header">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="netrix-header-title">NETRIX · {escape(screen_title)}</div>
                    <div class="netrix-header-sub">
                        Source: <strong>{escape(source_label)}</strong> &nbsp;|&nbsp;
                        Session: <strong>{escape(session_state)}</strong>
                    </div>
                </div>
                <div>
                    {badge_html}
                    <span class="netrix-pill">Analytics Only · Non-Identity</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: Sequence[Dict[str, str]]) -> None:
    """Render a responsive row of KPI cards."""
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, item in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="netrix-kpi">
                    <div class="netrix-kpi-label">{escape(item.get("label", ""))}</div>
                    <div class="netrix-kpi-value">{escape(item.get("value", "0"))}</div>
                    <div class="netrix-kpi-sub">{escape(item.get("sub", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_overlay_legend() -> None:
    """Render visual legend explaining annotated video overlays."""
    c = THEME_COLORS
    st.markdown(
        f"""
        <div class="netrix-legend">
            <strong style="color:{c["text_primary"]};">Overlay Legend:</strong>
            &nbsp; <span style="color:{c["accent_cyan"]};">■</span> Bounding Box &amp; Track ID (#id class conf)
            &nbsp;|&nbsp; <span style="color:{c["accent_teal"]};">━━</span> Trajectory Trail
            &nbsp;|&nbsp; <span style="color:#EAB308;">──</span> Virtual Counting Line
            &nbsp;|&nbsp; <span style="color:#10B981;">▢</span> Zone (Normal)
            &nbsp;<span style="color:#F59E0B;">▢</span> Warning
            &nbsp;<span style="color:#EF4444;">▢</span> High / Candidate Alert
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render NETRIX branding in the sidebar."""
    if LOGO_ICON_PATH.exists():
        col1, col2 = st.sidebar.columns([1, 3])
        with col1:
            st.image(str(LOGO_ICON_PATH), width=48)
        with col2:
            st.markdown("### NETRIX\n<small>Video Analytics</small>", unsafe_allow_html=True)
    else:
        st.sidebar.markdown("### NETRIX\n<small>Video Analytics</small>", unsafe_allow_html=True)
    st.sidebar.caption(ANALYTICS_DISCLAIMER)


def render_event_history_table(
    repo: NetrixRepository,
    session_id: Optional[str] = None,
    key_prefix: str = "events",
    limit: int = 200,
) -> None:
    """Render filterable event table with CSV export and human-review status controls."""
    rows = repo.query_events(session_id=session_id, limit=limit)

    all_types = sorted({r["event_type"] for r in rows})
    all_classes = sorted({r["object_class"] for r in rows})

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_types = st.multiselect("Filter Event Type", all_types, key=f"{key_prefix}_types")
    with f2:
        sel_classes = st.multiselect("Filter Object Class", all_classes, key=f"{key_prefix}_classes")
    with f3:
        sel_status = st.selectbox(
            "Review Status",
            ["All", "unreviewed", "confirmed", "false_positive", "dismissed"],
            key=f"{key_prefix}_status",
        )

    filtered: List[Dict[str, Any]] = repo.query_events(
        session_id=session_id,
        event_types=sel_types or None,
        object_classes=sel_classes or None,
        review_status=None if sel_status == "All" else sel_status,
        limit=limit,
    )

    c_left, c_right = st.columns([3, 1])
    with c_left:
        st.caption(f"Showing {len(filtered)} persisted event(s).")
    with c_right:
        csv_data = export_events_to_csv(filtered)
        st.download_button(
            label="Export Events CSV",
            data=csv_data,
            file_name="netrix_events.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv_dl",
            use_container_width=True,
        )

    if not filtered:
        st.info("No events match the selected filters yet.")
        return

    display_cols = [
        "timestamp",
        "event_type",
        "object_class",
        "track_id",
        "confidence",
        "review_status",
        "is_candidate",
        "description",
    ]
    table_rows = [{col: r.get(col) for col in display_cols} for r in filtered]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # Human-in-the-loop review update control
    with st.expander("Update Event Review Status", expanded=False):
        event_options = {
            f"{r['timestamp']} | {r['event_type']} | #{r['track_id']} ({r['event_id']})": r["event_id"]
            for r in filtered[:50]
        }
        selected_label = st.selectbox("Select Event", list(event_options.keys()), key=f"{key_prefix}_rev_sel")
        new_status = st.selectbox(
            "New Status",
            ["unreviewed", "confirmed", "false_positive", "dismissed"],
            key=f"{key_prefix}_rev_val",
        )
        if st.button("Save Review Status", key=f"{key_prefix}_rev_btn"):
            repo.update_event_review_status(event_options[selected_label], new_status)
            st.success(f"Updated event {event_options[selected_label]} to '{new_status}'.")
            st.rerun()
