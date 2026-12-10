"""Reusable Streamlit UI widgets: header, KPI cards, legend, and event table."""

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import streamlit as st

from config import ANALYTICS_DISCLAIMER, LOGO_ICON_PATH, THEME_COLORS
from database.repository import NetrixRepository, build_shift_report_html, export_events_to_csv


def render_app_header(
    screen_title: str,
    source_label: str = "No active source",
    session_state: str = "idle",
    extra_badge: Optional[str] = None,
) -> None:
    """Render top status header displaying active source and session state."""
    badge_html = f'<span class="netrix-pill">{escape(extra_badge)}</span>' if extra_badge else ""
    html = (
        '<div class="netrix-header">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">'
        "<div>"
        f'<div class="netrix-header-title">NETRIX · {escape(screen_title)}</div>'
        '<div class="netrix-header-sub">'
        f"Source: <strong>{escape(source_label)}</strong> &nbsp;|&nbsp; "
        f"Session: <strong>{escape(session_state)}</strong>"
        "</div>"
        "</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:0.35rem;align-items:center;">{badge_html}<span class="netrix-pill">Analytics Only · Non-Identity</span></div>'
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_row(metrics: Sequence[Dict[str, str]]) -> None:
    """Render a responsive row of KPI cards."""
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, item in zip(cols, metrics):
        with col:
            html = (
                '<div class="netrix-kpi">'
                f'<div class="netrix-kpi-label">{escape(item.get("label", ""))}</div>'
                f'<div class="netrix-kpi-value">{escape(item.get("value", "0"))}</div>'
                f'<div class="netrix-kpi-sub">{escape(item.get("sub", ""))}</div>'
                "</div>"
            )
            st.markdown(html, unsafe_allow_html=True)


def render_overlay_legend() -> None:
    """Render visual legend explaining annotated video overlays."""
    c = THEME_COLORS
    html = (
        '<div class="netrix-legend">'
        f'<strong style="color:{c["text_primary"]};">Overlay Legend:</strong> '
        f'&nbsp;<span style="color:{c["accent_cyan"]};">■</span> Bounding Box &amp; Track ID (#id class conf) '
        f'&nbsp;|&nbsp; <span style="color:{c["accent_teal"]};">━━</span> Trajectory Trail '
        '&nbsp;|&nbsp; <span style="color:#EAB308;">──</span> Virtual Counting Line '
        '&nbsp;|&nbsp; <span style="color:#10B981;">▢</span> Zone (Normal) '
        '&nbsp;<span style="color:#F59E0B;">▢</span> Warning '
        '&nbsp;<span style="color:#EF4444;">▢</span> High / Candidate Alert'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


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
    all_cams = sorted({r["camera_id"] for r in rows if r.get("camera_id")})

    f1, f2 = st.columns(2)
    with f1:
        sel_cam = st.selectbox("Camera", ["All"] + all_cams, key=f"{key_prefix}_cam")
    with f2:
        sel_status = st.selectbox(
            "Review Status",
            ["All", "unreviewed", "confirmed", "escalated_for_review", "false_positive", "dismissed"],
            key=f"{key_prefix}_status",
        )
    f3, f4 = st.columns(2)
    with f3:
        sel_types = st.multiselect("Filter Event Type", all_types, key=f"{key_prefix}_types")
    with f4:
        sel_classes = st.multiselect("Filter Object Class", all_classes, key=f"{key_prefix}_classes")

    filtered: List[Dict[str, Any]] = repo.query_events(
        session_id=session_id,
        camera_id=None if sel_cam == "All" else sel_cam,
        event_types=sel_types or None,
        object_classes=sel_classes or None,
        review_status=None if sel_status == "All" else sel_status,
        limit=limit,
    )

    c_left, c_mid, c_right = st.columns([1.6, 1.0, 1.1])
    with c_left:
        st.caption(f"Showing {len(filtered)} persisted event(s).")
    with c_mid:
        csv_data = export_events_to_csv(filtered)
        st.download_button(
            label="Export Events CSV",
            data=csv_data,
            file_name="netrix_events.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv_dl",
            use_container_width=True,
        )
    with c_right:
        shift_html = build_shift_report_html(
            events=filtered,
            cameras=repo.list_camera_sources(only_enabled=False),
        )
        st.download_button(
            label="Shift Report (HTML)",
            data=shift_html,
            file_name="netrix_shift_report.html",
            mime="text/html",
            key=f"{key_prefix}_html_dl",
            use_container_width=True,
        )

    if not filtered:
        st.info("No events match the selected filters yet.")
        return

    display_cols = [
        "timestamp",
        "camera_name",
        "event_type",
        "object_class",
        "track_id",
        "confidence",
        "review_status",
        "reviewed_by",
        "is_candidate",
        "description",
    ]
    table_rows = [{col: r.get(col) for col in display_cols} for r in filtered]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # Human-in-the-loop triage, evidence snapshot preview & audit log
    with st.expander("Operator Event Triage & Evidence Preview", expanded=False):
        event_options = {
            f"{r['timestamp']} | {r.get('camera_name') or r.get('camera_id') or 'video'} | {r['event_type']} ({r['event_id']})": r
            for r in filtered[:50]
        }
        selected_label = st.selectbox("Select Event", list(event_options.keys()), key=f"{key_prefix}_rev_sel")
        sel_row = event_options[selected_label]

        ev_col1, ev_col2 = st.columns([1.2, 1.0])
        with ev_col1:
            ev_path = sel_row.get("evidence_path")
            if ev_path and Path(ev_path).exists():
                st.image(str(ev_path), caption=f"Evidence Snapshot ({sel_row['event_id']})", use_container_width=True)
            else:
                st.caption("No evidence snapshot saved for this event (enable 'Save Event Snapshots' in camera/video config).")
        with ev_col2:
            reviewer = st.text_input("Officer / Operator ID", value=sel_row.get("reviewed_by") or "", key=f"{key_prefix}_rev_by")
            statuses_list = ["unreviewed", "confirmed", "escalated_for_review", "false_positive", "dismissed"]
            cur_idx = statuses_list.index(sel_row["review_status"]) if sel_row.get("review_status") in statuses_list else 0
            new_status = st.selectbox("Disposition", statuses_list, index=cur_idx, key=f"{key_prefix}_rev_val")
            notes = st.text_area("Review Notes", value=sel_row.get("review_notes") or "", key=f"{key_prefix}_rev_notes")
            if st.button("Save Audit Decision", type="primary", key=f"{key_prefix}_rev_btn", use_container_width=True):
                repo.update_event_review_status(
                    sel_row["event_id"],
                    review_status=new_status,
                    reviewed_by=reviewer,
                    review_notes=notes,
                )
                st.success(f"Updated event {sel_row['event_id']} -> '{new_status}'.")
                st.rerun()
