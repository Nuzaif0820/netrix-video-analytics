"""Live Camera Monitoring & Experimental Traffic Analytics Streamlit screen."""

import time
from typing import Dict, List, Optional, Sequence
import uuid

import cv2
import streamlit as st

from config import (
    DEFAULT_CONGESTION_THRESHOLD,
    DEFAULT_EVENT_COOLDOWN_SEC,
    DEFAULT_TEMPORAL_CONFIRM_FRAMES,
    VEHICLE_CLASSES,
)
from core.analytics import AnalyticsEngine
from core.counter import VirtualLine
from core.live_stream import LiveStreamReader, test_stream_connection
from core.traffic_rules import (
    LaneConfig,
    SignalRegionConfig,
    StopLineConfig,
    TrafficRuleEvaluator,
)
from database.repository import NetrixRepository
from ui.components import render_app_header, render_kpi_row, render_overlay_legend
from ui.dashboard import get_cached_detector
from utils.validation import sanitize_stream_url, validate_stream_source


def _stop_active_reader() -> None:
    reader: Optional[LiveStreamReader] = st.session_state.pop("live_reader", None)
    if reader is not None:
        reader.stop()
    st.session_state["live_running"] = False


def render_live_monitor_screen(
    repo: NetrixRepository,
    model_name: str,
    confidence: float,
    selected_classes: Sequence[str],
    device: str = "auto",
) -> None:
    """Render Live Camera Monitoring with stream health, calibration, and candidate alerts."""
    active_source_label = st.session_state.get("live_source_label", "No camera connected")
    live_state = "streaming" if st.session_state.get("live_running", False) else "idle"
    render_app_header(
        "Live Monitoring (Traffic Mode Experimental)",
        source_label=active_source_label,
        session_state=live_state,
        extra_badge="Candidate Alerts Only",
    )

    st.warning(
        "Experimental Traffic Analytics: Candidate alerts (wrong-way, stop-line, red-light, congestion) "
        "require per-camera calibration and are strictly for human review—not automated enforcement. "
        "Red-light logic stays inactive unless a signal region is calibrated and marked validated."
    )

    # 1. Camera source selection & local saved sources (credentials stripped before SQLite storage)
    saved_cams = repo.list_camera_sources(only_enabled=True)
    with st.expander("Camera Source Configuration & Connection Test", expanded=True):
        c1, c2 = st.columns([2, 1])
        with c1:
            source_mode = st.radio("Source Type", ["Local Webcam", "RTSP / HTTP Stream"], horizontal=True)
            if source_mode == "Local Webcam":
                cam_index = st.number_input("Webcam Index", min_value=0, max_value=10, value=0, step=1)
                raw_source = str(int(cam_index))
                src_type = "webcam"
            else:
                raw_source = st.text_input(
                    "Stream URL (rtsp://... or http://...)",
                    placeholder="rtsp://camera-host:554/stream1",
                    type="default",
                )
                src_type = "rtsp"
        with c2:
            cam_name = st.text_input("Camera Label", value="Traffic Cam 01")
            b_test, b_save = st.columns(2)
            if b_test.button("Test Connection", use_container_width=True):
                ok, msg, _ = test_stream_connection(raw_source)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
            if b_save.button("Save Source", use_container_width=True):
                val = validate_stream_source(raw_source)
                if not val.valid:
                    st.error(val.error)
                else:
                    cid = f"cam_{uuid.uuid4().hex[:8]}"
                    repo.upsert_camera_source(
                        camera_id=cid,
                        name=cam_name or "Camera",
                        source_type=src_type,
                        raw_url=raw_source,
                    )
                    st.success(f"Saved sanitized camera profile '{cam_name}' (credentials excluded).")
                    st.rerun()

        if saved_cams:
            st.caption(
                "Saved profiles (sanitized): "
                + ", ".join(f"{c['name']} ({c['sanitized_url']})" for c in saved_cams[:5])
            )

    # 2. Traffic Calibration & Rule Configuration
    with st.expander("Lane, Direction, Stop-Line & Signal Calibration", expanded=False):
        t1, t2, t3 = st.columns(3)
        with t1:
            enable_traffic = st.checkbox("Enable Experimental Traffic Rules", value=True)
            enable_wrong_way = st.checkbox("Wrong-Way Candidate Rule", value=True)
            flow_dir_label = st.selectbox(
                "Expected Lane Flow Direction",
                ["Downward (towards camera)", "Upward (away from camera)", "Left-to-Right", "Right-to-Left"],
            )
            dir_map = {
                "Downward (towards camera)": (0.0, 1.0),
                "Upward (away from camera)": (0.0, -1.0),
                "Left-to-Right": (1.0, 0.0),
                "Right-to-Left": (-1.0, 0.0),
            }
            expected_dir = dir_map[flow_dir_label]
        with t2:
            enable_stop_line = st.checkbox("Stop-Line Candidate Rule", value=True)
            stop_line_y = st.slider("Stop-Line Y (normalized)", 0.2, 0.9, 0.68, 0.02)
            enable_congestion = st.checkbox("Lane Congestion Proxy", value=True)
            cong_thresh = st.number_input("Congestion Vehicle Threshold", min_value=2, max_value=50, value=DEFAULT_CONGESTION_THRESHOLD)
        with t3:
            enable_signal = st.checkbox("Enable Signal Region (Optional)", value=False)
            signal_validated = st.checkbox("Signal Region Calibrated & Validated", value=False)
            sig_x1 = st.slider("Signal ROI X1", 0.0, 0.9, 0.78, 0.02)
            sig_y1 = st.slider("Signal ROI Y1", 0.0, 0.9, 0.08, 0.02)
            max_live_seconds = st.number_input("Session Run Limit (sec, 0=manual stop)", min_value=0, max_value=3600, value=60)

    # 3. Controls
    ctrl1, ctrl2 = st.columns(2)
    start_live = ctrl1.button("Start Live Monitoring", type="primary", use_container_width=True)
    stop_live = ctrl2.button("Stop Live Stream", use_container_width=True)

    if stop_live:
        st.session_state["live_stop_requested"] = True
        _stop_active_reader()
        st.info("Live stream stopped and camera resources released.")

    health_placeholder = st.empty()
    frame_placeholder = st.empty()
    render_overlay_legend()
    kpi_placeholder = st.empty()
    events_placeholder = st.empty()

    if start_live:
        val = validate_stream_source(raw_source)
        if not val.valid:
            st.error(val.error)
            return

        detector = get_cached_detector(model_name, device=device)
        if not detector.load_model():
            st.error(detector.load_error or "Failed to load YOLO model.")
            return

        _stop_active_reader()
        safe_label = sanitize_stream_url(raw_source)
        st.session_state["live_source_label"] = safe_label
        st.session_state["live_stop_requested"] = False
        st.session_state["live_running"] = True

        reader = LiveStreamReader(source=raw_source)
        if not reader.start():
            st.error(reader.get_health().last_error or "Failed to start live stream.")
            st.session_state["live_running"] = False
            return

        st.session_state["live_reader"] = reader
        session_id = f"live_{uuid.uuid4().hex[:10]}"
        repo.create_session(
            session_id=session_id,
            source_type=src_type,
            source_label=safe_label,
            model_name=model_name,
            metadata={"traffic_rules_enabled": enable_traffic},
        )

        evaluator = None
        if enable_traffic:
            lane = LaneConfig(
                lane_id="lane_1",
                name="Calibrated Lane 1",
                polygon=((0.15, 0.2), (0.85, 0.2), (0.9, 0.92), (0.1, 0.92)),
                expected_direction=expected_dir,
                normalized=True,
                congestion_threshold=int(cong_thresh),
            )
            sline = StopLineConfig(
                line_id="stop_1",
                name="Stop Line 1",
                start=(0.12, stop_line_y),
                end=(0.88, stop_line_y),
                normalized=True,
            )
            sig_cfg = SignalRegionConfig(
                region_id="sig_1",
                name="Signal ROI",
                bbox=(sig_x1, sig_y1, min(1.0, sig_x1 + 0.1), min(1.0, sig_y1 + 0.15)),
                normalized=True,
                enabled=enable_signal,
                validated=signal_validated,
            )
            evaluator = TrafficRuleEvaluator(
                lanes=[lane],
                stop_lines=[sline] if enable_stop_line else [],
                signal_region=sig_cfg,
                temporal_confirm_frames=DEFAULT_TEMPORAL_CONFIRM_FRAMES,
                enable_wrong_way=enable_wrong_way,
                enable_stop_line=enable_stop_line,
                enable_congestion=enable_congestion,
            )

        classes_to_use = list(selected_classes) if selected_classes else (list(sorted(VEHICLE_CLASSES)) if enable_traffic else None)
        engine = AnalyticsEngine(
            detector=detector,
            session_id=session_id,
            lines=[VirtualLine("flow_1", "Flow Line", (0.1, 0.5), (0.9, 0.5), normalized=True)],
            cooldown_sec=float(DEFAULT_EVENT_COOLDOWN_SEC),
            allowed_classes=classes_to_use,
            confidence=confidence,
            traffic_evaluator=evaluator,
        )

        run_start = time.monotonic()
        frame_idx = 0
        recent_candidates: List[Dict[str, object]] = []
        final_status = "stopped"

        try:
            while not st.session_state.get("live_stop_requested", False):
                if max_live_seconds > 0 and (time.monotonic() - run_start) >= max_live_seconds:
                    final_status = "completed"
                    break

                health = reader.get_health()
                with health_placeholder.container():
                    render_kpi_row(
                        [
                            {"label": "Connection", "value": health.status.upper(), "sub": health.sanitized_source},
                            {"label": "Stream FPS", "value": f"{health.measured_fps:.1f}", "sub": f"Latency: {health.latency_ms:.1f} ms"},
                            {"label": "Dropped Frames", "value": str(health.dropped_frames), "sub": f"Reconnects: {health.reconnect_attempts}"},
                            {"label": "Frame Age", "value": f"{health.last_frame_age_sec or 0.0:.1f}s", "sub": "STALE" if health.stale_frame else "Fresh"},
                        ]
                    )

                if health.status in {"offline", "auth_failed"}:
                    st.error(health.last_error or f"Stream entered '{health.status}' state.")
                    final_status = health.status
                    break

                frame, _ = reader.read_latest()
                if frame is None:
                    time.sleep(0.05)
                    continue

                ts_sec = time.monotonic() - run_start
                res = engine.process_frame(
                    frame=frame,
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    measured_fps=health.measured_fps,
                )
                if res.new_events:
                    repo.insert_events_batch(res.new_events)
                    for ev in res.new_events:
                        recent_candidates.insert(
                            0,
                            {
                                "time": ev.timestamp,
                                "type": ev.event_type,
                                "class": ev.object_class,
                                "track": ev.track_id,
                                "candidate": ev.is_candidate,
                                "description": ev.description,
                            },
                        )

                rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

                with kpi_placeholder.container():
                    render_kpi_row(
                        [
                            {"label": "Active Tracks", "value": str(res.counting.active_tracks), "sub": f"Unique: {res.counting.unique_track_count}"},
                            {"label": "Events Emitted", "value": str(len(engine.event_engine.events)), "sub": "Deduplicated"},
                            {"label": "Inference", "value": f"{res.inference_time_ms:.1f} ms", "sub": f"Frame #{frame_idx}"},
                        ]
                    )

                with events_placeholder.container():
                    st.markdown("### Candidate Alerts & Live Events")
                    if recent_candidates:
                        st.dataframe(recent_candidates[:20], use_container_width=True, hide_index=True)
                    else:
                        st.caption("No candidate alerts or crossing events emitted yet.")

                frame_idx += 1
                time.sleep(0.01)
        finally:
            reader.stop()
            st.session_state.pop("live_reader", None)
            st.session_state["live_running"] = False
            repo.finish_session(session_id, status=final_status, metadata={"frames": frame_idx})
