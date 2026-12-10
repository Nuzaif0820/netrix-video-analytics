"""Dashboard, Video Analysis, Event History, and Settings/About Streamlit screens."""

from pathlib import Path
import json
import time
from typing import Any, Dict, List, Optional, Sequence
import uuid

import cv2
import streamlit as st

from config import (
    ANALYTICS_DISCLAIMER,
    AVAILABLE_MODELS,
    COCO_ANALYTICS_CLASSES,
    DEFAULT_CONFIDENCE,
    DEFAULT_EVENT_COOLDOWN_SEC,
    DEFAULT_MODEL_NAME,
    DEFAULT_SNAPSHOT_RETENTION_DAYS,
    LOGO_BANNER_PATH,
    SNAPSHOTS_DIR,
    VAULT_PATH,
    VEHICLE_CLASSES,
)
from core.analytics import AnalyticsEngine, TimeSeriesPoint
from core.counter import VirtualLine
from core.credentials import CredentialVault
from core.detector import ObjectDetector
from core.zone_manager import PolygonZone
from database.repository import NetrixRepository, purge_old_snapshots
from ui.charts import (
    build_class_distribution_chart,
    build_detections_over_time_chart,
    build_event_timeline_chart,
    build_occupancy_chart,
    build_traffic_flow_chart,
)
from ui.components import (
    render_app_header,
    render_event_history_table,
    render_kpi_row,
    render_overlay_legend,
)
from utils.helpers import cleanup_file, format_duration, save_temp_upload
from utils.validation import validate_video_file


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_cached_detector(model_name: str, device: str = "auto") -> ObjectDetector:
    """Cache YOLO detector instance across Streamlit reruns."""
    detector = ObjectDetector(model_name=model_name, device=device)
    detector.load_model()
    return detector


def render_overview_dashboard(repo: NetrixRepository) -> None:
    """Render the main Dashboard screen summarizing latest or persisted analytics."""
    sessions = repo.list_sessions(limit=20)
    latest_session = sessions[0] if sessions else None
    all_events = repo.query_events(limit=500)

    source_label = latest_session["source_label"] if latest_session else "No session yet"
    status_label = latest_session["status"] if latest_session else "idle"
    render_app_header("Dashboard Overview", source_label=source_label, session_state=status_label)

    if LOGO_BANNER_PATH.exists():
        st.image(str(LOGO_BANNER_PATH), use_container_width=True)

    # Pull live session state if available, otherwise reconstruct from latest persisted session
    last_summary: Optional[Dict[str, Any]] = st.session_state.get("last_run_summary")
    history: List[TimeSeriesPoint] = st.session_state.get("last_history", [])
    class_counts: Dict[str, int] = st.session_state.get("last_class_counts", {})
    line_counts: Dict[str, Dict[str, int]] = st.session_state.get("last_line_counts", {})

    if last_summary is None and latest_session is not None:
        try:
            meta_saved = json.loads(latest_session.get("metadata_json") or "{}")
        except (TypeError, ValueError):
            meta_saved = {}
        if meta_saved:
            last_summary = meta_saved
            class_counts = meta_saved.get("class_counts", {}) or {}
            line_counts = meta_saved.get("line_counts", {}) or {}
            raw_hist = meta_saved.get("history_points", []) or []
            history = [
                TimeSeriesPoint(
                    frame_index=int(pt.get("f", 0)),
                    timestamp_sec=float(pt.get("t", 0.0)),
                    frame_detections=int(pt.get("d", 0)),
                    active_tracks=int(pt.get("a", 0)),
                    unique_tracks=int(pt.get("u", 0)),
                    occupancy=int(pt.get("o", 0)),
                    measured_fps=float(pt.get("fps", 0.0)),
                    inference_time_ms=float(pt.get("inf", 0.0)),
                )
                for pt in raw_hist
            ]

    unique_total = int(last_summary.get("unique_tracks", 0)) if last_summary else 0
    vehicle_total = sum(v for k, v in class_counts.items() if k.lower() in VEHICLE_CLASSES)
    people_total = class_counts.get("person", 0)
    avg_fps = float(last_summary.get("avg_fps", 0.0)) if last_summary else 0.0
    avg_inf = float(last_summary.get("avg_inference_ms", 0.0)) if last_summary else 0.0
    occ_now = history[-1].occupancy if history else int((last_summary or {}).get("last_occupancy", 0))

    render_kpi_row(
        [
            {"label": "Unique Tracks", "value": str(unique_total), "sub": f"People: {people_total} | Vehicles: {vehicle_total}"},
            {"label": "Current Occupancy", "value": str(occ_now), "sub": "Active in configured zones"},
            {"label": "Persisted Events", "value": str(len(all_events)), "sub": f"Sessions logged: {len(sessions)}"},
            {"label": "Measured Speed", "value": f"{avg_fps:.1f} FPS", "sub": f"Inference: {avg_inf:.1f} ms"},
        ]
    )

    st.markdown("### Analytics Summary")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_class_distribution_chart(class_counts), use_container_width=True)
    with c2:
        st.plotly_chart(build_event_timeline_chart(all_events), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(build_detections_over_time_chart(history), use_container_width=True)
    with c4:
        st.plotly_chart(build_traffic_flow_chart(line_counts), use_container_width=True)

    st.markdown("### Recent Sessions")
    if sessions:
        st.dataframe(
            [
                {
                    "session_id": s["session_id"],
                    "source_type": s["source_type"],
                    "source_label": s["source_label"],
                    "model": s["model_name"],
                    "status": s["status"],
                    "started_at": s["started_at"],
                }
                for s in sessions[:10]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run a Video Analysis or Live Monitoring session to populate dashboard metrics.")


def render_video_analysis_screen(
    repo: NetrixRepository,
    model_name: str,
    confidence: float,
    selected_classes: Sequence[str],
    device: str = "auto",
) -> None:
    """Render offline video upload, configuration, playback controls, and analytics."""
    uploaded = st.file_uploader(
        "Upload Video File (MP4, AVI, MOV, MKV, WEBM)",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="video_uploader",
    )

    # Persist uploaded file safely to a temp file only when filename/size changes
    if uploaded is not None:
        upload_sig = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("uploaded_sig") != upload_sig:
            old_tmp = st.session_state.get("uploaded_tmp_path")
            cleanup_file(old_tmp)
            suffix = Path(uploaded.name).suffix or ".mp4"
            tmp_path = save_temp_upload(uploaded.getvalue(), suffix=suffix)
            st.session_state["uploaded_tmp_path"] = str(tmp_path)
            st.session_state["uploaded_sig"] = upload_sig
            st.session_state["uploaded_name"] = uploaded.name
            st.session_state["video_validation"] = validate_video_file(tmp_path)

    validation = st.session_state.get("video_validation")
    source_name = st.session_state.get("uploaded_name", "None")
    run_state = st.session_state.get("video_run_state", "idle")
    render_app_header("Video Analysis", source_label=source_name, session_state=run_state)

    if uploaded is None or validation is None:
        st.info("Upload an authorized video file above to validate metadata and start analysis.")
        return

    if not validation.valid or validation.metadata is None:
        st.error(f"Video validation failed: {validation.error}")
        return

    meta = validation.metadata
    render_kpi_row(
        [
            {"label": "Resolution", "value": meta.resolution, "sub": f"Codec: {meta.codec or 'unknown'}"},
            {"label": "Frame Rate", "value": f"{meta.fps:.2f} FPS", "sub": f"Frames: {meta.frame_count}"},
            {"label": "Duration", "value": format_duration(meta.duration_sec), "sub": f"Size: {meta.file_size_bytes / (1024*1024):.2f} MB"},
        ]
    )

    # Spatial & Analytics Configuration
    with st.expander("Line, Zone & Processing Configuration", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            enable_line = st.checkbox("Enable Virtual Counting Line", value=True)
            line_y = st.slider("Line Y Position (normalized)", 0.1, 0.9, 0.55, 0.05)
        with col_b:
            enable_zone = st.checkbox("Enable Monitored Zone", value=True)
            warn_thresh = st.number_input("Occupancy Warn Threshold", min_value=1, max_value=100, value=3)
            high_thresh = st.number_input("Occupancy High Threshold", min_value=1, max_value=200, value=6)
        with col_c:
            frame_stride = st.number_input("Frame Stride (1 = every frame)", min_value=1, max_value=15, value=1)
            cooldown_sec = st.number_input("Event Cooldown (sec)", min_value=0.0, max_value=60.0, value=float(DEFAULT_EVENT_COOLDOWN_SEC))
            save_snaps = st.checkbox("Save Event Evidence Snapshots", value=False)
            draw_trails = st.checkbox("Draw Trajectory Trails", value=True)

    # Controls: Start, Pause/Resume, Stop, Reset (FR-07)
    b1, b2, b3, b4 = st.columns(4)
    start_clicked = b1.button("Start", type="primary", use_container_width=True)
    pause_label = "Resume" if st.session_state.get("video_paused", False) else "Pause"
    pause_clicked = b2.button(pause_label, use_container_width=True)
    stop_clicked = b3.button("Stop", use_container_width=True)
    reset_clicked = b4.button("Reset", use_container_width=True)

    if pause_clicked:
        st.session_state["video_paused"] = not st.session_state.get("video_paused", False)
    if stop_clicked:
        st.session_state["video_stop_requested"] = True
        st.session_state["video_run_state"] = "stopped"
    if reset_clicked:
        for key in (
            "video_paused",
            "video_stop_requested",
            "last_run_summary",
            "last_history",
            "last_class_counts",
            "last_line_counts",
            "active_session_id",
        ):
            st.session_state.pop(key, None)
        st.session_state["video_run_state"] = "idle"
        st.rerun()

    frame_placeholder = st.empty()
    render_overlay_legend()
    kpi_placeholder = st.empty()
    charts_placeholder = st.empty()

    if start_clicked:
        detector = get_cached_detector(model_name, device=device)
        if not detector.load_model():
            st.error(detector.load_error or "Could not load YOLO weights.")
            return

        lines = (
            [VirtualLine("line_1", "Main Line", (0.05, line_y), (0.95, line_y), normalized=True)]
            if enable_line
            else []
        )
        zones = (
            [
                PolygonZone(
                    zone_id="zone_1",
                    name="Primary Zone",
                    points=((0.15, 0.2), (0.85, 0.2), (0.85, 0.85), (0.15, 0.85)),
                    normalized=True,
                    occupancy_warn_threshold=int(warn_thresh),
                    occupancy_high_threshold=int(high_thresh),
                    min_confirm_frames=2,
                    cooldown_sec=float(cooldown_sec),
                )
            ]
            if enable_zone
            else []
        )

        session_id = f"vid_{uuid.uuid4().hex[:10]}"
        st.session_state["active_session_id"] = session_id
        st.session_state["video_run_state"] = "running"
        st.session_state["video_stop_requested"] = False
        st.session_state["video_paused"] = False

        repo.create_session(
            session_id=session_id,
            source_type="video",
            source_label=source_name,
            model_name=model_name,
            metadata={"resolution": meta.resolution, "fps": meta.fps, "frames": meta.frame_count},
        )

        engine = AnalyticsEngine(
            detector=detector,
            session_id=session_id,
            lines=lines,
            zones=zones,
            cooldown_sec=float(cooldown_sec),
            save_snapshots=save_snaps,
            allowed_classes=selected_classes or None,
            confidence=confidence,
        )

        cap = cv2.VideoCapture(st.session_state["uploaded_tmp_path"])
        if not cap.isOpened():
            repo.finish_session(session_id, status="failed")
            st.error("Unable to reopen temporary video file for playback.")
            return

        progress_bar = st.progress(0.0, text="Processing video...")
        frame_idx = 0
        processed = 0
        inf_times: List[float] = []
        run_start = time.perf_counter()
        fps_src = meta.fps if meta.fps > 0 else 30.0
        final_status = "completed"

        try:
            while True:
                if st.session_state.get("video_stop_requested", False):
                    final_status = "stopped"
                    break
                if st.session_state.get("video_paused", False):
                    time.sleep(0.1)
                    continue

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break

                if frame_idx % int(frame_stride) != 0:
                    frame_idx += 1
                    continue

                iter_start = time.perf_counter()
                elapsed_total = max(1e-6, iter_start - run_start)
                inst_fps = (processed + 1) / elapsed_total
                ts_sec = frame_idx / fps_src

                res = engine.process_frame(
                    frame=frame,
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    measured_fps=inst_fps,
                    draw_trails=draw_trails,
                )
                if res.error:
                    st.warning(f"Frame {frame_idx}: {res.error}")
                    frame_idx += 1
                    continue

                if res.new_events:
                    repo.insert_events_batch(res.new_events)

                processed += 1
                inf_times.append(res.inference_time_ms)

                if processed % 10 == 0:
                    repo.insert_aggregate(
                        session_id=session_id,
                        timestamp_bucket=format_duration(ts_sec),
                        object_class="all",
                        detections_count=res.counting.frame_detections,
                        unique_tracks_count=res.counting.unique_track_count,
                        occupancy=res.zones.total_occupancy,
                        measured_fps=inst_fps,
                    )

                # Update preview & metrics smoothly
                rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

                with kpi_placeholder.container():
                    render_kpi_row(
                        [
                            {"label": "Frame Detections", "value": str(res.counting.frame_detections), "sub": f"Active tracks: {res.counting.active_tracks}"},
                            {"label": "Unique Tracks", "value": str(res.counting.unique_track_count), "sub": f"Events: {len(engine.event_engine.events)}"},
                            {"label": "Zone Occupancy", "value": str(res.zones.total_occupancy), "sub": f"Frame #{frame_idx}"},
                            {"label": "Measured FPS", "value": f"{inst_fps:.1f}", "sub": f"Inf: {res.inference_time_ms:.1f} ms"},
                        ]
                    )

                if meta.frame_count > 0:
                    pct = min(1.0, (frame_idx + 1) / meta.frame_count)
                    progress_bar.progress(pct, text=f"Processed frame {frame_idx + 1}/{meta.frame_count}")

                frame_idx += 1
        finally:
            cap.release()
            progress_bar.empty()

        avg_fps = processed / max(1e-6, time.perf_counter() - run_start)
        avg_inf = sum(inf_times) / len(inf_times) if inf_times else 0.0
        last_cnt = engine.counter.update([], meta.width, meta.height, frame_detections=0)
        hist_step = max(1, len(engine.history) // 120) if engine.history else 1
        sampled_history = [
            {
                "f": p.frame_index,
                "t": p.timestamp_sec,
                "d": p.frame_detections,
                "a": p.active_tracks,
                "u": p.unique_tracks,
                "o": p.occupancy,
                "fps": p.measured_fps,
                "inf": p.inference_time_ms,
            }
            for p in engine.history[::hist_step]
        ]
        summary_data = {
            "frames_processed": processed,
            "unique_tracks": last_cnt.unique_track_count,
            "avg_fps": round(avg_fps, 2),
            "avg_inference_ms": round(avg_inf, 2),
            "last_occupancy": engine.history[-1].occupancy if engine.history else 0,
            "class_counts": dict(last_cnt.unique_counts_by_class),
            "line_counts": dict(last_cnt.line_counts),
            "history_points": sampled_history,
        }
        repo.finish_session(session_id, status=final_status, metadata=summary_data)
        st.session_state["video_run_state"] = final_status
        st.session_state["last_run_summary"] = summary_data
        st.session_state["last_history"] = list(engine.history)
        st.session_state["last_class_counts"] = dict(last_cnt.unique_counts_by_class)
        st.session_state["last_line_counts"] = dict(last_cnt.line_counts)
        st.success(f"Video processing {final_status}: {processed} frames analyzed at {avg_fps:.2f} FPS.")

    # Render charts from latest completed/paused run
    history: List[TimeSeriesPoint] = st.session_state.get("last_history", [])
    class_counts: Dict[str, int] = st.session_state.get("last_class_counts", {})
    line_counts: Dict[str, Dict[str, int]] = st.session_state.get("last_line_counts", {})
    if history:
        with charts_placeholder.container():
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_detections_over_time_chart(history), use_container_width=True)
            with c2:
                st.plotly_chart(build_occupancy_chart(history), use_container_width=True)
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(build_class_distribution_chart(class_counts), use_container_width=True)
            with c4:
                st.plotly_chart(build_traffic_flow_chart(line_counts), use_container_width=True)

    st.markdown("### Session Events")
    render_event_history_table(
        repo,
        session_id=st.session_state.get("active_session_id"),
        key_prefix="video_events",
    )


def render_event_history_screen(repo: NetrixRepository) -> None:
    """Render global Event History screen across all persisted sessions."""
    render_app_header("Event History", source_label="SQLite Repository", session_state="ready")
    render_event_history_table(repo, session_id=None, key_prefix="global_events", limit=500)


def render_settings_about_screen(repo: NetrixRepository) -> None:
    """Render Settings, Station Diagnostics, Retention Hygiene, and Privacy Guardrails."""
    render_app_header("Settings & Station Diagnostics", source_label="System Config", session_state="ready")

    vault = CredentialVault(vault_path=VAULT_PATH)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Runtime & Station Security")
        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            device_info = torch.cuda.get_device_name(0) if cuda_ok else "CPU baseline"
        except Exception:
            cuda_ok = False
            device_info = "CPU baseline"

        st.write(f"- **Compute Device:** `{device_info}` (CUDA available: `{cuda_ok}`)")
        st.write(f"- **Credential Vault:** `{vault.backend_name}` (`{vault.vault_path}`)")
        st.write(f"- **Default Model:** `{DEFAULT_MODEL_NAME}`")
        st.write(f"- **Available Models:** `{', '.join(AVAILABLE_MODELS)}`")
        st.write(f"- **Supported Classes:** `{', '.join(COCO_ANALYTICS_CLASSES)}`")
        st.write(f"- **SQLite Database:** `{repo.db_path}`")

        st.markdown("### Evidence Retention Policy")
        ret_days = st.number_input(
            "Snapshot Retention (days)",
            min_value=0,
            max_value=365,
            value=DEFAULT_SNAPSHOT_RETENTION_DAYS,
            help="0 deletes all existing snapshots immediately when purged.",
        )
        if st.button("Purge Expired Snapshots", use_container_width=True):
            deleted = purge_old_snapshots(int(ret_days), SNAPSHOTS_DIR)
            st.success(f"Removed {deleted} expired snapshot file(s) from '{SNAPSHOTS_DIR}'.")

    with col2:
        st.markdown("### Privacy & Responsible Use Guardrails")
        st.info(ANALYTICS_DISCLAIMER)
        st.markdown(
            """
            - **No Identity System:** Track IDs are short-term association labels, not personal identities.
            - **Prohibited Capabilities:** No facial recognition, biometrics, emotion inference, license-plate reading, or person profiling.
            - **Camera Security:** Stream passwords are encrypted locally via Windows DPAPI and never stored in plaintext in SQLite or logs.
            - **Known Limitations:** Occlusion, low light, rain/glare, camera movement, and CPU-only throughput can affect accuracy and FPS.
            """
        )
