"""Multi-Camera Village Station Console & Visual Calibration UI."""

import time
from typing import Any, Dict, List, Sequence
import uuid

import cv2
import numpy as np
import streamlit as st

from config import (
    DEFAULT_CONGESTION_THRESHOLD,
    DEFAULT_EVENT_COOLDOWN_SEC,
    DEFAULT_LIVE_FRAME_STRIDE,
    MAX_CONCURRENT_CAMERAS,
    VAULT_PATH,
)
from core.camera_manager import (
    CALIBRATION_PRESETS,
    MultiCameraManager,
    default_calibration_dict,
    parse_calibration_dict,
    render_calibration_preview,
)
from core.credentials import CredentialVault
from core.live_stream import capture_calibration_frame, test_stream_connection
from database.repository import NetrixRepository
from ui.components import render_app_header, render_kpi_row, render_overlay_legend
from ui.dashboard import get_cached_detector
from utils.validation import validate_stream_source


@st.cache_resource
def get_credential_vault() -> CredentialVault:
    """Return singleton DPAPI-backed local credential vault."""
    return CredentialVault(vault_path=VAULT_PATH)


@st.cache_resource
def get_multi_camera_manager(model_name: str, device: str = "auto") -> MultiCameraManager:
    """Return persistent MultiCameraManager so background streams survive tab changes."""
    repo = NetrixRepository()
    vault = get_credential_vault()
    detector = get_cached_detector(model_name, device=device)
    return MultiCameraManager(
        repo=repo,
        vault=vault,
        detector=detector,
        max_concurrent=MAX_CONCURRENT_CAMERAS,
    )


def _blank_calibration_canvas() -> np.ndarray:
    canvas = np.full((360, 640, 3), 24, dtype=np.uint8)
    for x in range(0, 640, 64):
        cv2.line(canvas, (x, 0), (x, 360), (45, 55, 72), 1)
    for y in range(0, 360, 36):
        cv2.line(canvas, (0, y), (640, y), (45, 55, 72), 1)
    cv2.putText(
        canvas,
        "Calibration Grid (capture live frame for camera view)",
        (95, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_live_monitor_screen(
    repo: NetrixRepository,
    model_name: str,
    confidence: float,
    selected_classes: Sequence[str],
    device: str = "auto",
) -> None:
    """Render Village Multi-Camera Live Monitoring, Visual Calibration & Candidate Alerts."""
    del selected_classes  # Per-camera class selection is stored in each camera's calibration profile

    vault = get_credential_vault()
    mgr = get_multi_camera_manager(model_name, device=device)
    saved_cams = repo.list_camera_sources(only_enabled=False)
    statuses = mgr.get_all_statuses()
    active_count = mgr.active_count()

    render_app_header(
        "Station Multi-Camera Console",
        source_label=f"{len(saved_cams)} registered camera(s) | {active_count} active",
        session_state="monitoring" if active_count > 0 else "standby",
        extra_badge="Candidate Alerts Only",
    )

    st.warning(
        "Station Analytics Notice: Traffic & perimeter alerts (wrong-way, stop-line, red-light, congestion, zone entry) "
        "are experimental candidate alerts for officer/operator verification only—never automated enforcement or identity tracking. "
        f"RTSP credentials are encrypted locally via `{vault.backend_name}`."
    )

    # 1. Multi-Camera Fleet Controls
    g1, g2, g3, g4 = st.columns(4)
    if g1.button("Start All", type="primary", use_container_width=True):
        results = mgr.start_all(confidence=confidence)
        for cname, ok, msg in results:
            if ok:
                st.toast(f"{cname}: {msg}")
            else:
                st.warning(f"{cname}: {msg}")
        st.rerun()
    if g2.button("Stop All", use_container_width=True):
        mgr.stop_all()
        st.info("Stopped all active camera streams and released hardware resources.")
        st.rerun()
    if g3.button("Refresh", use_container_width=True):
        st.rerun()
    auto_refresh = g4.checkbox("Auto-Refresh", value=active_count > 0)

    # 2. Multi-Camera Live Grid
    st.markdown("### Village Camera Grid")
    if not saved_cams:
        st.info("No cameras registered yet. Add a local webcam or village RTSP camera below to begin.")
    else:
        for row_idx in range(0, len(saved_cams), 2):
            cols = st.columns(2)
            for col_idx, cam in enumerate(saved_cams[row_idx : row_idx + 2]):
                cid = cam["camera_id"]
                st_info = statuses.get(cid)
                with cols[col_idx]:
                    with st.container(border=True):
                        loc = cam.get("location_label") or "Unspecified location"
                        conn_status = st_info.health.status.upper() if st_info else str(cam.get("last_status", "IDLE")).upper()
                        st.markdown(f"**{cam['name']}** · `{conn_status}`")
                        st.caption(f"Location: {loc} | Source: `{cam['sanitized_url']}`")

                        if st_info and st_info.latest_frame is not None:
                            rgb = cv2.cvtColor(st_info.latest_frame, cv2.COLOR_BGR2RGB)
                            st.image(rgb, channels="RGB", use_container_width=True)
                        else:
                            st.info("Stream standby — press Start to view live annotated feed.")

                        if st_info:
                            render_kpi_row(
                                [
                                    {"label": "Tracks", "value": str(st_info.active_tracks), "sub": f"Unique: {st_info.unique_tracks}"},
                                    {"label": "Occupancy", "value": str(st_info.occupancy), "sub": f"Events: {st_info.events_emitted}"},
                                    {"label": "Speed", "value": f"{st_info.pipeline_fps:.1f} FPS", "sub": f"Drop: {st_info.health.dropped_frames}"},
                                ]
                            )
                            if st_info.health.last_error:
                                st.error(st_info.health.last_error)

                        b_start, b_stop, b_del = st.columns(3)
                        if b_start.button("Start", key=f"start_{cid}", use_container_width=True):
                            ok, msg = mgr.start_camera(cid, confidence=confidence)
                            if ok:
                                st.rerun()
                            else:
                                st.error(msg)
                        if b_stop.button("Stop", key=f"stop_{cid}", use_container_width=True):
                            mgr.stop_camera(cid)
                            st.rerun()
                        if b_del.button("Del", key=f"del_{cid}", help="Remove camera", use_container_width=True):
                            mgr.stop_camera(cid)
                            vault.delete_secret(cid)
                            repo.delete_camera_source(cid)
                            st.rerun()

        render_overlay_legend()

    # 3. Live Candidate Events Feed across all active cameras
    all_recent: List[Dict[str, Any]] = []
    for st_info in statuses.values():
        all_recent.extend(st_info.recent_events)
    all_recent.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    if all_recent:
        st.markdown("### Live Candidate Alerts & Crossing Feed")
        st.dataframe(all_recent[:25], use_container_width=True, hide_index=True)

    # 4. Register Camera & Visual Calibration Studio
    with st.expander("Add / Calibrate Village Camera Profile", expanded=not bool(saved_cams)):
        cam_choices = ["+ New Camera"] + [f"{c['name']} ({c['camera_id']})" for c in saved_cams]
        selected_choice = st.selectbox("Select Camera to Add or Re-Calibrate", cam_choices)

        editing_cam = None
        if selected_choice != "+ New Camera":
            sel_id = selected_choice.rsplit("(", 1)[-1].rstrip(")")
            editing_cam = repo.get_camera_source(sel_id)

        existing_calib = parse_calibration_dict(editing_cam.get("config_json") if editing_cam else None)

        c1, c2 = st.columns([3, 2])
        with c1:
            cam_name = st.text_input(
                "Camera Name",
                value=editing_cam["name"] if editing_cam else "Village Gate Cam 01",
            )
            location_label = st.text_input(
                "Village Location / Landmark",
                value=editing_cam.get("location_label", "") if editing_cam else "Main Chowk / North Entry",
            )
            source_mode = st.radio("Source Type", ["RTSP / HTTP Stream", "Local Webcam"], horizontal=True)
            if source_mode == "Local Webcam":
                cam_index = st.number_input("Webcam Index", min_value=0, max_value=10, value=0, step=1)
                raw_source = str(int(cam_index))
                src_type = "webcam"
            else:
                raw_source = st.text_input(
                    "Stream URL (rtsp://user:pass@ip:554/stream)",
                    placeholder="rtsp://operator:password@192.168.1.50:554/stream1",
                    type="password",
                )
                src_type = "rtsp"
                if editing_cam and not raw_source and vault.has_secret(editing_cam["camera_id"]):
                    st.caption("Existing encrypted credential will be preserved if Stream URL is left blank.")

        with c2:
            if st.button("Test Connection", use_container_width=True):
                target_url = raw_source or (vault.load_secret(editing_cam["camera_id"]) if editing_cam else "")
                ok, msg, _ = test_stream_connection(target_url or "")
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            if st.button("Capture Calibration Frame", use_container_width=True):
                target_url = raw_source or (vault.load_secret(editing_cam["camera_id"]) if editing_cam else "")
                ok, msg, snap = capture_calibration_frame(target_url or "")
                if ok and snap is not None:
                    st.session_state["calib_snapshot"] = snap
                    st.success(msg)
                else:
                    st.warning(f"{msg} Showing calibration grid fallback.")
                    st.session_state["calib_snapshot"] = _blank_calibration_canvas()

        st.markdown("#### Spatial & Traffic Rule Calibration")
        preset_keys = list(CALIBRATION_PRESETS.keys())
        default_preset_idx = preset_keys.index(existing_calib.get("preset", "village_entry")) if existing_calib.get("preset") in preset_keys else 0
        preset_key = st.selectbox(
            "Calibration Preset",
            preset_keys,
            index=default_preset_idx,
            format_func=lambda k: CALIBRATION_PRESETS[k],
        )
        preset_defaults = default_calibration_dict(preset_key)
        # Keep existing values when editing the same preset; apply preset defaults when switching
        active_base = existing_calib if (editing_cam and existing_calib.get("preset") == preset_key) else preset_defaults

        p1, p2, p3 = st.columns(3)
        with p1:
            enable_line = st.checkbox("Virtual Line", value=bool(active_base["enable_line"]))
            line_y = st.slider("Counting Line Y", 0.10, 0.90, float(active_base["line_y"]), 0.02)
            enable_zone = st.checkbox("Monitored Zone", value=bool(active_base["enable_zone"]))
            z_pts = active_base["zone_points"]
            zx1 = st.slider("Zone Left X", 0.02, 0.45, float(z_pts[0][0]), 0.02)
            zx2 = st.slider("Zone Right X", 0.55, 0.98, float(z_pts[1][0]), 0.02)
        with p2:
            zy1 = st.slider("Zone Top Y", 0.05, 0.45, float(z_pts[0][1]), 0.02)
            zy2 = st.slider("Zone Bottom Y", 0.55, 0.98, float(z_pts[2][1]), 0.02)
            warn_thresh = st.number_input("Occupancy Warn Threshold", 1, 100, int(active_base["warn_threshold"]))
            high_thresh = st.number_input("Occupancy High Threshold", 1, 200, int(active_base["high_threshold"]))
            frame_stride = st.number_input("Frame Stride (2+ for multi-cam)", 1, 15, int(active_base.get("frame_stride", DEFAULT_LIVE_FRAME_STRIDE)))
        with p3:
            enable_traffic = st.checkbox("Traffic Rules", value=bool(active_base["enable_traffic"]))
            enable_wrong_way = st.checkbox("Wrong-Way Candidate", value=bool(active_base["enable_wrong_way"]))
            flow_label = st.selectbox(
                "Expected Lane Direction",
                ["Downward (towards camera)", "Upward (away from camera)", "Left-to-Right", "Right-to-Left"],
            )
            dir_map = {
                "Downward (towards camera)": [0.0, 1.0],
                "Upward (away from camera)": [0.0, -1.0],
                "Left-to-Right": [1.0, 0.0],
                "Right-to-Left": [-1.0, 0.0],
            }
            enable_stop_line = st.checkbox("Stop-Line Candidate", value=bool(active_base["enable_stop_line"]))
            stop_line_y = st.slider("Stop-Line Y", 0.20, 0.90, float(active_base["stop_line_y"]), 0.02)
            save_snapshots = st.checkbox("Save Event Snapshots", value=bool(active_base.get("save_snapshots", True)))

        calib_dict = {
            "preset": preset_key,
            "frame_stride": int(frame_stride),
            "cooldown_sec": float(DEFAULT_EVENT_COOLDOWN_SEC),
            "save_snapshots": bool(save_snapshots),
            "enable_line": bool(enable_line),
            "line_y": float(line_y),
            "enable_zone": bool(enable_zone),
            "zone_points": [[zx1, zy1], [zx2, zy1], [zx2, zy2], [zx1, zy2]],
            "warn_threshold": int(warn_thresh),
            "high_threshold": int(high_thresh),
            "enable_traffic": bool(enable_traffic),
            "enable_wrong_way": bool(enable_wrong_way),
            "expected_direction": dir_map[flow_label],
            "enable_stop_line": bool(enable_stop_line),
            "stop_line_y": float(stop_line_y),
            "enable_congestion": bool(enable_traffic),
            "congestion_threshold": int(active_base.get("congestion_threshold", DEFAULT_CONGESTION_THRESHOLD)),
            "enable_signal": False,
            "signal_validated": False,
            "signal_bbox": [0.80, 0.06, 0.90, 0.20],
            "allowed_classes": active_base.get("allowed_classes", []),
        }

        preview_base = st.session_state.get("calib_snapshot")
        if preview_base is None:
            preview_base = _blank_calibration_canvas()
        preview_img = render_calibration_preview(preview_base, calib_dict)
        st.image(
            cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
            caption="Visual Calibration Preview (Zone, Counting Line, Lane Vector & Stop-Line)",
            use_container_width=True,
        )

        if st.button("Save Camera Profile (Encrypted Vault)", type="primary", use_container_width=True):
            cid = editing_cam["camera_id"] if editing_cam else f"cam_{uuid.uuid4().hex[:8]}"
            secret_to_store = raw_source
            if not secret_to_store and editing_cam:
                secret_to_store = vault.load_secret(cid) or ""

            val = validate_stream_source(secret_to_store)
            if not val.valid:
                st.error(val.error)
            else:
                vault.store_secret(cid, secret_to_store)
                repo.upsert_camera_source(
                    camera_id=cid,
                    name=cam_name.strip() or "Village Camera",
                    source_type=src_type,
                    raw_url=secret_to_store,
                    config=calib_dict,
                    enabled=True,
                    location_label=location_label.strip(),
                )
                st.success(f"Saved camera '{cam_name}' with encrypted credentials ({vault.backend_name}) and calibration profile.")
                st.rerun()

    if auto_refresh and active_count > 0:
        time.sleep(1.5)
        st.rerun()
