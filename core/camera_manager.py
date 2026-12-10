"""Multi-camera background orchestration and persistent calibration profiles for village setups."""

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np

from config import (
    COCO_ANALYTICS_CLASSES,
    DEFAULT_CONGESTION_THRESHOLD,
    DEFAULT_EVENT_COOLDOWN_SEC,
    DEFAULT_LIVE_FRAME_STRIDE,
    DEFAULT_TEMPORAL_CONFIRM_FRAMES,
    MAX_CONCURRENT_CAMERAS,
    VEHICLE_CLASSES,
)
from core.analytics import AnalyticsEngine
from core.counter import VirtualLine, draw_virtual_lines
from core.credentials import CredentialVault
from core.detector import ObjectDetector
from core.live_stream import LiveStreamReader, StreamHealth
from core.traffic_rules import (
    LaneConfig,
    SignalRegionConfig,
    StopLineConfig,
    TrafficEvaluationResult,
    TrafficRuleEvaluator,
)
from core.zone_manager import PolygonZone, draw_zones
from database.repository import NetrixRepository
from utils.helpers import format_duration

logger = logging.getLogger("netrix.camera_manager")


CALIBRATION_PRESETS: Dict[str, str] = {
    "village_entry": "Village Entry / Perimeter",
    "two_way_road": "Two-Way Village Road",
    "one_way_approach": "One-Way Approach + Stop Line",
    "restricted_zone": "Restricted / Night Perimeter Zone",
}


def default_calibration_dict(preset: str = "village_entry") -> Dict[str, Any]:
    """Return a clean default calibration dictionary for a given station preset."""
    if preset == "one_way_approach":
        return {
            "preset": preset,
            "frame_stride": DEFAULT_LIVE_FRAME_STRIDE,
            "cooldown_sec": DEFAULT_EVENT_COOLDOWN_SEC,
            "save_snapshots": True,
            "enable_line": True,
            "line_y": 0.52,
            "enable_zone": True,
            "zone_points": [[0.12, 0.18], [0.88, 0.18], [0.92, 0.90], [0.08, 0.90]],
            "warn_threshold": 4,
            "high_threshold": 8,
            "enable_traffic": True,
            "enable_wrong_way": True,
            "expected_direction": [0.0, 1.0],
            "enable_stop_line": True,
            "stop_line_y": 0.68,
            "enable_congestion": True,
            "congestion_threshold": DEFAULT_CONGESTION_THRESHOLD,
            "enable_signal": False,
            "signal_validated": False,
            "signal_bbox": [0.80, 0.06, 0.90, 0.20],
            "allowed_classes": sorted(VEHICLE_CLASSES),
        }
    if preset == "two_way_road":
        return {
            "preset": preset,
            "frame_stride": DEFAULT_LIVE_FRAME_STRIDE,
            "cooldown_sec": DEFAULT_EVENT_COOLDOWN_SEC,
            "save_snapshots": True,
            "enable_line": True,
            "line_y": 0.55,
            "enable_zone": True,
            "zone_points": [[0.10, 0.20], [0.90, 0.20], [0.90, 0.88], [0.10, 0.88]],
            "warn_threshold": 6,
            "high_threshold": 12,
            "enable_traffic": True,
            "enable_wrong_way": False,
            "expected_direction": [0.0, 1.0],
            "enable_stop_line": False,
            "stop_line_y": 0.68,
            "enable_congestion": True,
            "congestion_threshold": 8,
            "enable_signal": False,
            "signal_validated": False,
            "signal_bbox": [0.80, 0.06, 0.90, 0.20],
            "allowed_classes": list(COCO_ANALYTICS_CLASSES),
        }
    if preset == "restricted_zone":
        return {
            "preset": preset,
            "frame_stride": DEFAULT_LIVE_FRAME_STRIDE,
            "cooldown_sec": 4.0,
            "save_snapshots": True,
            "enable_line": False,
            "line_y": 0.55,
            "enable_zone": True,
            "zone_points": [[0.18, 0.22], [0.82, 0.22], [0.82, 0.85], [0.18, 0.85]],
            "warn_threshold": 1,
            "high_threshold": 3,
            "enable_traffic": False,
            "enable_wrong_way": False,
            "expected_direction": [0.0, 1.0],
            "enable_stop_line": False,
            "stop_line_y": 0.68,
            "enable_congestion": False,
            "congestion_threshold": DEFAULT_CONGESTION_THRESHOLD,
            "enable_signal": False,
            "signal_validated": False,
            "signal_bbox": [0.80, 0.06, 0.90, 0.20],
            "allowed_classes": ["person", "car", "motorcycle", "truck"],
        }
    # Default: village_entry
    return {
        "preset": "village_entry",
        "frame_stride": DEFAULT_LIVE_FRAME_STRIDE,
        "cooldown_sec": DEFAULT_EVENT_COOLDOWN_SEC,
        "save_snapshots": True,
        "enable_line": True,
        "line_y": 0.55,
        "enable_zone": True,
        "zone_points": [[0.15, 0.20], [0.85, 0.20], [0.85, 0.85], [0.15, 0.85]],
        "warn_threshold": 3,
        "high_threshold": 6,
        "enable_traffic": False,
        "enable_wrong_way": False,
        "expected_direction": [0.0, 1.0],
        "enable_stop_line": False,
        "stop_line_y": 0.68,
        "enable_congestion": False,
        "congestion_threshold": DEFAULT_CONGESTION_THRESHOLD,
        "enable_signal": False,
        "signal_validated": False,
        "signal_bbox": [0.80, 0.06, 0.90, 0.20],
        "allowed_classes": list(COCO_ANALYTICS_CLASSES),
    }


def parse_calibration_dict(raw_json: Optional[Union[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """Merge persisted calibration JSON with safe defaults."""
    if isinstance(raw_json, dict):
        loaded = dict(raw_json)
    elif isinstance(raw_json, str) and raw_json.strip():
        try:
            loaded = json.loads(raw_json)
            if not isinstance(loaded, dict):
                loaded = {}
        except Exception:
            loaded = {}
    else:
        loaded = {}

    base = default_calibration_dict(str(loaded.get("preset", "village_entry")))
    base.update(loaded)
    return base


def build_engine_components(
    calib: Dict[str, Any],
) -> Tuple[List[VirtualLine], List[PolygonZone], Optional[TrafficRuleEvaluator]]:
    """Construct VirtualLines, PolygonZones, and optional TrafficRuleEvaluator from calibration."""
    lines: List[VirtualLine] = []
    if calib.get("enable_line", True):
        ly = float(calib.get("line_y", 0.55))
        lines.append(VirtualLine("flow_line", "Flow Line", (0.05, ly), (0.95, ly), normalized=True))

    zones: List[PolygonZone] = []
    raw_pts = calib.get("zone_points") or [[0.15, 0.20], [0.85, 0.20], [0.85, 0.85], [0.15, 0.85]]
    zone_pts = tuple((float(p[0]), float(p[1])) for p in raw_pts if len(p) >= 2)
    if calib.get("enable_zone", True) and len(zone_pts) >= 3:
        zones.append(
            PolygonZone(
                zone_id="monitored_zone",
                name="Monitored Zone",
                points=zone_pts,
                normalized=True,
                occupancy_warn_threshold=int(calib.get("warn_threshold", 3)),
                occupancy_high_threshold=int(calib.get("high_threshold", 6)),
                min_confirm_frames=2,
                cooldown_sec=float(calib.get("cooldown_sec", DEFAULT_EVENT_COOLDOWN_SEC)),
            )
        )

    evaluator: Optional[TrafficRuleEvaluator] = None
    if calib.get("enable_traffic", False):
        exp_dir = calib.get("expected_direction", [0.0, 1.0])
        lane = LaneConfig(
            lane_id="lane_1",
            name="Calibrated Lane",
            polygon=zone_pts if len(zone_pts) >= 3 else ((0.1, 0.15), (0.9, 0.15), (0.9, 0.9), (0.1, 0.9)),
            expected_direction=(float(exp_dir[0]), float(exp_dir[1])),
            normalized=True,
            congestion_threshold=int(calib.get("congestion_threshold", DEFAULT_CONGESTION_THRESHOLD)),
        )
        sline_y = float(calib.get("stop_line_y", 0.68))
        stop_lines = (
            [StopLineConfig("stop_1", "Stop Line", (0.10, sline_y), (0.90, sline_y), normalized=True)]
            if calib.get("enable_stop_line", False)
            else []
        )
        sb = calib.get("signal_bbox", [0.80, 0.06, 0.90, 0.20])
        sig_cfg = SignalRegionConfig(
            region_id="sig_1",
            name="Signal ROI",
            bbox=(float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])),
            normalized=True,
            enabled=bool(calib.get("enable_signal", False)),
            validated=bool(calib.get("signal_validated", False)),
        )
        evaluator = TrafficRuleEvaluator(
            lanes=[lane],
            stop_lines=stop_lines,
            signal_region=sig_cfg,
            temporal_confirm_frames=DEFAULT_TEMPORAL_CONFIRM_FRAMES,
            enable_wrong_way=bool(calib.get("enable_wrong_way", True)),
            enable_stop_line=bool(calib.get("enable_stop_line", False)),
            enable_congestion=bool(calib.get("enable_congestion", True)),
        )

    return lines, zones, evaluator


def render_calibration_preview(frame: np.ndarray, calib: Dict[str, Any]) -> np.ndarray:
    """Draw configured zones, lines, and traffic geometry onto a calibration snapshot."""
    lines, zones, evaluator = build_engine_components(calib)
    preview = draw_zones(frame, zones)
    preview = draw_virtual_lines(preview, lines)
    if evaluator is not None:
        preview = evaluator.draw_overlays(preview, TrafficEvaluationResult())
    return preview


@dataclass
class CameraWorkerStatus:
    """Thread-safe snapshot of a background camera worker's live state."""

    camera_id: str
    name: str
    location_label: str
    sanitized_url: str
    running: bool
    health: StreamHealth
    latest_frame: Optional[np.ndarray] = None
    active_tracks: int = 0
    unique_tracks: int = 0
    occupancy: int = 0
    events_emitted: int = 0
    inference_ms: float = 0.0
    pipeline_fps: float = 0.0
    session_id: Optional[str] = None
    recent_events: List[Dict[str, Any]] = field(default_factory=list)


class CameraWorker:
    """Background stream + analytics worker for one registered village camera."""

    def __init__(
        self,
        camera_row: Dict[str, Any],
        raw_source: Union[int, str],
        detector: ObjectDetector,
        inference_lock: threading.Lock,
        repo: NetrixRepository,
        confidence: float = 0.25,
        capture_factory: Optional[Callable[[Union[int, str], float], Any]] = None,
    ) -> None:
        self.camera_id = str(camera_row["camera_id"])
        self.name = str(camera_row["name"])
        self.location_label = str(camera_row.get("location_label", ""))
        self.sanitized_url = str(camera_row.get("sanitized_url", ""))
        self.source_type = str(camera_row.get("source_type", "rtsp"))
        self.calib = parse_calibration_dict(camera_row.get("config_json"))
        self.detector = detector
        self.inference_lock = inference_lock
        self.repo = repo
        self.confidence = float(confidence)

        self.reader = LiveStreamReader(
            source=raw_source,
            capture_factory=capture_factory,
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._session_id: Optional[str] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._active_tracks = 0
        self._unique_tracks = 0
        self._occupancy = 0
        self._events_emitted = 0
        self._inference_ms = 0.0
        self._pipeline_fps = 0.0
        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=25)

    def start(self) -> Tuple[bool, str]:
        if self._thread is not None and self._thread.is_alive():
            return True, f"Camera '{self.name}' is already running."

        if not self.reader.start():
            err = self.reader.get_health().last_error or "Unable to start stream reader."
            return False, err

        self._session_id = f"cam_{self.camera_id}_{uuid.uuid4().hex[:6]}"
        self.repo.create_session(
            session_id=self._session_id,
            source_type=self.source_type,
            source_label=f"{self.name} ({self.sanitized_url})",
            model_name=self.detector.model_name,
            metadata={"camera_id": self.camera_id, "location": self.location_label},
        )
        self.repo.update_camera_status(self.camera_id, "connecting")

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"NetrixCam-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        return True, f"Started '{self.name}'."

    def stop(self, timeout: float = 2.5) -> None:
        self._stop_event.set()
        self.reader.stop(join_timeout=timeout)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._session_id:
            self.repo.finish_session(self._session_id, status="stopped")
        self.repo.update_camera_status(self.camera_id, "stopped")

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def get_status(self) -> CameraWorkerStatus:
        health = self.reader.get_health()
        with self._state_lock:
            return CameraWorkerStatus(
                camera_id=self.camera_id,
                name=self.name,
                location_label=self.location_label,
                sanitized_url=self.sanitized_url,
                running=self.is_running,
                health=health,
                latest_frame=self._latest_frame.copy() if self._latest_frame is not None else None,
                active_tracks=self._active_tracks,
                unique_tracks=self._unique_tracks,
                occupancy=self._occupancy,
                events_emitted=self._events_emitted,
                inference_ms=self._inference_ms,
                pipeline_fps=self._pipeline_fps,
                session_id=self._session_id,
                recent_events=list(self._recent_events),
            )

    def _run_loop(self) -> None:
        lines, zones, evaluator = build_engine_components(self.calib)
        allowed = self.calib.get("allowed_classes") or None
        stride = max(1, int(self.calib.get("frame_stride", DEFAULT_LIVE_FRAME_STRIDE)))
        cooldown = float(calib_val := self.calib.get("cooldown_sec", DEFAULT_EVENT_COOLDOWN_SEC))
        del calib_val

        engine = AnalyticsEngine(
            detector=self.detector,
            session_id=self._session_id,
            camera_id=self.camera_id,
            lines=lines,
            zones=zones,
            cooldown_sec=cooldown,
            save_snapshots=bool(self.calib.get("save_snapshots", True)),
            allowed_classes=allowed,
            confidence=self.confidence,
            traffic_evaluator=evaluator,
        )

        raw_seen = 0
        processed = 0
        start_mono = time.monotonic()
        last_db_status = ""

        try:
            while not self._stop_event.is_set():
                health = self.reader.get_health()
                if health.status != last_db_status:
                    last_db_status = health.status
                    self.repo.update_camera_status(self.camera_id, health.status)

                if health.status in {"offline", "auth_failed"}:
                    break

                frame, _ = self.reader.read_latest()
                if frame is None:
                    self._stop_event.wait(timeout=0.04)
                    continue

                raw_seen += 1
                if (raw_seen - 1) % stride != 0:
                    continue

                ts_sec = time.monotonic() - start_mono
                with self.inference_lock:
                    res = engine.process_frame(
                        frame=frame,
                        frame_index=processed,
                        timestamp_sec=ts_sec,
                        measured_fps=health.measured_fps,
                    )

                if res.error:
                    self._stop_event.wait(timeout=0.05)
                    continue

                processed += 1
                pipeline_fps = processed / max(1e-6, time.monotonic() - start_mono)

                if res.new_events:
                    for ev in res.new_events:
                        ev.metadata["camera_name"] = self.name
                    self.repo.insert_events_batch(res.new_events, camera_name=self.name)

                if processed % 15 == 0 and self._session_id:
                    self.repo.insert_aggregate(
                        session_id=self._session_id,
                        camera_id=self.camera_id,
                        timestamp_bucket=format_duration(ts_sec),
                        object_class="all",
                        detections_count=res.counting.frame_detections,
                        unique_tracks_count=res.counting.unique_track_count,
                        occupancy=res.zones.total_occupancy,
                        measured_fps=pipeline_fps,
                        stream_health=health.status,
                    )

                with self._state_lock:
                    self._latest_frame = res.annotated_frame
                    self._active_tracks = res.counting.active_tracks
                    self._unique_tracks = res.counting.unique_track_count
                    self._occupancy = res.zones.total_occupancy
                    self._events_emitted = len(engine.event_engine.events)
                    self._inference_ms = res.inference_time_ms
                    self._pipeline_fps = round(pipeline_fps, 2)
                    for ev in res.new_events:
                        self._recent_events.appendleft(
                            {
                                "timestamp": ev.timestamp,
                                "camera": self.name,
                                "type": ev.event_type,
                                "class": ev.object_class,
                                "track_id": ev.track_id,
                                "candidate": ev.is_candidate,
                                "description": ev.description,
                            }
                        )
        except Exception as exc:
            logger.error("CameraWorker '%s' crashed: %s", self.camera_id, exc)
        finally:
            final_health = self.reader.get_health().status
            self.repo.update_camera_status(self.camera_id, final_health)


class MultiCameraManager:
    """Coordinates concurrent background workers for registered village cameras."""

    def __init__(
        self,
        repo: NetrixRepository,
        vault: CredentialVault,
        detector: ObjectDetector,
        max_concurrent: int = MAX_CONCURRENT_CAMERAS,
        capture_factory: Optional[Callable[[Union[int, str], float], Any]] = None,
    ) -> None:
        self.repo = repo
        self.vault = vault
        self.detector = detector
        self.max_concurrent = max(1, int(max_concurrent))
        self.capture_factory = capture_factory
        self._workers: Dict[str, CameraWorker] = {}
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for w in self._workers.values() if w.is_running)

    def start_camera(self, camera_id: str, confidence: float = 0.25) -> Tuple[bool, str]:
        cam = self.repo.get_camera_source(camera_id)
        if cam is None:
            return False, f"Camera '{camera_id}' not found."

        raw_secret = self.vault.load_secret(camera_id)
        if raw_secret is None:
            # Allow webcam:0 or non-credential sanitized fallback if local index stored
            sanitized = str(cam.get("sanitized_url", ""))
            if sanitized.startswith("webcam:"):
                raw_secret = sanitized.split(":", 1)[1]
            else:
                return False, f"Missing encrypted stream credential for '{cam['name']}'. Please re-save the source."

        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None and existing.is_running:
                return True, f"Camera '{cam['name']}' is already running."

            running_now = sum(1 for w in self._workers.values() if w.is_running)
            if running_now >= self.max_concurrent:
                return False, f"Capacity limit reached ({self.max_concurrent} concurrent cameras active)."

            worker = CameraWorker(
                camera_row=cam,
                raw_source=raw_secret,
                detector=self.detector,
                inference_lock=self._inference_lock,
                repo=self.repo,
                confidence=confidence,
                capture_factory=self.capture_factory,
            )
            self._workers[camera_id] = worker

        return worker.start()

    def stop_camera(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker is not None:
            worker.stop()

    def start_all(self, confidence: float = 0.25) -> List[Tuple[str, bool, str]]:
        cams = self.repo.list_camera_sources(only_enabled=True)
        results: List[Tuple[str, bool, str]] = []
        for cam in cams:
            ok, msg = self.start_camera(cam["camera_id"], confidence=confidence)
            results.append((cam["name"], ok, msg))
        return results

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for w in workers:
            w.stop()

    def get_all_statuses(self) -> Dict[str, CameraWorkerStatus]:
        with self._lock:
            items = list(self._workers.items())
        return {cid: w.get_status() for cid, w in items}
