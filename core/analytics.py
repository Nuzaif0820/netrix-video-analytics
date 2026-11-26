"""Unified analytics pipeline combining tracking, counting, zones, events, and time-series metrics."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import uuid

import numpy as np

from core.counter import CountingSnapshot, ObjectCounter, VirtualLine, draw_virtual_lines
from core.detector import ObjectDetector
from core.event_engine import AnalyticsEvent, EventEngine
from core.tracker import ObjectTracker, Track, draw_tracks
from core.zone_manager import PolygonZone, ZoneManager, ZoneStateSnapshot, draw_zones


@dataclass
class TimeSeriesPoint:
    """Single time-series observation for dashboard charts."""

    frame_index: int
    timestamp_sec: float
    frame_detections: int
    active_tracks: int
    unique_tracks: int
    occupancy: int
    measured_fps: float
    inference_time_ms: float


@dataclass
class FrameAnalyticsResult:
    """Complete per-frame output across tracking, counting, zones, and events."""

    frame_index: int
    timestamp_sec: float
    annotated_frame: np.ndarray
    tracks: List[Track] = field(default_factory=list)
    counting: CountingSnapshot = field(default_factory=CountingSnapshot)
    zones: ZoneStateSnapshot = field(default_factory=ZoneStateSnapshot)
    new_events: List[AnalyticsEvent] = field(default_factory=list)
    inference_time_ms: float = 0.0
    measured_fps: float = 0.0
    error: Optional[str] = None


class AnalyticsEngine:
    """Orchestrates Detection -> ByteTrack -> Counting -> Zones -> EventEngine -> Metrics."""

    def __init__(
        self,
        detector: ObjectDetector,
        session_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        lines: Optional[Sequence[VirtualLine]] = None,
        zones: Optional[Sequence[PolygonZone]] = None,
        cooldown_sec: float = 5.0,
        save_snapshots: bool = False,
        allowed_classes: Optional[Sequence[str]] = None,
        confidence: Optional[float] = None,
        traffic_evaluator: Optional[Any] = None,
    ) -> None:
        self.detector = detector
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.camera_id = camera_id
        self.allowed_classes = allowed_classes
        self.confidence = confidence
        self.traffic_evaluator = traffic_evaluator

        self.tracker = ObjectTracker()
        self.counter = ObjectCounter(lines=lines)
        self.zone_manager = ZoneManager(zones=zones)
        self.event_engine = EventEngine(
            session_id=self.session_id,
            camera_id=camera_id,
            cooldown_sec=cooldown_sec,
            save_snapshots=save_snapshots,
        )
        self.history: List[TimeSeriesPoint] = []
        self._last_occupancy_alert_level: Dict[str, str] = {}

    def reset(self, new_session_id: Optional[str] = None) -> None:
        if new_session_id:
            self.session_id = new_session_id
        else:
            self.session_id = f"sess_{uuid.uuid4().hex[:10]}"
        self.tracker.reset()
        self.counter.reset()
        self.zone_manager.reset()
        self.event_engine.reset(session_id=self.session_id)
        if self.traffic_evaluator is not None and hasattr(self.traffic_evaluator, "reset"):
            self.traffic_evaluator.reset()
        self.history.clear()
        self._last_occupancy_alert_level.clear()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        measured_fps: float = 0.0,
        draw_trails: bool = True,
    ) -> FrameAnalyticsResult:
        """Run the full analytics stack on a single frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return FrameAnalyticsResult(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                annotated_frame=np.zeros((1, 1, 3), dtype=np.uint8),
                error="Empty or invalid frame.",
            )

        height, width = frame.shape[:2]
        trk_res = self.tracker.track_frame(
            frame,
            detector=self.detector,
            confidence=self.confidence,
            allowed_classes=self.allowed_classes,
        )
        if trk_res.error:
            return FrameAnalyticsResult(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                annotated_frame=frame.copy(),
                inference_time_ms=trk_res.inference_time_ms,
                measured_fps=measured_fps,
                error=trk_res.error,
            )

        counting = self.counter.update(
            trk_res.tracks,
            frame_width=width,
            frame_height=height,
            frame_detections=len(trk_res.tracks),
        )
        zones = self.zone_manager.update(
            trk_res.tracks,
            frame_width=width,
            frame_height=height,
            timestamp_sec=timestamp_sec,
        )

        # Compose annotated frame: zones -> lines -> tracks -> traffic overlays
        annotated = draw_zones(frame, self.zone_manager.zones, zones.zone_occupancy, zones.zone_levels)
        annotated = draw_virtual_lines(annotated, self.counter.lines, counting.line_counts)
        annotated = draw_tracks(annotated, trk_res.tracks, draw_trails=draw_trails)

        new_events: List[AnalyticsEvent] = []

        for cross in counting.new_crossings:
            evt = self.event_engine.emit(
                event_type="line_crossing",
                object_class=cross.class_name,
                description=f"Track #{cross.track_id} ({cross.class_name}) crossed '{cross.line_name}' ({cross.direction})",
                confidence=cross.confidence,
                track_id=cross.track_id,
                dedup_key=f"{cross.line_id}:{cross.direction}",
                event_time_sec=timestamp_sec,
                frame=annotated,
                metadata={"line_id": cross.line_id, "direction": cross.direction},
            )
            if evt is not None:
                new_events.append(evt)

        for trans in zones.transitions:
            action = "entered" if trans.event_type == "zone_enter" else "exited"
            evt = self.event_engine.emit(
                event_type=trans.event_type,
                object_class=trans.class_name,
                description=f"Track #{trans.track_id} ({trans.class_name}) {action} '{trans.zone_name}' (occ={trans.occupancy_after})",
                confidence=trans.confidence,
                track_id=trans.track_id,
                dedup_key=trans.zone_id,
                event_time_sec=timestamp_sec,
                frame=annotated,
                metadata={"zone_id": trans.zone_id, "occupancy": trans.occupancy_after},
            )
            if evt is not None:
                new_events.append(evt)

        for zid, level in zones.zone_levels.items():
            prev_level = self._last_occupancy_alert_level.get(zid, "normal")
            self._last_occupancy_alert_level[zid] = level
            if level in {"warning", "high"} and level != prev_level:
                occ_val = zones.zone_occupancy.get(zid, 0)
                evt = self.event_engine.emit(
                    event_type="occupancy_threshold",
                    object_class="zone",
                    description=f"Zone '{zid}' reached {level} occupancy ({occ_val})",
                    confidence=1.0,
                    dedup_key=f"{zid}:{level}",
                    event_time_sec=timestamp_sec,
                    frame=annotated,
                    metadata={"zone_id": zid, "level": level, "occupancy": occ_val},
                )
                if evt is not None:
                    new_events.append(evt)

        # Optional experimental traffic rule evaluator (M7)
        if self.traffic_evaluator is not None:
            traffic_res = self.traffic_evaluator.evaluate(
                tracks=trk_res.tracks,
                frame=frame,
                frame_width=width,
                frame_height=height,
                timestamp_sec=timestamp_sec,
            )
            if hasattr(self.traffic_evaluator, "draw_overlays"):
                annotated = self.traffic_evaluator.draw_overlays(annotated, traffic_res)
            for cand in getattr(traffic_res, "candidates", []):
                evt = self.event_engine.emit(
                    event_type=cand.event_type,
                    object_class=cand.object_class,
                    description=cand.description,
                    confidence=cand.confidence,
                    track_id=cand.track_id,
                    dedup_key=cand.dedup_key,
                    event_time_sec=timestamp_sec,
                    frame=annotated,
                    is_candidate=True,
                    metadata=cand.metadata,
                )
                if evt is not None:
                    new_events.append(evt)

        self.history.append(
            TimeSeriesPoint(
                frame_index=frame_index,
                timestamp_sec=round(timestamp_sec, 3),
                frame_detections=counting.frame_detections,
                active_tracks=counting.active_tracks,
                unique_tracks=counting.unique_track_count,
                occupancy=zones.total_occupancy,
                measured_fps=round(measured_fps, 2),
                inference_time_ms=trk_res.inference_time_ms,
            )
        )

        return FrameAnalyticsResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            annotated_frame=annotated,
            tracks=trk_res.tracks,
            counting=counting,
            zones=zones,
            new_events=new_events,
            inference_time_ms=trk_res.inference_time_ms,
            measured_fps=measured_fps,
        )
