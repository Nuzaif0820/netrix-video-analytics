"""ByteTrack integration and track lifecycle/trajectory management."""

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import time
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import DEFAULT_TRACK_BUFFER, DEFAULT_TRAJECTORY_LENGTH
from core.detector import Detection, ObjectDetector, _to_list
from utils.helpers import color_for_label

logger = logging.getLogger("netrix.tracker")


@dataclass
class Track:
    """Tracked object state in a frame. IDs are short-term tracking labels, not identities."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    age_frames: int = 1
    lost_frames: int = 0

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])

    def reference_point(self, mode: str = "bottom_center") -> Tuple[float, float]:
        if mode == "center":
            return self.center
        return self.bottom_center

    @property
    def previous_point(self) -> Optional[Tuple[float, float]]:
        if len(self.trajectory) >= 2:
            return self.trajectory[-2]
        return None

    @property
    def current_point(self) -> Tuple[float, float]:
        if self.trajectory:
            return self.trajectory[-1]
        return self.bottom_center


@dataclass
class TrackingResult:
    """Output of a single tracking step."""

    tracks: List[Track] = field(default_factory=list)
    new_track_ids: List[int] = field(default_factory=list)
    lost_track_ids: List[int] = field(default_factory=list)
    inference_time_ms: float = 0.0
    error: Optional[str] = None


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    bbox: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    trajectory: Deque[Tuple[float, float]]
    age_frames: int = 1
    lost_frames: int = 0


class ObjectTracker:
    """Manages ByteTrack association via Ultralytics and maintains track trajectories."""

    def __init__(
        self,
        tracker_config: str = "bytetrack.yaml",
        trajectory_length: int = DEFAULT_TRAJECTORY_LENGTH,
        track_buffer: int = DEFAULT_TRACK_BUFFER,
        reference_mode: str = "bottom_center",
        iou_match_threshold: float = 0.25,
    ) -> None:
        self.tracker_config = tracker_config
        self.trajectory_length = max(2, int(trajectory_length))
        self.track_buffer = max(1, int(track_buffer))
        self.reference_mode = reference_mode
        self.iou_match_threshold = iou_match_threshold
        self._states: Dict[int, _TrackState] = {}
        self._next_local_id = 1
        self._seen_ids: set[int] = set()

    def reset(self) -> None:
        """Clear all active and historical track state."""
        self._states.clear()
        self._next_local_id = 1
        self._seen_ids.clear()

    def _point_for_bbox(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        if self.reference_mode == "center":
            return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        return ((bbox[0] + bbox[2]) / 2.0, bbox[3])

    def _apply_assigned_observations(
        self,
        observations: Sequence[Tuple[int, Tuple[float, float, float, float], int, str, float]],
        inference_time_ms: float = 0.0,
    ) -> TrackingResult:
        """Update internal track table given (track_id, bbox, class_id, class_name, conf)."""
        active_ids: set[int] = set()
        new_ids: List[int] = []
        active_tracks: List[Track] = []

        for tid, bbox, cls_id, cls_name, conf in observations:
            active_ids.add(tid)
            pt = self._point_for_bbox(bbox)
            if tid in self._states:
                st = self._states[tid]
                st.bbox = bbox
                st.class_id = cls_id
                st.class_name = cls_name
                st.confidence = conf
                st.age_frames += 1
                st.lost_frames = 0
                st.trajectory.append(pt)
            else:
                traj: Deque[Tuple[float, float]] = deque(maxlen=self.trajectory_length)
                traj.append(pt)
                st = _TrackState(
                    track_id=tid,
                    bbox=bbox,
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    trajectory=traj,
                    age_frames=1,
                    lost_frames=0,
                )
                self._states[tid] = st
                if tid not in self._seen_ids:
                    new_ids.append(tid)
                    self._seen_ids.add(tid)

            active_tracks.append(
                Track(
                    track_id=st.track_id,
                    bbox=st.bbox,
                    class_id=st.class_id,
                    class_name=st.class_name,
                    confidence=st.confidence,
                    trajectory=list(st.trajectory),
                    age_frames=st.age_frames,
                    lost_frames=st.lost_frames,
                )
            )

        lost_ids: List[int] = []
        to_delete: List[int] = []
        for tid, st in self._states.items():
            if tid not in active_ids:
                st.lost_frames += 1
                if st.lost_frames >= self.track_buffer:
                    lost_ids.append(tid)
                    to_delete.append(tid)
        for tid in to_delete:
            del self._states[tid]

        return TrackingResult(
            tracks=active_tracks,
            new_track_ids=new_ids,
            lost_track_ids=lost_ids,
            inference_time_ms=round(inference_time_ms, 2),
        )

    def _parse_tracked_result(
        self,
        raw_result: Any,
        frame_width: int,
        frame_height: int,
        min_confidence: float,
        allowed_classes: Optional[Iterable[str]],
    ) -> List[Tuple[int, Tuple[float, float, float, float], int, str, float]]:
        if raw_result is None:
            return []
        boxes = getattr(raw_result, "boxes", None)
        if boxes is None:
            return []
        if hasattr(boxes, "__len__") and len(boxes) == 0:
            return []

        ids_attr = getattr(boxes, "id", None)
        if ids_attr is None:
            return []

        names_map = getattr(raw_result, "names", {}) or {}
        allowed_set = {c.strip().lower() for c in allowed_classes if c and c.strip()} if allowed_classes else None

        try:
            xyxy_list = _to_list(boxes.xyxy)
            conf_list = _to_list(boxes.conf)
            cls_list = _to_list(boxes.cls)
            id_list = _to_list(ids_attr)
        except Exception as exc:
            logger.warning("Failed to parse ByteTrack boxes: %s", exc)
            return []

        observations: List[Tuple[int, Tuple[float, float, float, float], int, str, float]] = []
        for coords, conf, cls_val, tid_val in zip(xyxy_list, conf_list, cls_list, id_list):
            if len(coords) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
                conf_f = float(conf)
                cls_i = int(cls_val)
                tid_i = int(tid_val)
            except (TypeError, ValueError):
                continue

            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf_f)):
                continue
            if frame_width > 0 and frame_height > 0:
                x1 = max(0.0, min(x1, float(frame_width)))
                x2 = max(0.0, min(x2, float(frame_width)))
                y1 = max(0.0, min(y1, float(frame_height)))
                y2 = max(0.0, min(y2, float(frame_height)))
            if x2 <= x1 or y2 <= y1 or conf_f < min_confidence:
                continue

            class_name = str(names_map.get(cls_i, f"class_{cls_i}"))
            if allowed_set is not None and class_name.lower() not in allowed_set:
                continue

            observations.append((tid_i, (x1, y1, x2, y2), cls_i, class_name, round(conf_f, 4)))
        return observations

    def update_from_detections(
        self,
        detections: Sequence[Detection],
        inference_time_ms: float = 0.0,
    ) -> TrackingResult:
        """Associate pre-computed detections using greedy IoU matching (test & fallback mode)."""
        unmatched_tracks = set(self._states.keys())
        observations: List[Tuple[int, Tuple[float, float, float, float], int, str, float]] = []

        # Greedy best-IoU association per detection of matching class
        for det in detections:
            if not det.is_valid():
                continue
            best_tid: Optional[int] = None
            best_iou = self.iou_match_threshold
            for tid in unmatched_tracks:
                st = self._states[tid]
                if st.class_name != det.class_name:
                    continue
                score = compute_iou(st.bbox, det.bbox)
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is not None:
                unmatched_tracks.remove(best_tid)
                tid = best_tid
            else:
                tid = self._next_local_id
                self._next_local_id += 1

            observations.append((tid, det.bbox, det.class_id, det.class_name, det.confidence))

        return self._apply_assigned_observations(observations, inference_time_ms=inference_time_ms)

    def track_frame(
        self,
        frame: Optional[np.ndarray],
        detector: ObjectDetector,
        confidence: Optional[float] = None,
        allowed_classes: Optional[Sequence[str]] = None,
    ) -> TrackingResult:
        """Run detection + ByteTrack tracking on a frame via Ultralytics, with IoU fallback."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return TrackingResult(error="Empty or invalid frame for tracking.")

        height, width = frame.shape[:2]
        if not detector.load_model():
            return TrackingResult(error=detector.load_error or "Detector model failed to load.")

        raw_model = detector.raw_model
        conf_thresh = detector.confidence if confidence is None else float(confidence)

        if hasattr(raw_model, "track"):
            start = time.perf_counter()
            try:
                results = raw_model.track(
                    source=frame,
                    persist=True,
                    tracker=self.tracker_config,
                    conf=conf_thresh,
                    iou=detector.iou,
                    imgsz=detector.imgsz,
                    device=detector.resolved_device,
                    verbose=False,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                raw_result = results[0] if isinstance(results, (list, tuple)) and results else results
                obs = self._parse_tracked_result(
                    raw_result,
                    frame_width=width,
                    frame_height=height,
                    min_confidence=conf_thresh,
                    allowed_classes=allowed_classes,
                )
                # If ByteTrack returned boxes without IDs (rare on first frame), fallback cleanly
                if not obs and getattr(getattr(raw_result, "boxes", None), "id", None) is None:
                    det_res = detector.detect(frame, confidence=conf_thresh, allowed_classes=allowed_classes)
                    if det_res.error:
                        return TrackingResult(error=det_res.error, inference_time_ms=det_res.inference_time_ms)
                    return self.update_from_detections(det_res.detections, inference_time_ms=elapsed_ms)
                return self._apply_assigned_observations(obs, inference_time_ms=elapsed_ms)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                logger.warning("Native ByteTrack call failed (%s); falling back to IoU tracker.", exc)

        det_res = detector.detect(frame, confidence=conf_thresh, allowed_classes=allowed_classes)
        if det_res.error:
            return TrackingResult(error=det_res.error, inference_time_ms=det_res.inference_time_ms)
        return self.update_from_detections(det_res.detections, inference_time_ms=det_res.inference_time_ms)


def draw_tracks(
    frame: np.ndarray,
    tracks: Sequence[Track],
    draw_trails: bool = True,
) -> np.ndarray:
    """Return a copy of frame annotated with tracked IDs, boxes, confidence, and trajectories."""
    annotated = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox)
        color = color_for_label(f"{trk.class_name}-{trk.track_id}")
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if draw_trails and len(trk.trajectory) >= 2:
            pts = np.array([(int(round(px)), int(round(py))) for px, py in trk.trajectory], dtype=np.int32)
            cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2)

        label = f"#{trk.track_id} {trk.class_name} {trk.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, top + th + baseline + 6), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )
    return annotated
