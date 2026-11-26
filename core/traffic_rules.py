"""Experimental traffic-camera analytics and candidate violation rules.

IMPORTANT DISCLAIMER:
    All traffic events emitted by this module (wrong-way, stop-line crossing,
    red-light crossing, congestion) are experimental candidate alerts for human
    review only—not legal determinations, evidence, or automated enforcement.
    Camera geometry must be calibrated per view and validated on permitted footage.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_CONGESTION_THRESHOLD,
    DEFAULT_TEMPORAL_CONFIRM_FRAMES,
    DEFAULT_WRONG_WAY_ALIGNMENT_THRESHOLD,
    DEFAULT_WRONG_WAY_MIN_DISPLACEMENT,
    VEHICLE_CLASSES,
)
from core.geometry import (
    Point,
    displacement_vector,
    point_in_polygon,
    resolve_points,
    segment_crosses_line,
    vector_alignment,
)
from core.tracker import Track


@dataclass(frozen=True)
class LaneConfig:
    """Calibrated lane polygon with expected traffic flow vector."""

    lane_id: str
    name: str
    polygon: Tuple[Point, ...]
    expected_direction: Point  # e.g. (0.0, 1.0) for downward flow
    normalized: bool = True
    allowed_classes: Tuple[str, ...] = tuple(sorted(VEHICLE_CLASSES))
    congestion_threshold: int = DEFAULT_CONGESTION_THRESHOLD


@dataclass(frozen=True)
class StopLineConfig:
    """Calibrated virtual stop-line in image coordinates."""

    line_id: str
    name: str
    start: Point
    end: Point
    normalized: bool = True
    violation_direction: Optional[str] = None  # "positive" | "negative" | None (any)
    allowed_classes: Tuple[str, ...] = tuple(sorted(VEHICLE_CLASSES))


@dataclass(frozen=True)
class SignalRegionConfig:
    """Optional calibrated signal-light region. Red-light rules only run if validated=True."""

    region_id: str
    name: str
    bbox: Tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) or pixel
    normalized: bool = True
    enabled: bool = False
    validated: bool = False


@dataclass(frozen=True)
class TrafficCandidateEvent:
    """Experimental candidate traffic event for human review."""

    event_type: str
    object_class: str
    track_id: Optional[int]
    confidence: float
    description: str
    dedup_key: str
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class TrafficEvaluationResult:
    """Per-frame traffic analytics state and candidate events."""

    vehicle_counts_by_class: Dict[str, int] = field(default_factory=dict)
    lane_occupancy: Dict[str, int] = field(default_factory=dict)
    congested_lanes: List[str] = field(default_factory=list)
    signal_state: str = "disabled"  # disabled | unvalidated | red | amber | green | uncertain
    candidates: List[TrafficCandidateEvent] = field(default_factory=list)


def estimate_signal_state(frame: Optional[np.ndarray], signal_cfg: Optional[SignalRegionConfig]) -> str:
    """Estimate traffic signal color state ('red', 'amber', 'green', 'uncertain') from a calibrated ROI."""
    if signal_cfg is None or not signal_cfg.enabled:
        return "disabled"
    if not signal_cfg.validated:
        return "unvalidated"
    if frame is None or frame.size == 0:
        return "uncertain"

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = signal_cfg.bbox
    if signal_cfg.normalized:
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h

    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(0, min(w, int(round(x2))))
    iy2 = max(0, min(h, int(round(y2))))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        return "uncertain"

    roi = frame[iy1:iy2, ix1:ix2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_px = float(roi.shape[0] * roi.shape[1])

    # Require reasonable saturation & brightness so dark/washed regions return 'uncertain'
    red_mask1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    red_ratio = float(np.count_nonzero(cv2.bitwise_or(red_mask1, red_mask2))) / total_px

    amber_mask = cv2.inRange(hsv, np.array([15, 110, 110]), np.array([32, 255, 255]))
    amber_ratio = float(np.count_nonzero(amber_mask)) / total_px

    green_mask = cv2.inRange(hsv, np.array([40, 90, 90]), np.array([90, 255, 255]))
    green_ratio = float(np.count_nonzero(green_mask)) / total_px

    scores = {"red": red_ratio, "amber": amber_ratio, "green": green_ratio}
    best_state = max(scores, key=scores.get)
    best_val = scores[best_state]
    second_val = sorted(scores.values(), reverse=True)[1]

    # Must exceed minimum coverage and clearly beat runner-up to avoid false triggers
    if best_val < 0.08 or (best_val - second_val) < 0.04:
        return "uncertain"
    return best_state


class TrafficRuleEvaluator:
    """Evaluates experimental lane, wrong-way, stop-line, red-light, and congestion rules."""

    def __init__(
        self,
        lanes: Optional[Sequence[LaneConfig]] = None,
        stop_lines: Optional[Sequence[StopLineConfig]] = None,
        signal_region: Optional[SignalRegionConfig] = None,
        temporal_confirm_frames: int = DEFAULT_TEMPORAL_CONFIRM_FRAMES,
        min_displacement_norm: float = DEFAULT_WRONG_WAY_MIN_DISPLACEMENT,
        alignment_threshold: float = DEFAULT_WRONG_WAY_ALIGNMENT_THRESHOLD,
        enable_wrong_way: bool = True,
        enable_stop_line: bool = True,
        enable_congestion: bool = True,
    ) -> None:
        self.lanes = list(lanes or [])
        self.stop_lines = list(stop_lines or [])
        self.signal_region = signal_region
        self.temporal_confirm_frames = max(1, int(temporal_confirm_frames))
        self.min_displacement_norm = float(min_displacement_norm)
        self.alignment_threshold = float(alignment_threshold)
        self.enable_wrong_way = enable_wrong_way
        self.enable_stop_line = enable_stop_line
        self.enable_congestion = enable_congestion

        self._wrong_way_streaks: Dict[Tuple[str, int], int] = defaultdict(int)
        self._emitted_wrong_way: set[Tuple[str, int]] = set()
        self._emitted_stop_line: set[Tuple[str, int]] = set()
        self._congestion_streaks: Dict[str, int] = defaultdict(int)
        self._emitted_congestion: set[str] = set()

    def reset(self) -> None:
        self._wrong_way_streaks.clear()
        self._emitted_wrong_way.clear()
        self._emitted_stop_line.clear()
        self._congestion_streaks.clear()
        self._emitted_congestion.clear()

    def evaluate(
        self,
        tracks: Sequence[Track],
        frame: Optional[np.ndarray],
        frame_width: int,
        frame_height: int,
        timestamp_sec: float,
    ) -> TrafficEvaluationResult:
        """Evaluate traffic rules across active vehicle tracks."""
        del timestamp_sec
        vehicle_counts: Dict[str, int] = defaultdict(int)
        for trk in tracks:
            if trk.class_name.lower() in VEHICLE_CLASSES:
                vehicle_counts[trk.class_name.lower()] += 1

        signal_state = estimate_signal_state(frame, self.signal_region)
        candidates: List[TrafficCandidateEvent] = []
        lane_occupancy: Dict[str, int] = {}
        congested_lanes: List[str] = []

        diag_px = max(1.0, math.hypot(float(frame_width), float(frame_height)))
        min_disp_px = self.min_displacement_norm * diag_px

        # 1. Lane occupancy, congestion proxy, and wrong-way candidate detection
        for lane in self.lanes:
            poly_px = resolve_points(lane.polygon, frame_width, frame_height, normalized=lane.normalized)
            allowed = {c.lower() for c in lane.allowed_classes}
            in_lane_tracks: List[Track] = []
            active_keys_in_lane: set[Tuple[str, int]] = set()

            for trk in tracks:
                if trk.class_name.lower() not in allowed:
                    continue
                pt = trk.bottom_center
                if point_in_polygon(pt, poly_px, include_boundary=True):
                    in_lane_tracks.append(trk)
                    active_keys_in_lane.add((lane.lane_id, trk.track_id))

                    if self.enable_wrong_way:
                        disp = displacement_vector(trk.trajectory)
                        if disp is not None and math.hypot(disp[0], disp[1]) >= min_disp_px:
                            align = vector_alignment(disp, lane.expected_direction)
                            key = (lane.lane_id, trk.track_id)
                            if align <= self.alignment_threshold:
                                self._wrong_way_streaks[key] += 1
                                if (
                                    self._wrong_way_streaks[key] >= self.temporal_confirm_frames
                                    and key not in self._emitted_wrong_way
                                ):
                                    self._emitted_wrong_way.add(key)
                                    candidates.append(
                                        TrafficCandidateEvent(
                                            event_type="wrong_way_candidate",
                                            object_class=trk.class_name,
                                            track_id=trk.track_id,
                                            confidence=trk.confidence,
                                            description=(
                                                f"[Candidate] Track #{trk.track_id} ({trk.class_name}) "
                                                f"moving opposite to lane '{lane.name}' (align={align:.2f})"
                                            ),
                                            dedup_key=f"wrong_way:{lane.lane_id}",
                                            metadata={"lane_id": lane.lane_id, "alignment": round(align, 3)},
                                        )
                                    )
                            else:
                                self._wrong_way_streaks[key] = 0

            # Reset wrong-way streaks for tracks no longer in this lane
            for k in list(self._wrong_way_streaks.keys()):
                if k[0] == lane.lane_id and k not in active_keys_in_lane:
                    self._wrong_way_streaks[k] = 0

            occ = len(in_lane_tracks)
            lane_occupancy[lane.lane_id] = occ

            if self.enable_congestion:
                if occ >= lane.congestion_threshold:
                    self._congestion_streaks[lane.lane_id] += 1
                    congested_lanes.append(lane.lane_id)
                    if (
                        self._congestion_streaks[lane.lane_id] >= self.temporal_confirm_frames
                        and lane.lane_id not in self._emitted_congestion
                    ):
                        self._emitted_congestion.add(lane.lane_id)
                        candidates.append(
                            TrafficCandidateEvent(
                                event_type="congestion_candidate",
                                object_class="traffic",
                                track_id=None,
                                confidence=1.0,
                                description=(
                                    f"[Candidate] Congestion proxy in '{lane.name}': "
                                    f"{occ} vehicles >= threshold {lane.congestion_threshold}"
                                ),
                                dedup_key=f"congestion:{lane.lane_id}",
                                metadata={"lane_id": lane.lane_id, "vehicle_count": occ},
                            )
                        )
                else:
                    self._congestion_streaks[lane.lane_id] = 0
                    self._emitted_congestion.discard(lane.lane_id)

        # 2. Stop-line crossing & gated red-light crossing candidates
        if self.enable_stop_line:
            for sline in self.stop_lines:
                p1, p2 = resolve_points([sline.start, sline.end], frame_width, frame_height, normalized=sline.normalized)
                allowed = {c.lower() for c in sline.allowed_classes}
                for trk in tracks:
                    if trk.class_name.lower() not in allowed:
                        continue
                    prev_pt = trk.previous_point
                    curr_pt = trk.bottom_center
                    if prev_pt is None:
                        continue
                    crossing = segment_crosses_line(prev_pt, curr_pt, p1, p2)
                    if crossing is None:
                        continue
                    if sline.violation_direction and crossing != sline.violation_direction:
                        continue

                    s_key = (sline.line_id, trk.track_id)
                    if s_key in self._emitted_stop_line:
                        continue
                    self._emitted_stop_line.add(s_key)

                    # Only emit red-light candidate if signal region is calibrated, validated, AND clearly 'red'
                    if signal_state == "red":
                        candidates.append(
                            TrafficCandidateEvent(
                                event_type="red_light_candidate",
                                object_class=trk.class_name,
                                track_id=trk.track_id,
                                confidence=trk.confidence,
                                description=(
                                    f"[Candidate] Track #{trk.track_id} ({trk.class_name}) "
                                    f"crossed stop-line '{sline.name}' during RED signal estimate"
                                ),
                                dedup_key=f"red_light:{sline.line_id}",
                                metadata={"stop_line_id": sline.line_id, "signal_state": signal_state},
                            )
                        )
                    else:
                        candidates.append(
                            TrafficCandidateEvent(
                                event_type="stop_line_candidate",
                                object_class=trk.class_name,
                                track_id=trk.track_id,
                                confidence=trk.confidence,
                                description=(
                                    f"[Candidate] Track #{trk.track_id} ({trk.class_name}) "
                                    f"crossed stop-line '{sline.name}' (signal={signal_state})"
                                ),
                                dedup_key=f"stop_line:{sline.line_id}",
                                metadata={"stop_line_id": sline.line_id, "signal_state": signal_state},
                            )
                        )

        return TrafficEvaluationResult(
            vehicle_counts_by_class=dict(vehicle_counts),
            lane_occupancy=lane_occupancy,
            congested_lanes=congested_lanes,
            signal_state=signal_state,
            candidates=candidates,
        )

    def draw_overlays(self, frame: np.ndarray, result: TrafficEvaluationResult) -> np.ndarray:
        """Draw calibrated lane polygons, direction arrows, stop-lines, and optional signal ROI."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        for lane in self.lanes:
            pts_px = resolve_points(lane.polygon, w, h, normalized=lane.normalized)
            if len(pts_px) >= 3:
                poly_np = np.array([(int(round(x)), int(round(y))) for x, y in pts_px], dtype=np.int32)
                is_cong = lane.lane_id in result.congested_lanes
                color = (68, 68, 239) if is_cong else (212, 182, 6)
                cv2.polylines(annotated, [poly_np], True, color, 2)

                # Draw expected flow direction arrow at centroid
                cx = int(sum(p[0] for p in pts_px) / len(pts_px))
                cy = int(sum(p[1] for p in pts_px) / len(pts_px))
                dx, dy = lane.expected_direction
                mag = max(1e-6, math.hypot(dx, dy))
                tip = (int(cx + (dx / mag) * 35), int(cy + (dy / mag) * 35))
                cv2.arrowedLine(annotated, (cx, cy), tip, color, 2, tipLength=0.35)

                occ = result.lane_occupancy.get(lane.lane_id, 0)
                cv2.putText(
                    annotated,
                    f"{lane.name}: {occ} veh",
                    (int(poly_np[0][0]) + 5, max(22, int(poly_np[0][1]) + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        for sline in self.stop_lines:
            p1, p2 = resolve_points([sline.start, sline.end], w, h, normalized=sline.normalized)
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            cv2.line(annotated, pt1, pt2, (0, 120, 255), 3, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"STOP: {sline.name}",
                (pt1[0] + 4, max(20, pt1[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

        if self.signal_region is not None and self.signal_region.enabled:
            x1, y1, x2, y2 = self.signal_region.bbox
            if self.signal_region.normalized:
                x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
            cv2.rectangle(
                annotated,
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                (255, 255, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"Signal: {result.signal_state}",
                (int(round(x1)), max(18, int(round(y1)) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated
