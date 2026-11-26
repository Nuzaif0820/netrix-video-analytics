"""Unique-track counting and direction-aware virtual line-crossing analytics."""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.geometry import Point, resolve_points, segment_crosses_line
from core.tracker import Track


@dataclass(frozen=True)
class VirtualLine:
    """Configured virtual line for directional crossing counts."""

    line_id: str
    name: str
    start: Point
    end: Point
    normalized: bool = True
    allowed_classes: Tuple[str, ...] = ()
    positive_label: str = "in"
    negative_label: str = "out"


@dataclass(frozen=True)
class LineCrossingEvent:
    """Represents a single deduplicated virtual line crossing by a track."""

    line_id: str
    line_name: str
    track_id: int
    class_name: str
    direction: str
    confidence: float
    point: Point


@dataclass
class CountingSnapshot:
    """Frame-level and cumulative counting snapshot."""

    frame_detections: int = 0
    active_tracks: int = 0
    unique_track_count: int = 0
    unique_counts_by_class: Dict[str, int] = field(default_factory=dict)
    line_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    new_crossings: List[LineCrossingEvent] = field(default_factory=list)


class ObjectCounter:
    """Tracks unique object counts (never per-frame inflated) and virtual line crossings."""

    def __init__(
        self,
        lines: Optional[Sequence[VirtualLine]] = None,
        reference_mode: str = "bottom_center",
        deduplicate_per_line: bool = True,
    ) -> None:
        self.lines: List[VirtualLine] = list(lines or [])
        self.reference_mode = reference_mode
        self.deduplicate_per_line = deduplicate_per_line

        self._seen_tracks: Dict[int, str] = {}
        self._unique_by_class: Dict[str, int] = defaultdict(int)
        self._crossed_pairs: Dict[str, set[Tuple[int, str]]] = defaultdict(set)
        self._crossed_any_direction: Dict[str, set[int]] = defaultdict(set)
        self._line_counts: Dict[str, Dict[str, int]] = {}
        self._init_line_buckets()

    def _init_line_buckets(self) -> None:
        for line in self.lines:
            self._line_counts.setdefault(
                line.line_id,
                {
                    line.positive_label: 0,
                    line.negative_label: 0,
                    "total": 0,
                },
            )

    def set_lines(self, lines: Sequence[VirtualLine]) -> None:
        self.lines = list(lines)
        self._init_line_buckets()

    def reset(self) -> None:
        self._seen_tracks.clear()
        self._unique_by_class.clear()
        self._crossed_pairs.clear()
        self._crossed_any_direction.clear()
        self._line_counts.clear()
        self._init_line_buckets()

    def update(
        self,
        tracks: Sequence[Track],
        frame_width: int,
        frame_height: int,
        frame_detections: Optional[int] = None,
    ) -> CountingSnapshot:
        """Update unique track totals and evaluate virtual line crossings for active tracks."""
        for trk in tracks:
            if trk.track_id not in self._seen_tracks:
                self._seen_tracks[trk.track_id] = trk.class_name
                self._unique_by_class[trk.class_name] += 1

        new_crossings: List[LineCrossingEvent] = []
        for line in self.lines:
            self._line_counts.setdefault(
                line.line_id,
                {line.positive_label: 0, line.negative_label: 0, "total": 0},
            )
            l_start, l_end = resolve_points(
                [line.start, line.end],
                width=frame_width,
                height=frame_height,
                normalized=line.normalized,
            )
            allowed = {c.lower() for c in line.allowed_classes} if line.allowed_classes else None

            for trk in tracks:
                if allowed is not None and trk.class_name.lower() not in allowed:
                    continue
                prev_pt = trk.previous_point
                curr_pt = trk.reference_point(self.reference_mode)
                if prev_pt is None:
                    continue

                raw_dir = segment_crosses_line(prev_pt, curr_pt, l_start, l_end)
                if raw_dir is None:
                    continue

                dir_label = line.positive_label if raw_dir == "positive" else line.negative_label
                if self.deduplicate_per_line and trk.track_id in self._crossed_any_direction[line.line_id]:
                    continue
                if (trk.track_id, dir_label) in self._crossed_pairs[line.line_id]:
                    continue

                self._crossed_any_direction[line.line_id].add(trk.track_id)
                self._crossed_pairs[line.line_id].add((trk.track_id, dir_label))
                self._line_counts[line.line_id][dir_label] = (
                    self._line_counts[line.line_id].get(dir_label, 0) + 1
                )
                self._line_counts[line.line_id]["total"] += 1

                new_crossings.append(
                    LineCrossingEvent(
                        line_id=line.line_id,
                        line_name=line.name,
                        track_id=trk.track_id,
                        class_name=trk.class_name,
                        direction=dir_label,
                        confidence=trk.confidence,
                        point=curr_pt,
                    )
                )

        return CountingSnapshot(
            frame_detections=len(tracks) if frame_detections is None else int(frame_detections),
            active_tracks=len(tracks),
            unique_track_count=len(self._seen_tracks),
            unique_counts_by_class=dict(self._unique_by_class),
            line_counts={k: dict(v) for k, v in self._line_counts.items()},
            new_crossings=new_crossings,
        )


def draw_virtual_lines(
    frame: np.ndarray,
    lines: Sequence[VirtualLine],
    line_counts: Optional[Dict[str, Dict[str, int]]] = None,
) -> np.ndarray:
    """Draw virtual counting lines and live crossing counters onto a copy of frame."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    for line in lines:
        p1, p2 = resolve_points([line.start, line.end], width, height, normalized=line.normalized)
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(annotated, pt1, pt2, (212, 182, 6), 2, cv2.LINE_AA)

        counts = (line_counts or {}).get(line.line_id, {})
        c_pos = counts.get(line.positive_label, 0)
        c_neg = counts.get(line.negative_label, 0)
        label = f"{line.name}: {line.positive_label}={c_pos} | {line.negative_label}={c_neg}"
        mid_x = int((pt1[0] + pt2[0]) / 2)
        mid_y = max(20, int((pt1[1] + pt2[1]) / 2) - 8)
        cv2.putText(
            annotated,
            label,
            (max(10, mid_x - 80), mid_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated
