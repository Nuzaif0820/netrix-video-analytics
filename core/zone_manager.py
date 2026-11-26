"""Polygon zone management, occupancy estimation, and enter/exit state machine.

Occlusion & perspective notes:
    Zone occupancy is estimated from active track reference points (default:
    bottom-center of the bounding box). Heavy occlusion, overlapping crowds, or
    extreme camera angles can cause temporary track loss or missed zone counts.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_EVENT_COOLDOWN_SEC,
    DEFAULT_OCCUPANCY_HIGH_THRESHOLD,
    DEFAULT_OCCUPANCY_WARN_THRESHOLD,
)
from core.geometry import Point, point_in_polygon, resolve_points
from core.tracker import Track


@dataclass(frozen=True)
class PolygonZone:
    """Configurable polygon region with class filters and occupancy thresholds."""

    zone_id: str
    name: str
    points: Tuple[Point, ...]
    normalized: bool = True
    allowed_classes: Tuple[str, ...] = ()
    occupancy_warn_threshold: int = DEFAULT_OCCUPANCY_WARN_THRESHOLD
    occupancy_high_threshold: int = DEFAULT_OCCUPANCY_HIGH_THRESHOLD
    min_confirm_frames: int = 1
    cooldown_sec: float = DEFAULT_EVENT_COOLDOWN_SEC


@dataclass(frozen=True)
class ZoneTransition:
    """Enter or exit event emitted for a track interacting with a zone."""

    zone_id: str
    zone_name: str
    track_id: int
    class_name: str
    event_type: str  # "zone_enter" | "zone_exit"
    confidence: float
    occupancy_after: int
    timestamp_sec: float


@dataclass
class ZoneStateSnapshot:
    """Per-frame zone occupancy counts, alert levels, and transitions."""

    zone_occupancy: Dict[str, int] = field(default_factory=dict)
    zone_levels: Dict[str, str] = field(default_factory=dict)
    total_occupancy: int = 0
    transitions: List[ZoneTransition] = field(default_factory=list)


class ZoneManager:
    """Tracks per-zone occupancy, temporal confirmation, and enter/exit cooldowns."""

    def __init__(
        self,
        zones: Optional[Sequence[PolygonZone]] = None,
        reference_mode: str = "bottom_center",
    ) -> None:
        self.zones: List[PolygonZone] = list(zones or [])
        self.reference_mode = reference_mode
        # State per (zone_id, track_id)
        self._inside_confirmed: Dict[str, set[int]] = defaultdict(set)
        self._in_streak: Dict[Tuple[str, int], int] = defaultdict(int)
        self._out_streak: Dict[Tuple[str, int], int] = defaultdict(int)
        self._last_event_ts: Dict[Tuple[str, int, str], float] = {}
        self._last_seen_track_info: Dict[int, Tuple[str, float]] = {}

    def set_zones(self, zones: Sequence[PolygonZone]) -> None:
        self.zones = list(zones)

    def reset(self) -> None:
        self._inside_confirmed.clear()
        self._in_streak.clear()
        self._out_streak.clear()
        self._last_event_ts.clear()
        self._last_seen_track_info.clear()

    def _cooldown_ok(self, zone: PolygonZone, track_id: int, event_type: str, ts: float) -> bool:
        last_ts = self._last_event_ts.get((zone.zone_id, track_id, event_type))
        if last_ts is not None and (ts - last_ts) < zone.cooldown_sec:
            return False
        self._last_event_ts[(zone.zone_id, track_id, event_type)] = ts
        return True

    def update(
        self,
        tracks: Sequence[Track],
        frame_width: int,
        frame_height: int,
        timestamp_sec: float,
    ) -> ZoneStateSnapshot:
        """Evaluate all configured polygon zones against active tracks."""
        active_by_id: Dict[int, Track] = {t.track_id: t for t in tracks}
        for trk in tracks:
            self._last_seen_track_info[trk.track_id] = (trk.class_name, trk.confidence)

        zone_occupancy: Dict[str, int] = {}
        zone_levels: Dict[str, str] = {}
        transitions: List[ZoneTransition] = []

        for zone in self.zones:
            poly_px = resolve_points(
                zone.points,
                width=frame_width,
                height=frame_height,
                normalized=zone.normalized,
            )
            allowed = {c.lower() for c in zone.allowed_classes} if zone.allowed_classes else None
            confirm_req = max(1, int(zone.min_confirm_frames))

            raw_inside_ids: set[int] = set()
            for trk in tracks:
                if allowed is not None and trk.class_name.lower() not in allowed:
                    continue
                ref_pt = trk.reference_point(self.reference_mode)
                if point_in_polygon(ref_pt, poly_px, include_boundary=True):
                    raw_inside_ids.add(trk.track_id)

            # Update streaks for tracks currently inside
            for tid in raw_inside_ids:
                key = (zone.zone_id, tid)
                self._in_streak[key] += 1
                self._out_streak[key] = 0
                if tid not in self._inside_confirmed[zone.zone_id] and self._in_streak[key] >= confirm_req:
                    self._inside_confirmed[zone.zone_id].add(tid)
                    if self._cooldown_ok(zone, tid, "zone_enter", timestamp_sec):
                        trk = active_by_id[tid]
                        transitions.append(
                            ZoneTransition(
                                zone_id=zone.zone_id,
                                zone_name=zone.name,
                                track_id=tid,
                                class_name=trk.class_name,
                                event_type="zone_enter",
                                confidence=trk.confidence,
                                occupancy_after=len(self._inside_confirmed[zone.zone_id]),
                                timestamp_sec=timestamp_sec,
                            )
                        )

            # Check previously confirmed or tracked-in-zone IDs that are no longer inside
            candidate_exit_ids = list(self._inside_confirmed[zone.zone_id] - raw_inside_ids)
            for tid in candidate_exit_ids:
                key = (zone.zone_id, tid)
                self._in_streak[key] = 0
                self._out_streak[key] += 1
                if self._out_streak[key] >= confirm_req:
                    self._inside_confirmed[zone.zone_id].discard(tid)
                    if self._cooldown_ok(zone, tid, "zone_exit", timestamp_sec):
                        cls_name, conf = self._last_seen_track_info.get(tid, ("object", 0.0))
                        transitions.append(
                            ZoneTransition(
                                zone_id=zone.zone_id,
                                zone_name=zone.name,
                                track_id=tid,
                                class_name=cls_name,
                                event_type="zone_exit",
                                confidence=conf,
                                occupancy_after=len(self._inside_confirmed[zone.zone_id]),
                                timestamp_sec=timestamp_sec,
                            )
                        )

            # Also reset in-streak for tracks not inside & not confirmed
            for (zid, tid) in list(self._in_streak.keys()):
                if zid == zone.zone_id and tid not in raw_inside_ids:
                    self._in_streak[(zid, tid)] = 0

            # Active occupancy reflects confirmed tracks currently present inside the zone
            occ = len(self._inside_confirmed[zone.zone_id] & set(active_by_id.keys()))
            zone_occupancy[zone.zone_id] = occ

            if occ >= zone.occupancy_high_threshold:
                zone_levels[zone.zone_id] = "high"
            elif occ >= zone.occupancy_warn_threshold:
                zone_levels[zone.zone_id] = "warning"
            else:
                zone_levels[zone.zone_id] = "normal"

        # Total unique active tracks inside any zone (or sum if no overlap)
        all_in_zones: set[int] = set()
        for zone in self.zones:
            all_in_zones |= (self._inside_confirmed[zone.zone_id] & set(active_by_id.keys()))

        return ZoneStateSnapshot(
            zone_occupancy=zone_occupancy,
            zone_levels=zone_levels,
            total_occupancy=len(all_in_zones),
            transitions=transitions,
        )


def draw_zones(
    frame: np.ndarray,
    zones: Sequence[PolygonZone],
    zone_occupancy: Optional[Dict[str, int]] = None,
    zone_levels: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """Draw semi-transparent polygon regions and occupancy counts onto a copy of frame."""
    annotated = frame.copy()
    overlay = frame.copy()
    height, width = annotated.shape[:2]

    level_colors = {
        "normal": (166, 184, 20),   # teal
        "warning": (11, 158, 245),  # amber
        "high": (68, 68, 239),      # red
    }

    for zone in zones:
        pts_px = resolve_points(zone.points, width, height, normalized=zone.normalized)
        if len(pts_px) < 3:
            continue
        poly_np = np.array([(int(round(x)), int(round(y))) for x, y in pts_px], dtype=np.int32)
        level = (zone_levels or {}).get(zone.zone_id, "normal")
        color = level_colors.get(level, (166, 184, 20))

        cv2.fillPoly(overlay, [poly_np], color)
        cv2.polylines(annotated, [poly_np], isClosed=True, color=color, thickness=2)

        occ = (zone_occupancy or {}).get(zone.zone_id, 0)
        anchor = tuple(poly_np[0])
        label = f"{zone.name}: {occ} ({level})"
        cv2.putText(
            annotated,
            label,
            (int(anchor[0]) + 6, max(22, int(anchor[1]) + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)
    return annotated
