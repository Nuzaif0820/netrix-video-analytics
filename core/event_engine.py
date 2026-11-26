"""Event engine managing deduplication, cooldowns, categories, and optional snapshots."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid

import cv2
import numpy as np

from config import DEFAULT_EVENT_COOLDOWN_SEC, SNAPSHOTS_DIR

logger = logging.getLogger("netrix.event_engine")


@dataclass
class AnalyticsEvent:
    """Structured analytics or candidate traffic event."""

    event_id: str
    timestamp: str
    session_id: str
    event_type: str
    object_class: str
    description: str
    confidence: float = 0.0
    camera_id: Optional[str] = None
    track_id: Optional[int] = None
    evidence_path: Optional[str] = None
    review_status: str = "unreviewed"
    is_candidate: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class EventEngine:
    """Deduplicates and rate-limits events via configurable cooldowns."""

    def __init__(
        self,
        session_id: str,
        camera_id: Optional[str] = None,
        cooldown_sec: float = DEFAULT_EVENT_COOLDOWN_SEC,
        save_snapshots: bool = False,
        snapshots_dir: Path = SNAPSHOTS_DIR,
    ) -> None:
        self.session_id = session_id
        self.camera_id = camera_id
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.save_snapshots = save_snapshots
        self.snapshots_dir = snapshots_dir
        self._last_emitted: Dict[tuple, float] = {}
        self._events: List[AnalyticsEvent] = []

    def reset(self, session_id: Optional[str] = None) -> None:
        if session_id is not None:
            self.session_id = session_id
        self._last_emitted.clear()
        self._events.clear()

    def _save_snapshot(self, frame: Optional[np.ndarray], event_id: str) -> Optional[str]:
        if not self.save_snapshots or frame is None or frame.size == 0:
            return None
        try:
            out_dir = self.snapshots_dir / self.session_id
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{event_id}.jpg"
            ok = cv2.imwrite(str(out_path), frame)
            return str(out_path) if ok else None
        except Exception as exc:
            logger.warning("Failed to save snapshot for event %s: %s", event_id, exc)
            return None

    def emit(
        self,
        event_type: str,
        object_class: str,
        description: str,
        confidence: float = 0.0,
        track_id: Optional[int] = None,
        dedup_key: Optional[str] = None,
        event_time_sec: Optional[float] = None,
        frame: Optional[np.ndarray] = None,
        is_candidate: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        bypass_cooldown: bool = False,
    ) -> Optional[AnalyticsEvent]:
        """Create and record an AnalyticsEvent if it passes cooldown/dedup checks."""
        now_key = (event_type, dedup_key or "", track_id, object_class)
        check_time = float(event_time_sec) if event_time_sec is not None else datetime.now(timezone.utc).timestamp()

        if not bypass_cooldown and self.cooldown_sec > 0.0:
            prev_ts = self._last_emitted.get(now_key)
            if prev_ts is not None and (check_time - prev_ts) < self.cooldown_sec:
                return None

        self._last_emitted[now_key] = check_time
        event_id = uuid.uuid4().hex[:12]
        evidence_path = self._save_snapshot(frame, event_id)
        ts_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        evt = AnalyticsEvent(
            event_id=event_id,
            timestamp=ts_iso,
            session_id=self.session_id,
            camera_id=self.camera_id,
            event_type=event_type,
            object_class=object_class,
            track_id=track_id,
            confidence=round(float(confidence), 4),
            description=description,
            evidence_path=evidence_path,
            review_status="unreviewed",
            is_candidate=is_candidate,
            metadata=dict(metadata or {}),
        )
        self._events.append(evt)
        return evt

    @property
    def events(self) -> List[AnalyticsEvent]:
        return list(self._events)

    def filter_events(
        self,
        event_types: Optional[Sequence[str]] = None,
        object_classes: Optional[Sequence[str]] = None,
        review_status: Optional[str] = None,
    ) -> List[AnalyticsEvent]:
        """Filter in-memory events by type, class, and review status."""
        types_set = {t.lower() for t in event_types} if event_types else None
        cls_set = {c.lower() for c in object_classes} if object_classes else None
        status_norm = review_status.lower() if review_status else None

        return [
            e
            for e in self._events
            if (types_set is None or e.event_type.lower() in types_set)
            and (cls_set is None or e.object_class.lower() in cls_set)
            and (status_norm is None or e.review_status.lower() == status_norm)
        ]
