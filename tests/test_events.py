"""Unit tests for EventEngine deduplication, cooldown, snapshots, and filtering."""

from pathlib import Path

import numpy as np

from core.event_engine import EventEngine


def test_event_engine_cooldown_and_snapshot(tmp_path: Path) -> None:
    engine = EventEngine(
        session_id="sess_01",
        cooldown_sec=5.0,
        save_snapshots=True,
        snapshots_dir=tmp_path,
    )
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    e1 = engine.emit(
        event_type="zone_enter",
        object_class="person",
        description="Person entered Lobby",
        confidence=0.91,
        track_id=3,
        dedup_key="z1",
        event_time_sec=10.0,
        frame=frame,
    )
    assert e1 is not None
    assert e1.evidence_path is not None
    assert Path(e1.evidence_path).exists()

    # Within cooldown window -> suppressed
    e2 = engine.emit(
        event_type="zone_enter",
        object_class="person",
        description="Person entered Lobby",
        confidence=0.90,
        track_id=3,
        dedup_key="z1",
        event_time_sec=12.0,
        frame=frame,
    )
    assert e2 is None

    # After cooldown -> emitted
    e3 = engine.emit(
        event_type="zone_enter",
        object_class="person",
        description="Person entered Lobby",
        confidence=0.92,
        track_id=3,
        dedup_key="z1",
        event_time_sec=16.0,
        frame=frame,
    )
    assert e3 is not None
    assert len(engine.events) == 2


def test_event_engine_filtering() -> None:
    engine = EventEngine(session_id="sess_02", cooldown_sec=0.0)
    engine.emit("line_crossing", "car", "Car crossed A", 0.8, track_id=1)
    engine.emit("zone_enter", "person", "Person entered Z1", 0.9, track_id=2)

    assert len(engine.filter_events(event_types=["line_crossing"])) == 1
    assert len(engine.filter_events(object_classes=["person"])) == 1
    assert len(engine.filter_events(review_status="unreviewed")) == 2
