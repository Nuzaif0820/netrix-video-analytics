"""Unit tests for unique-track counting and virtual line crossing deduplication."""

from core.counter import ObjectCounter, VirtualLine
from core.tracker import Track


def _trk(tid: int, cls_name: str, pts: list[tuple[float, float]]) -> Track:
    cx, cy = pts[-1]
    return Track(
        track_id=tid,
        bbox=(cx - 10.0, cy - 30.0, cx + 10.0, cy),
        class_id=0 if cls_name == "person" else 2,
        class_name=cls_name,
        confidence=0.9,
        trajectory=pts,
        age_frames=len(pts),
    )


def test_unique_counts_do_not_inflate_across_frames() -> None:
    counter = ObjectCounter()

    s1 = counter.update(
        [_trk(1, "person", [(50.0, 50.0)]), _trk(2, "car", [(200.0, 80.0)])],
        frame_width=640,
        frame_height=480,
        frame_detections=3,
    )
    assert s1.frame_detections == 3
    assert s1.active_tracks == 2
    assert s1.unique_track_count == 2
    assert s1.unique_counts_by_class == {"person": 1, "car": 1}

    # Same tracks appear in frame 2 -> unique count remains 2
    s2 = counter.update(
        [_trk(1, "person", [(50.0, 50.0), (55.0, 55.0)]), _trk(2, "car", [(200.0, 80.0), (210.0, 80.0)])],
        frame_width=640,
        frame_height=480,
        frame_detections=2,
    )
    assert s2.unique_track_count == 2
    assert s2.unique_counts_by_class == {"person": 1, "car": 1}


def test_line_crossing_direction_and_deduplication() -> None:
    line = VirtualLine(
        line_id="gate_1",
        name="Main Gate",
        start=(0.0, 0.5),
        end=(1.0, 0.5),
        normalized=True,
        positive_label="in",
        negative_label="out",
    )
    counter = ObjectCounter(lines=[line], deduplicate_per_line=True)

    # Track 10 crosses downward across y=240 (0.5 * 480) -> "in"
    s1 = counter.update(
        [_trk(10, "person", [(320.0, 200.0), (320.0, 280.0)])],
        frame_width=640,
        frame_height=480,
    )
    assert len(s1.new_crossings) == 1
    assert s1.new_crossings[0].direction == "in"
    assert s1.line_counts["gate_1"] == {"in": 1, "out": 0, "total": 1}

    # Track 10 jitters back across the line -> deduplicated
    s2 = counter.update(
        [_trk(10, "person", [(320.0, 200.0), (320.0, 280.0), (320.0, 220.0)])],
        frame_width=640,
        frame_height=480,
    )
    assert len(s2.new_crossings) == 0
    assert s2.line_counts["gate_1"] == {"in": 1, "out": 0, "total": 1}

    # Track 11 crosses upward -> "out"
    s3 = counter.update(
        [_trk(11, "person", [(100.0, 300.0), (100.0, 200.0)])],
        frame_width=640,
        frame_height=480,
    )
    assert len(s3.new_crossings) == 1
    assert s3.new_crossings[0].direction == "out"
    assert s3.line_counts["gate_1"] == {"in": 1, "out": 1, "total": 2}
