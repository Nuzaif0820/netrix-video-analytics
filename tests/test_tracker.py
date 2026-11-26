"""Unit tests for ByteTrack wrapper, ID association, and track lifecycle."""

from types import SimpleNamespace

import numpy as np

from core.detector import Detection, ObjectDetector
from core.tracker import ObjectTracker, draw_tracks


def test_tracker_associates_moving_objects_and_handles_lost_tracks() -> None:
    tracker = ObjectTracker(trajectory_length=5, track_buffer=2)

    # Frame 1: two objects enter
    res1 = tracker.update_from_detections(
        [
            Detection((10.0, 10.0, 50.0, 50.0), 0, "person", 0.9),
            Detection((100.0, 20.0, 160.0, 80.0), 2, "car", 0.88),
        ]
    )
    assert len(res1.tracks) == 2
    assert res1.new_track_ids == [1, 2]
    assert res1.lost_track_ids == []

    # Frame 2: both shift slightly -> IDs persist, trajectories grow
    res2 = tracker.update_from_detections(
        [
            Detection((14.0, 12.0, 54.0, 52.0), 0, "person", 0.91),
            Detection((108.0, 22.0, 168.0, 82.0), 2, "car", 0.87),
        ]
    )
    assert [t.track_id for t in res2.tracks] == [1, 2]
    assert res2.new_track_ids == []
    assert len(res2.tracks[0].trajectory) == 2
    assert res2.tracks[0].age_frames == 2

    # Frame 3 & 4: person disappears -> becomes lost after track_buffer=2 frames
    res3 = tracker.update_from_detections([Detection((112.0, 22.0, 172.0, 82.0), 2, "car", 0.86)])
    assert res3.lost_track_ids == []
    res4 = tracker.update_from_detections([Detection((116.0, 22.0, 176.0, 82.0), 2, "car", 0.85)])
    assert res4.lost_track_ids == [1]


def test_tracker_uses_native_bytetrack_ids_when_available() -> None:
    class MockTrackModel:
        def __init__(self) -> None:
            self.call = 0

        def track(self, **kwargs):
            self.call += 1
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=np.array([[20.0 + self.call * 5, 30.0, 80.0 + self.call * 5, 110.0]]),
                        conf=np.array([0.92]),
                        cls=np.array([2.0]),
                        id=np.array([42.0]),
                    ),
                    names={2: "car"},
                )
            ]

    detector = ObjectDetector(device="cpu", model_loader=lambda _: MockTrackModel())
    tracker = ObjectTracker(trajectory_length=4)
    frame = np.zeros((200, 300, 3), dtype=np.uint8)

    r1 = tracker.track_frame(frame, detector)
    r2 = tracker.track_frame(frame, detector)

    assert r1.error is None
    assert r1.tracks[0].track_id == 42
    assert r1.new_track_ids == [42]
    assert r2.tracks[0].track_id == 42
    assert r2.new_track_ids == []
    assert len(r2.tracks[0].trajectory) == 2

    annotated = draw_tracks(frame, r2.tracks, draw_trails=True)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)
