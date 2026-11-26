"""End-to-end integration tests across AnalyticsEngine, TrafficRuleEvaluator, and SQLite repository."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.analytics import AnalyticsEngine
from core.counter import VirtualLine
from core.detector import ObjectDetector
from core.traffic_rules import LaneConfig, StopLineConfig, TrafficRuleEvaluator
from core.zone_manager import PolygonZone
from database.repository import NetrixRepository, export_events_to_csv


def test_end_to_end_analytics_persistence_and_export(tmp_path: Path) -> None:
    class SequenceTrackModel:
        def __init__(self) -> None:
            self.step = 0

        def track(self, **kwargs):
            self.step += 1
            # Car #1 moves downward across virtual line y=300 and stop-line y=400
            y_bottom = 220.0 + self.step * 70.0
            # Car #2 moves upward (wrong-way) inside lane
            y2_bottom = 520.0 - self.step * 60.0
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=np.array([
                            [180.0, y_bottom - 40.0, 240.0, y_bottom],
                            [380.0, y2_bottom - 40.0, 440.0, y2_bottom],
                        ]),
                        conf=np.array([0.92, 0.89]),
                        cls=np.array([2.0, 2.0]),
                        id=np.array([1.0, 2.0]),
                    ),
                    names={2: "car"},
                )
            ]

    detector = ObjectDetector(device="cpu", model_loader=lambda _: SequenceTrackModel())
    repo = NetrixRepository(db_path=tmp_path / "e2e.db")
    session_id = "e2e_sess_1"
    repo.create_session(session_id, "video", "synthetic_clip.mp4", "mock-yolo")

    evaluator = TrafficRuleEvaluator(
        lanes=[
            LaneConfig(
                lane_id="lane_south",
                name="Southbound",
                polygon=((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)),
                expected_direction=(0.0, 1.0),
                normalized=True,
                congestion_threshold=5,
            )
        ],
        stop_lines=[
            StopLineConfig(
                line_id="stop_1",
                name="Main Stop",
                start=(0.05, 0.66),
                end=(0.95, 0.66),
                normalized=True,
            )
        ],
        temporal_confirm_frames=2,
    )

    engine = AnalyticsEngine(
        detector=detector,
        session_id=session_id,
        lines=[VirtualLine("line_1", "Mid Line", (0.05, 0.5), (0.95, 0.5), normalized=True)],
        zones=[
            PolygonZone(
                zone_id="zone_1",
                name="Core Zone",
                points=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
                normalized=True,
                min_confirm_frames=1,
            )
        ],
        cooldown_sec=0.0,
        traffic_evaluator=evaluator,
    )

    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    for idx in range(4):
        res = engine.process_frame(frame, frame_index=idx, timestamp_sec=float(idx) * 0.5, measured_fps=20.0)
        assert res.error is None
        repo.insert_events_batch(res.new_events)

    repo.finish_session(session_id, status="completed")

    persisted = repo.query_events(session_id=session_id)
    event_types = {e["event_type"] for e in persisted}
    assert "zone_enter" in event_types
    assert "line_crossing" in event_types
    assert "wrong_way_candidate" in event_types
    assert "stop_line_candidate" in event_types

    csv_text = export_events_to_csv(persisted)
    assert "wrong_way_candidate" in csv_text
    assert len(engine.history) == 4
    assert engine.history[-1].unique_tracks == 2
