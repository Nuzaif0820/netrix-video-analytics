"""Unit tests for offline video processor (unreadable input, EOF, pause/stop)."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from core.detector import ObjectDetector
from core.video_processor import VideoProcessor


def _make_video(path: Path, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()
    for idx in range(frames):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + idx * 5, 20), (50 + idx * 5, 70), (200, 200, 0), -1)
        writer.write(frame)
    writer.release()
    return path


def _mock_detector() -> ObjectDetector:
    class MockModel:
        def predict(self, **kwargs):
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=np.array([[20.0, 20.0, 60.0, 80.0]]),
                        conf=np.array([0.85]),
                        cls=np.array([2.0]),
                    ),
                    names={2: "car"},
                )
            ]

    return ObjectDetector(device="cpu", model_loader=lambda _: MockModel())


def test_video_processor_unreadable_input(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.mp4"
    bad_file.write_bytes(b"corrupted" * 50)
    processor = VideoProcessor(detector=_mock_detector())

    packets = list(processor.process_video(bad_file))
    assert packets == []
    assert processor.last_summary.error is not None


def test_video_processor_eof_and_output_write(tmp_path: Path) -> None:
    src = _make_video(tmp_path / "in.mp4", frames=6)
    out = tmp_path / "out.mp4"
    processor = VideoProcessor(detector=_mock_detector())

    packets = list(processor.process_video(src, output_path=out))
    assert len(packets) == 6
    assert processor.last_summary.total_frames_processed == 6
    assert processor.last_summary.total_detections == 6
    assert processor.last_summary.stopped_early is False
    assert out.exists() and out.stat().st_size > 0


def test_video_processor_stop_and_pause_hooks(tmp_path: Path) -> None:
    src = _make_video(tmp_path / "in_stop.mp4", frames=10)
    processor = VideoProcessor(detector=_mock_detector())

    collected = []
    for pkt in processor.process_video(src):
        collected.append(pkt)
        if len(collected) == 3:
            processor.request_stop()

    assert len(collected) == 3
    assert processor.last_summary.stopped_early is True
