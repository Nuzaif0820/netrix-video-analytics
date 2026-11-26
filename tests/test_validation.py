"""Unit tests for video and stream validation utilities."""

from pathlib import Path

import cv2
import numpy as np

from utils.logging_config import redact_secrets
from utils.validation import (
    sanitize_stream_url,
    validate_stream_source,
    validate_video_file,
)


def _create_sample_video(path: Path, frames: int = 10, width: int = 160, height: int = 120) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"
    for idx in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + idx * 5, 20), (50 + idx * 5, 70), (255, 200, 0), -1)
        writer.write(frame)
    writer.release()
    return path


def test_validate_valid_video(tmp_path: Path) -> None:
    video_path = _create_sample_video(tmp_path / "sample.mp4", frames=12)
    result = validate_video_file(video_path)

    assert result.valid is True
    assert result.error is None
    assert result.metadata is not None
    assert result.metadata.width == 160
    assert result.metadata.height == 120
    assert result.metadata.frame_count >= 1
    assert result.metadata.fps > 0


def test_validate_missing_file(tmp_path: Path) -> None:
    result = validate_video_file(tmp_path / "missing.mp4")
    assert result.valid is False
    assert "does not exist" in (result.error or "").lower()


def test_validate_empty_and_corrupt_mp4(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    res_empty = validate_video_file(empty_file)
    assert res_empty.valid is False

    fake_mp4 = tmp_path / "fake.mp4"
    fake_mp4.write_bytes(b"not a real video payload" * 40)
    res_fake = validate_video_file(fake_mp4)
    assert res_fake.valid is False


def test_validate_oversized_file(tmp_path: Path) -> None:
    video_path = _create_sample_video(tmp_path / "small.mp4", frames=4)
    res = validate_video_file(video_path, max_size_bytes=100)
    assert res.valid is False
    assert "maximum allowed size" in (res.error or "").lower()


def test_sanitize_and_validate_stream_urls() -> None:
    raw = "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1"
    sanitized = sanitize_stream_url(raw)
    assert "SuperSecret123" not in sanitized
    assert "admin" not in sanitized
    assert "192.168.1.50:554/stream1" in sanitized

    assert "SuperSecret123" not in redact_secrets(f"Connecting to {raw} failed")
    assert validate_stream_source(raw).valid is True
    assert validate_stream_source("0").valid is True
    assert validate_stream_source(0).valid is True
    assert validate_stream_source("ftp://example.com/feed").valid is False
    assert validate_stream_source(-1).valid is False
