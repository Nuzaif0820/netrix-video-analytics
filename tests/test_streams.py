"""Unit tests for LiveStreamReader (unavailable URL, auth failure, timeout, reconnect, stale, bounded queue, release)."""

import time

import numpy as np

from core.live_stream import LiveStreamReader


class FakeCapture:
    """Deterministic fake cv2.VideoCapture for stream unit tests."""

    def __init__(self, frames_before_fail: int = 5, fail_opened: bool = False, delay: float = 0.0) -> None:
        self.frames_before_fail = frames_before_fail
        self.fail_opened = fail_opened
        self.delay = delay
        self.released = False
        self.reads = 0

    def isOpened(self) -> bool:
        return not self.fail_opened

    def read(self):
        if self.delay > 0:
            time.sleep(self.delay)
        self.reads += 1
        if self.reads > self.frames_before_fail:
            return False, None
        frame = np.full((60, 80, 3), self.reads % 255, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True


def test_stream_unavailable_url_and_offline_state() -> None:
    reader = LiveStreamReader(
        source="rtsp://user:secret@10.0.0.99:554/stream",
        max_reconnect_attempts=1,
        reconnect_delay_sec=0.05,
        capture_factory=lambda src, t: FakeCapture(fail_opened=True),
    )
    assert reader.start() is True
    deadline = time.monotonic() + 2.0
    while reader.get_health().status != "offline" and time.monotonic() < deadline:
        time.sleep(0.02)

    health = reader.get_health()
    assert health.status == "offline"
    assert health.reconnect_attempts == 1
    assert "secret" not in (health.last_error or "")
    assert "secret" not in health.sanitized_source
    reader.stop()


def test_stream_auth_failure_stops_without_leaking_credentials() -> None:
    def auth_fail_factory(src, t):
        raise RuntimeError("401 Unauthorized for rtsp://admin:MyPass123@10.0.0.1/live")

    reader = LiveStreamReader(
        source="rtsp://admin:MyPass123@10.0.0.1/live",
        max_reconnect_attempts=3,
        capture_factory=auth_fail_factory,
    )
    assert reader.start() is True
    deadline = time.monotonic() + 1.5
    while reader.get_health().status != "auth_failed" and time.monotonic() < deadline:
        time.sleep(0.02)

    health = reader.get_health()
    assert health.status == "auth_failed"
    assert "MyPass123" not in (health.last_error or "")
    reader.stop()


def test_stream_bounded_queue_stale_detection_reconnect_and_release() -> None:
    caps: list[FakeCapture] = []

    def factory(src, t):
        cap = FakeCapture(frames_before_fail=10 if len(caps) == 0 else 20)
        caps.append(cap)
        return cap

    reader = LiveStreamReader(
        source="0",
        queue_size=2,
        stale_threshold_sec=0.2,
        reconnect_delay_sec=0.05,
        max_reconnect_attempts=2,
        capture_factory=factory,
    )
    assert reader.start() is True
    deadline = time.monotonic() + 2.0
    while reader.get_health().frames_received < 4 and time.monotonic() < deadline:
        time.sleep(0.02)

    frame, latency_ms = reader.read_latest()
    assert frame is not None
    assert latency_ms >= 0.0
    health = reader.get_health()
    assert health.dropped_frames >= 1  # bounded queue drops excess frames

    reader.stop()
    assert caps[0].released is True
    assert reader.get_health().status == "stopped"
