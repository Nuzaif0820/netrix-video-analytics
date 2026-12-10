"""Isolated live camera/RTSP stream reader with bounded buffering, timeouts, and reconnects.

Protocol & compatibility limitations:
    - OpenCV VideoCapture RTSP support depends on FFmpeg backend capabilities and
      network/firewall reachability.
    - H.264/H.265 streams with high keyframe intervals or unstable networks may exhibit
      frame drops or startup delay.
    - Credentials in RTSP URLs are never logged or stored in plaintext in database/config.
"""

from collections import deque
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any, Callable, Deque, Optional, Tuple, Union

import cv2
import numpy as np

from config import (
    DEFAULT_FRAME_QUEUE_SIZE,
    DEFAULT_MAX_RECONNECT_ATTEMPTS,
    DEFAULT_RECONNECT_DELAY_SEC,
    DEFAULT_STALE_FRAME_THRESHOLD_SEC,
    DEFAULT_STREAM_TIMEOUT_SEC,
)
from utils.logging_config import redact_secrets
from utils.validation import sanitize_stream_url, validate_stream_source

logger = logging.getLogger("netrix.live_stream")


@dataclass(frozen=True)
class StreamHealth:
    """Snapshot of live stream connection health and throughput indicators."""

    status: str  # idle | connecting | connected | reconnecting | offline | auth_failed | stopped
    sanitized_source: str
    measured_fps: float
    latency_ms: float
    dropped_frames: int
    frames_received: int
    reconnect_attempts: int
    last_frame_age_sec: Optional[float]
    stale_frame: bool
    last_error: Optional[str] = None


def _default_capture_factory(source: Union[int, str], timeout_sec: float) -> Any:
    """Open an OpenCV VideoCapture with RTSP TCP/timeout hints when supported."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        idx = int(source)
        return cv2.VideoCapture(idx)

    timeout_us = int(max(1.0, timeout_sec) * 1_000_000)
    prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;tcp|stimeout;{timeout_us}"
    try:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        return cap
    finally:
        if prev_opts is None:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts


def _classify_open_error(source: Union[int, str], detail: str = "") -> Tuple[str, str]:
    """Classify connection errors without leaking credential-bearing URLs."""
    safe_src = sanitize_stream_url(str(source))
    lowered = detail.lower()
    if any(tok in lowered for tok in ("401", "unauthorized", "auth", "forbidden", "403")):
        return "auth_failed", f"Authentication failed for stream '{safe_src}'."
    if "timeout" in lowered or "timed out" in lowered:
        return "reconnecting", f"Connection timed out for stream '{safe_src}'."
    return "reconnecting", f"Unable to open stream '{safe_src}'."


class LiveStreamReader:
    """Background frame reader maintaining a bounded latest-frame queue."""

    def __init__(
        self,
        source: Union[int, str],
        queue_size: int = DEFAULT_FRAME_QUEUE_SIZE,
        timeout_sec: float = DEFAULT_STREAM_TIMEOUT_SEC,
        reconnect_delay_sec: float = DEFAULT_RECONNECT_DELAY_SEC,
        max_reconnect_attempts: int = DEFAULT_MAX_RECONNECT_ATTEMPTS,
        stale_threshold_sec: float = DEFAULT_STALE_FRAME_THRESHOLD_SEC,
        capture_factory: Optional[Callable[[Union[int, str], float], Any]] = None,
    ) -> None:
        self._raw_source: Union[int, str] = int(source) if isinstance(source, str) and source.isdigit() else source
        self.sanitized_source = sanitize_stream_url(str(self._raw_source))
        self.queue_size = max(1, int(queue_size))
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.reconnect_delay_sec = max(0.05, float(reconnect_delay_sec))
        self.max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self.stale_threshold_sec = max(0.2, float(stale_threshold_sec))
        self._capture_factory = capture_factory or _default_capture_factory

        self._buffer: Deque[Tuple[np.ndarray, float]] = deque(maxlen=self.queue_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Any = None

        self._status = "idle"
        self._last_error: Optional[str] = None
        self._last_frame_mono: Optional[float] = None
        self._frames_received = 0
        self._dropped_frames = 0
        self._reconnect_attempts = 0
        self._measured_fps = 0.0
        self._latency_ms = 0.0
        self._fps_window_start = time.monotonic()
        self._fps_window_frames = 0

    def start(self) -> bool:
        """Validate source syntax and launch background reader thread."""
        val = validate_stream_source(self._raw_source)
        if not val.valid:
            with self._lock:
                self._status = "offline"
                self._last_error = val.error
            return False

        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        with self._lock:
            self._status = "connecting"
            self._last_error = None
            self._reconnect_attempts = 0

        self._thread = threading.Thread(target=self._run_loop, name="NetrixStreamReader", daemon=True)
        self._thread.start()
        return True

    def stop(self, join_timeout: float = 2.0) -> None:
        """Signal reader thread to stop and release capture resources promptly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        self._release_capture()
        with self._lock:
            if self._status not in {"offline", "auth_failed"}:
                self._status = "stopped"

    def _release_capture(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _push_frame(self, frame: np.ndarray, capture_mono: float) -> None:
        with self._lock:
            if len(self._buffer) >= self.queue_size:
                # deque(maxlen=...) automatically drops oldest; count overflow explicitly
                self._dropped_frames += 1
            self._buffer.append((frame, capture_mono))
            self._frames_received += 1
            self._last_frame_mono = capture_mono
            self._status = "connected"
            self._last_error = None
            self._reconnect_attempts = 0

            self._fps_window_frames += 1
            elapsed = capture_mono - self._fps_window_start
            if elapsed >= 0.5:
                self._measured_fps = self._fps_window_frames / elapsed
                self._fps_window_start = capture_mono
                self._fps_window_frames = 0

    def read_latest(self) -> Tuple[Optional[np.ndarray], float]:
        """Pop the most recent buffered frame and return (frame, latency_ms)."""
        with self._lock:
            if not self._buffer:
                return None, 0.0
            # Drain older queued frames so UI never lags behind live stream
            dropped = len(self._buffer) - 1
            if dropped > 0:
                self._dropped_frames += dropped
            frame, captured_at = self._buffer[-1]
            self._buffer.clear()
            latency_ms = max(0.0, (time.monotonic() - captured_at) * 1000.0)
            self._latency_ms = latency_ms
            return frame, round(latency_ms, 2)

    def get_health(self) -> StreamHealth:
        """Return thread-safe StreamHealth snapshot."""
        now = time.monotonic()
        with self._lock:
            age = (now - self._last_frame_mono) if self._last_frame_mono is not None else None
            stale = age is not None and age > self.stale_threshold_sec and self._status == "connected"
            return StreamHealth(
                status=self._status,
                sanitized_source=self.sanitized_source,
                measured_fps=round(self._measured_fps, 2),
                latency_ms=round(self._latency_ms, 2),
                dropped_frames=self._dropped_frames,
                frames_received=self._frames_received,
                reconnect_attempts=self._reconnect_attempts,
                last_frame_age_sec=round(age, 2) if age is not None else None,
                stale_frame=stale,
                last_error=self._last_error,
            )

    def _run_loop(self) -> None:
        attempts = 0
        try:
            while not self._stop_event.is_set():
                if self._cap is None:
                    try:
                        cap = self._capture_factory(self._raw_source, self.timeout_sec)
                    except Exception as exc:
                        status, err = _classify_open_error(self._raw_source, str(exc))
                        logger.warning("Stream open exception for %s: %s", self.sanitized_source, redact_secrets(str(exc)))
                        if status == "auth_failed":
                            with self._lock:
                                self._status = "auth_failed"
                                self._last_error = err
                            return
                        attempts += 1
                        if not self._handle_reconnect_wait(attempts, err):
                            return
                        continue

                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                        attempts += 1
                        err = f"Stream unavailable: '{self.sanitized_source}'."
                        if not self._handle_reconnect_wait(attempts, err):
                            return
                        continue

                    self._cap = cap
                    attempts = 0
                    with self._lock:
                        self._status = "connected"
                        self._last_error = None

                read_start = time.monotonic()
                try:
                    ok, frame = self._cap.read()
                except Exception as exc:
                    ok, frame = False, None
                    logger.warning("Stream read error on %s: %s", self.sanitized_source, redact_secrets(str(exc)))

                if not ok or frame is None or frame.size == 0:
                    self._release_capture()
                    attempts += 1
                    timed_out = (time.monotonic() - read_start) >= self.timeout_sec
                    reason = "Stream read timeout" if timed_out else "Empty frame / stream disconnected"
                    if not self._handle_reconnect_wait(attempts, f"{reason} ({self.sanitized_source})."):
                        return
                    continue

                self._push_frame(frame, time.monotonic())
        finally:
            self._release_capture()

    def _handle_reconnect_wait(self, attempts: int, error_msg: str) -> bool:
        if attempts > self.max_reconnect_attempts:
            with self._lock:
                self._status = "offline"
                self._reconnect_attempts = attempts - 1
                self._last_error = error_msg
            logger.error("Stream '%s' marked offline after %d failed attempts.", self.sanitized_source, attempts - 1)
            return False

        with self._lock:
            self._status = "reconnecting"
            self._reconnect_attempts = attempts
            self._last_error = error_msg

        self._stop_event.wait(timeout=self.reconnect_delay_sec)
        return not self._stop_event.is_set()


def test_stream_connection(source: Union[int, str], timeout_sec: float = 4.0) -> Tuple[bool, str, Optional[Tuple[int, int]]]:
    """Perform a one-shot connection test and return (ok, message, resolution)."""
    ok, msg, frame = capture_calibration_frame(source, timeout_sec=timeout_sec)
    if not ok or frame is None:
        return False, msg, None
    h, w = frame.shape[:2]
    return True, msg, (w, h)


def capture_calibration_frame(
    source: Union[int, str],
    timeout_sec: float = 4.0,
) -> Tuple[bool, str, Optional[np.ndarray]]:
    """Capture a single frame from a webcam or RTSP source for calibration preview."""
    val = validate_stream_source(source)
    if not val.valid:
        return False, val.error or "Invalid stream source.", None

    safe_src = sanitize_stream_url(str(source))
    raw = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = None
    try:
        cap = _default_capture_factory(raw, timeout_sec)
        if not cap.isOpened():
            return False, f"Failed to open '{safe_src}'.", None
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, f"Opened '{safe_src}' but failed to decode an initial frame.", None
        h, w = frame.shape[:2]
        return True, f"Connected to '{safe_src}' ({w}x{h}).", frame
    except Exception as exc:
        return False, f"Connection error for '{safe_src}': {redact_secrets(str(exc))}", None
    finally:
        if cap is not None:
            cap.release()
