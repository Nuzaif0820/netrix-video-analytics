"""Input validation for video files and camera stream sources."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlparse, urlunparse

import cv2

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_VIDEO_SIZE_BYTES,
    MIN_VIDEO_SIZE_BYTES,
)


@dataclass(frozen=True)
class VideoMetadata:
    """Decoded metadata extracted from a video source."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int
    codec: str = ""

    @property
    def resolution(self) -> str:
        """Return human-readable WxH resolution string."""
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a video file or stream source."""

    valid: bool
    error: Optional[str] = None
    metadata: Optional[VideoMetadata] = None


def _decode_fourcc(fourcc_int: int) -> str:
    """Convert OpenCV integer FOURCC code into printable string."""
    if fourcc_int <= 0:
        return ""
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    decoded = "".join(c for c in chars if 32 <= ord(c) <= 126)
    return decoded.strip()


def validate_video_file(
    file_path: Union[str, Path],
    max_size_bytes: int = MAX_VIDEO_SIZE_BYTES,
    min_size_bytes: int = MIN_VIDEO_SIZE_BYTES,
) -> ValidationResult:
    """Validate a video file by decoding its stream and reading a frame.

    Checks existence, file size bounds, and OpenCV decoding rather than trusting
    file extensions alone.
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        return ValidationResult(valid=False, error="Video file does not exist.")

    size_bytes = path.stat().st_size
    if size_bytes < min_size_bytes:
        return ValidationResult(
            valid=False,
            error=f"Video file is empty or too small ({size_bytes} bytes).",
        )

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return ValidationResult(
            valid=False,
            error=f"Video file exceeds maximum allowed size ({max_mb:.0f} MB).",
        )

    if path.suffix and path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(ALLOWED_VIDEO_EXTENSIONS)
        return ValidationResult(
            valid=False,
            error=f"Unsupported file extension '{path.suffix}'. Allowed: {allowed}.",
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return ValidationResult(
                valid=False,
                error="Unable to open video stream. File may be corrupted or use an unsupported codec.",
            )

        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return ValidationResult(
                valid=False,
                error="Video stream opened but no decodable frames were found.",
            )

        height, width = frame.shape[:2]
        cap_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        cap_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 0.0
        frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        duration_sec = (frame_count / fps) if (fps > 0.0 and frame_count > 0) else 0.0
        codec = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))

        metadata = VideoMetadata(
            width=cap_width or width,
            height=cap_height or height,
            fps=round(fps, 2),
            frame_count=frame_count,
            duration_sec=round(duration_sec, 2),
            file_size_bytes=size_bytes,
            codec=codec,
        )
        return ValidationResult(valid=True, metadata=metadata)
    finally:
        cap.release()


def sanitize_stream_url(url: str) -> str:
    """Return a stream URL with username and password stripped/masked.

    Handles passwords containing special characters such as '#' or '?' before
    the authority host separator '@'.
    """
    raw = (url or "").strip()
    if not raw:
        return ""
    if raw.isdigit():
        return f"webcam:{raw}"

    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        if scheme.lower() in {"rtsp", "rtsps", "http", "https"}:
            slash_idx = rest.find("/")
            authority = rest if slash_idx == -1 else rest[:slash_idx]
            suffix = "" if slash_idx == -1 else rest[slash_idx:]
            if "@" in authority:
                _, hostport = authority.rsplit("@", 1)
                return f"{scheme}://***:***@{hostport}{suffix}"
            return raw

    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        return raw

    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port else ""
        masked_netloc = f"***:***@{host}{port}"
        return urlunparse(parsed._replace(netloc=masked_netloc))

    return raw


def validate_stream_source(source: Union[str, int]) -> ValidationResult:
    """Validate a webcam index or RTSP/HTTP stream URL syntax."""
    if isinstance(source, int):
        if source < 0:
            return ValidationResult(valid=False, error="Webcam index must be >= 0.")
        return ValidationResult(valid=True)

    raw = (source or "").strip()
    if not raw:
        return ValidationResult(valid=False, error="Stream source cannot be empty.")

    if raw.isdigit():
        return ValidationResult(valid=True)

    # Parse the credential-sanitized form so passwords with '#' or '?' don't break host parsing
    parsed = urlparse(sanitize_stream_url(raw))
    if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"}:
        return ValidationResult(
            valid=False,
            error="Stream URL must use rtsp://, rtsps://, http://, https://, or a numeric webcam index.",
        )
    if not parsed.hostname:
        return ValidationResult(valid=False, error="Stream URL is missing a hostname.")

    return ValidationResult(valid=True)
