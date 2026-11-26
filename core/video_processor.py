"""Offline video processing loop with pause/stop control and measured FPS metrics."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Callable, Generator, Optional, Sequence, Union

import cv2
import numpy as np

from core.detector import Detection, ObjectDetector, draw_detections
from utils.validation import VideoMetadata, validate_video_file

logger = logging.getLogger("netrix.video_processor")


@dataclass
class FramePacket:
    """Processed output for a single video frame."""

    frame_index: int
    timestamp_sec: float
    frame: np.ndarray
    annotated_frame: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    measured_fps: float = 0.0
    error: Optional[str] = None


@dataclass
class VideoProcessingSummary:
    """Aggregate summary produced when a video processing run completes or stops."""

    total_frames_processed: int = 0
    total_detections: int = 0
    avg_inference_ms: float = 0.0
    avg_fps: float = 0.0
    stopped_early: bool = False
    error: Optional[str] = None
    metadata: Optional[VideoMetadata] = None


class VideoProcessor:
    """Reads and validates an offline video file and yields FramePacket results."""

    def __init__(
        self,
        detector: ObjectDetector,
        frame_stride: int = 1,
        allowed_classes: Optional[Sequence[str]] = None,
        confidence: Optional[float] = None,
    ) -> None:
        self.detector = detector
        self.frame_stride = max(1, int(frame_stride))
        self.allowed_classes = allowed_classes
        self.confidence = confidence
        self._stop_requested = False
        self._paused = False
        self.last_summary = VideoProcessingSummary()

    def request_stop(self) -> None:
        self._stop_requested = True

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    @property
    def is_paused(self) -> bool:
        return self._paused

    def process_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        max_frames: Optional[int] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        should_pause: Optional[Callable[[], bool]] = None,
        frame_hook: Optional[Callable[[FramePacket], np.ndarray]] = None,
    ) -> Generator[FramePacket, None, VideoProcessingSummary]:
        """Validate video, iterate frames until EOF or stop, and yield FramePacket items."""
        self._stop_requested = False
        validation = validate_video_file(video_path)
        if not validation.valid or validation.metadata is None:
            summary = VideoProcessingSummary(error=validation.error or "Invalid video file.")
            self.last_summary = summary
            return summary

        metadata = validation.metadata
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            summary = VideoProcessingSummary(
                error="Failed to reopen validated video file.",
                metadata=metadata,
            )
            self.last_summary = summary
            return summary

        writer: Optional[cv2.VideoWriter] = None
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_fps = metadata.fps if metadata.fps > 0 else 24.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, out_fps, (metadata.width, metadata.height))
            if not writer.isOpened():
                writer.release()
                writer = None
                logger.warning("Could not open output VideoWriter for '%s'", out_p)

        processed = 0
        total_dets = 0
        inf_times: list[float] = []
        fps_samples: list[float] = []
        frame_idx = 0
        stopped_early = False
        run_start = time.perf_counter()

        try:
            while True:
                if self._stop_requested or (should_stop is not None and should_stop()):
                    stopped_early = True
                    break

                if self._paused or (should_pause is not None and should_pause()):
                    time.sleep(0.05)
                    continue

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    # EOF or empty trailing frame
                    break

                if frame_idx % self.frame_stride != 0:
                    frame_idx += 1
                    continue

                iter_start = time.perf_counter()
                det_res = self.detector.detect(
                    frame,
                    confidence=self.confidence,
                    allowed_classes=self.allowed_classes,
                )
                annotated = draw_detections(frame, det_res.detections)
                iter_elapsed = max(1e-6, time.perf_counter() - iter_start)
                inst_fps = 1.0 / iter_elapsed

                fps_src = metadata.fps if metadata.fps > 0 else 30.0
                timestamp_sec = frame_idx / fps_src

                packet = FramePacket(
                    frame_index=frame_idx,
                    timestamp_sec=round(timestamp_sec, 3),
                    frame=frame,
                    annotated_frame=annotated,
                    detections=det_res.detections,
                    inference_time_ms=det_res.inference_time_ms,
                    measured_fps=round(inst_fps, 2),
                    error=det_res.error,
                )

                if frame_hook is not None:
                    packet.annotated_frame = frame_hook(packet)

                if writer is not None:
                    writer.write(packet.annotated_frame)

                processed += 1
                total_dets += len(det_res.detections)
                inf_times.append(det_res.inference_time_ms)
                fps_samples.append(inst_fps)

                yield packet

                frame_idx += 1
                if max_frames is not None and processed >= max_frames:
                    stopped_early = True
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        total_elapsed = max(1e-6, time.perf_counter() - run_start)
        summary = VideoProcessingSummary(
            total_frames_processed=processed,
            total_detections=total_dets,
            avg_inference_ms=round(sum(inf_times) / len(inf_times), 2) if inf_times else 0.0,
            avg_fps=round(processed / total_elapsed, 2) if processed > 0 else 0.0,
            stopped_early=stopped_early,
            metadata=metadata,
        )
        self.last_summary = summary
        return summary
