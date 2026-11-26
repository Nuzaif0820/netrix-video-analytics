"""YOLO object detection wrapper independent of UI."""

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import DEFAULT_CONFIDENCE, DEFAULT_IMAGE_SIZE, DEFAULT_IOU, DEFAULT_MODEL_NAME, MODELS_DIR
from utils.helpers import color_for_label

logger = logging.getLogger("netrix.detector")


@dataclass(frozen=True)
class Detection:
    """Structured representation of a single object detection."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_id: int
    class_name: str
    confidence: float

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])

    def is_valid(self) -> bool:
        if len(self.bbox) != 4:
            return False
        if not all(math.isfinite(v) for v in self.bbox):
            return False
        if not math.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            return False
        return self.bbox[2] > self.bbox[0] and self.bbox[3] > self.bbox[1]


@dataclass
class DetectionResult:
    """Result returned for a single frame inference call."""

    detections: List[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    error: Optional[str] = None


def _to_list(value: Any) -> list:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def parse_ultralytics_result(
    raw_result: Any,
    frame_width: int,
    frame_height: int,
    min_confidence: float = 0.0,
    allowed_classes: Optional[Iterable[str]] = None,
) -> List[Detection]:
    """Parse raw Ultralytics/mock result into validated Detection objects."""
    if raw_result is None:
        return []

    boxes = getattr(raw_result, "boxes", None)
    if boxes is None:
        return []
    if hasattr(boxes, "__len__") and len(boxes) == 0:
        return []

    names_map = getattr(raw_result, "names", {}) or {}
    allowed_set = {c.strip().lower() for c in allowed_classes if c and c.strip()} if allowed_classes else None

    try:
        xyxy_list = _to_list(boxes.xyxy)
        conf_list = _to_list(boxes.conf)
        cls_list = _to_list(boxes.cls)
    except Exception as exc:
        logger.warning("Failed to extract box tensors from detection output: %s", exc)
        return []

    parsed: List[Detection] = []
    for coords, conf, cls_val in zip(xyxy_list, conf_list, cls_list):
        if len(coords) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            conf_f = float(conf)
            cls_i = int(cls_val)
        except (TypeError, ValueError):
            continue

        if not (all(math.isfinite(v) for v in (x1, y1, x2, y2, conf_f))):
            continue

        # Clamp boxes to frame bounds when positive dimensions are known
        if frame_width > 0 and frame_height > 0:
            x1 = max(0.0, min(x1, float(frame_width)))
            x2 = max(0.0, min(x2, float(frame_width)))
            y1 = max(0.0, min(y1, float(frame_height)))
            y2 = max(0.0, min(y2, float(frame_height)))

        if x2 <= x1 or y2 <= y1:
            continue
        if conf_f < min_confidence or conf_f < 0.0 or conf_f > 1.0:
            continue

        class_name = str(names_map.get(cls_i, f"class_{cls_i}"))
        if allowed_set is not None and class_name.lower() not in allowed_set:
            continue

        det = Detection(
            bbox=(x1, y1, x2, y2),
            class_id=cls_i,
            class_name=class_name,
            confidence=round(conf_f, 4),
        )
        if det.is_valid():
            parsed.append(det)

    return parsed


class ObjectDetector:
    """Cached Ultralytics YOLO detector with error handling and device fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        device: str = "auto",
        model_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self._model_loader = model_loader
        self._model: Any = None
        self.load_error: Optional[str] = None
        self.resolved_device: str = "cpu"

    def _resolve_model_path(self) -> str:
        candidate = Path(self.model_name)
        if candidate.exists():
            return str(candidate)
        local_model = MODELS_DIR / self.model_name
        if local_model.exists():
            return str(local_model)
        # If user gave an explicit path with directory separators that doesn't exist, fail clearly
        if len(candidate.parts) > 1:
            raise FileNotFoundError(f"Model weights not found at '{self.model_name}'.")
        return self.model_name

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def load_model(self) -> bool:
        """Load and cache the YOLO model; returns True on success."""
        if self._model is not None:
            return True

        try:
            model_ref = self._resolve_model_path()
            self.resolved_device = self._resolve_device()
            if self._model_loader is not None:
                self._model = self._model_loader(model_ref)
            else:
                from ultralytics import YOLO

                self._model = YOLO(model_ref)
            self.load_error = None
            logger.info("Loaded detector '%s' on device '%s'", model_ref, self.resolved_device)
            return True
        except Exception as exc:
            self._model = None
            self.load_error = f"Failed to load detection model '{self.model_name}': {exc}"
            logger.error(self.load_error)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def raw_model(self) -> Any:
        return self._model

    def detect(
        self,
        frame: Optional[np.ndarray],
        confidence: Optional[float] = None,
        allowed_classes: Optional[Sequence[str]] = None,
    ) -> DetectionResult:
        """Run object detection on a single BGR frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return DetectionResult(error="Empty or invalid input frame.")

        height, width = frame.shape[:2]
        if not self.load_model():
            return DetectionResult(
                frame_width=width,
                frame_height=height,
                error=self.load_error or "Model is not loaded.",
            )

        conf_thresh = self.confidence if confidence is None else float(confidence)
        start = time.perf_counter()
        try:
            results = self._model.predict(
                source=frame,
                conf=conf_thresh,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.resolved_device,
                verbose=False,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            msg = f"Inference error: {exc}"
            logger.error(msg)
            return DetectionResult(
                inference_time_ms=round(elapsed_ms, 2),
                frame_width=width,
                frame_height=height,
                error=msg,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        raw_result = results[0] if isinstance(results, (list, tuple)) and results else results
        detections = parse_ultralytics_result(
            raw_result,
            frame_width=width,
            frame_height=height,
            min_confidence=conf_thresh,
            allowed_classes=allowed_classes,
        )
        return DetectionResult(
            detections=detections,
            inference_time_ms=round(elapsed_ms, 2),
            frame_width=width,
            frame_height=height,
        )


def draw_detections(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Return a copy of frame annotated with bounding boxes, labels, and confidence."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        color = color_for_label(det.class_name)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, top + th + baseline + 6), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )
    return annotated
