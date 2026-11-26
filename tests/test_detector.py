"""Unit tests for YOLO object detector wrapper (mocked, no weights required)."""

from types import SimpleNamespace

import numpy as np

from core.detector import Detection, ObjectDetector, draw_detections, parse_ultralytics_result


def _make_mock_boxes(xyxy, conf, cls_ids):
    return SimpleNamespace(
        xyxy=np.array(xyxy, dtype=float),
        conf=np.array(conf, dtype=float),
        cls=np.array(cls_ids, dtype=float),
    )


def test_parse_empty_and_malformed_boxes() -> None:
    assert parse_ultralytics_result(None, 640, 480) == []

    empty_res = SimpleNamespace(boxes=_make_mock_boxes([], [], []), names={0: "person"})
    assert parse_ultralytics_result(empty_res, 640, 480) == []

    # Includes inverted box, NaN box, negative box, below-confidence box, and 1 valid box
    mixed_res = SimpleNamespace(
        boxes=_make_mock_boxes(
            [
                [100, 100, 50, 150],       # inverted x2 < x1
                [10, 10, float("nan"), 40],  # NaN
                [10, 10, 40, 40],         # below min_confidence
                [20, 30, 120, 200],       # valid
            ],
            [0.9, 0.8, 0.15, 0.87],
            [0, 0, 2, 2],
        ),
        names={0: "person", 2: "car"},
    )
    parsed = parse_ultralytics_result(mixed_res, 640, 480, min_confidence=0.3)
    assert len(parsed) == 1
    assert parsed[0].class_name == "car"
    assert parsed[0].confidence == 0.87
    assert parsed[0].bbox == (20.0, 30.0, 120.0, 200.0)


def test_detector_class_filter_and_inference_error() -> None:
    class MockModel:
        def predict(self, **kwargs):
            return [
                SimpleNamespace(
                    boxes=_make_mock_boxes(
                        [[10, 10, 100, 100], [150, 20, 260, 180]],
                        [0.91, 0.78],
                        [0, 2],
                    ),
                    names={0: "person", 2: "car"},
                )
            ]

    detector = ObjectDetector(confidence=0.5, device="cpu", model_loader=lambda _: MockModel())
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    res_all = detector.detect(frame)
    assert res_all.error is None
    assert len(res_all.detections) == 2
    assert res_all.inference_time_ms >= 0.0

    res_car = detector.detect(frame, allowed_classes=["car"])
    assert len(res_car.detections) == 1
    assert res_car.detections[0].class_name == "car"

    annotated = draw_detections(frame, res_car.detections)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)


def test_detector_handles_missing_weights_and_bad_frames() -> None:
    detector = ObjectDetector(model_name="models/does_not_exist_weight.pt", device="cpu")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    res = detector.detect(frame)
    assert res.error is not None
    assert "not found" in res.error.lower() or "failed" in res.error.lower()
    assert res.detections == []

    empty_res = detector.detect(None)
    assert empty_res.error is not None


def test_detector_handles_runtime_inference_exception() -> None:
    class BrokenModel:
        def predict(self, **kwargs):
            raise RuntimeError("Simulated inference failure")

    detector = ObjectDetector(device="cpu", model_loader=lambda _: BrokenModel())
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    res = detector.detect(frame)

    assert res.error is not None
    assert "inference error" in res.error.lower()
    assert res.detections == []


def test_detection_geometry_properties() -> None:
    det = Detection(bbox=(10.0, 20.0, 50.0, 100.0), class_id=0, class_name="person", confidence=0.9)
    assert det.width == 40.0
    assert det.height == 80.0
    assert det.area == 3200.0
    assert det.center == (30.0, 60.0)
    assert det.bottom_center == (30.0, 100.0)
    assert det.is_valid() is True
