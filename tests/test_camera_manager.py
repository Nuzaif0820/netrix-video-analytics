"""Unit tests for MultiCameraManager, calibration presets, and concurrent camera capacity."""

from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from core.camera_manager import (
    MultiCameraManager,
    default_calibration_dict,
    render_calibration_preview,
)
from core.credentials import CredentialVault
from core.detector import ObjectDetector
from database.repository import NetrixRepository


class _FakeCamCapture:
    def __init__(self) -> None:
        self.released = False
        self.n = 0

    def isOpened(self) -> bool:
        return True

    def read(self):
        self.n += 1
        time.sleep(0.01)
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True


def _mock_detector() -> ObjectDetector:
    class MockTrackModel:
        def track(self, **kwargs):
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=np.array([[80.0, 90.0, 160.0, 190.0]]),
                        conf=np.array([0.88]),
                        cls=np.array([2.0]),
                        id=np.array([1.0]),
                    ),
                    names={2: "car"},
                )
            ]

    return ObjectDetector(device="cpu", model_loader=lambda _: MockTrackModel())


def test_multi_camera_manager_concurrent_streams_and_capacity(tmp_path: Path) -> None:
    repo = NetrixRepository(db_path=tmp_path / "station.db")
    vault = CredentialVault(vault_path=tmp_path / "vault.json")
    detector = _mock_detector()

    for idx in range(3):
        cid = f"cam_{idx}"
        url = f"rtsp://officer:Secret{idx}@192.168.1.{10 + idx}:554/stream1"
        calib = default_calibration_dict("one_way_approach")
        calib["frame_stride"] = 1
        repo.upsert_camera_source(
            camera_id=cid,
            name=f"Junction {idx}",
            source_type="rtsp",
            raw_url=url,
            config=calib,
            location_label=f"Village Sector {idx}",
        )
        vault.store_secret(cid, url)

    mgr = MultiCameraManager(
        repo=repo,
        vault=vault,
        detector=detector,
        max_concurrent=2,
        capture_factory=lambda src, t: _FakeCamCapture(),
    )

    ok0, _ = mgr.start_camera("cam_0")
    ok1, _ = mgr.start_camera("cam_1")
    ok2, msg2 = mgr.start_camera("cam_2")

    assert ok0 is True
    assert ok1 is True
    assert ok2 is False
    assert "capacity limit" in msg2.lower()

    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        statuses = mgr.get_all_statuses()
        if (
            statuses["cam_0"].latest_frame is not None
            and statuses["cam_1"].latest_frame is not None
        ):
            break
        time.sleep(0.05)

    statuses = mgr.get_all_statuses()
    assert statuses["cam_0"].latest_frame is not None
    assert statuses["cam_0"].unique_tracks >= 1
    assert statuses["cam_1"].latest_frame is not None
    assert "Secret0" not in statuses["cam_0"].sanitized_url

    mgr.stop_all()
    assert mgr.active_count() == 0


def test_calibration_preview_draws_overlays() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    calib = default_calibration_dict("one_way_approach")
    calib["enable_signal"] = True
    preview = render_calibration_preview(frame, calib)
    assert preview.shape == frame.shape
    assert not np.array_equal(preview, frame)
