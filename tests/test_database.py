"""Unit tests for SQLite schema, parameterized repository queries, and CSV export."""

import csv
import io
import os
from pathlib import Path
import time

from core.event_engine import AnalyticsEvent
from database.repository import (
    NetrixRepository,
    build_shift_report_html,
    export_events_to_csv,
    purge_old_snapshots,
)


def test_sqlite_sessions_cameras_events_and_aggregates(tmp_path: Path) -> None:
    db_path = tmp_path / "test_netrix.db"
    repo = NetrixRepository(db_path=db_path)

    repo.create_session(
        session_id="sess_100",
        source_type="video",
        source_label="clip.mp4",
        model_name="yolo11n.pt",
        metadata={"fps": 30.0},
    )
    session = repo.get_session("sess_100")
    assert session is not None
    assert session["status"] == "running"

    # Camera credential sanitization + location & calibration persistence check
    repo.upsert_camera_source(
        camera_id="cam_1",
        name="North Gate",
        source_type="rtsp",
        raw_url="rtsp://operator:TopSecret99@10.0.0.12:554/h264",
        location_label="Main Chowk",
    )
    repo.update_camera_calibration("cam_1", {"preset": "one_way_approach", "frame_stride": 2})
    cams = repo.list_camera_sources()
    assert len(cams) == 1
    assert cams[0]["location_label"] == "Main Chowk"
    assert "TopSecret99" not in cams[0]["sanitized_url"]
    assert "operator" not in cams[0]["sanitized_url"]

    e1 = AnalyticsEvent(
        event_id="evt_a",
        timestamp="2026-11-26T10:00:01+00:00",
        session_id="sess_100",
        camera_id="cam_1",
        event_type="line_crossing",
        object_class="car",
        track_id=5,
        confidence=0.88,
        description="Car #5 crossed line",
    )
    e2 = AnalyticsEvent(
        event_id="evt_b",
        timestamp="2026-11-26T10:00:02+00:00",
        session_id="sess_100",
        camera_id="cam_1",
        event_type="zone_enter",
        object_class="person",
        track_id=8,
        confidence=0.93,
        description="Person #8 entered Lobby",
    )
    repo.insert_events_batch([e1, e2], camera_name="North Gate")

    car_events = repo.query_events(session_id="sess_100", object_classes=["car"])
    assert len(car_events) == 1
    assert car_events[0]["event_id"] == "evt_a"
    assert car_events[0]["camera_name"] == "North Gate"

    repo.update_event_review_status(
        "evt_a",
        "confirmed",
        reviewed_by="Officer A. Khan",
        review_notes="Verified on gate feed",
    )
    confirmed = repo.query_events(review_status="confirmed")
    assert len(confirmed) == 1
    assert confirmed[0]["reviewed_by"] == "Officer A. Khan"
    assert confirmed[0]["review_notes"] == "Verified on gate feed"
    assert confirmed[0]["reviewed_at"]

    html_report = build_shift_report_html(confirmed, cams, operator_name="Officer A. Khan")
    assert "NETRIX Station Shift Handover Report" in html_report
    assert "Officer A. Khan" in html_report
    assert "North Gate" in html_report

    repo.insert_aggregate(
        session_id="sess_100",
        timestamp_bucket="00:00:05",
        object_class="all",
        detections_count=12,
        unique_tracks_count=4,
        occupancy=2,
        measured_fps=24.5,
    )
    aggs = repo.query_aggregates("sess_100")
    assert len(aggs) == 1
    assert aggs[0]["unique_tracks_count"] == 4

    repo.finish_session("sess_100", status="completed")
    assert repo.get_session("sess_100")["status"] == "completed"


def test_csv_export_format(tmp_path: Path) -> None:
    events = [
        AnalyticsEvent(
            event_id="evt_csv_1",
            timestamp="2026-11-26T10:00:01+00:00",
            session_id="sess_csv",
            event_type="zone_enter",
            object_class="person",
            track_id=1,
            confidence=0.9,
            description="Entered zone",
        )
    ]
    csv_path = tmp_path / "events.csv"
    csv_text = export_events_to_csv(events, output_path=csv_path)

    assert csv_path.exists()
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["event_id"] == "evt_csv_1"
    assert rows[0]["object_class"] == "person"


def test_snapshot_retention_purge(tmp_path: Path) -> None:
    snap_dir = tmp_path / "snapshots" / "sess_1"
    snap_dir.mkdir(parents=True)
    old_file = snap_dir / "old.jpg"
    new_file = snap_dir / "new.jpg"
    old_file.write_bytes(b"jpg")
    new_file.write_bytes(b"jpg")

    old_ts = time.time() - (20 * 86400)
    os.utime(old_file, (old_ts, old_ts))

    deleted = purge_old_snapshots(retention_days=14, snapshots_dir=tmp_path / "snapshots")
    assert deleted == 1
    assert not old_file.exists()
    assert new_file.exists()
