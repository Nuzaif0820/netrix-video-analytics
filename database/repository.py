"""Parameterized SQLite repository for sessions, camera sources, events, and aggregates."""

import csv
from datetime import datetime, timedelta, timezone
from html import escape
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from config import ANALYTICS_DISCLAIMER, DB_PATH, SNAPSHOTS_DIR
from core.event_engine import AnalyticsEvent
from database.db import db_session, init_db
from utils.validation import sanitize_stream_url


class NetrixRepository:
    """Data access repository using parameterized SQL queries."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    # --- Sessions ---

    def create_session(
        self,
        session_id: str,
        source_type: str,
        source_label: str,
        model_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        status: str = "running",
    ) -> None:
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        safe_label = sanitize_stream_url(source_label) if "://" in source_label else source_label
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis_sessions
                    (session_id, started_at, ended_at, source_type, source_label, model_name, metadata_json, status)
                VALUES (?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    started_at,
                    source_type,
                    safe_label,
                    model_name,
                    json.dumps(metadata or {}),
                    status,
                ),
            )

    def finish_session(
        self,
        session_id: str,
        status: str = "completed",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        ended_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with db_session(self.db_path) as conn:
            if metadata is not None:
                conn.execute(
                    """
                    UPDATE analysis_sessions
                    SET ended_at = ?, status = ?, metadata_json = ?
                    WHERE session_id = ?
                    """,
                    (ended_at, status, json.dumps(metadata), session_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE analysis_sessions
                    SET ended_at = ?, status = ?
                    WHERE session_id = ?
                    """,
                    (ended_at, status, session_id),
                )

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM analysis_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_sessions ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Camera Sources ---

    def upsert_camera_source(
        self,
        camera_id: str,
        name: str,
        source_type: str,
        raw_url: str,
        config: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
        location_label: str = "",
    ) -> None:
        """Persist camera metadata with credentials stripped from the stored URL."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        sanitized = sanitize_stream_url(raw_url)
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO camera_sources
                    (camera_id, name, location_label, source_type, sanitized_url, config_json, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    name = excluded.name,
                    location_label = excluded.location_label,
                    source_type = excluded.source_type,
                    sanitized_url = excluded.sanitized_url,
                    config_json = excluded.config_json,
                    enabled = excluded.enabled
                """,
                (
                    camera_id,
                    name,
                    location_label.strip(),
                    source_type,
                    sanitized,
                    json.dumps(config or {}),
                    1 if enabled else 0,
                    created_at,
                ),
            )

    def get_camera_source(self, camera_id: str) -> Optional[Dict[str, Any]]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM camera_sources WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_camera_calibration(self, camera_id: str, config: Dict[str, Any]) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE camera_sources SET config_json = ? WHERE camera_id = ?",
                (json.dumps(config), camera_id),
            )

    def update_camera_status(self, camera_id: str, status: str) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE camera_sources SET last_status = ? WHERE camera_id = ?",
                (status, camera_id),
            )

    def list_camera_sources(self, only_enabled: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM camera_sources"
        if only_enabled:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY created_at DESC"
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def delete_camera_source(self, camera_id: str) -> None:
        with db_session(self.db_path) as conn:
            conn.execute("DELETE FROM camera_sources WHERE camera_id = ?", (camera_id,))

    # --- Events ---

    def insert_event(self, event: AnalyticsEvent, camera_name: Optional[str] = None) -> None:
        self.insert_events_batch([event], camera_name=camera_name)

    def insert_events_batch(
        self,
        events: Sequence[AnalyticsEvent],
        camera_name: Optional[str] = None,
    ) -> None:
        if not events:
            return
        with db_session(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO events (
                    event_id, session_id, camera_id, camera_name, timestamp, event_type,
                    object_class, track_id, confidence, description,
                    evidence_path, review_status, is_candidate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.event_id,
                        e.session_id,
                        e.camera_id,
                        camera_name or e.metadata.get("camera_name"),
                        e.timestamp,
                        e.event_type,
                        e.object_class,
                        e.track_id,
                        float(e.confidence),
                        e.description,
                        e.evidence_path,
                        e.review_status,
                        1 if e.is_candidate else 0,
                        json.dumps(e.metadata),
                    )
                    for e in events
                ],
            )

    def query_events(
        self,
        session_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        event_types: Optional[Sequence[str]] = None,
        object_classes: Optional[Sequence[str]] = None,
        review_status: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []

        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if event_types:
            placeholders = ", ".join("?" for _ in event_types)
            clauses.append(f"event_type IN ({placeholders})")
            params.extend(event_types)
        if object_classes:
            placeholders = ", ".join("?" for _ in object_classes)
            clauses.append(f"object_class IN ({placeholders})")
            params.extend(object_classes)
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where_sql} ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))

        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def update_event_review_status(
        self,
        event_id: str,
        review_status: str,
        reviewed_by: str = "",
        review_notes: str = "",
    ) -> None:
        reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE events
                SET review_status = ?, reviewed_by = ?, reviewed_at = ?, review_notes = ?
                WHERE event_id = ?
                """,
                (review_status, reviewed_by.strip(), reviewed_at, review_notes.strip(), event_id),
            )

    # --- Aggregates ---

    def insert_aggregate(
        self,
        session_id: str,
        timestamp_bucket: str,
        object_class: str,
        detections_count: int,
        unique_tracks_count: int,
        occupancy: int,
        measured_fps: float,
        stream_health: str = "ok",
        camera_id: Optional[str] = None,
    ) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO aggregates (
                    session_id, camera_id, timestamp_bucket, object_class,
                    detections_count, unique_tracks_count, occupancy, measured_fps, stream_health
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    camera_id,
                    timestamp_bucket,
                    object_class,
                    int(detections_count),
                    int(unique_tracks_count),
                    int(occupancy),
                    float(measured_fps),
                    stream_health,
                ),
            )

    def query_aggregates(self, session_id: str) -> List[Dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM aggregates WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def export_events_to_csv(
    events: Sequence[Dict[str, Any] | AnalyticsEvent],
    output_path: Optional[Path | str] = None,
) -> str:
    """Serialize event rows or AnalyticsEvent instances into CSV text (and optional file)."""
    fieldnames = [
        "event_id",
        "timestamp",
        "session_id",
        "camera_id",
        "camera_name",
        "event_type",
        "object_class",
        "track_id",
        "confidence",
        "description",
        "evidence_path",
        "review_status",
        "reviewed_by",
        "reviewed_at",
        "review_notes",
        "is_candidate",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    for item in events:
        if isinstance(item, AnalyticsEvent):
            row = {
                "event_id": item.event_id,
                "timestamp": item.timestamp,
                "session_id": item.session_id,
                "camera_id": item.camera_id or "",
                "camera_name": item.metadata.get("camera_name", ""),
                "event_type": item.event_type,
                "object_class": item.object_class,
                "track_id": item.track_id if item.track_id is not None else "",
                "confidence": item.confidence,
                "description": item.description,
                "evidence_path": item.evidence_path or "",
                "review_status": item.review_status,
                "reviewed_by": "",
                "reviewed_at": "",
                "review_notes": "",
                "is_candidate": item.is_candidate,
            }
        else:
            row = {k: item.get(k, "") for k in fieldnames}
        writer.writerow(row)

    csv_text = buf.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(csv_text, encoding="utf-8")
    return csv_text


def purge_old_snapshots(
    retention_days: int,
    snapshots_dir: Path | str = SNAPSHOTS_DIR,
) -> int:
    """Remove evidence JPEG snapshots older than retention_days and return count deleted."""
    root = Path(snapshots_dir)
    if not root.exists():
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, int(retention_days)))
    deleted = 0
    for file_path in root.rglob("*.jpg"):
        try:
            mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                file_path.unlink()
                deleted += 1
        except OSError:
            continue
    return deleted


def build_shift_report_html(
    events: Sequence[Dict[str, Any]],
    cameras: Sequence[Dict[str, Any]],
    operator_name: str = "Station Operator",
) -> str:
    """Generate a printable standalone HTML shift handover report for human review."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cam_rows = "".join(
        f"<tr><td>{escape(str(c.get('name', '')))}</td>"
        f"<td>{escape(str(c.get('location_label', '')))}</td>"
        f"<td>{escape(str(c.get('sanitized_url', '')))}</td>"
        f"<td>{escape(str(c.get('last_status', 'idle')))}</td></tr>"
        for c in cameras
    ) or "<tr><td colspan='4'>No saved local cameras.</td></tr>"

    evt_rows = "".join(
        f"<tr><td>{escape(str(e.get('timestamp', '')))}</td>"
        f"<td>{escape(str(e.get('camera_name') or e.get('camera_id') or '-'))}</td>"
        f"<td>{escape(str(e.get('event_type', '')))}</td>"
        f"<td>{escape(str(e.get('object_class', '')))}</td>"
        f"<td>{escape(str(e.get('review_status', 'unreviewed')))}</td>"
        f"<td>{escape(str(e.get('reviewed_by') or '-'))}</td>"
        f"<td>{escape(str(e.get('description', '')))}</td></tr>"
        for e in events
    ) or "<tr><td colspan='7'>No events logged in selected scope.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NETRIX Station Shift Handover Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px; color: #0f172a; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #475569; font-size: 0.9rem; margin-bottom: 16px; }}
  .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 10px 14px; margin-bottom: 18px; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; margin-bottom: 24px; font-size: 0.86rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>NETRIX Station Shift Handover Report</h1>
  <div class="meta">Generated: {escape(generated_at)} &nbsp;|&nbsp; Prepared by: {escape(operator_name or 'Station Operator')} &nbsp;|&nbsp; Total Events: {len(events)}</div>
  <div class="banner"><strong>Analytics Notice:</strong> {escape(ANALYTICS_DISCLAIMER)}</div>
  <h2>Registered Local Cameras</h2>
  <table>
    <thead><tr><th>Name</th><th>Location</th><th>Sanitized Source</th><th>Last Status</th></tr></thead>
    <tbody>{cam_rows}</tbody>
  </table>
  <h2>Event &amp; Candidate Alert Log</h2>
  <table>
    <thead><tr><th>Timestamp</th><th>Camera</th><th>Type</th><th>Class</th><th>Review Status</th><th>Reviewer</th><th>Description</th></tr></thead>
    <tbody>{evt_rows}</tbody>
  </table>
</body>
</html>"""
