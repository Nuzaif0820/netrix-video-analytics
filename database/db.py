"""SQLite schema initialization and connection management."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from config import DB_PATH


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection configured with Row factory and foreign keys."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a committed/rolled-back SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    """Add new columns idempotently to existing SQLite tables during upgrades."""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col_name, col_def in columns.items():
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Initialize NETRIX SQLite tables and indexes idempotently."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analysis_sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                source_type TEXT NOT NULL,
                source_label TEXT NOT NULL,
                model_name TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'running'
            );

            CREATE TABLE IF NOT EXISTS camera_sources (
                camera_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                location_label TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL,
                sanitized_url TEXT NOT NULL,
                config_json TEXT NOT NULL DEFAULT '{}',
                enabled INTEGER NOT NULL DEFAULT 1,
                last_status TEXT NOT NULL DEFAULT 'idle',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                camera_id TEXT,
                camera_name TEXT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                object_class TEXT NOT NULL,
                track_id INTEGER,
                confidence REAL NOT NULL DEFAULT 0.0,
                description TEXT NOT NULL,
                evidence_path TEXT,
                review_status TEXT NOT NULL DEFAULT 'unreviewed',
                reviewed_by TEXT,
                reviewed_at TEXT,
                review_notes TEXT,
                is_candidate INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (session_id) REFERENCES analysis_sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS aggregates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                camera_id TEXT,
                timestamp_bucket TEXT NOT NULL,
                object_class TEXT NOT NULL,
                detections_count INTEGER NOT NULL DEFAULT 0,
                unique_tracks_count INTEGER NOT NULL DEFAULT 0,
                occupancy INTEGER NOT NULL DEFAULT 0,
                measured_fps REAL NOT NULL DEFAULT 0.0,
                stream_health TEXT NOT NULL DEFAULT 'ok',
                FOREIGN KEY (session_id) REFERENCES analysis_sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
            CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id);
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
            CREATE INDEX IF NOT EXISTS idx_aggregates_session ON aggregates(session_id);
            CREATE INDEX IF NOT EXISTS idx_aggregates_bucket ON aggregates(timestamp_bucket);
            """
        )
        _ensure_columns(
            conn,
            "camera_sources",
            {
                "location_label": "TEXT NOT NULL DEFAULT ''",
                "last_status": "TEXT NOT NULL DEFAULT 'idle'",
            },
        )
        _ensure_columns(
            conn,
            "events",
            {
                "camera_name": "TEXT",
                "reviewed_by": "TEXT",
                "reviewed_at": "TEXT",
                "review_notes": "TEXT",
            },
        )
