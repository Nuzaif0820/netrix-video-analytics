"""General helper functions for NETRIX."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Iterable, Tuple

from config import DATA_DIR, LOGS_DIR, MODELS_DIR, SNAPSHOTS_DIR, UPLOADS_DIR


def ensure_runtime_dirs() -> None:
    """Ensure local runtime directories exist without modifying git-tracked placeholders."""
    for directory in (DATA_DIR, MODELS_DIR, UPLOADS_DIR, SNAPSHOTS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_temp_upload(data: bytes, suffix: str = ".mp4", target_dir: Path = UPLOADS_DIR) -> Path:
    """Persist uploaded bytes safely to a temporary file and return its path."""
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    fd, tmp_path = tempfile.mkstemp(prefix="netrix_", suffix=clean_suffix, dir=str(target_dir))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except Exception:
        cleanup_file(tmp_path)
        raise
    return Path(tmp_path)


def cleanup_file(path: Path | str | None) -> bool:
    """Remove a temporary file safely if it exists."""
    if path is None:
        return False
    target = Path(path)
    try:
        if target.exists() and target.is_file():
            target.unlink()
            return True
    except OSError:
        return False
    return False


def format_duration(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS string."""
    if seconds <= 0:
        return "00:00"
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def color_for_label(label: str) -> Tuple[int, int, int]:
    """Return a deterministic BGR color tuple for a given class label or track ID."""
    palette: Tuple[Tuple[int, int, int], ...] = (
        (212, 182, 6),    # cyan-teal
        (166, 184, 20),   # teal
        (129, 185, 16),   # emerald
        (11, 158, 245),   # amber
        (246, 130, 59),   # blue
        (246, 92, 139),   # violet
        (153, 72, 236),   # pink
        (180, 140, 30),   # deep cyan
    )
    digest = hashlib.md5(label.encode("utf-8")).digest()
    return palette[digest[0] % len(palette)]


def iter_files_safe(directory: Path, suffixes: Iterable[str]) -> list[Path]:
    """Return sorted files in directory matching given suffixes."""
    if not directory.exists():
        return []
    allowed = {s.lower() for s in suffixes}
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in allowed
    )
