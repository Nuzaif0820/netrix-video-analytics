"""Central configuration for NETRIX Video Analytics."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
ASSETS_DIR: Path = BASE_DIR / "assets"
LOGO_ICON_PATH: Path = ASSETS_DIR / "logo" / "netrix_icon.png"
LOGO_BANNER_PATH: Path = ASSETS_DIR / "logo" / "netrix_banner.png"

UPLOADS_DIR: Path = DATA_DIR / "uploads"
SNAPSHOTS_DIR: Path = DATA_DIR / "snapshots"
LOGS_DIR: Path = BASE_DIR / "logs"
DB_PATH: Path = DATA_DIR / "netrix.db"
CAMERAS_CONFIG_PATH: Path = DATA_DIR / "cameras.json"
VAULT_PATH: Path = DATA_DIR / "credentials.vault.json"

# Station multi-camera & retention defaults
MAX_CONCURRENT_CAMERAS = 4
DEFAULT_LIVE_FRAME_STRIDE = 2
DEFAULT_SNAPSHOT_RETENTION_DAYS = 14

APP_TITLE = "NETRIX"
APP_SUBTITLE = "Intelligent Video Analytics & Object Tracking"
ANALYTICS_DISCLAIMER = (
    "NETRIX is an analytics demonstrator—not an identity system. "
    "No facial recognition, biometrics, license-plate reading, or person profiling is performed. "
    "Traffic events are candidate alerts for human review only."
)

# Video input & validation (FR-01)
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MIN_VIDEO_SIZE_BYTES = 256
MAX_VIDEO_SIZE_MB = 500
MAX_VIDEO_SIZE_BYTES = MAX_VIDEO_SIZE_MB * 1024 * 1024

# Detection defaults (FR-02)
AVAILABLE_MODELS = ("yolo11n.pt", "yolov8n.pt", "yolo11s.pt", "yolov8s.pt")
DEFAULT_MODEL_NAME = "yolo11n.pt"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640

# Supported COCO classes for general & traffic analytics
COCO_ANALYTICS_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
)
VEHICLE_CLASSES = frozenset({"car", "motorcycle", "bus", "truck", "bicycle"})

# Tracking & trajectory defaults (FR-03)
DEFAULT_TRAJECTORY_LENGTH = 30
DEFAULT_TRACK_BUFFER = 30

# Zone, counting & event defaults (FR-04, FR-05, FR-06)
DEFAULT_EVENT_COOLDOWN_SEC = 5.0
DEFAULT_OCCUPANCY_WARN_THRESHOLD = 5
DEFAULT_OCCUPANCY_HIGH_THRESHOLD = 10
DEFAULT_TEMPORAL_CONFIRM_FRAMES = 3

# Live stream defaults (FR-08)
DEFAULT_STREAM_TIMEOUT_SEC = 8.0
DEFAULT_RECONNECT_DELAY_SEC = 2.0
DEFAULT_MAX_RECONNECT_ATTEMPTS = 5
DEFAULT_FRAME_QUEUE_SIZE = 2
DEFAULT_STALE_FRAME_THRESHOLD_SEC = 3.0

# Traffic analytics defaults (FR-09)
DEFAULT_CONGESTION_THRESHOLD = 6
DEFAULT_WRONG_WAY_MIN_DISPLACEMENT = 0.03
DEFAULT_WRONG_WAY_ALIGNMENT_THRESHOLD = -0.45

# UI Theme palette
THEME_COLORS = {
    "bg_primary": "#0B1120",
    "bg_secondary": "#111827",
    "bg_card": "#162032",
    "border": "#1E293B",
    "text_primary": "#F8FAFC",
    "text_muted": "#94A3B8",
    "accent_cyan": "#06B6D4",
    "accent_teal": "#14B8A6",
    "status_ok": "#10B981",
    "status_warn": "#F59E0B",
    "status_alert": "#EF4444",
}


@dataclass(frozen=True)
class DetectionConfig:
    """Configuration parameters for YOLO object detection."""

    model_name: str = DEFAULT_MODEL_NAME
    confidence: float = DEFAULT_CONFIDENCE
    iou: float = DEFAULT_IOU
    imgsz: int = DEFAULT_IMAGE_SIZE
    classes: Tuple[str, ...] = field(default_factory=tuple)
    device: str = "auto"


@dataclass(frozen=True)
class AnalyticsConfig:
    """Configuration parameters for counting, zones, events, and traffic rules."""

    occupancy_warn_threshold: int = DEFAULT_OCCUPANCY_WARN_THRESHOLD
    occupancy_high_threshold: int = DEFAULT_OCCUPANCY_HIGH_THRESHOLD
    event_cooldown_sec: float = DEFAULT_EVENT_COOLDOWN_SEC
    temporal_confirm_frames: int = DEFAULT_TEMPORAL_CONFIRM_FRAMES
    save_snapshots: bool = False
    congestion_threshold: int = DEFAULT_CONGESTION_THRESHOLD
