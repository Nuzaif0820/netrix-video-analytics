<p align="center">
  <img src="assets/logo/netrix_banner.png" alt="NETRIX Intelligent Video Analytics" width="760">
</p>

# NETRIX — Intelligent Video Analytics & Object Tracking

Modular Python computer-vision platform for offline video detection, **ByteTrack** multi-object tracking, unique-track counting, frame-relative virtual line & polygon zone analytics, SQLite event persistence with CSV export, and an experimental live traffic-camera monitoring mode built with **Ultralytics YOLO**, **OpenCV**, **Streamlit**, and **Plotly**.

> **Responsible-Use & Traffic-Demo Disclaimer:**  
> NETRIX is an **analytics demonstrator—not an identity system**. It performs **no facial recognition, biometrics, emotion inference, license-plate reading (ALPR), or person profiling**. Track IDs are short-term association labels only. All traffic-camera alerts (`wrong_way_candidate`, `stop_line_candidate`, `red_light_candidate`, `congestion_candidate`) are **experimental candidate alerts for human review**—never legal determinations, evidence, or automated enforcement.

---

## Features

### Core Analytics (MVP)
- **Validated Video Input (`FR-01`):** Validates uploaded files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) by decoding via OpenCV—rejecting empty, corrupt, unreadable, or oversized files and displaying resolution, FPS, frame count, duration, and codec.
- **YOLO Object Detection (`FR-02`):** Cached Ultralytics YOLO wrapper (`yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`) with configurable confidence, class filtering, malformed-box filtering, and graceful handling of missing weights or inference errors.
- **ByteTrack Multi-Object Tracking (`FR-03`):** Persistent frame-to-frame track IDs, short trajectory trails, and lost-track lifecycle management.
- **Unique-Track Counting (`FR-04`):** Separates per-frame detections from deduplicated unique-track counts across classes.
- **Dashboard & Persistence (`FR-06`, `FR-07`):** Dark charcoal/navy Streamlit dashboard with Start / Pause / Resume / Stop / Reset controls, real-time KPIs, interactive Plotly charts, SQLite storage (`analysis_sessions`, `camera_sources`, `events`, `aggregates`), human-review status updates, and CSV export.

### Spatial, Live Camera & Station Deployment (Phase 2 & Field Readiness)
- **Multi-Camera Village Station Console:** Background `MultiCameraManager` runs up to 4 local USB/RTSP cameras concurrently across tabs with per-camera frame stride, stream health metrics, and live grid previews.
- **Encrypted Local Credential Vault:** Camera RTSP URLs and passwords are encrypted at rest via **Windows DPAPI** (`core/credentials.py` -> `data/credentials.vault.json`) and never stored in plaintext in SQLite or logs.
- **Visual Calibration Studio:** Capture a live calibration frame, select station presets (*Village Entry*, *Two-Way Road*, *One-Way Approach + Stop Line*, *Restricted Zone*), preview polygons/lines/direction vectors before starting, and persist calibration per camera.
- **Operator Event Triage & Shift Reports:** Review saved evidence snapshots, record officer ID, disposition, and review notes in SQLite, purge expired snapshots by retention days, and export **CSV** or **HTML Shift Handover Reports**.
- **Virtual Line Crossing & Polygon Zones:** Direction-aware crossing counts with deduplication, temporal confirmation, cooldowns, and normal/warning/high occupancy thresholds.
- **Experimental Traffic Rules (`FR-09`):** Calibrated lane polygons with expected flow vectors, wrong-way candidates (temporally confirmed), stop-line crossing candidates, lane congestion/queue proxy, and optional validated signal-state gating.

---

## Dashboard Preview

<p align="center">
  <img src="assets/screenshots/dashboard_overview.png" alt="NETRIX Dashboard Overview" width="760">
</p>

---

## System Architecture

```mermaid
flowchart LR
    A["Video File / Webcam / RTSP"] --> B["Input Validation & LiveStreamReader"]
    B --> C["OpenCV Frame Decoding"]
    C --> D["YOLO Detector (Ultralytics)"]
    D --> E["ByteTrack Tracker & Trajectories"]
    E --> F["ObjectCounter (Unique + Virtual Lines)"]
    E --> G["ZoneManager (Polygons & Occupancy)"]
    E --> H["TrafficRuleEvaluator (Experimental)"]
    F --> I["EventEngine (Cooldown & Deduplication)"]
    G --> I
    H --> I
    I --> J["SQLite Repository & CSV Export"]
    J --> K["Streamlit + Plotly Dashboard"]
```

---

## Repository Structure

```text
netrix-video-analytics/
├── app.py                     # Main Streamlit entrypoint
├── config.py                  # Paths, defaults, thresholds, and theme palette
├── requirements.txt           # Python dependencies
├── README.md
├── .gitignore
├── core/
│   ├── detector.py            # Cached YOLO wrapper & box validation
│   ├── tracker.py             # ByteTrack integration & trajectory state
│   ├── video_processor.py     # Offline video processing & playback controls
│   ├── live_stream.py         # Background webcam/RTSP reader & health metrics
│   ├── geometry.py            # 2D polygon, line crossing & direction math
│   ├── counter.py             # Unique-track & directional line counting
│   ├── zone_manager.py        # Polygon occupancy, temporal confirm & cooldowns
│   ├── traffic_rules.py       # Experimental wrong-way, stop-line, signal & queue rules
│   ├── analytics.py           # Unified pipeline & time-series history
│   └── event_engine.py        # Event deduplication, cooldown & optional snapshots
├── database/
│   ├── db.py                  # SQLite schema & WAL connection manager
│   └── repository.py          # Parameterized CRUD & CSV export
├── ui/
│   ├── dashboard.py           # Overview, Video Analysis, Event History, Settings
│   ├── live_monitor.py        # Live Camera & Traffic Calibration screen
│   ├── components.py          # Header, KPI cards, legend & event table
│   ├── charts.py              # Plotly analytics charts
│   └── styles.py              # Dark charcoal/navy + cyan/teal CSS theme
├── utils/
│   ├── validation.py          # Decode-based video checks & URL sanitization
│   ├── logging_config.py      # Credential-redacting log filter
│   └── helpers.py             # Temp upload cleanup & visual helpers
├── assets/logo/               # NETRIX icon and banner assets
├── data/.gitkeep              # Local runtime DB/uploads/snapshots (gitignored)
├── models/.gitkeep            # Local YOLO weights (gitignored)
└── tests/                     # 33 unit & end-to-end pytest tests
```

---

## Setup & Usage (Windows-First)

1. **Create and activate a virtual environment (Python 3.11+):**
   ```powershell
   git clone https://github.com/Nuzaif0820/netrix-video-analytics.git
   cd netrix-video-analytics
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Launch the Station Console (Windows one-click or CLI):**
   Double-click `launch_netrix.bat` or run:
   ```powershell
   streamlit run app.py
   ```
   *(Optional RTX / NVIDIA GPU acceleration: run `powershell -ExecutionPolicy Bypass -File scripts\enable_gpu.ps1`. On first inference run, Ultralytics downloads the selected YOLO weights locally; weight files are excluded from Git.)*

3. **Run the automated test suite (no model weights required):**
   ```powershell
   pytest -v
   ```

---

## Measured Performance & Test Summary

- **Automated Tests:** `37 passed` (`tests/test_camera_manager.py`, `tests/test_counter.py`, `tests/test_credentials.py`, `tests/test_database.py`, `tests/test_detector.py`, `tests/test_end_to_end.py`, `tests/test_events.py`, `tests/test_geometry.py`, `tests/test_streams.py`, `tests/test_tracker.py`, `tests/test_traffic_rules.py`, `tests/test_validation.py`, `tests/test_video_processor.py`, `tests/test_zones.py`) using synthetic coordinates, fake stream captures, and mocked detections.
- **Measured CPU Benchmark:**
  - **Model:** `yolo11n.pt` + ByteTrack + `AnalyticsEngine`
  - **Device:** CPU baseline (`torch 2.15.0+cpu`, Python 3.14.3, Windows)
  - **Resolution / Stream Count:** `640x480`, 1 stream, 15 measured frames after warmup
  - **Average Inference Time:** `88.84 ms / frame`
  - **End-to-End Pipeline Throughput:** `5.52 FPS`

---

## Known Limitations & Privacy Guardrails

- **CPU Throughput:** Real-time 30 FPS performance is not guaranteed on CPU-only hardware; NETRIX always reports measured FPS, inference latency, and dropped-frame counters.
- **Occlusion & Perspective:** Bounding-box reference points (`bottom_center`) can lose accuracy under heavy crowd occlusion, low light, rain, glare, or extreme camera angles.
- **Camera Calibration:** Polygon zones, virtual lines, lane directions, stop-lines, and optional signal regions are view-specific and must be recalibrated whenever camera position or zoom changes.
- **RTSP Compatibility:** RTSP reliability depends on OpenCV/FFmpeg codec support (H.264/H.265) and local network access. Credentials are stripped from logs, UI status, and SQLite (`sanitized_url`).
- **Privacy:** Local processing is preferred; demo clips should use authorized footage with sensitive faces or plates redacted before publishing.
