# C-UAS Unified (`c-uas-unified`)

Edge Counter-UAS perception, multi-target tracking, state supervision, and MAVLink guidance pipeline for NVIDIA Jetson Orin and Pixhawk flight controllers.

## Components
- **Capture (`core/capture.py`)**: Thread-safe `FrameRingBuffer` with live camera/video ingestion (`argus://0` or video/webcam source) and synthetic simulation (`--mock`).
- **Detection & Classification (`core/inference.py`, `run_cuas.py`)**: YOLO11n TensorRT detector (`best.engine`) and MobileNetV3 ONNX classifier (`mobilenetv3_bird_drone.onnx`) with EMA confidence smoothing.
- **Tracking & Range (`core/tracker.py`, `core/estimator.py`, `core/depth_estimator.py`)**: Kalman tracker (`BBoxKalmanTracker`), sticky-target selection, geometric range estimation, 3D ray projection, and optional monocular depth estimation.
- **Supervisor (`core/supervisor.py`)**: State machine (`PREVIEW_SCAN` -> `TRACKING` -> `READY` -> `ACTIVE` / `FAULT`) with dwell timers, coasting, and dropout lock-holds.
- **MAVLink Follower (`core/mavlink_follower.py`)**: Clamped body-frame velocity (`vx`, `vy`, `vz`) and yaw-rate (`SET_POSITION_TARGET_LOCAL_NED`) controller gated by standoff rules, pilot override, and `--engage`.
- **Dashboard (`dashboard/app.py`)**: Non-blocking FastAPI + Uvicorn server (`0.0.0.0:8080`) with concurrent `/video_feed` streaming and `/ws/telemetry`.

## Quick Start
bash
PYTHONPATH=. python run_cuas.py 

--source argus://0 

--detector runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engine 

--classifier runs/classifier/mobilenetv3_bird_drone.onnx 

--mavlink-dry-run 

--device 0

