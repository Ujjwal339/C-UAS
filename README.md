# C-UAS Unified (`c-uas-unified`)

Edge Counter-Unmanned Aircraft System (Counter-UAS) perception, multi-target tracking, state supervision, and autonomous MAVLink guidance pipeline designed for **NVIDIA Jetson Orin** and **Pixhawk** flight controllers.

---

## Overview

`c-uas-unified` executes an end-to-end sense-track-decide-act loop at the tactical edge:

1. **Video Ingestion:** Captures live frames from an IMX477 CSI camera (`argus://0`), V4L2 camera, recorded video, or synthetic simulation (`--mock`) into a thread-safe `FrameRingBuffer`.
2. **Two-Stage Aerial Perception:**
   - **Stage 1 (Detection):** Real-time object detection via a TensorRT-optimized **YOLO11n** engine (`best.engine`).
   - **Stage 2 (Verification):** Crop-level **MobileNetV3** ONNX classifier (`mobilenetv3_bird_drone.onnx`) distinguishing `drone`, `bird`, and `clutter` with exponential moving average (EMA) confidence smoothing to suppress avian false positives.
3. **Multi-Target Kalman Tracking & Range Estimation:** Associates detections across frames using an 8-state bounding-box Kalman filter (`BBoxKalmanTracker`), estimates target range and 3D bearing via pinhole geometry (`estimator.py`) or optional monocular depth (`depth_estimator.py`), and ranks threats by closest standoff distance.
4. **Deterministic State Supervision:** Transitions across `PREVIEW_SCAN` -> `TRACKING` -> `READY` -> `ACTIVE` (or `FAULT`) using dwell timers, confidence thresholds, coasting, and dropout lock-holds.
5. **Clamped MAVLink Guidance:** Emits body-frame velocity (`vx`, `vy`, `vz`) and yaw-rate commands (`SET_POSITION_TARGET_LOCAL_NED`) via `pymavlink`, strictly gated by minimum standoff distance, velocity/yaw clamps, pilot RC mode overrides, and explicit `--engage` arming.
6. **Multi-Client Web HUD:** Serves an asynchronous FastAPI + Uvicorn telemetry and MJPEG video dashboard (`0.0.0.0:8080`) accessible simultaneously from multiple browsers/devices over LAN or Tailscale.

---

## Repository Structure

```text
c-uas-unified/
├── run_cuas.py                      # Main CLI entrypoint orchestrating capture, inference, tracking, MAVLink, and HUD
├── requirements.txt                 # Python runtime dependencies
├── configs/
│   ├── camera.yaml                  # Camera resolution, FOV, focal/sensor calibration parameters
│   ├── mission_profile.yaml         # Standoff distances, velocity/yaw limits, and guidance gains
│   └── supervisor.yaml              # State machine dwell times, confidence gates, and coasting thresholds
├── core/
│   ├── capture.py                   # Threaded frame grabber (Argus/V4L2/file/mock) & FrameRingBuffer
│   ├── inference.py                 # YOLO11n TensorRT detector & MobileNetV3 ONNX ROI classifier
│   ├── tracker.py                   # 8-state BBoxKalmanTracker & closest-target priority selection
│   ├── estimator.py                 # Geometric wingspan range & 3D ray projection
│   ├── depth_estimator.py           # Optional monocular depth estimation module
│   ├── supervisor.py                # Deterministic state machine & safety interlock supervisor
│   ├── mavlink_follower.py          # Clamped body-frame velocity/yaw MAVLink setpoint controller
│   └── pipeline_runner.py           # End-to-end threaded runtime loop & HUD frame annotation
├── dashboard/
│   └── app.py                       # Non-blocking FastAPI app (/video_feed async MJPEG & /ws/telemetry)
├── training/
│   ├── ingest_kaggle_bird_drone.py  # Dataset ingestion & normalization utilities
│   ├── prepare_detector_splits.py   # Train/val/test split preparation for aerial detector
│   ├── train_yolo11n.py             # YOLO11n detector training & TensorRT export pipeline
│   ├── train_detector.py            # Detector training wrapper
│   ├── prepare_classifier_crops.py  # ROI crop extraction for bird/drone/clutter classification
│   ├── split_classifier_by_sequence.py # Sequence-aware train/val splitting to prevent leakage
│   ├── add_unlabeled_mavic_to_cls.py   # Semi-automated dataset expansion for Mavic sequences
│   ├── train_bird_cls.py            # MobileNetV3 classifier training & ONNX export
│   ├── eval_detector_test.py        # Detector precision/recall/mAP evaluation
│   ├── eval_false_alarms.py         # Avian & background false-alarm benchmarking
│   └── eval_end_to_end.py           # Full pipeline evaluation across test clips
├── tools/
│   └── render_detections.py         # Offline bounding-box and telemetry video renderer
├── tests/
│   ├── test_pipeline_core.py        # Unit tests for ring buffer, tracker, estimator, and supervisor
│   ├── test_high_speed_tracking.py  # Stress tests for fast-moving targets and coasting recovery
│   └── test_mavlink_follower.py     # Unit tests for standoff clamping, rate limits, and pilot override
└── runs/
    └── visual_check/                # Sample annotated inference frames (mavic_clip_snap_*.jpg)
Installation & Setup1. Create Virtual EnvironmentBashpython3 -m venv cuas-venv
source cuas-venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
2. Model Weights PlacementLarge model binaries (.engine, .onnx, .pt, .pth) are excluded from Git tracking via .gitignore. Place or export your trained weights into the expected paths:Detector (TensorRT): runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engineClassifier (ONNX): runs/classifier/mobilenetv3_bird_drone.onnxUsage1. Synthetic Simulation (No Camera or Flight Controller Required)BashPYTHONPATH=. python run_cuas.py --mock --mavlink-dry-run
2. Live Camera Bench Test (MAVLink Dry-Run)Runs IMX477 capture (argus://0), TensorRT detection, ONNX classification, and the web HUD without transmitting MAVLink motion commands:BashPYTHONPATH=. python run_cuas.py \
  --source argus://0 \
  --detector runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engine \
  --classifier runs/classifier/mobilenetv3_bird_drone.onnx \
  --mavlink-dry-run \
  --device 0
3. Live MAVLink Guidance Mode (Propellers Removed for Bench Testing)Connects to the Pixhawk flight controller over /dev/ttyACM0 and enables active setpoint output (--engage):BashPYTHONPATH=. python run_cuas.py \
  --source argus://0 \
  --detector runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engine \
  --classifier runs/classifier/mobilenetv3_bird_drone.onnx \
  --mavlink /dev/ttyACM0 \
  --engage \
  --device 0
Common CLI FlagsFlagDefaultDescription--sourceargus://0Video source (argus://0, V4L2 device index, or .mp4 path)--mockFalseRun synthetic target generator instead of hardware camera--detector(config/CLI)Path to YOLO11n .engine or .pt weights--classifier(config/CLI)Path to MobileNetV3 .onnx classifier--mavlinkNoneSerial/UDP MAVLink endpoint (e.g., /dev/ttyACM0, udp:127.0.0.1:14550)--mavlink-dry-runFalseCompute follower commands without transmitting MAVLink packets--engageFalseAuthorize live SET_POSITION_TARGET_LOCAL_NED velocity transmission--device0CUDA device index for inferenceMulti-Client Web DashboardOnce run_cuas.py is running, open the dashboard from any browser on your local network or Tailscale mesh:Plaintexthttp://<JETSON_IP>:8080/
Live Annotated Stream (/video_feed): Non-blocking async MJPEG stream supporting multiple concurrent viewers across laptops, tablets, and mobile browsers.Real-Time Telemetry (/ws/telemetry): Live WebSocket feed displaying state transitions, target class/confidence, estimated range, standoff safety alerts, velocity setpoints (vx, vy, vz, yaw_rate), multi-target priority queue, and supervisor logs.Operator Controls: Pause/resume video stream per client and stamp operator markers (POST /api/event) into the live event log.Running TestsRun the automated unit and safety verification suite before field deployment:Bashcd c-uas-unified
PYTHONPATH=. pytest -v tests/
Safety & Operational GuidelinesPropellers Off on Bench: Always remove all propellers before running with --mavlink and --engage on the bench.RC Override Priority: Configure a physical transmitter switch for LOITER or STABILIZE mode; MAVLinkFollower immediately yields control if the pilot exits GUIDED mode.Standoff & Velocity Clamps: Never disable minimum standoff distance checks or body-frame velocity/yaw rate saturation limits in configs/mission_profile.yaml.
---
