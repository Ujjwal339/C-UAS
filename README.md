<h1 align="center">🛰️ C-UAS Unified</h1>

<p align="center">
  <b>Edge Counter-UAS perception, multi-target tracking, state supervision &amp; MAVLink autonomous guidance</b><br>
  Built for <b>NVIDIA Jetson Orin</b> companion computers paired with <b>Pixhawk (PX4 / ArduPilot)</b> flight controllers.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Jetson" src="https://img.shields.io/badge/NVIDIA-Jetson%20Orin-76B900?logo=nvidia&logoColor=white">
  <img alt="YOLO11n" src="https://img.shields.io/badge/Detector-YOLO11n%20%7C%20TensorRT-orange">
  <img alt="Classifier" src="https://img.shields.io/badge/Classifier-MobileNetV3-blue">
  <img alt="MAVLink" src="https://img.shields.io/badge/MAVLink-PX4%20%7C%20ArduPilot-red">
  <img alt="FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-009688?logo=fastapi&logoColor=white">
</p>

<p align="center">
  <img src="<img width="1600" height="933" alt="architecture" src="[https://github.com/user-attachments/assets/8c9733f7-e413-4c33-a293-a6ea04be60c0](https://github.com/Ujjwal339/C-UAS/blob/main/runs/visual_check/architecture.svg)" />
" alt="C-UAS Unified architecture and data flow" width="900">
</p>

---

## 📑 Table of Contents

1. [System Overview](#-system-overview)
2. [Architecture & Data Flow](#-architecture--data-flow)
3. [Sample Detections](#-sample-detections)
4. [Repository Structure](#-repository-structure)
5. [Core Modules](#-core-modules)
6. [Configuration Files](#-configuration-files)
7. [Multi-Client Web Dashboard](#-multi-client-web-dashboard)
8. [Installation & Setup](#-installation--setup)
9. [Running the Pipeline](#-running-the-pipeline)
10. [Training & Evaluation Scripts](#-training--evaluation-scripts)
11. [Testing](#-testing)
12. [Safety Protocols & Pre-Flight Checklist](#-safety-protocols--pre-flight-checklist)

---

## 🔍 System Overview

`c-uas-unified` runs real-time aerial target detection, fine-grained bird/drone classification, Kalman filtering, 3D range estimation, and closed-loop body-frame velocity guidance directly on edge hardware.

| Capability | Details |
|---|---|
| **Low-latency video ingestion** | MIPI CSI cameras via GStreamer/Argus (`argus://0`, e.g. IMX477), USB/V4L2 cameras, recorded video files, and a synthetic `--mock` generator |
| **Two-stage perception** | **Detector:** TensorRT-accelerated **YOLO11n** (`best.engine`) for fast bounding-box localization.<br>**Classifier:** **MobileNetV3** (`mobilenetv3_bird_drone.onnx`), a 3-class (`bird` / `clutter` / `drone`) ROI classifier with EMA temporal smoothing to suppress false positives |
| **Multi-target tracking** | 8-state bounding-box Kalman filter (`BBoxKalmanTracker`) with velocity/acceleration prediction, coasting through brief occlusions, and closest-target priority lock with sticky hysteresis |
| **Range & 3D ray estimation** | Geometric pinhole wingspan range estimation, 3D bearing-ray projection, and optional monocular depth estimation (`core/depth_estimator.py`) |
| **Deterministic state machine** | `CUASSupervisor` enforces dwell timers, confidence gates, and lock-hold timeouts across `PREVIEW_SCAN`, `TRACKING`, `READY`, `ACTIVE`, and `FAULT` |
| **Safety-gated MAVLink follower** | Clamped body-frame velocity (`vx`, `vy`, `vz`) and yaw-rate setpoints (`SET_POSITION_TARGET_LOCAL_NED`) over serial/UDP, protected by minimum standoff enforcement, pilot mode-switch override detection, and an explicit `--engage` flag |
| **Concurrent multi-client HUD** | Non-blocking FastAPI + Uvicorn server (`0.0.0.0:8080`) streaming annotated MJPEG video (`/video_feed`) and WebSocket telemetry (`/ws/telemetry`) to multiple simultaneous clients |

---

## 🧭 Architecture & Data Flow

The diagram at the top of this README shows the full pipeline. The same flow in text form:

```text
+-----------------------------------------------------------------------------+
|                        NVIDIA Jetson Orin (Edge Compute)                    |
|                                                                             |
|  [IMX477 / Video / Mock]                                                    |
|            |                                                                |
|            v                                                                |
|  [FrameRingBuffer] ---> [YOLO11n TensorRT] ---> [MobileNetV3 ONNX]          |
|  (core/capture.py)      (core/inference.py)     (3-Class + EMA Filter)      |
|                                                         |                   |
|                                                         v                   |
|  [FastAPI Dashboard] <--- [HUD Overlay] <--- [BBoxKalmanTracker + Range]    |
|  (dashboard/app.py)                           (core/tracker.py, estimator)  |
|   |-- /video_feed (Async MJPEG)                         |                   |
|   |-- /ws/telemetry (WebSocket)                         v                   |
|   +-- /api/event (POST)                      [CUASSupervisor FSM]           |
|                                               (core/supervisor.py)          |
|                                                         |                   |
|                                                         v                   |
|                                              [MAVLinkFollower Controller]   |
|                                               (core/mavlink_follower.py)    |
+---------------------------------------------------------|-------------------+
                                                          | pymavlink
                                                          | (SET_POSITION_TARGET_LOCAL_NED)
                                                          v
                                            +---------------------------+
                                            | Pixhawk Flight Controller |
                                            | (GUIDED / OFFBOARD Mode)  |
                                            +---------------------------+
```

---

## 🎯 Sample Detections

Annotated frames from the pipeline's visual verification run (`runs/visual_check/`). The detector keeps a lock on the target as it approaches, from a few pixels wide to filling a large part of the frame.

<table align="center">
  <tr>
    <td align="center"><img src="runs/visual_check/mavic_clip_snap_00030.jpg" width="200" alt="Far-range detection"></td>
    <td align="center"><img src="runs/visual_check/mavic_clip_snap_00120.jpg" width="200" alt="Mid-range detection"></td>
    <td align="center"><img src="runs/visual_check/mavic_clip_snap_00240.jpg" width="200" alt="Close-range detection"></td>
    <td align="center"><img src="runs/visual_check/mavic_clip_snap_00330.jpg" width="200" alt="Near-range detection"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Far range</b><br>small target acquired</sub></td>
    <td align="center"><sub><b>Mid range</b><br>tracked through cloud clutter</sub></td>
    <td align="center"><sub><b>Close range</b><br>airframe clearly resolved</sub></td>
    <td align="center"><sub><b>Near range</b><br>target fills the frame</sub></td>
  </tr>
</table>

<p align="center">
  <img src="runs/visual_check/mavic_clip_snap_00168.jpg" width="200" alt="Target with a bird flock in the frame"><br>
  <sub><b>Bird flock in frame</b>: the scene the MobileNetV3 bird/drone classifier is built to handle</sub>
</p>

---

## 🗂️ Repository Structure

```text
c-uas-unified/
├── run_cuas.py                        # Main CLI entrypoint launching pipeline runner & FastAPI server
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
├── docs/
│   ├── architecture.svg               # Architecture diagram (vector)
│   └── architecture.png               # Architecture diagram (raster, used in README)
├── configs/
│   ├── camera.yaml                    # Camera intrinsics, resolution, FOV, and reference wingspan
│   ├── mission_profile.yaml           # Standoff distances, velocity clamps, yaw gains, and MAVLink limits
│   └── supervisor.yaml                # FSM thresholds, dwell timers, coasting, and lock-hold parameters
├── core/
│   ├── capture.py                     # Thread-safe FrameRingBuffer, Argus/V4L2/file capture, mock source
│   ├── inference.py                   # YOLO11n TensorRT/ONNX detector & MobileNetV3 ROI classifier
│   ├── tracker.py                     # 8-state Kalman tracker, IoU/Mahalanobis association, coasting
│   ├── estimator.py                   # Pinhole range estimation & 3D camera-frame ray projection
│   ├── depth_estimator.py             # Optional monocular depth map estimation backend
│   ├── supervisor.py                  # Deterministic FSM (PREVIEW_SCAN -> TRACKING -> READY -> ACTIVE)
│   ├── mavlink_follower.py            # Clamped body-frame velocity/yaw controller & MAVLink interface
│   └── pipeline_runner.py             # Orchestrates capture, inference, tracking, FSM, MAVLink & HUD
├── dashboard/
│   └── app.py                         # Multi-client FastAPI + WebSocket HUD & async MJPEG streamer
├── tools/
│   └── render_detections.py           # Offline video/frame annotation and visual inspection utility
├── training/
│   ├── ingest_kaggle_bird_drone.py    # Dataset ingestion and class normalization
│   ├── prepare_detector_splits.py     # Train/val/test splitting for YOLO detector datasets
│   ├── train_yolo11n.py               # YOLO11n detector training & TensorRT/ONNX export
│   ├── train_detector.py              # General detector training wrapper
│   ├── eval_detector_test.py          # Detector precision/recall/mAP evaluation
│   ├── prepare_classifier_crops.py    # ROI crop extraction for bird/clutter/drone classification
│   ├── split_classifier_by_sequence.py# Sequence-aware train/val split preventing data leakage
│   ├── add_unlabeled_mavic_to_cls.py  # Pseudo-labeling / unlabeled drone sequence integration
│   ├── train_bird_cls.py              # MobileNetV3 3-class classifier training & ONNX export
│   ├── eval_false_alarms.py           # False-alarm benchmarking on non-drone/bird footage
│   └── eval_end_to_end.py             # Full-pipeline end-to-end replay & metrics evaluation
├── tests/
│   ├── test_pipeline_core.py          # Unit tests for ring buffer, tracker, estimator & supervisor
│   ├── test_high_speed_tracking.py    # High-velocity target motion & coasting recovery tests
│   └── test_mavlink_follower.py       # Standoff clamping, zero-command safety & pilot override tests
└── runs/
    └── visual_check/                  # Sample annotated visual verification frames
```

---

## ⚙️ Core Modules

### 1. Capture & Ring Buffer (`core/capture.py`)
- Implements `FrameRingBuffer` with thread-safe latest-frame retrieval (`frame_id`, `timestamp`, BGR image), so inference and web streaming never stall camera capture.
- Supports `argus://0` (Jetson CSI GStreamer pipeline), integer webcam indices (`0`, `1`), video paths (`.mp4`, `.avi`), and synthetic moving-target test frames (`--mock`).

### 2. Detection & Classification (`core/inference.py`)
- **Primary detector (YOLO11n):** runs TensorRT (`.engine`) or ONNX/PyTorch weights at edge frame rates to propose aerial bounding boxes.
- **Secondary classifier (MobileNetV3):** crops each candidate box, classifies it as `bird`, `clutter`, or `drone`, and applies per-track EMA probability smoothing to eliminate transient bird/background false triggers.

### 3. Multi-Target Tracking & Estimation (`core/tracker.py`, `core/estimator.py`, `core/depth_estimator.py`)
- **`BBoxKalmanTracker`:** tracks `[cx, cy, w, h, vx, vy, vw, vh]` across frames, predicting positions during brief detection dropouts (`is_coasting`) and ranking multiple targets by estimated proximity (`priority_rank`).
- **Range & ray estimation:** computes metric distance (`range_m`) from apparent bounding-box span and camera focal length (`configs/camera.yaml`), plus unit direction vectors in camera/body coordinates.

### 4. State Supervisor (`core/supervisor.py`)
Manages transitions across five states:

| State | Behavior |
|---|---|
| `PREVIEW_SCAN` | Scanning incoming frames; zero follower output |
| `TRACKING` | Candidate target acquired; verifying sustained drone classification confidence |
| `READY` | Confidence dwell timer satisfied (`ready_dwell_sec`); target locked (`locked_track_id`) and guidance setpoints computed |
| `ACTIVE` | Closed-loop following engaged (`active_dwell_sec` + `--engage` active) |
| `FAULT` | Pipeline, sensor, or MAVLink heartbeat error; immediately commands zero velocity |

### 5. MAVLink Follower (`core/mavlink_follower.py`)
Converts horizontal/vertical pixel errors and range delta into body-frame velocity commands (`vx_mps`, `vy_mps`, `vz_mps`) and `yaw_rate_deg_s`.

**Built-in safeguards:**
- Blocks forward closure (`vx <= 0`) whenever `range_m <= min_standoff_m`.
- Clamps all linear velocities and yaw rates to `configs/mission_profile.yaml` limits.
- Sends zero-velocity hold commands whenever the supervisor leaves `ACTIVE`, target lock is lost, or `--mavlink-dry-run` is active.
- Monitors flight controller heartbeats and yields immediately if the RC pilot switches out of `GUIDED` / `OFFBOARD` mode.

---

## 🛠️ Configuration Files

| File | Purpose |
|---|---|
| `configs/camera.yaml` | Image width/height, horizontal/vertical FOV, focal length, and assumed target wingspan (m) for range estimation |
| `configs/mission_profile.yaml` | Target standoff distance, minimum safety standoff distance, max forward/lateral/vertical speeds (m/s), max yaw rate (deg/s), and PID gains |
| `configs/supervisor.yaml` | Minimum drone confidence thresholds, READY/ACTIVE dwell durations, max coasting frames, and sticky target lock-hold timeout |

---

## 🖥️ Multi-Client Web Dashboard

`dashboard/app.py` serves a responsive browser HUD on `0.0.0.0:8080`.

| Endpoint | Description |
|---|---|
| `GET /` | Full operator HUD: live annotated video, supervisor state banner, target classification & confidence, estimated range, standoff warning badge, real-time velocity/yaw setpoints, multi-target priority list, system FPS/GPU health, and IST-timestamped event logs |
| `GET /video_feed` | Non-blocking async MJPEG stream (`multipart/x-mixed-replace`) yielding deduplicated JPEG frames with `await asyncio.sleep(0.04)`, so multiple laptops, tablets, or phones can view the stream concurrently without blocking Uvicorn |
| `WS /ws/telemetry` | Independent per-client WebSocket pushing JSON telemetry and the latest 50 supervisor events at 5 Hz |
| `POST /api/event` | Lets operators stamp timestamped test markers into the live event log from the HUD |

Open `http://<JETSON_IP>:8080/` (over LAN or Tailscale, for example) from one or several devices at the same time.

---

## 📦 Installation & Setup

### Prerequisites
- **Hardware:** NVIDIA Jetson Orin (Nano / NX / AGX) with JetPack 6.x (CUDA, TensorRT, GStreamer), and an optional Pixhawk flight controller over USB (`/dev/ttyACM0`) or UART (`/dev/ttyTHS1`).
- **Python:** 3.10+

### Environment installation

```bash
git clone https://github.com/Ujjwal339/C-UAS.git
cd C-UAS

python3 -m venv cuas-venv
source cuas-venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On NVIDIA Jetson, install NVIDIA's JetPack-compatible PyTorch / ONNX Runtime wheels if hardware CUDA/TensorRT execution providers are required.

---

## ▶️ Running the Pipeline

### 1. Synthetic simulation mode (no camera or flight controller required)

```bash
PYTHONPATH=. python run_cuas.py --mock --mavlink-dry-run
```

### 2. Live IMX477 camera + TensorRT bench dry-run (no MAVLink transmission)

```bash
PYTHONPATH=. python run_cuas.py \
  --source argus://0 \
  --detector runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engine \
  --classifier runs/classifier/mobilenetv3_bird_drone.onnx \
  --mavlink-dry-run \
  --device 0
```

### 3. Live MAVLink bench / tethered test (propellers removed)

```bash
PYTHONPATH=. python run_cuas.py \
  --source argus://0 \
  --detector runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.engine \
  --classifier runs/classifier/mobilenetv3_bird_drone.onnx \
  --mavlink /dev/ttyACM0 \
  --engage \
  --device 0
```

### Accessing the dashboard
Open `http://<JETSON_IP>:8080/` from any device on the same network.

---

## 🧪 Training & Evaluation Scripts

The `training/` directory contains the full dataset preparation, model training, and offline evaluation pipeline.

**Detector training & export**
```bash
python training/prepare_detector_splits.py
python training/train_yolo11n.py
python training/eval_detector_test.py
```

**3-class classifier (bird / clutter / drone) training**
```bash
python training/prepare_classifier_crops.py
python training/split_classifier_by_sequence.py
python training/train_bird_cls.py
```

**End-to-end & false-alarm benchmarking**
```bash
python training/eval_false_alarms.py
python training/eval_end_to_end.py
```

---

## ✅ Testing

Run the automated unit and safety test suite with `pytest`:

```bash
PYTHONPATH=. pytest -v tests/
```

| Test file | Coverage |
|---|---|
| `tests/test_pipeline_core.py` | `FrameRingBuffer`, Kalman tracker initialization/updates, geometric range math, and `CUASSupervisor` state transitions |
| `tests/test_high_speed_tracking.py` | Target association and coasting recovery under rapid frame-to-frame motion |
| `tests/test_mavlink_follower.py` | Velocity clamping, minimum standoff blocking, zero-command fallback on target loss, and manual pilot override handling |

---

## ⚠️ Safety Protocols & Pre-Flight Checklist

> **Warning:** This software can command a real aircraft. Follow every step below before enabling live MAVLink output.

- [ ] **Propellers off for bench tests.** Always remove propellers before connecting a flight battery or running `--mavlink ... --engage` indoors.
- [ ] **Verify motor & frame orientation.** Confirm body-frame `vx` (forward), `vy` (right), `vz` (down), and yaw signs in `MAVLINK: DRY-RUN` on the HUD before enabling live output.
- [ ] **RC manual override.** Configure an RC transmitter mode switch to `LOITER` or `STABILIZE` so the safety pilot can immediately override `GUIDED` / `OFFBOARD` commands at any time.
- [ ] **Standoff verification.** Confirm `min_standoff_m` in `configs/mission_profile.yaml` is set appropriately for your airframe and test range.

---

<p align="center">
  Built by <a href="https://github.com/Ujjwal339">Ujjwal</a> · B.Tech ECE, IIIT Manipur
</p>
