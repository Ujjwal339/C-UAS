# C-UAS Unified (`c-uas-unified`)

An edge-based **Counter-Unmanned Aircraft System (C-UAS) perception and
monitoring pipeline** for aerial-object detection, bird/clutter
rejection, multi-object tracking, range estimation, state supervision,
and operator situational awareness.

The project is designed for development on an Ubuntu laptop with an
NVIDIA GPU and eventual edge deployment on an NVIDIA Jetson Orin
companion computer. The repository also contains interfaces and
configuration intended for integration with a Pixhawk-based test
platform. This README documents the perception, monitoring, and
bench-testing scope; it does not provide instructions for autonomous
interception or close-proximity pursuit.

------------------------------------------------------------------------

## Table of Contents

1.  [Project Overview](#project-overview)
2.  [Current Development Status](#current-development-status)
3.  [System Architecture](#system-architecture)
4.  [Repository Structure](#repository-structure)
5.  [Core Modules](#core-modules)
6.  [Configuration](#configuration)
7.  [Dashboard](#dashboard)
8.  [Installation](#installation)
9.  [Running the Perception Pipeline](#running-the-perception-pipeline)
10. [Training and Evaluation](#training-and-evaluation)
11. [Testing](#testing)
12. [Safety and Limitations](#safety-and-limitations)
13. [Roadmap](#roadmap)

------------------------------------------------------------------------

## Project Overview

`c-uas-unified` is a modular computer-vision pipeline intended to
identify and monitor aerial objects while reducing false detections
caused by birds and background clutter.

### Main capabilities

-   **Video ingestion:** Supports camera streams, USB/V4L2 sources,
    video files, and a synthetic `--mock` source.
-   **Two-stage perception:**
    -   YOLO11n proposes aerial-object bounding boxes.
    -   MobileNetV3 classifies candidate crops as `bird`, `clutter`, or
        `drone`.
-   **Temporal tracking:** An 8-state bounding-box Kalman filter
    maintains object tracks through short detection gaps.
-   **Geometric estimation:** Camera calibration and apparent target
    size can be used for approximate range and bearing estimation.
-   **State supervision:** A deterministic supervisor manages scan,
    tracking, readiness, and fault states using confidence and
    observation-freshness checks.
-   **Operator dashboard:** FastAPI provides an annotated MJPEG video
    stream and WebSocket telemetry.
-   **Development simulation:** CPU-compatible mock mode supports
    software testing without a camera or flight controller.

### Target platforms

  -----------------------------------------------------------------------
  Platform                            Intended role
  ----------------------------------- -----------------------------------
  Ubuntu laptop with NVIDIA RTX 4050  Model training, evaluation,
  (6 GB VRAM)                         integration, and development

  NVIDIA Jetson Orin Nano             Intended edge inference and
                                      monitoring platform

  Pixhawk / PX4 / ArduPilot           Flight-controller integration
                                      target for controlled, supervised
                                      testing
  -----------------------------------------------------------------------

The Jetson deployment and hardware-in-the-loop behavior should be
treated as pending until verified on the actual target hardware.

------------------------------------------------------------------------

## Current Development Status

  -----------------------------------------------------------------------
  Component                           Status
  ----------------------------------- -----------------------------------
  Detector dataset staging            Prepared

  Bird / clutter / drone classifier   Prepared
  dataset                             

  DJI Mavic dataset audit and         Implemented; dataset review pending
  crop-rescue utility                 

  YOLO11n detector training           In progress

  MobileNetV3-Small classifier        Script prepared; training pending
  training                            

  Capture and frame ring buffer       Implemented

  Kalman tracking                     Implemented

  Range and camera-ray estimation     Implemented

  Optional monocular-depth adapter    Implemented as an optional
                                      relative-depth component

  Supervisor state machine            Implemented

  FastAPI dashboard                   Reported as running locally

  CPU unit tests                      Reported as passing

  Held-out real-video evaluation      Pending

  Jetson performance validation       Pending
  -----------------------------------------------------------------------

Status reflects the project notes supplied for this README and should be
updated as new tests are completed.

------------------------------------------------------------------------

## System Architecture

``` text
Camera / Video / Mock Source
            |
            v
    Frame Ring Buffer
            |
            v
       YOLO11n Detector
            |
            v
   Candidate Bounding Boxes
            |
            v
   MobileNetV3 Classifier
   (bird / clutter / drone)
            |
            v
     Kalman Multi-Object
          Tracker
            |
            v
  Range / Bearing Estimation
            |
            v
     State Supervisor
            |
            +--------------------+
            |                    |
            v                    v
     Annotated Video       Telemetry / Events
            |                    |
            +---------+----------+
                      |
                      v
              FastAPI Dashboard
```

The perception and monitoring components are kept modular so that
capture, inference, tracking, estimation, and visualization can be
tested independently.

------------------------------------------------------------------------

## Repository Structure

``` text
c-uas-unified/
├── run_cuas.py
├── requirements.txt
├── README.md
├── configs/
│   ├── camera.yaml
│   ├── mission_profile.yaml
│   └── supervisor.yaml
├── core/
│   ├── capture.py
│   ├── inference.py
│   ├── tracker.py
│   ├── estimator.py
│   ├── depth_estimator.py
│   ├── supervisor.py
│   └── pipeline_runner.py
├── dashboard/
│   └── app.py
├── tools/
│   └── render_detections.py
├── training/
│   ├── ingest_kaggle_bird_drone.py
│   ├── prepare_detector_splits.py
│   ├── train_yolo11n.py
│   ├── train_detector.py
│   ├── eval_detector_test.py
│   ├── prepare_classifier_crops.py
│   ├── split_classifier_by_sequence.py
│   ├── add_unlabeled_mavic_to_cls.py
│   ├── train_bird_cls.py
│   ├── eval_false_alarms.py
│   └── eval_end_to_end.py
├── tests/
│   ├── test_pipeline_core.py
│   ├── test_high_speed_tracking.py
│   └── test_mavlink_follower.py
└── runs/
    └── visual_check/
```

Generated datasets, model weights, and exported engines may be stored
outside version control depending on their size and licensing. Check the
repository's `.gitignore` and dataset licenses before committing data or
model artifacts.

------------------------------------------------------------------------

## Core Modules

### 1. Capture and frame buffering --- `core/capture.py`

-   Thread-safe `FrameRingBuffer`.
-   Frame IDs and monotonic timestamps associate inference results with
    the correct source frame.
-   Supports camera, video-file, and synthetic input modes.
-   ROI extraction uses the corresponding frame ID to avoid mixing
    detections with a newer frame.

### 2. Detection and classification --- `core/inference.py`

-   YOLO11n provides candidate bounding boxes.
-   MobileNetV3 classifies candidate image regions into `bird`,
    `clutter`, and `drone`.
-   Temporal probability smoothing can reduce transient class changes.
-   Model formats and runtime providers depend on the installed
    environment and target hardware.

### 3. Tracking --- `core/tracker.py`

`BBoxKalmanTracker` uses an 8-element state representation:

``` text
[cx, cy, w, h, vx, vy, vw, vh]
```

The tracker estimates bounding-box position and size over time and can
coast through brief detection gaps. Tracking performance must be
evaluated on representative footage with known frame rates and target
motion.

### 4. Range and bearing estimation --- `core/estimator.py`

The estimator uses camera calibration and apparent object size to
produce an estimate with an explicit confidence/validity category. A
size-based estimate is only as reliable as the target-size prior, camera
calibration, and bounding-box quality.

### 5. Optional depth estimation --- `core/depth_estimator.py`

An asynchronous adapter for a monocular depth model is available.
Monocular depth output is relative depth unless independently
calibrated; it should not be treated as validated metric distance.

### 6. State supervision --- `core/supervisor.py`

The supervisor manages the perception pipeline's state and checks
confidence, dwell time, and observation freshness. The configured states
include scan, tracking, readiness, active, and fault/hold behavior.
Exact transition rules are defined in `configs/supervisor.yaml` and
should be verified against the current source code.

### 7. Pipeline orchestration --- `core/pipeline_runner.py`

Connects capture, inference, tracking, estimation, supervision, and
dashboard telemetry. `run_cuas.py` is the command-line entry point.

------------------------------------------------------------------------

## Configuration

Configuration is kept outside the Python source files.

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `configs/camera.yaml`               Image dimensions, camera
                                      intrinsics/FOV, mounting pose, and
                                      target-size assumptions

  `configs/mission_profile.yaml`      Runtime settings such as buffering,
                                      frame rate, and dashboard
                                      configuration

  `configs/supervisor.yaml`           Confidence thresholds, state dwell
                                      periods, and stale-observation
                                      timeouts
  -----------------------------------------------------------------------

Review the values for the actual camera and environment before relying
on any range or timing estimate. Example configuration values are not
substitutes for calibration.

------------------------------------------------------------------------

## Dashboard

`dashboard/app.py` provides a browser-based monitoring interface using
FastAPI, MJPEG, and WebSockets.

The documented endpoints are:

  Endpoint          Purpose
  ----------------- ----------------------------------
  `/`               Operator dashboard
  `/video_feed`     Annotated MJPEG video
  `/ws/telemetry`   Live telemetry and event updates
  `/api/event`      Operator event markers

The development configuration uses `127.0.0.1:8080`. If the server is
exposed on a LAN, restrict access to trusted devices and networks.

Open the dashboard locally at:

``` text
http://127.0.0.1:8080/
```

------------------------------------------------------------------------

## Installation

### Prerequisites

-   Ubuntu Linux
-   Python 3.10 or newer
-   Git
-   NVIDIA GPU for accelerated model training (optional for CPU
    mock/testing)
-   Camera hardware for live capture (optional)
-   JetPack-compatible dependencies when deploying to Jetson

### Clone and create an environment

``` bash
git clone https://github.com/Ujjwal339/c-uas-unified.git
cd c-uas-unified

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the repository URL or capitalization differs, use the exact clone URL
shown on the GitHub repository page.

For Jetson, install the NVIDIA-supported PyTorch, CUDA, TensorRT, and
ONNX Runtime packages compatible with the installed JetPack release. Do
not assume that desktop Linux wheels are compatible with Jetson.

------------------------------------------------------------------------

## Running the Perception Pipeline

### 1. CPU mock mode

Run the synthetic source without a camera:

``` bash
PYTHONPATH=. python run_cuas.py --mock
```

If the current CLI requires an explicit dry-run option for any
flight-controller interface, keep that interface disabled during
software-only testing.

### 2. Video-file input

``` bash
PYTHONPATH=. python run_cuas.py \
  --source path/to/video.mp4 \
  --detector path/to/best.pt \
  --classifier path/to/mobilenetv3_bird_drone.onnx
```

Confirm the supported command-line arguments with:

``` bash
python run_cuas.py --help
```

### 3. Camera input

For a supported USB camera, use its configured device index. On Jetson,
a CSI camera may use the source string configured by the capture backend
(for example, `argus://0`).

``` bash
PYTHONPATH=. python run_cuas.py \
  --source 0 \
  --detector path/to/best.pt \
  --classifier path/to/mobilenetv3_bird_drone.onnx
```

Camera source syntax can vary by backend. Verify it using
`run_cuas.py --help` and the current capture implementation.

------------------------------------------------------------------------

## Training and Evaluation

The `training/` directory contains dataset preparation, model training,
and evaluation scripts.

### Detector

``` bash
python training/prepare_detector_splits.py
python training/train_yolo11n.py
python training/eval_detector_test.py
```

### Classifier

``` bash
python training/prepare_classifier_crops.py
python training/split_classifier_by_sequence.py
python training/train_bird_cls.py
```

### False-alarm and end-to-end evaluation

``` bash
python training/eval_false_alarms.py
python training/eval_end_to_end.py
```

Use separate train, validation, and test data. Where images originate
from video, split by sequence or source video where possible to reduce
near-duplicate leakage across splits.

Report detector precision, recall, and mAP alongside classifier
per-class precision/recall and confusion matrices. For false-alarm
measurements, document the amount of negative-video time evaluated; a
count of clutter images alone is not a false-alarms-per-hour
measurement.

------------------------------------------------------------------------

## Testing

Run the CPU test suite:

``` bash
PYTHONPATH=. pytest -v tests/
```

The documented test modules cover:

-   Ring-buffer and pipeline behavior.
-   Kalman tracker initialization, updates, and coasting.
-   High-motion tracking cases.
-   Estimator and supervisor behavior.
-   Flight-controller interface safety checks, where supported by the
    local test implementation.

A passing unit-test suite does not establish safe or reliable real-world
flight behavior. Hardware-in-the-loop and controlled field validation
are separate activities.

------------------------------------------------------------------------

## Safety and Limitations

-   Begin with synthetic data and recorded video. Do not connect
    propellers or enable flight-controller outputs during initial
    software validation.
-   Keep any flight-controller integration disabled or in a verified
    dry-run mode during perception development.
-   Any physical test must be conducted in a legally authorized,
    controlled environment with an independent safety pilot and a
    readily accessible manual override.
-   Do not use unvalidated monocular depth or apparent-size estimates as
    safety-critical metric range.
-   Detection and classification can fail under motion blur, small
    apparent target size, occlusion, changing illumination, compression,
    and domain shift.
-   Dataset provenance, usage rights, and redistribution conditions must
    be checked before publishing datasets or model weights.
-   This repository's reported development status is not a certification
    of airworthiness, operational reliability, or regulatory compliance.

------------------------------------------------------------------------

## Roadmap

-   [ ] Complete YOLO11n detector training and evaluate on a held-out
    test set.
-   [ ] Audit DJI Mavic labels and review rescued crops.
-   [ ] Train MobileNetV3-Small and export the classifier.
-   [ ] Measure per-class precision, recall, confusion matrix, and false
    alarms on recorded video.
-   [ ] Run end-to-end replay evaluation and record FPS, latency, and
    tracking continuity.
-   [ ] Validate the camera calibration and range-estimation error.
-   [ ] Benchmark memory, temperature, and inference latency on Jetson
    Orin Nano.
-   [ ] Expand automated tests and document reproducible evaluation
    results.
-   [ ] Complete dashboard and deployment documentation.

------------------------------------------------------------------------

## Acknowledgements and Dataset Notes

This project uses third-party datasets and pretrained model components.
Add the exact dataset citations, licenses, source links, and model
attribution here before public release. The presence of a dataset in a
training pipeline does not imply permission to redistribute it.

## License

Add the repository's chosen license here. Until a license is included,
reuse and redistribution permissions should not be assumed.
