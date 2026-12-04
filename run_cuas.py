import argparse
from pathlib import Path
import uvicorn
import yaml

from core.depth_estimator import DepthAnythingEstimator
from core.estimator import CameraConfig
from core.inference import (
    MobileNetClassifierAdapter,
    SyntheticTargetSimulator,
    YOLODetectorAdapter,
)
from core.pipeline_runner import CUASPipelineRunner
from core.mavlink_follower import FollowerConfig, MAVLinkFollower
from core.supervisor import SupervisorConfig
from dashboard.app import TelemetryState, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C-UAS Edge Pipeline + Tactical HUD")
    parser.add_argument("--source", default="0", help="Video file path, RTSP URL, or webcam index")
    parser.add_argument("--detector", type=Path, default=None, help="Path to YOLO11n .pt or .onnx weights")
    parser.add_argument("--classifier", type=Path, default=None, help="Path to MobileNetV3 .onnx or .pth weights")
    parser.add_argument("--mavlink", default=None, help="MAVLink connection string (e.g. udp:127.0.0.1:14550); omit for dry-run")
    parser.add_argument("--mavlink-dry-run", action="store_true", help="Compute setpoints without sending MAVLink packets")
    parser.add_argument("--depth", action="store_true", help="Enable optional Depth Anything monocular overlay")
    parser.add_argument("--depth-model", default="LiheYoung/depth_anything_vits14-hf", help="HF model id for Depth Anything")
    parser.add_argument("--depth-stride", type=int, default=6, help="Run depth estimation every N frames")
    parser.add_argument("--camera-cfg", type=Path, default=Path("configs/camera.yaml"))
    parser.add_argument("--supervisor-cfg", type=Path, default=Path("configs/supervisor.yaml"))
    parser.add_argument("--mission-cfg", type=Path, default=Path("configs/mission_profile.yaml"))
    parser.add_argument("--mock", action="store_true", help="Run CPU-only synthetic target simulation")
    parser.add_argument("--engage", action="store_true", help="Permit READY -> ACTIVE transition")
    parser.add_argument("--device", default="0", help="Inference device ('0' for GPU, 'cpu' for CPU)")
    args = parser.parse_args()

    mission = {}
    if args.mission_cfg.exists():
        mission = yaml.safe_load(args.mission_cfg.read_text(encoding="utf-8")) or {}

    cap_cfg = mission.get("capture", {})
    dash_cfg = mission.get("dashboard", {})
    cam_cfg = CameraConfig.from_yaml(args.camera_cfg)
    sup_cfg = SupervisorConfig.from_yaml(args.supervisor_cfg)

    telem = TelemetryState(max_events=int(dash_cfg.get("max_log_events", 200)))

    detector_fn = None
    classifier_fn = None
    if args.mock:
        sim = SyntheticTargetSimulator()
        detector_fn = sim.detect
        classifier_fn = sim.classify
        telem.log_event("WARN", "Running in --mock CPU simulation mode")
    else:
        if args.detector is not None and args.detector.exists():
            dev = int(args.device) if str(args.device).isdigit() else args.device
            detector_fn = YOLODetectorAdapter(args.detector, conf_thresh=sup_cfg.detector_min, device=dev)
            telem.log_event("INFO", f"Loaded detector: {args.detector}")
        if args.classifier is not None and args.classifier.exists():
            use_cuda = str(args.device) != "cpu"
            classifier_fn = MobileNetClassifierAdapter(args.classifier, use_cuda=use_cuda)
            telem.log_event("INFO", f"Loaded classifier: {args.classifier}")

    depth_est = None
    if args.depth:
        dev_str = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
        depth_est = DepthAnythingEstimator(model_id=args.depth_model, device=dev_str)
        if depth_est.available:
            telem.log_event("INFO", f"Loaded Depth Anything ({args.depth_model}) stride={args.depth_stride}")
        else:
            telem.log_event("WARN", f"Depth Anything unavailable ({depth_est._init_error}); using camera/size estimator")
            depth_est = None

    follower = MAVLinkFollower(
        FollowerConfig(),
        connection_str=(None if args.mavlink_dry_run else args.mavlink),
    )
    mode_label = "DRY-RUN" if (args.mavlink_dry_run or not args.mavlink) else args.mavlink
    telem.log_event("INFO", f"MAVLinkFollower initialized ({mode_label})")

    runner = CUASPipelineRunner(
        source=args.source,
        telemetry=telem,
        camera_cfg=cam_cfg,
        supervisor_cfg=sup_cfg,
        detector_fn=detector_fn,
        classifier_fn=classifier_fn,
        depth_estimator=depth_est,
        follower=follower,
        depth_stride=args.depth_stride,
        target_fps=float(cap_cfg.get("default_fps", 30.0)),
        loop=True,
    )
    runner.supervisor.set_engagement_active(args.engage)
    runner.start()

    host = str(dash_cfg.get("host", "0.0.0.0"))
    port = int(dash_cfg.get("port", 8080))
    jpeg_q = int(cap_cfg.get("jpeg_quality", 80))

    try:
        uvicorn.run(create_app(runner.hud_buffer, telem, jpeg_quality=jpeg_q), host=host, port=port, log_level="warning")
    finally:
        runner.stop()


if __name__ == "__main__":
    main()
