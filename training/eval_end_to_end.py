import argparse
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import cv2
import numpy as np
import torch

from core.capture import extract_padded_roi
from core.supervisor import CUASSupervisor, SupervisorConfig, SystemState, TrackObservation
from core.tracker import BBoxKalmanTracker, cxcywh_to_xyxy

DetectorFn = Callable[[np.ndarray], List[Tuple[Tuple[float, float, float, float], float]]]
ClassifierFn = Callable[[np.ndarray], Tuple[str, float]]


def run_deterministic_replay(
    video_path: Path,
    detector_fn: DetectorFn,
    classifier_fn: Optional[ClassifierFn] = None,
    sup_cfg: Optional[SupervisorConfig] = None,
    tracker_det_min: float = 0.20,
) -> dict:
    """Deterministic frame-by-frame replay (loop=False, video timestamps) through detector/tracker/cls/supervisor."""
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open video: {video_path}"

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 25.0

    cfg = sup_cfg or SupervisorConfig()
    tracker = BBoxKalmanTracker()
    supervisor = CUASSupervisor(cfg)

    frame_idx = 0
    prev_t: Optional[float] = None
    first_t: Optional[float] = None
    last_t: Optional[float] = None

    total_frames = 0
    frames_with_raw_det = 0
    first_det_t: Optional[float] = None
    first_tracking_t: Optional[float] = None
    first_ready_t: Optional[float] = None
    ready_entries = 0
    prev_state = SystemState.PREVIEW_SCAN

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            total_frames += 1
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = (pos_msec / 1000.0) if (pos_msec and pos_msec > 0) else (frame_idx - 1) / fps
            if first_t is None:
                first_t = t
            last_t = t
            dt = (t - prev_t) if prev_t is not None else (1.0 / fps)
            prev_t = t

            raw_dets = detector_fn(frame)
            tracker_dets = [(box, conf) for (box, conf) in raw_dets if conf >= tracker_det_min]
            if tracker_dets:
                frames_with_raw_det += 1
                if first_det_t is None:
                    first_det_t = t

            tracks = tracker.update(tracker_dets, frame_id=frame_idx, timestamp=t, dt=dt)
            obs: Optional[TrackObservation] = None
            if tracks:
                primary = max(tracks, key=lambda tr: (tr.hits - tr.missed, tr.detector_conf))
                box = cxcywh_to_xyxy(primary.mean)
                cls_label, cls_conf = "drone", primary.detector_conf
                if classifier_fn is not None:
                    roi = extract_padded_roi(frame, box, pad_ratio=0.25, out_size=(128, 128))
                    if roi is not None:
                        cls_label, cls_conf = classifier_fn(roi)

                obs = TrackObservation(
                    track_id=primary.track_id,
                    is_coasting=(primary.missed > 0),
                    frame_id=frame_idx,
                    timestamp=t,
                    bbox_xyxy=box,
                    detector_conf=primary.detector_conf,
                    cls_label=cls_label,
                    cls_conf=cls_conf,
                )

            dec = supervisor.step(obs, now=t)
            if dec.state in (SystemState.TRACKING, SystemState.READY, SystemState.ACTIVE) and first_tracking_t is None:
                first_tracking_t = t
            if dec.state in (SystemState.READY, SystemState.ACTIVE):
                if first_ready_t is None:
                    first_ready_t = t
                if prev_state not in (SystemState.READY, SystemState.ACTIVE):
                    ready_entries += 1
            prev_state = dec.state
    finally:
        cap.release()

    duration_sec = max(0.0, (last_t - first_t) if (first_t is not None and last_t is not None) else (total_frames / fps))
    duration_hours = duration_sec / 3600.0

    return {
        "video": str(video_path),
        "frames": total_frames,
        "duration_sec": round(duration_sec, 3),
        "detection_rate": round(frames_with_raw_det / max(1, total_frames), 4),
        "time_to_first_det_sec": None if first_det_t is None or first_t is None else round(first_det_t - first_t, 3),
        "time_to_tracking_sec": None if first_tracking_t is None or first_t is None else round(first_tracking_t - first_t, 3),
        "time_to_ready_sec": None if first_ready_t is None or first_t is None else round(first_ready_t - first_t, 3),
        "ready_entries": ready_entries,
        "ready_per_hour": round(ready_entries / duration_hours, 2) if duration_hours > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic end-to-end C-UAS replay evaluator")
    parser.add_argument("--drone-free-videos", nargs="*", type=Path, default=[])
    parser.add_argument("--drone-videos", nargs="*", type=Path, default=[])
    parser.add_argument("--detector", type=Path, default=None)
    parser.add_argument("--classifier", type=Path, default=None)
    parser.add_argument("--supervisor-cfg", type=Path, default=Path("configs/supervisor.yaml"))
    parser.add_argument("--device", default=None, help="Device for detector ('cpu', '0', etc.). Defaults to '0' if CUDA available else 'cpu'.")
    args = parser.parse_args()

    sup_cfg = SupervisorConfig.from_yaml(args.supervisor_cfg)
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    if args.detector is not None and args.detector.exists():
        from core.inference import YOLODetectorAdapter

        det_fn: DetectorFn = YOLODetectorAdapter(args.detector, conf_thresh=0.15, device=device)
    else:
        det_fn = lambda _img: []

    cls_fn: Optional[ClassifierFn] = None
    if args.classifier is not None and args.classifier.exists():
        from core.inference import MobileNetClassifierAdapter

        cls_fn = MobileNetClassifierAdapter(args.classifier)

    total_ready = 0
    total_free_sec = 0.0
    for vp in args.drone_free_videos:
        res = run_deterministic_replay(vp, det_fn, cls_fn, sup_cfg)
        total_ready += res["ready_entries"]
        total_free_sec += res["duration_sec"]
        print("[DRONE-FREE]", res)

    if total_free_sec > 0:
        agg_far_hr = total_ready / (total_free_sec / 3600.0)
        print(f"[AGGREGATE DRONE-FREE] ready_entries={total_ready} over {total_free_sec:.1f}s -> READY/hr = {agg_far_hr:.2f}")

    for vp in args.drone_videos:
        res = run_deterministic_replay(vp, det_fn, cls_fn, sup_cfg)
        print("[DRONE]", res)


if __name__ == "__main__":
    main()
