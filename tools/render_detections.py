import argparse
from pathlib import Path
import cv2
import torch

from core.capture import extract_padded_roi
from core.inference import MobileNetClassifierAdapter, YOLODetectorAdapter
from core.tracker import BBoxKalmanTracker, cxcywh_to_xyxy


def main() -> None:
    parser = argparse.ArgumentParser(description="Render annotated detection + classification video")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path("runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.pt"),
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=Path("runs/classifier/mobilenetv3_bird_drone.onnx"),
    )
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/visual_check"))
    parser.add_argument("--max-snaps", type=int, default=12)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    cap = cv2.VideoCapture(str(args.source))
    assert cap.isOpened(), f"Could not open video: {args.source}"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 25.0

    out_video = args.out_dir / f"{args.source.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = YOLODetectorAdapter(args.detector, conf_thresh=args.conf, device=device)
    cls = MobileNetClassifierAdapter(args.classifier) if args.classifier.exists() else None
    tracker = BBoxKalmanTracker()

    frame_id = 0
    snaps_saved = 0
    det_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            t = (frame_id - 1) / fps
            dt = 1.0 / fps

            raw_dets = det(frame)
            tracks = tracker.update(raw_dets, frame_id=frame_id, timestamp=t, dt=dt)

            # Draw raw detector boxes in yellow
            for (x1, y1, x2, y2), d_conf in raw_dets:
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(frame, p1, p2, (0, 220, 255), 1)
                cv2.putText(
                    frame,
                    f"det {d_conf:.2f}",
                    (p1[0], max(15, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 220, 255),
                    1,
                )

            # Draw tracked boxes + classifier verdict in green (drone) or red/orange (other)
            if tracks:
                det_frames += 1
            for tr in tracks:
                x1, y1, x2, y2 = cxcywh_to_xyxy(tr.mean)
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                label, c_conf = "drone", tr.detector_conf
                if cls is not None:
                    roi = extract_padded_roi(frame, (x1, y1, x2, y2), pad_ratio=0.25, out_size=(128, 128))
                    if roi is not None:
                        label, c_conf = cls(roi)

                color = (0, 255, 0) if label == "drone" else (0, 120, 255)
                cv2.rectangle(frame, p1, p2, color, 2)
                cv2.putText(
                    frame,
                    f"ID {tr.track_id} | {label} {c_conf:.2f} (det {tr.detector_conf:.2f})",
                    (p1[0], min(h - 8, p2[1] + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

            writer.write(frame)
            if tracks and snaps_saved < args.max_snaps and frame_id % max(1, int(fps // 2)) == 0:
                snap_path = args.out_dir / f"{args.source.stem}_snap_{frame_id:05d}.jpg"
                cv2.imwrite(str(snap_path), frame)
                snaps_saved += 1
    finally:
        cap.release()
        writer.release()

    print(f"Frames with tracks: {det_frames}/{frame_id} | Saved video: {out_video} | Snapshots: {snaps_saved}")


if __name__ == "__main__":
    main()
