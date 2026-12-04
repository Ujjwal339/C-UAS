import argparse
import time
from pathlib import Path
import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def evaluate_folder_false_alarms(
    folder: Path,
    predict_fn,
    fps_equiv: float = 25.0,
    drone_conf_threshold: float = 0.50,
) -> dict:
    """Compute false-alarm rate per hour over non-target (bird/clutter) crops or frames."""
    files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    total_samples = 0
    false_alarms = 0

    for path in files:
        img = cv2.imread(str(path))
        if img is None:
            continue
        total_samples += 1
        label, conf = predict_fn(img)
        if label.lower() == "drone" and conf >= drone_conf_threshold:
            false_alarms += 1

    duration_sec = total_samples / max(1e-6, fps_equiv)
    duration_hours = duration_sec / 3600.0
    far_per_hour = (false_alarms / duration_hours) if duration_hours > 0 else 0.0

    return {
        "folder": str(folder),
        "samples": total_samples,
        "false_alarms": false_alarms,
        "equiv_hours": round(duration_hours, 4),
        "false_alarms_per_hour": round(far_per_hour, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("dataset/classifier/test/bird"))
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    # Placeholder predictor until MobileNetV3 ONNX/checkpoint inference is wired in
    def dummy_cls(_img: np.ndarray) -> tuple[str, float]:
        return ("clutter", 0.99)

    t0 = time.time()
    metrics = evaluate_folder_false_alarms(args.folder, dummy_cls, fps_equiv=args.fps, drone_conf_threshold=args.threshold)
    metrics["elapsed_sec"] = round(time.time() - t0, 3)
    print(metrics)
