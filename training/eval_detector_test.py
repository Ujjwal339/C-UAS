import argparse
from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained detector on held-out test split")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/detect/runs/detector/yolo11n_cuas_split_v1/weights/best.pt"),
    )
    parser.add_argument("--data", type=Path, default=Path("dataset/seraphim/data.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    model = YOLO(str(args.weights))
    model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, workers=args.workers, device=0)


if __name__ == "__main__":
    main()
