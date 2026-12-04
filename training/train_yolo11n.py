from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python process. Refusing to fall back to CPU.")

    data_yaml = Path("dataset/seraphim/data.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Expected {data_yaml}.")

    model = YOLO("yolo11n.pt")

    results = model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        amp=True,
        workers=2,
        cache=False,
        patience=20,
        cos_lr=True,
        close_mosaic=10,
        project="runs/detector",
        name="yolo11n_cuas_640",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    best_model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)

if __name__ == "__main__":
    main()
