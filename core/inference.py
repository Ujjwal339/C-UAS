import math
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np


class YOLODetectorAdapter:
    """Wraps Ultralytics YOLO11n (.pt or .onnx) for single-frame detection."""

    def __init__(self, weights_path: str | Path, conf_thresh: float = 0.35, imgsz: int = 640, device: str | int = 0):
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.device = device

    def __call__(self, frame_bgr: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], float]]:
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            device=self.device,
            verbose=False,
        )
        detections: List[Tuple[Tuple[float, float, float, float], float]] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections
        for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(float, xyxy[:4])
            detections.append(((x1, y1, x2, y2), float(conf)))
        return detections


class MobileNetClassifierAdapter:
    """Runs 128x128 Bird-vs-Drone-vs-Clutter classification via ONNX Runtime or PyTorch."""

    def __init__(
        self,
        model_path: str | Path,
        classes: Optional[List[str]] = None,
        img_size: int = 128,
        use_cuda: bool = True,
    ):
        self.model_path = Path(model_path)
        self.classes = classes or ["bird", "clutter", "drone"]
        self.img_size = img_size
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self._backend = "onnx"

        if self.model_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
        else:
            import torch
            import torch.nn as nn
            from torchvision import models

            self._backend = "torch"
            self.device = torch.device("cuda:0" if (use_cuda and torch.cuda.is_available()) else "cpu")
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            if isinstance(ckpt, dict) and "classes" in ckpt:
                self.classes = list(ckpt["classes"])
            model = models.mobilenet_v3_small(weights=None)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(self.classes))
            state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            model.load_state_dict(state_dict)
            self.torch_model = model.to(self.device).eval()

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - self._mean) / self._std
        return np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]

    def __call__(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        inp = self._preprocess(crop_bgr)
        if self._backend == "onnx":
            logits = self.session.run(None, {self.input_name: inp})[0][0]
        else:
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(inp).to(self.device)
                logits = self.torch_model(tensor)[0].cpu().numpy()

        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        idx = int(np.argmax(probs))
        label = self.classes[idx] if idx < len(self.classes) else "unknown"
        return label, float(probs[idx])


class SyntheticTargetSimulator:
    """CPU-only mock detector + classifier for verifying HUD, tracker, and supervisor states."""

    def __init__(self):
        self._step = 0

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], float]]:
        self._step += 1
        h, w = frame_bgr.shape[:2]
        cx = w * (0.5 + 0.25 * math.sin(self._step * 0.04))
        cy = h * (0.45 + 0.15 * math.cos(self._step * 0.03))
        bw, bh = 54.0, 38.0
        return [((cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5), 0.91)]

    def classify(self, _crop_bgr: np.ndarray) -> Tuple[str, float]:
        return ("drone", 0.94)
