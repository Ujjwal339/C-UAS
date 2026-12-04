from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class DepthPositionEstimate:
    depth_value: Optional[float]
    range_m: Optional[float]
    position_xyz: Optional[Tuple[float, float, float]]
    source_tag: str


class DepthAnythingEstimator:
    """Monocular depth adapter for LiheYoung/Depth-Anything with bbox sampling."""

    def __init__(
        self,
        model_id: str = "LiheYoung/depth_anything_vits14-hf",
        device: str = "cuda:0",
        scale_factor: float = 1.0,
        min_range_m: float = 2.0,
        max_range_m: float = 500.0,
    ):
        self.model_id = model_id
        self.device = device
        self.scale_factor = float(scale_factor)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self._pipe = None
        self._init_error: Optional[str] = None

        try:
            from transformers import pipeline
            import torch

            dev_arg = 0 if (device.startswith("cuda") and torch.cuda.is_available()) else -1
            self._pipe = pipeline(task="depth-estimation", model=self.model_id, device=dev_arg)
        except Exception as exc:
            self._init_error = str(exc)

    @property
    def available(self) -> bool:
        return self._pipe is not None

    def predict_depth_map(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self._pipe is None:
            return None
        from PIL import Image

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        out = self._pipe(pil_img)
        depth_pil = out.get("depth")
        if depth_pil is None:
            return None
        depth_arr = np.asarray(depth_pil, dtype=np.float32)
        if depth_arr.shape[:2] != (h, w):
            depth_arr = cv2.resize(depth_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth_arr

    def estimate_for_bbox(
        self,
        depth_map: Optional[np.ndarray],
        bbox_xyxy: Tuple[float, float, float, float],
        fx: float = 800.0,
        fy: float = 800.0,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
    ) -> DepthPositionEstimate:
        if depth_map is None or depth_map.size == 0:
            return DepthPositionEstimate(None, None, None, "UNAVAILABLE")

        h, w = depth_map.shape[:2]
        if cx is None:
            cx = w * 0.5
        if cy is None:
            cy = h * 0.5

        x1, y1, x2, y2 = bbox_xyxy
        # Sample inner 60% of bbox to reduce background/sky edge contamination
        bw = max(2.0, x2 - x1)
        bh = max(2.0, y2 - y1)
        ix1 = max(0, min(w - 1, int(x1 + 0.2 * bw)))
        iy1 = max(0, min(h - 1, int(y1 + 0.2 * bh)))
        ix2 = max(ix1 + 1, min(w, int(x2 - 0.2 * bw)))
        iy2 = max(iy1 + 1, min(h, int(y2 - 0.2 * bh)))

        patch = depth_map[iy1:iy2, ix1:ix2]
        valid = patch[np.isfinite(patch) & (patch > 1e-4)]
        if valid.size == 0:
            return DepthPositionEstimate(None, None, None, "UNAVAILABLE")

        raw_val = float(np.median(valid))
        # Depth Anything outputs higher values for closer objects (inverse/disparity-like) or metric depth;
        # scale_factor converts model output into meters when calibrated.
        est_range = raw_val * self.scale_factor
        if not (self.min_range_m <= est_range <= self.max_range_m):
            est_range = None

        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
        pos_xyz: Optional[Tuple[float, float, float]] = None
        if est_range is not None:
            x_cam = ((u - cx) / fx) * est_range
            y_cam = ((v - cy) / fy) * est_range
            z_cam = est_range
            pos_xyz = (round(float(x_cam), 2), round(float(y_cam), 2), round(float(z_cam), 2))

        return DepthPositionEstimate(
            depth_value=round(raw_val, 4),
            range_m=None if est_range is None else round(float(est_range), 2),
            position_xyz=pos_xyz,
            source_tag="DEPTH_ANYTHING_MONOCULAR",
        )
