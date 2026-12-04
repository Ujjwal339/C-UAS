from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import yaml


class RangeContract(str, Enum):
    UNAVAILABLE = "UNAVAILABLE"
    APPROXIMATE_SIZE = "APPROXIMATE_SIZE"
    MONOCULAR_RELATIVE = "MONOCULAR_RELATIVE"
    VALIDATED_METRIC = "VALIDATED_METRIC"


@dataclass
class CameraConfig:
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 320.0
    cy: float = 240.0
    position_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    known_wingspan_m: float = 0.65
    min_valid_range_m: float = 1.0
    max_valid_range_m: float = 500.0
    _r_wc: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._r_wc = rotation_matrix_wc(self.roll_deg, self.pitch_deg, self.yaw_deg)

    @property
    def r_wc(self) -> np.ndarray:
        return self._r_wc

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraConfig":
        p = Path(path)
        if not p.exists():
            return cls()
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        intr = data.get("intrinsics", {})
        mnt = data.get("mount", {})
        prior = data.get("target_prior", {})
        pos = mnt.get("position_m", [0.0, 0.0, 0.0])
        return cls(
            fx=float(intr.get("fx", 800.0)),
            fy=float(intr.get("fy", 800.0)),
            cx=float(intr.get("cx", 320.0)),
            cy=float(intr.get("cy", 240.0)),
            position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            roll_deg=float(mnt.get("roll_deg", 0.0)),
            pitch_deg=float(mnt.get("pitch_deg", 0.0)),
            yaw_deg=float(mnt.get("yaw_deg", 0.0)),
            known_wingspan_m=float(prior.get("known_wingspan_m", 0.65)),
            min_valid_range_m=float(prior.get("min_valid_range_m", 1.0)),
            max_valid_range_m=float(prior.get("max_valid_range_m", 500.0)),
        )


@dataclass
class RangeEstimate:
    range_m: Optional[float]
    contract: RangeContract
    note: str = ""


def estimate_range_from_bbox(
    bbox_xyxy: Tuple[float, float, float, float],
    focal_length_px: Optional[float] = None,
    known_wingspan_m: float = 0.65,
    metric_range_m: Optional[float] = None,
    metric_valid: bool = False,
    min_valid_range_m: float = 1.0,
    max_valid_range_m: float = 500.0,
) -> RangeEstimate:
    """Compute target range under explicit contract tiers."""
    if metric_valid and metric_range_m is not None and math.isfinite(metric_range_m):
        if min_valid_range_m <= metric_range_m <= max_valid_range_m:
            return RangeEstimate(
                range_m=float(metric_range_m),
                contract=RangeContract.VALIDATED_METRIC,
                note="Validated metric range source",
            )

    x1, y1, x2, y2 = bbox_xyxy
    pixel_span = max(abs(x2 - x1), abs(y2 - y1))
    if (
        focal_length_px is not None
        and focal_length_px > 0.0
        and pixel_span > 1.0
        and known_wingspan_m > 0.0
    ):
        approx_r = (known_wingspan_m * focal_length_px) / pixel_span
        if min_valid_range_m <= approx_r <= max_valid_range_m:
            return RangeEstimate(
                range_m=float(approx_r),
                contract=RangeContract.APPROXIMATE_SIZE,
                note=f"Approximate pinhole span estimate (span={pixel_span:.1f}px, prior={known_wingspan_m}m)",
            )

    return RangeEstimate(
        range_m=None,
        contract=RangeContract.UNAVAILABLE,
        note="Insufficient calibration or out-of-bounds range",
    )


def rotation_matrix_wc(roll_deg: float = 0.0, pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Build 3x3 rotation matrix R_WC mapping camera frame vectors to world frame."""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(r), -math.sin(r)],
        [0.0, math.sin(r), math.cos(r)],
    ], dtype=np.float64)

    ry = np.array([
        [math.cos(p), 0.0, math.sin(p)],
        [0.0, 1.0, 0.0],
        [-math.sin(p), 0.0, math.cos(p)],
    ], dtype=np.float64)

    rz = np.array([
        [math.cos(y), -math.sin(y), 0.0],
        [math.sin(y), math.cos(y), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    return rz @ ry @ rx


def project_camera_ray_to_world(
    u_px: float,
    v_px: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    range_m: float,
    cam_pos_w: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_wc: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project pixel (u, v) at range_m into world coordinates r_W = t_WC + R_WC * p_C."""
    if r_wc is None:
        r_wc = np.eye(3, dtype=np.float64)

    x_norm = (u_px - cx) / max(1e-6, fx)
    y_norm = (v_px - cy) / max(1e-6, fy)
    ray_c = np.array([x_norm, y_norm, 1.0], dtype=np.float64)
    ray_c = ray_c / np.linalg.norm(ray_c)
    p_c = ray_c * float(range_m)

    t_wc = np.asarray(cam_pos_w, dtype=np.float64).reshape(3)
    return t_wc + (r_wc @ p_c)
