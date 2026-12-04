from dataclasses import dataclass, field
import math
from typing import List, Tuple
import numpy as np


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def xyxy_to_cxcywh(box: Tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


@dataclass
class Track:
    track_id: int
    mean: np.ndarray       # [cx, cy, w, h, vx, vy, vw, vh]
    cov: np.ndarray        # 8x8 covariance
    detector_conf: float
    last_frame_id: int
    last_timestamp: float
    hits: int = 1
    missed: int = 0
    cls_label: str = "drone"
    cls_conf: float = 0.0

    @property
    def speed_px_per_sec(self) -> float:
        return float(math.hypot(float(self.mean[4]), float(self.mean[5])))


@dataclass
class BBoxKalmanTracker:
    """High-agility IoU + gated center-distance constant-velocity tracker for fast aerial targets."""

    iou_threshold: float = 0.18
    max_missed: int = 10
    max_center_dist_scale: float = 2.5
    max_speed_px_per_sec: float = 2500.0
    _next_id: int = 1
    tracks: List[Track] = field(default_factory=list)

    def _f_matrix(self, dt: float) -> np.ndarray:
        f = np.eye(8, dtype=np.float64)
        for i in range(4):
            f[i, i + 4] = dt
        return f

    def _h_matrix(self) -> np.ndarray:
        h = np.zeros((4, 8), dtype=np.float64)
        h[0, 0] = 1.0
        h[1, 1] = 1.0
        h[2, 2] = 1.0
        h[3, 3] = 1.0
        return h

    def predict(self, dt: float) -> None:
        dt_clamped = max(1e-3, min(dt, 0.5))
        f = self._f_matrix(dt_clamped)
        # Higher velocity/size process noise to accommodate rapid maneuvers up to 240 km/h
        q = np.diag([25.0, 25.0, 20.0, 20.0, 900.0, 900.0, 400.0, 400.0])
        for trk in self.tracks:
            trk.mean = f @ trk.mean
            trk.cov = f @ trk.cov @ f.T + q

    def _apply_measurement(
        self,
        trk: Track,
        box: Tuple[float, float, float, float],
        conf: float,
        frame_id: int,
        timestamp: float,
        h: np.ndarray,
        r: np.ndarray,
    ) -> None:
        z = xyxy_to_cxcywh(box)
        innov = z - (h @ trk.mean)
        s = h @ trk.cov @ h.T + r
        k = trk.cov @ h.T @ np.linalg.inv(s)
        trk.mean = trk.mean + (k @ innov)
        trk.cov = (np.eye(8) - k @ h) @ trk.cov
        trk.detector_conf = float(conf)
        trk.last_frame_id = frame_id
        trk.last_timestamp = timestamp
        trk.hits += 1
        trk.missed = 0

    def update(
        self,
        detections: List[Tuple[Tuple[float, float, float, float], float]],
        frame_id: int,
        timestamp: float,
        dt: float = 1.0 / 30.0,
    ) -> List[Track]:
        dt_clamped = max(1e-3, min(dt, 0.5))
        self.predict(dt_clamped)
        h = self._h_matrix()
        r = np.diag([20.0, 20.0, 36.0, 36.0])

        matched_tracks = set()
        matched_dets = set()

        # Pass 1: IoU-gated matching
        candidates = []
        for d_idx, (box, _) in enumerate(detections):
            for t_idx, trk in enumerate(self.tracks):
                iou = compute_iou(box, cxcywh_to_xyxy(trk.mean))
                if iou >= self.iou_threshold:
                    candidates.append((iou, t_idx, d_idx))
        candidates.sort(key=lambda item: item[0], reverse=True)

        for _, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            box, conf = detections[d_idx]
            self._apply_measurement(self.tracks[t_idx], box, conf, frame_id, timestamp, h, r)

        # Pass 2: Center-distance + scale-gated fallback for fast non-overlapping targets
        dist_candidates = []
        for d_idx, (box, _) in enumerate(detections):
            if d_idx in matched_dets:
                continue
            z = xyxy_to_cxcywh(box)
            for t_idx, trk in enumerate(self.tracks):
                if t_idx in matched_tracks:
                    continue
                pred_cx, pred_cy, pred_w, pred_h = float(trk.mean[0]), float(trk.mean[1]), max(1.0, float(trk.mean[2])), max(1.0, float(trk.mean[3]))
                scale_ratio = max(z[2] / pred_w, pred_w / z[2], z[3] / pred_h, pred_h / z[3])
                if scale_ratio > 2.2:
                    continue
                dist = math.hypot(float(z[0]) - pred_cx, float(z[1]) - pred_cy)
                diag = math.hypot(pred_w, pred_h)
                max_gate = max(self.max_center_dist_scale * diag, self.max_speed_px_per_sec * dt_clamped)
                if dist <= max_gate:
                    dist_candidates.append((dist, t_idx, d_idx))
        dist_candidates.sort(key=lambda item: item[0])

        for _, t_idx, d_idx in dist_candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            box, conf = detections[d_idx]
            self._apply_measurement(self.tracks[t_idx], box, conf, frame_id, timestamp, h, r)

        for t_idx, trk in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                trk.missed += 1

        self.tracks = [trk for trk in self.tracks if trk.missed <= self.max_missed]

        for d_idx, (box, conf) in enumerate(detections):
            if d_idx in matched_dets:
                continue
            z = xyxy_to_cxcywh(box)
            mean = np.zeros(8, dtype=np.float64)
            mean[:4] = z
            cov = np.diag([36.0, 36.0, 64.0, 64.0, 1600.0, 1600.0, 600.0, 600.0])
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    mean=mean,
                    cov=cov,
                    detector_conf=float(conf),
                    last_frame_id=frame_id,
                    last_timestamp=timestamp,
                )
            )
            self._next_id += 1

        return list(self.tracks)
