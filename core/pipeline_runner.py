import threading
import time
from typing import Callable, List, Optional, Tuple
import cv2
import numpy as np

from core.capture import FramePacket, FrameRingBuffer, ReplayCaptureWorker, extract_padded_roi
from core.depth_estimator import DepthAnythingEstimator
from core.estimator import (
    CameraConfig,
    RangeContract,
    estimate_range_from_bbox,
    project_camera_ray_to_world,
)
from core.mavlink_follower import MAVLinkFollower, VelocitySetpoint
from core.supervisor import CUASSupervisor, SupervisorConfig, TrackObservation
from core.tracker import BBoxKalmanTracker, cxcywh_to_xyxy
from dashboard.app import TelemetryState

DetectorFn = Callable[[np.ndarray], List[Tuple[Tuple[float, float, float, float], float]]]
ClassifierFn = Callable[[np.ndarray], Tuple[str, float]]


def draw_hud_overlay(frame: np.ndarray, state_name: str, active_track: Optional[dict]) -> np.ndarray:
    annotated = frame.copy()
    cv2.putText(
        annotated,
        f"STATE: {state_name}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (60, 170, 230),
        2,
    )
    if not active_track:
        return annotated

    prio_tid = active_track.get("track_id")
    other_color = (0, 220, 0)       # Normal green (BGR) for non-priority drones
    priority_color = (0, 215, 255)   # Distinct bright amber/gold (BGR) for priority drone

    # 1. Draw all tracked drones (non-priority first in green, priority on top in amber/gold)
    all_tracks = active_track.get("all_tracks") or []
    for item in all_tracks:
        bbox = item.get("bbox_xyxy")
        if not bbox or len(bbox) < 4:
            continue
        tid = item.get("track_id")
        is_prio = bool(item.get("is_closest_priority")) or (prio_tid is not None and tid == prio_tid)
        if is_prio:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        rng = item.get("range_m")
        rng_txt = f" {float(rng):.1f}m" if isinstance(rng, (int, float)) else ""
        lbl = f"#{tid} {item.get('cls_label') or 'drone'}{rng_txt}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), other_color, 2)
        cv2.putText(
            annotated,
            lbl,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            other_color,
            2,
        )

    # 2. Draw priority drone in distinct color with detailed telemetry tag
    if active_track.get("bbox_xyxy"):
        x1, y1, x2, y2 = [int(round(float(v))) for v in active_track["bbox_xyxy"]]
        cls_name = active_track.get("label") or active_track.get("cls_label") or "drone"
        label = f"P1 #{prio_tid} {cls_name} {float(active_track.get('cls_conf') or 0.0):.2f}"
        if active_track.get("range_m") is not None:
            label += f" | {active_track['range_m']}m ({active_track.get('range_contract')})"
        if active_track.get("world_xyz_m"):
            label += f" w={active_track['world_xyz_m']}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), priority_color, 3)
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            priority_color,
            2,
        )

    return annotated


def _select_closest_observation(
    tracks,
    frame_id: int,
    timestamp: float,
    cam_cfg: CameraConfig,
    classifier_fn: Optional[ClassifierFn],
    raw_buffer,
    pkt,
    sticky_track_id: Optional[int] = None,
    switch_margin_m: float = 1.5,
) -> tuple[Optional[TrackObservation], List[dict]]:
    if not tracks:
        return None, []

    observations: List[tuple[TrackObservation, dict]] = []
    for trk in tracks:
        box = cxcywh_to_xyxy(trk.mean)
        cls_label, cls_conf = "drone", trk.detector_conf
        if classifier_fn is not None:
            src_pkt = raw_buffer.get_by_id(trk.last_frame_id) or pkt
            roi = extract_padded_roi(src_pkt.image, box, pad_ratio=0.25, out_size=(128, 128))
            if roi is not None:
                cls_label, cls_conf = classifier_fn(roi)

        trk.cls_label = cls_label
        trk.cls_conf = cls_conf

        rng_est = estimate_range_from_bbox(
            box,
            focal_length_px=cam_cfg.fx,
            known_wingspan_m=cam_cfg.known_wingspan_m,
            min_valid_range_m=cam_cfg.min_valid_range_m,
            max_valid_range_m=cam_cfg.max_valid_range_m,
        )
        obs = TrackObservation(
            track_id=trk.track_id,
            is_coasting=(trk.missed > 0),
            frame_id=frame_id,
            timestamp=timestamp,
            bbox_xyxy=box,
            detector_conf=trk.detector_conf,
            cls_label=cls_label,
            cls_conf=cls_conf,
            range_m=rng_est.range_m,
            range_contract=rng_est.contract.value,
        )
        speed_px = round(float(np.hypot(trk.mean[4], trk.mean[5])), 1) if len(trk.mean) >= 6 else 0.0
        summary = {
            "track_id": trk.track_id,
            "cls_label": cls_label,
            "cls_conf": round(float(cls_conf), 3),
            "detector_conf": round(float(trk.detector_conf), 3),
            "range_m": round(float(rng_est.range_m), 2) if rng_est.range_m is not None else None,
            "speed_px_s": speed_px,
            "is_coasting": bool(trk.missed > 0),
            "bbox_xyxy": [round(float(v), 1) for v in box],
        }
        observations.append((obs, summary))

    # Sort active (non-coasting) tracks first, then smallest finite range_m, then highest detector_conf
    observations.sort(
        key=lambda item: (
            1 if item[0].is_coasting else 0,
            0 if (item[0].range_m is not None and item[0].range_m == item[0].range_m) else 1,
            item[0].range_m if item[0].range_m is not None else float("inf"),
            -float(item[0].detector_conf or 0.0),
        )
    )

    best_obs = observations[0][0]
    # Hysteresis: keep current sticky_track_id unless new candidate is active and significantly closer
    if sticky_track_id is not None and best_obs.track_id != sticky_track_id:
        sticky_pair = next((item for item in observations if item[0].track_id == sticky_track_id), None)
        if sticky_pair is not None and not sticky_pair[0].is_coasting:
            cur_r = sticky_pair[0].range_m
            new_r = best_obs.range_m
            if cur_r is None or new_r is None or (cur_r - new_r) < switch_margin_m:
                best_obs = sticky_pair[0]
                observations.remove(sticky_pair)
                observations.insert(0, sticky_pair)
    all_summaries = []
    for idx, (_, s) in enumerate(observations):
        s["priority_rank"] = idx + 1
        s["is_closest_priority"] = (idx == 0)
        all_summaries.append(s)

    return best_obs, all_summaries


class CUASPipelineRunner:
    """Low-latency pipeline for fast UAV tracking, classification, range/ray projection, and HUD."""

    def __init__(
        self,
        source: str | int,
        telemetry: TelemetryState,
        camera_cfg: Optional[CameraConfig] = None,
        supervisor_cfg: Optional[SupervisorConfig] = None,
        detector_fn: Optional[DetectorFn] = None,
        classifier_fn: Optional[ClassifierFn] = None,
        depth_estimator: Optional[DepthAnythingEstimator] = None,
        follower: Optional[MAVLinkFollower] = None,
        depth_stride: int = 6,
        target_fps: float = 30.0,
        loop: bool = True,
    ):
        self.telemetry = telemetry
        self.cam_cfg = camera_cfg or CameraConfig()
        self.raw_buffer = FrameRingBuffer(maxlen=120)
        self.hud_buffer = FrameRingBuffer(maxlen=24)
        self.capture = ReplayCaptureWorker(source=source, buffer=self.raw_buffer, loop=loop, target_fps=target_fps)
        self.tracker = BBoxKalmanTracker()
        self.supervisor = CUASSupervisor(supervisor_cfg or SupervisorConfig())
        self.detector_fn = detector_fn
        self.classifier_fn = classifier_fn
        self.depth_estimator = depth_estimator
        self.follower = follower
        self._start_ts = time.monotonic()
        self.depth_stride = max(1, int(depth_stride))

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._depth_thread: Optional[threading.Thread] = None
        self._depth_lock = threading.Lock()
        self._latest_depth_map: Optional[np.ndarray] = None
        self._last_depth_frame_id = 0
        self._last_frame_id = 0
        self._last_ts: Optional[float] = None

    def start(self) -> None:
        self.capture.start()
        self._stop_event.clear()
        if not (self._thread and self._thread.is_alive()):
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        if self.depth_estimator is not None and self.depth_estimator.available:
            if not (self._depth_thread and self._depth_thread.is_alive()):
                self._depth_thread = threading.Thread(target=self._depth_worker, daemon=True)
                self._depth_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._depth_thread:
            self._depth_thread.join(timeout=2.0)
        self.capture.stop()

    def _depth_worker(self) -> None:
        while not self._stop_event.is_set():
            pkt = self.raw_buffer.latest()
            if (
                pkt is None
                or self.depth_estimator is None
                or pkt.frame_id == self._last_depth_frame_id
                or (pkt.frame_id % self.depth_stride) != 0
            ):
                time.sleep(0.03)
                continue

            self._last_depth_frame_id = pkt.frame_id
            dmap = self.depth_estimator.predict_depth_map(pkt.image)
            if dmap is not None:
                with self._depth_lock:
                    self._latest_depth_map = dmap

    def _get_depth_map(self) -> Optional[np.ndarray]:
        with self._depth_lock:
            return self._latest_depth_map

    def _loop(self) -> None:
        fps_smooth = 0.0
        while not self._stop_event.is_set():
            pkt = self.raw_buffer.latest()
            if pkt is None or pkt.frame_id == self._last_frame_id:
                time.sleep(0.002)
                continue

            now = time.time()
            dt = (now - self._last_ts) if self._last_ts is not None else (1.0 / 30.0)
            self._last_ts = now
            self._last_frame_id = pkt.frame_id
            inst_fps = 1.0 / max(1e-3, dt)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            detections = self.detector_fn(pkt.image) if self.detector_fn is not None else []
            tracks = self.tracker.update(detections, frame_id=pkt.frame_id, timestamp=pkt.timestamp, dt=dt)

            best_obs: Optional[TrackObservation] = None
            depth_val = None
            depth_rel_range = None

            all_tracks_summary: List[dict] = []
            all_tracks_summary: List[dict] = []
            if tracks:
                sticky_id = self.supervisor.active_track.track_id if self.supervisor.active_track is not None else None
                best_obs, all_tracks_summary = _select_closest_observation(
                    tracks,
                    frame_id=pkt.frame_id,
                    timestamp=pkt.timestamp,
                    cam_cfg=self.cam_cfg,
                    classifier_fn=self.classifier_fn,
                    raw_buffer=self.raw_buffer,
                    pkt=pkt,
                    sticky_track_id=sticky_id,
                )
                if best_obs is not None and self.depth_estimator is not None:
                    dmap = self._get_depth_map()
                    d_est = self.depth_estimator.estimate_for_bbox(
                        dmap,
                        best_obs.bbox_xyxy,
                        fx=self.cam_cfg.fx,
                        fy=self.cam_cfg.fy,
                        cx=self.cam_cfg.cx,
                        cy=self.cam_cfg.cy,
                    )
                    depth_val = d_est.depth_value
                    depth_rel_range = d_est.range_m

            decision = self.supervisor.step(best_obs, now=now)
            setpoint: Optional[VelocitySetpoint] = None
            if self.follower is not None:
                h_px, w_px = pkt.image.shape[:2]
                sup_obs = self.supervisor.active_track if best_obs is None else best_obs
                setpoint = self.follower.compute_setpoint(
                    decision.state,
                    sup_obs,
                    frame_wh=(w_px, h_px),
                    now=now,
                )
                if setpoint.active and self.follower._mav is not None:
                    try:
                        boot_ms = int(max(0.0, (now - self._start_ts) * 1000.0))
                        self.follower.send_setpoint(setpoint, time_boot_ms=boot_ms)
                    except Exception as exc:
                        self.telemetry.log_event("WARN", f"MAVLink send error: {exc}")
            for lvl, msg in decision.events:
                self.telemetry.log_event(lvl, msg)

            track_payload = decision.active_track
            if track_payload is not None:
                track_payload["all_tracks"] = all_tracks_summary
                track_payload["tracked_count"] = len(all_tracks_summary)
            if track_payload is not None and best_obs is not None:
                track_payload["speed_px_s"] = round(
                    float(np.hypot(self.tracker.tracks[0].mean[4], self.tracker.tracks[0].mean[5])), 1
                ) if self.tracker.tracks else 0.0
                if best_obs.range_m is not None:
                    u = 0.5 * (best_obs.bbox_xyxy[0] + best_obs.bbox_xyxy[2])
                    v = 0.5 * (best_obs.bbox_xyxy[1] + best_obs.bbox_xyxy[3])
                    world_pt = project_camera_ray_to_world(
                        u,
                        v,
                        self.cam_cfg.fx,
                        self.cam_cfg.fy,
                        self.cam_cfg.cx,
                        self.cam_cfg.cy,
                        best_obs.range_m,
                        self.cam_cfg.position_m,
                        self.cam_cfg.r_wc,
                    )
                    track_payload["world_xyz_m"] = world_pt.round(2).tolist()
                if depth_val is not None:
                    track_payload["depth_monocular_raw"] = depth_val
                    track_payload["depth_monocular_contract"] = RangeContract.MONOCULAR_RELATIVE.value
                if depth_rel_range is not None:
                    track_payload["depth_monocular_scaled_m"] = depth_rel_range

            self.telemetry.update_status(
                state=decision.state.value,
                active_track=track_payload,
                health={"fps": round(fps_smooth, 1), "frame_id": pkt.frame_id, "status": "NOMINAL"},
            )

            if track_payload is not None and setpoint is not None:
                track_payload["follower_cmd"] = {
                    "active": setpoint.active,
                    "vx_mps": setpoint.vx_body_mps,
                    "vy_mps": setpoint.vy_body_mps,
                    "vz_mps": setpoint.vz_body_mps,
                    "yaw_rate_deg_s": setpoint.yaw_rate_deg_s,
                    "reason": setpoint.reason,
                }
            vis = draw_hud_overlay(pkt.image, decision.state.value, track_payload)
            self.hud_buffer.push(FramePacket(frame_id=pkt.frame_id, timestamp=pkt.timestamp, image=vis))
