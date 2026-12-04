from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import time
import yaml


class SystemState(str, Enum):
    PREVIEW_SCAN = "PREVIEW_SCAN"
    TRACKING = "TRACKING"
    READY = "READY"
    ACTIVE = "ACTIVE"
    FAULT = "FAULT"


@dataclass
class TrackObservation:
    track_id: int
    frame_id: int
    timestamp: float
    bbox_xyxy: Tuple[float, float, float, float]
    detector_conf: float
    cls_label: str = "drone"
    cls_conf: float = 1.0
    is_coasting: bool = False
    range_m: Optional[float] = None
    range_contract: Optional[Any] = None
    speed_mps: Optional[float] = None
    source: Optional[str] = None


@dataclass
class SupervisorConfig:
    stale_observation_sec: float = 0.50
    lock_hold_sec: float = 0.15
    ready_dwell_sec: float = 0.40
    active_dwell_sec: float = 0.40
    min_detector_conf: float = 0.25
    min_drone_conf: float = 0.65
    exit_drone_conf: float = 0.50
    cls_ema_alpha: float = 0.35

    @property
    def detector_min(self) -> float:
        return self.min_detector_conf

    @property
    def drone_cls_min(self) -> float:
        return self.min_drone_conf

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SupervisorConfig":
        cfg_path = Path(path)
        if not cfg_path.exists():
            return cls()
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        timeouts = data.get("timeouts", {}) or {}
        thresholds = data.get("thresholds", {}) or {}
        confidence = data.get("confidence", {}) or {}

        min_det = confidence.get("detector_min", thresholds.get("min_detector_conf", 0.25))
        min_drone = confidence.get("drone_cls_min", thresholds.get("min_drone_conf", 0.65))
        exit_drone = thresholds.get("exit_drone_conf", max(0.25, float(min_drone) - 0.15))
        stale_sec = float(timeouts.get("stale_observation_sec", 0.50))
        lock_hold = float(timeouts.get("lock_hold_sec", min(0.15, stale_sec * 0.5)))

        return cls(
            stale_observation_sec=stale_sec,
            lock_hold_sec=max(0.0, lock_hold),
            ready_dwell_sec=float(timeouts.get("ready_dwell_sec", 0.40)),
            active_dwell_sec=float(timeouts.get("active_dwell_sec", 0.40)),
            min_detector_conf=float(min_det),
            min_drone_conf=float(min_drone),
            exit_drone_conf=float(exit_drone),
            cls_ema_alpha=float(thresholds.get("cls_ema_alpha", 0.35)),
        )


@dataclass
class SupervisorDecision:
    state: SystemState
    active_track: Optional[Dict[str, Any]] = None
    events: List[Tuple[str, str]] = field(default_factory=list)


class CUASSupervisor:
    def __init__(self, config: Optional[SupervisorConfig] = None):
        self.cfg = config or SupervisorConfig()
        self.state: SystemState = SystemState.PREVIEW_SCAN
        self.active_track: Optional[TrackObservation] = None
        self._ready_since: Optional[float] = None
        self._active_since: Optional[float] = None
        self._engagement_active: bool = False
        self._prev_track_id: Optional[int] = None
        self._smoothed_drone_conf: float = 0.0
        self._track_is_drone: bool = False
        self._last_valid_ts: Optional[float] = None
        self._locked_track_id: Optional[int] = None

    def set_engagement_active(self, active: bool) -> None:
        self._engagement_active = bool(active)

    def _clear_lock_state(self) -> None:
        self._ready_since = None
        self._active_since = None
        self._prev_track_id = None
        self._locked_track_id = None
        self._smoothed_drone_conf = 0.0
        self._track_is_drone = False
        self._last_valid_ts = None

    def trigger_fault(self, reason: str, now: Optional[float] = None) -> SupervisorDecision:
        ts = time.monotonic() if now is None else float(now)
        self.state = SystemState.FAULT
        self.active_track = None
        self._clear_lock_state()
        return SupervisorDecision(
            state=self.state,
            active_track=self._track_dict(),
            events=[("ERROR", f"Fault triggered ({ts:.2f}s): {reason}")],
        )

    def _reset_track_dwell(self) -> None:
        self._ready_since = None
        self._active_since = None

    def _update_smoothed_drone_conf(self, obs: TrackObservation) -> bool:
        raw_drone_prob = obs.cls_conf if obs.cls_label == "drone" else (1.0 - obs.cls_conf)
        raw_drone_prob = max(0.0, min(1.0, float(raw_drone_prob)))

        if self._prev_track_id != obs.track_id:
            self._smoothed_drone_conf = raw_drone_prob
            self._track_is_drone = raw_drone_prob >= self.cfg.min_drone_conf
        else:
            alpha = max(0.05, min(1.0, self.cfg.cls_ema_alpha))
            self._smoothed_drone_conf = (alpha * raw_drone_prob) + ((1.0 - alpha) * self._smoothed_drone_conf)
            if self._track_is_drone:
                if self._smoothed_drone_conf < self.cfg.exit_drone_conf:
                    self._track_is_drone = False
            else:
                if self._smoothed_drone_conf >= self.cfg.min_drone_conf:
                    self._track_is_drone = True

        return self._track_is_drone

    def step(self, obs: Optional[TrackObservation], now: Optional[float] = None) -> SupervisorDecision:
        ts = time.monotonic() if now is None else float(now)
        events: List[Tuple[str, str]] = []

        if self.state == SystemState.FAULT:
            return SupervisorDecision(state=self.state, active_track=self._track_dict(), events=events)

        # 1. Check if current track is stale when no fresh observation is arriving
        has_fresh_obs = obs is not None and (ts - obs.timestamp) <= self.cfg.stale_observation_sec
        if (
            not has_fresh_obs
            and self.active_track is not None
            and (ts - self.active_track.timestamp) > self.cfg.stale_observation_sec
        ):
            events.append(("WARN", f"Track {self.active_track.track_id} stale (> {self.cfg.stale_observation_sec:.2f}s)"))
            self.active_track = None
            self._clear_lock_state()
            if self.state != SystemState.PREVIEW_SCAN:
                self.state = SystemState.PREVIEW_SCAN
                events.append(("INFO", "State -> PREVIEW_SCAN"))

        # 2. Process fresh/valid observation
        if obs is not None and (ts - obs.timestamp) <= self.cfg.stale_observation_sec:
            if self._prev_track_id is not None and self._prev_track_id != obs.track_id:
                self._reset_track_dwell()
                self._locked_track_id = None
                events.append(("INFO", f"Track ID changed ({self._prev_track_id} -> {obs.track_id}); reset dwell"))

            is_drone = self._update_smoothed_drone_conf(obs)
            self._prev_track_id = obs.track_id

            if obs.cls_label in ("bird", "clutter") and not is_drone:
                kind = "Rejected bird" if obs.cls_label == "bird" else "Ignored clutter"
                events.append(("INFO", f"{kind} track {obs.track_id} (ema_drone={self._smoothed_drone_conf:.2f})"))
                self.active_track = None
                self._clear_lock_state()
                if self.state != SystemState.PREVIEW_SCAN:
                    self.state = SystemState.PREVIEW_SCAN
                    events.append(("INFO", "State -> PREVIEW_SCAN"))
            elif obs.detector_conf >= self.cfg.min_detector_conf and is_drone:
                self.active_track = obs
                self._last_valid_ts = ts

                if self.state == SystemState.PREVIEW_SCAN:
                    self.state = SystemState.TRACKING
                    self._reset_track_dwell()
                    events.append(("INFO", f"State -> TRACKING (id={obs.track_id}, ema_drone={self._smoothed_drone_conf:.2f})"))

                # Never advance into READY or ACTIVE while coasting without a live detection
                if obs.is_coasting:
                    if self.state in (SystemState.READY, SystemState.ACTIVE):
                        self.state = SystemState.TRACKING
                        events.append(("INFO", f"Coasting track {obs.track_id}; holding at TRACKING"))
                else:
                    if self._ready_since is None:
                        self._ready_since = ts
                    dwell = ts - self._ready_since

                    if self._engagement_active:
                        if self._active_since is None:
                            self._active_since = ts
                        if (ts - self._active_since) >= self.cfg.active_dwell_sec and self.state != SystemState.ACTIVE:
                            self.state = SystemState.ACTIVE
                            self._locked_track_id = obs.track_id
                            events.append(("WARN", f"State -> ACTIVE (id={obs.track_id})"))
                        elif self.state == SystemState.PREVIEW_SCAN:
                            self.state = SystemState.TRACKING
                    else:
                        self._active_since = None
                        if dwell >= self.cfg.ready_dwell_sec:
                            if self.state != SystemState.READY:
                                self.state = SystemState.READY
                                self._locked_track_id = obs.track_id
                                events.append(("INFO", f"State -> READY (id={obs.track_id}, dwell={dwell:.2f}s)"))
                        else:
                            if self.state == SystemState.READY:
                                self.state = SystemState.TRACKING
                                events.append(("INFO", f"State -> TRACKING (id={obs.track_id})"))
            else:
                # Below threshold / non-drone: hold briefly within lock_hold_sec if previously locked/tracking same ID
                in_hold = (
                    self._last_valid_ts is not None
                    and (ts - self._last_valid_ts) <= self.cfg.lock_hold_sec
                    and self.state in (SystemState.TRACKING, SystemState.READY)
                )
                if in_hold:
                    if self.state == SystemState.READY:
                        self.state = SystemState.TRACKING
                    events.append(("INFO", f"Brief low-conf/non-drone gap on track {obs.track_id}; holding lock window"))
                else:
                    self._reset_track_dwell()
                    self._locked_track_id = None
                    if self.state != SystemState.PREVIEW_SCAN:
                        self.state = SystemState.PREVIEW_SCAN
                        events.append(("INFO", "State -> PREVIEW_SCAN"))

        # 3. Missing observation (None): apply lock_hold_sec before resetting dwell/state
        elif obs is None:
            if self.active_track is not None and (ts - self.active_track.timestamp) > self.cfg.stale_observation_sec:
                self.active_track = None
                self._clear_lock_state()
                if self.state != SystemState.PREVIEW_SCAN:
                    self.state = SystemState.PREVIEW_SCAN
                    events.append(("INFO", "State -> PREVIEW_SCAN"))
            elif (
                self._last_valid_ts is not None
                and (ts - self._last_valid_ts) <= self.cfg.lock_hold_sec
                and self.state in (SystemState.TRACKING, SystemState.READY)
            ):
                # Hold track ID, EMA, and dwell across brief 1-2 frame dropouts; step READY down to TRACKING while unobserved
                events.append(("INFO", f"Dropout hold ({ts - self._last_valid_ts:.3f}s <= {self.cfg.lock_hold_sec:.2f}s); keeping state/ID/dwell"))
            else:
                self._reset_track_dwell()
                self._locked_track_id = None
                if self.state != SystemState.PREVIEW_SCAN:
                    self.state = SystemState.PREVIEW_SCAN
                    events.append(("INFO", "State -> PREVIEW_SCAN"))

        return SupervisorDecision(state=self.state, active_track=self._track_dict(), events=events)

    def _track_dict(self) -> Optional[Dict[str, Any]]:
        t = self.active_track
        if t is None:
            return None
        return {
            "track_id": t.track_id,
            "frame_id": t.frame_id,
            "timestamp": t.timestamp,
            "bbox_xyxy": list(t.bbox_xyxy),
            "detector_conf": t.detector_conf,
            "cls_label": t.cls_label,
            "cls_conf": t.cls_conf,
            "smoothed_drone_conf": round(self._smoothed_drone_conf, 4),
            "is_coasting": t.is_coasting,
            "locked_track_id": self._locked_track_id,
            "range_m": t.range_m,
        }
