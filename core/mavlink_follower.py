from dataclasses import dataclass
import math
from typing import Optional, Tuple
from core.supervisor import SystemState, TrackObservation


@dataclass
class FollowerConfig:
    min_standoff_m: float = 2.0
    desired_standoff_m: float = 5.0
    max_vel_xy_mps: float = 4.0
    max_vel_z_mps: float = 1.5
    max_yaw_rate_deg_s: float = 35.0
    kp_yaw_deg_per_norm_x: float = 40.0
    kp_vz_per_norm_y: float = 2.0
    kp_closing_mps_per_m: float = 0.35
    command_timeout_sec: float = 0.25

    def __post_init__(self) -> None:
        if self.min_standoff_m < 1.0:
            self.min_standoff_m = 1.0
        if self.desired_standoff_m < self.min_standoff_m:
            self.desired_standoff_m = self.min_standoff_m + 3.0

@dataclass
class VelocitySetpoint:
    vx_body_mps: float
    vy_body_mps: float
    vz_body_mps: float
    yaw_rate_deg_s: float
    active: bool
    reason: str


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class MAVLinkFollower:
    """Computes bounded body-frame velocity/yaw-rate setpoints from locked C-UAS tracks."""

    def __init__(self, config: Optional[FollowerConfig] = None, connection_str: Optional[str] = None):
        self.cfg = config or FollowerConfig()
        self.connection_str = connection_str
        self._mav = None
        self._pilot_override = False
        self._offboard_enabled = True

        if connection_str:
            try:
                from pymavlink import mavutil

                self._mav = mavutil.mavlink_connection(connection_str)
            except Exception:
                self._mav = None

    def set_pilot_override(self, overridden: bool) -> None:
        self._pilot_override = bool(overridden)

    def set_offboard_enabled(self, enabled: bool) -> None:
        self._offboard_enabled = bool(enabled)

    def compute_setpoint(
        self,
        state: SystemState,
        obs: Optional[TrackObservation],
        frame_wh: Tuple[int, int] = (1280, 720),
        now: Optional[float] = None,
    ) -> VelocitySetpoint:
        if self._pilot_override:
            return VelocitySetpoint(0.0, 0.0, 0.0, 0.0, False, "RC/pilot override active")
        if not self._offboard_enabled:
            return VelocitySetpoint(0.0, 0.0, 0.0, 0.0, False, "Guided/Offboard mode not active")
        if state not in (SystemState.READY, SystemState.ACTIVE):
            return VelocitySetpoint(0.0, 0.0, 0.0, 0.0, False, f"Supervisor state {state.value} not locked")
        if obs is None or obs.is_coasting:
            return VelocitySetpoint(0.0, 0.0, 0.0, 0.0, False, "No live non-coasting observation")
        if now is not None and (now - obs.timestamp) > self.cfg.command_timeout_sec:
            return VelocitySetpoint(0.0, 0.0, 0.0, 0.0, False, "Observation stale for guidance")

        fw = max(1.0, float(frame_wh[0]))
        fh = max(1.0, float(frame_wh[1]))
        x1, y1, x2, y2 = obs.bbox_xyxy
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Normalized image error in [-1, 1]
        err_x = _clamp((cx - 0.5 * fw) / (0.5 * fw), -1.0, 1.0)
        err_y = _clamp((cy - 0.5 * fh) / (0.5 * fh), -1.0, 1.0)

        yaw_rate = _clamp(err_x * self.cfg.kp_yaw_deg_per_norm_x, -self.cfg.max_yaw_rate_deg_s, self.cfg.max_yaw_rate_deg_s)
        # In NED/body frame, negative vz climbs when target is above center (err_y < 0)
        vz = _clamp(err_y * self.cfg.kp_vz_per_norm_y, -self.cfg.max_vel_z_mps, self.cfg.max_vel_z_mps)

        # Enforce minimum standoff distance when range estimate is available
        vx = 0.0
        if obs.range_m is not None and math.isfinite(obs.range_m):
            if obs.range_m <= self.cfg.min_standoff_m:
                vx = 0.0
            else:
                range_err = obs.range_m - self.cfg.desired_standoff_m
                vx = _clamp(range_err * self.cfg.kp_closing_mps_per_m, -self.cfg.max_vel_xy_mps, self.cfg.max_vel_xy_mps)
                if obs.range_m < self.cfg.min_standoff_m + 2.0 and vx > 0.0:
                    vx = 0.0

        vy = _clamp(-err_x * 1.5, -self.cfg.max_vel_xy_mps, self.cfg.max_vel_xy_mps)
        return VelocitySetpoint(
            vx_body_mps=round(vx, 3),
            vy_body_mps=round(vy, 3),
            vz_body_mps=round(vz, 3),
            yaw_rate_deg_s=round(yaw_rate, 2),
            active=True,
            reason=f"Tracking track_id={obs.track_id} in {state.value}",
        )

    def send_setpoint(self, sp: VelocitySetpoint, time_boot_ms: int = 0) -> bool:
        if not sp.active or self._mav is None or self._pilot_override:
            return False
        from pymavlink import mavutil

        # Ignore position and acceleration; send body-frame velocity + yaw rate
        type_mask = (
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
            | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        )
        self._mav.mav.set_position_target_local_ned_send(
            max(0, int(time_boot_ms)) & 0xFFFFFFFF,
            self._mav.target_system or 1,
            self._mav.target_component or 1,
            mavutil.mavlink.MAV_FRAME_BODY_NED,
            type_mask,
            0.0,
            0.0,
            0.0,
            float(sp.vx_body_mps),
            float(sp.vy_body_mps),
            float(sp.vz_body_mps),
            0.0,
            0.0,
            0.0,
            0.0,
            math.radians(float(sp.yaw_rate_deg_s)),
        )
        return True
