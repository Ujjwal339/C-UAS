from core.mavlink_follower import FollowerConfig, MAVLinkFollower
from core.supervisor import SystemState, TrackObservation


def test_follower_inactive_when_unlocked_or_coasting():
    follower = MAVLinkFollower(FollowerConfig(min_standoff_m=10.0))
    obs = TrackObservation(
        track_id=3,
        frame_id=10,
        timestamp=50.0,
        bbox_xyxy=(800.0, 200.0, 840.0, 230.0),
        detector_conf=0.88,
        cls_label="drone",
        cls_conf=0.95,
        is_coasting=False,
        range_m=30.0,
    )

    sp_preview = follower.compute_setpoint(SystemState.PREVIEW_SCAN, obs, now=50.0)
    assert not sp_preview.active
    assert (sp_preview.vx_body_mps, sp_preview.vy_body_mps, sp_preview.vz_body_mps, sp_preview.yaw_rate_deg_s) == (0.0, 0.0, 0.0, 0.0)

    coasting_obs = TrackObservation(**{**obs.__dict__, "is_coasting": True})
    sp_coast = follower.compute_setpoint(SystemState.READY, coasting_obs, now=50.0)
    assert not sp_coast.active


def test_follower_respects_standoff_and_clamps_rates():
    cfg = FollowerConfig(
        min_standoff_m=10.0,
        desired_standoff_m=20.0,
        max_vel_xy_mps=3.0,
        max_vel_z_mps=1.2,
        max_yaw_rate_deg_s=25.0,
    )
    follower = MAVLinkFollower(cfg)

    far_obs = TrackObservation(
        track_id=7,
        frame_id=20,
        timestamp=60.0,
        bbox_xyxy=(1200.0, 650.0, 1250.0, 690.0),
        detector_conf=0.92,
        cls_label="drone",
        cls_conf=0.96,
        range_m=45.0,
    )
    sp_far = follower.compute_setpoint(SystemState.READY, far_obs, frame_wh=(1280, 720), now=60.0)
    assert sp_far.active
    assert -3.0 <= sp_far.vx_body_mps <= 3.0
    assert -3.0 <= sp_far.vy_body_mps <= 3.0
    assert -1.2 <= sp_far.vz_body_mps <= 1.2
    assert -25.0 <= sp_far.yaw_rate_deg_s <= 25.0
    assert sp_far.vx_body_mps > 0.0

    close_obs = TrackObservation(**{**far_obs.__dict__, "range_m": 8.0})
    sp_close = follower.compute_setpoint(SystemState.ACTIVE, close_obs, frame_wh=(1280, 720), now=60.0)
    assert sp_close.active
    assert sp_close.vx_body_mps == 0.0


def test_follower_yields_on_pilot_override_or_stale_obs():
    follower = MAVLinkFollower()
    obs = TrackObservation(
        track_id=2,
        frame_id=5,
        timestamp=10.0,
        bbox_xyxy=(640.0, 360.0, 680.0, 390.0),
        detector_conf=0.9,
        range_m=25.0,
    )

    sp_stale = follower.compute_setpoint(SystemState.READY, obs, now=10.5)
    assert not sp_stale.active

    follower.set_pilot_override(True)
    sp_ovr = follower.compute_setpoint(SystemState.READY, obs, now=10.1)
    assert not sp_ovr.active
