from pathlib import Path
from core.estimator import CameraConfig
from core.supervisor import CUASSupervisor, SystemState, TrackObservation
from core.tracker import BBoxKalmanTracker


def test_camera_config_load():
    cfg = CameraConfig.from_yaml(Path("configs/camera.yaml"))
    assert cfg.fx > 0 and cfg.fy > 0
    assert cfg.r_wc.shape == (3, 3)


def test_fast_target_tracking_and_active_transition():
    tracker = BBoxKalmanTracker(iou_threshold=0.18, max_missed=10)
    sup = CUASSupervisor()
    sup.set_engagement_active(True)

    t0 = 200.0
    # Rapid horizontal displacement simulating fast aerial movement
    tracks = tracker.update([((80.0, 120.0, 124.0, 152.0), 0.92)], frame_id=1, timestamp=t0, dt=0.04)
    tracks = tracker.update([((145.0, 122.0, 189.0, 154.0), 0.94)], frame_id=2, timestamp=t0 + 0.04, dt=0.04)
    assert len(tracks) == 1
    assert tracks[0].speed_px_per_sec > 0.0

    obs1 = TrackObservation(
        track_id=tracks[0].track_id,
        frame_id=2,
        timestamp=t0 + 0.04,
        bbox_xyxy=(145.0, 122.0, 189.0, 154.0),
        detector_conf=0.94,
        cls_label="drone",
        cls_conf=0.95,
    )
    sup.step(obs1, now=t0 + 0.04)

    obs2 = TrackObservation(
        track_id=tracks[0].track_id,
        frame_id=15,
        timestamp=t0 + 0.55,
        bbox_xyxy=(210.0, 124.0, 254.0, 156.0),
        detector_conf=0.95,
        cls_label="drone",
        cls_conf=0.96,
    )
    dec = sup.step(obs2, now=t0 + 0.55)
    assert dec.state == SystemState.ACTIVE


if __name__ == "__main__":
    test_camera_config_load()
    test_fast_target_tracking_and_active_transition()
    print("High-speed tracking and supervisor tests passed.")
