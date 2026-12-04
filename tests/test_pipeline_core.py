import numpy as np

from core.capture import FramePacket, FrameRingBuffer, extract_padded_roi
from core.estimator import RangeContract, estimate_range_from_bbox, project_camera_ray_to_world
from core.supervisor import CUASSupervisor, SystemState, TrackObservation
from core.tracker import BBoxKalmanTracker, cxcywh_to_xyxy


def test_ring_buffer_and_roi():
    buf = FrameRingBuffer(maxlen=3)
    for fid in range(1, 6):
        img = np.full((240, 320, 3), fid * 10, dtype=np.uint8)
        buf.push(FramePacket(frame_id=fid, timestamp=float(fid), image=img))

    assert buf.get_by_id(1) is None
    assert buf.get_by_id(2) is None
    pkt4 = buf.get_by_id(4)
    assert pkt4 is not None and pkt4.frame_id == 4

    roi = extract_padded_roi(pkt4.image, (50.0, 50.0, 90.0, 90.0), pad_ratio=0.25, out_size=(128, 128))
    assert roi is not None and roi.shape == (128, 128, 3)


def test_kalman_tracker_coast_and_reacquire():
    trk = BBoxKalmanTracker(iou_threshold=0.2, max_missed=5)
    t0 = 10.0
    active = trk.update([((100.0, 100.0, 140.0, 140.0), 0.9)], frame_id=1, timestamp=t0, dt=0.1)
    assert len(active) == 1
    tid = active[0].track_id

    # Missed detection: filter coasts forward
    trk.update([], frame_id=2, timestamp=t0 + 0.1, dt=0.1)
    assert len(trk.tracks) == 1
    assert trk.tracks[0].missed == 1
    pred_box = cxcywh_to_xyxy(trk.tracks[0].mean)
    assert len(pred_box) == 4

    # Re-acquire near predicted position
    reacq = trk.update([(pred_box, 0.85)], frame_id=3, timestamp=t0 + 0.2, dt=0.1)
    assert len(reacq) == 1 and reacq[0].track_id == tid and reacq[0].missed == 0


def test_supervisor_rejects_bird_and_handles_stale():
    sup = CUASSupervisor()
    t0 = 50.0

    # Bird observation should not promote to READY
    d_bird = sup.step(
        TrackObservation(
            track_id=7,
            frame_id=1,
            timestamp=t0,
            bbox_xyxy=(10.0, 10.0, 30.0, 30.0),
            detector_conf=0.8,
            cls_label="bird",
            cls_conf=0.95,
        ),
        now=t0,
    )
    assert d_bird.state == SystemState.PREVIEW_SCAN

    # Drone observation progresses to READY after dwell
    sup.step(
        TrackObservation(
            track_id=8,
            frame_id=2,
            timestamp=t0 + 0.1,
            bbox_xyxy=(100.0, 100.0, 140.0, 130.0),
            detector_conf=0.9,
            cls_label="drone",
            cls_conf=0.92,
        ),
        now=t0 + 0.1,
    )
    d_ready = sup.step(
        TrackObservation(
            track_id=8,
            frame_id=15,
            timestamp=t0 + 0.6,
            bbox_xyxy=(102.0, 101.0, 142.0, 131.0),
            detector_conf=0.9,
            cls_label="drone",
            cls_conf=0.94,
        ),
        now=t0 + 0.6,
    )
    assert d_ready.state == SystemState.READY

    # Stale timeout returns to PREVIEW_SCAN
    d_stale = sup.step(None, now=t0 + 1.5)
    assert d_stale.state == SystemState.PREVIEW_SCAN


def test_range_contract_and_world_projection():
    unavail = estimate_range_from_bbox((10, 10, 50, 50), focal_length_px=None)
    assert unavail.contract == RangeContract.UNAVAILABLE and unavail.range_m is None

    approx = estimate_range_from_bbox((100, 100, 140, 140), focal_length_px=800.0, known_wingspan_m=0.65)
    assert approx.contract == RangeContract.APPROXIMATE_SIZE and approx.range_m is not None

    world_pt = project_camera_ray_to_world(320.0, 240.0, 800.0, 800.0, 320.0, 240.0, 25.0, (1.0, 2.0, 3.0))
    assert np.allclose(world_pt, np.array([1.0, 2.0, 28.0]))


if __name__ == "__main__":
    test_ring_buffer_and_roi()
    test_kalman_tracker_coast_and_reacquire()
    test_supervisor_rejects_bird_and_handles_stale()
    test_range_contract_and_world_projection()
    print("All core pipeline unit tests passed.")
