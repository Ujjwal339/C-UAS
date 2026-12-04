from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Dict, Optional, Tuple
import cv2
import numpy as np


@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    image: np.ndarray


class FrameRingBuffer:
    """Thread-safe ring buffer keyed by monotonic frame_id."""

    def __init__(self, maxlen: int = 120):
        self._buffer: deque[FramePacket] = deque(maxlen=maxlen)
        self._index: Dict[int, FramePacket] = {}
        self._lock = threading.Lock()

    def push(self, packet: FramePacket) -> None:
        with self._lock:
            if len(self._buffer) == self._buffer.maxlen and self._buffer:
                evicted = self._buffer[0]
                self._index.pop(evicted.frame_id, None)
            self._buffer.append(packet)
            self._index[packet.frame_id] = packet

    def get_by_id(self, frame_id: int) -> Optional[FramePacket]:
        with self._lock:
            return self._index.get(frame_id)

    def latest(self) -> Optional[FramePacket]:
        with self._lock:
            return self._buffer[-1] if self._buffer else None


def extract_padded_roi(
    image: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    pad_ratio: float = 0.25,
    out_size: Optional[Tuple[int, int]] = (128, 128),
) -> Optional[np.ndarray]:
    """Extract a padded crop from image; resizes if out_size is given."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio

    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(w, int(round(x2 + px)))
    iy2 = min(h, int(round(y2 + py)))

    if ix2 <= ix1 or iy2 <= iy1:
        return None

    crop = image[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return None
    if out_size is not None:
        return cv2.resize(crop, out_size, interpolation=cv2.INTER_LINEAR)
    return crop


class ReplayCaptureWorker:
    """Reads video/camera frames in a background thread and populates FrameRingBuffer."""

    def __init__(
        self,
        source: str | int,
        buffer: Optional[FrameRingBuffer] = None,
        loop: bool = True,
        target_fps: float = 30.0,
    ):
        self.source = int(source) if str(source).isdigit() else source
        self.buffer = buffer or FrameRingBuffer()
        self.loop = loop
        self.target_fps = max(1.0, target_fps)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_counter = 0
        self.eof_reached = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run_argus(self, sensor_id: int, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        import subprocess
        import numpy as np

        cmd = (
            f"gst-launch-1.0 -q nvarguscamerasrc sensor-id={sensor_id} ! "
            f"'video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1' ! "
            f"nvvidconv ! 'video/x-raw, format=BGRx' ! "
            f"videoconvert ! 'video/x-raw, format=BGR' ! fdsink fd=1"
        )
        frame_bytes = width * height * 3
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=frame_bytes * 2,
        )
        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set():
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                    if err.strip():
                        print(f"[argus] GStreamer stopped: {err.strip()}")
                    self.eof_reached = True
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                self._frame_counter += 1
                self.buffer.push(FramePacket(
                    frame_id=self._frame_counter,
                    timestamp=time.time(),
                    image=frame,
                ))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _run(self) -> None:
        if isinstance(self.source, str) and self.source.startswith("argus://"):
            sid_str = self.source.split("://", 1)[1].split("/", 1)[0] or "0"
            self._run_argus(int(sid_str))
            return
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.eof_reached = True
            return

        frame_interval = 1.0 / self.target_fps
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if self.loop and not isinstance(self.source, int):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.eof_reached = True
                    break

                self._frame_counter += 1
                pkt = FramePacket(
                    frame_id=self._frame_counter,
                    timestamp=time.time(),
                    image=frame,
                )
                self.buffer.push(pkt)

                elapsed = time.monotonic() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        finally:
            cap.release()
