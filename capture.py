"""Newest-frame capture: one shared slot fed by a scrcpy v4l2 reader thread."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from frame import Frame


class LatestFrame:
    """Single-slot buffer: a slow consumer sees the newest frame, never a backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._failure: BaseException | None = None

    def publish(self, frame: Frame) -> None:
        with self._lock:
            self._frame = frame

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def fail(self, error: BaseException) -> None:
        """Record a reader's fatal error for the next stalled() call to raise."""
        with self._lock:
            self._failure = error

    def stalled(self, now: float, timeout: float) -> bool:
        """True when the newest frame is older than ``timeout``, or none arrived yet."""
        with self._lock:
            failure, frame = self._failure, self._frame
        if failure is not None:
            raise RuntimeError("capture reader failed") from failure
        return frame is None or now - frame.timestamp > timeout


class V4L2Source:
    """scrcpy's v4l2 device, drained by a daemon thread into one shared slot."""

    def __init__(self, device: int | str) -> None:
        self._capture = cv2.VideoCapture(device)
        if not self._capture.isOpened():
            raise RuntimeError(f"cannot open capture device {device!r}; is the scrcpy v4l2 sink up?")
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # only the freshest driver buffer is worth having
        self._frames = LatestFrame()
        self._closed = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, name="v4l2-reader", daemon=True)
        self._reader.start()

    def latest(self) -> Frame | None:
        return None if self._closed.is_set() else self._frames.latest()

    def stalled(self, now: float, timeout: float) -> bool:
        return self._frames.stalled(now, timeout)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        # shortcut: a reader blocked in read() can race the release, upgrade if that ever crashes us
        self._reader.join(timeout=1.0)
        self._capture.release()

    def _read_loop(self) -> None:
        seq = 0
        try:
            while not self._closed.is_set():
                ok, image = self._capture.read()
                if not ok:
                    time.sleep(0.05)  # a device that stops delivering must not spin the CPU
                    continue
                pixels = np.asarray(image, dtype=np.uint8)
                self._frames.publish(Frame(seq=seq, timestamp=time.monotonic(), image=pixels))
                seq += 1
        except Exception as error:  # a dying reader must not take the process with it
            self._frames.fail(error)
