"""Newest-frame capture: one shared slot fed by a v4l2 or adb screencap reader thread."""

from __future__ import annotations

import subprocess
import threading
import time

import cv2
import numpy as np
import numpy.typing as npt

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


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _decode_png(payload: bytes) -> npt.NDArray[np.uint8] | None:
    # adb exec-out merges stderr into stdout, so driver warnings can precede the PNG header.
    start = payload.find(_PNG_MAGIC)
    if start == -1:
        return None
    image = cv2.imdecode(np.frombuffer(payload[start:], dtype=np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else np.asarray(image, dtype=np.uint8)


class AdbScreencapSource:
    """Frames from ``adb exec-out screencap -p``: a few fps, the path that needs no v4l2 sink."""

    def __init__(self, serial: str, adb: str = "adb") -> None:
        self._command = [adb, "-s", serial, "exec-out", "screencap", "-p"]
        state = subprocess.run(
            [adb, "-s", serial, "get-state"], capture_output=True, text=True, timeout=15
        )
        if state.stdout.strip() != "device":
            detail = state.stdout.strip() or state.stderr.strip() or "no answer"
            raise RuntimeError(f"{serial} is not usable over adb ({detail}); accept the debugging key on the device")
        self._frames = LatestFrame()
        self._closed = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, name="screencap-reader", daemon=True)
        self._reader.start()

    def latest(self) -> Frame | None:
        return None if self._closed.is_set() else self._frames.latest()

    def stalled(self, now: float, timeout: float) -> bool:
        return self._frames.stalled(now, timeout)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        # shortcut: a reader waiting on adb finishes its current call, upgrade if that ever wedges shutdown
        self._reader.join(timeout=2.0)

    def _read_loop(self) -> None:
        seq = 0
        try:
            while not self._closed.is_set():
                done = subprocess.run(self._command, capture_output=True, timeout=30)
                pixels = _decode_png(done.stdout) if done.returncode == 0 else None
                if pixels is None:
                    time.sleep(0.2)  # a device that stops decoding must not spin the CPU
                    continue
                self._frames.publish(Frame(seq=seq, timestamp=time.monotonic(), image=pixels))
                seq += 1
        except Exception as error:  # a dying reader must not take the process with it
            self._frames.fail(error)
