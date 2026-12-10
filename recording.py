"""Run recording and replay: video.mp4 plus one json line per frame clock entry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frame import Frame

_FPS = 30.0  # the mp4 is for eyeballing; replay cadence comes from frames.jsonl


@dataclass(frozen=True, slots=True)
class FrameStamp:
    """Recorded clock entry for one frame."""

    seq: int
    timestamp: float


def load_frames(run_dir: Path) -> tuple[FrameStamp, ...]:
    """Every frames.jsonl entry of a run, in write order."""
    stamps: list[FrameStamp] = []
    for line in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # a run killed mid-write leaves a truncated last line
            break
        stamps.append(FrameStamp(seq=int(row["seq"]), timestamp=float(row["timestamp"])))
    return tuple(stamps)


class VideoRecorder:
    """Appends every frame to video.mp4 and its receipt time to frames.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self._video_path = run_dir / "video.mp4"
        self._video: cv2.VideoWriter | None = None
        self._clock = (run_dir / "frames.jsonl").open("w", encoding="utf-8")

    def write(self, frame: Frame) -> None:
        if self._video is None:
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            self._video = cv2.VideoWriter(str(self._video_path), fourcc, _FPS, (frame.width, frame.height))
            if not self._video.isOpened():
                raise RuntimeError(f"cannot write {self._video_path}")
        self._video.write(frame.image)
        self._clock.write(json.dumps({"seq": frame.seq, "timestamp": frame.timestamp}) + "\n")

    def close(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None
        if not self._clock.closed:
            self._clock.close()


class ReplaySource:
    """Replays a run's video.mp4 at the cadence recorded in frames.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self._stamps = load_frames(run_dir)
        self._video = cv2.VideoCapture(str(run_dir / "video.mp4"))
        if not self._video.isOpened():
            raise RuntimeError(f"cannot open {run_dir / 'video.mp4'}")
        self._started: float | None = None
        self._next = 0
        self._closed = False

    def latest(self) -> Frame | None:
        """The next recorded frame once its recorded delay has elapsed, else None."""
        if self._closed or self._next >= len(self._stamps):
            return None
        now = time.monotonic()
        if self._started is None:
            self._started = now
        stamp = self._stamps[self._next]
        if now - self._started < stamp.timestamp - self._stamps[0].timestamp:
            return None
        ok, image = self._video.read()
        if not ok:
            raise RuntimeError(f"video.mp4 ended before frame {stamp.seq}")
        self._next += 1
        # The recorded timestamp keeps replay deterministic for time-dependent logic.
        return Frame(seq=stamp.seq, timestamp=stamp.timestamp, image=np.asarray(image, dtype=np.uint8))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._video.release()
