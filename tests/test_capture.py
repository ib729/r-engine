from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from capture import AdbScreencapSource, LatestFrame, V4L2Source
from frame import Frame, FrameSource
from recording import FrameStamp, ReplaySource, VideoRecorder, load_frames

WIDTH, HEIGHT = 32, 24


def make_frame(seq: int, timestamp: float, shade: int = 0) -> Frame:
    return Frame(seq=seq, timestamp=timestamp, image=np.full((HEIGHT, WIDTH, 3), shade, dtype=np.uint8))


def wait_for(source: FrameSource, within: float) -> Frame | None:
    """Poll a live source, sleeping a few milliseconds at a time, until it has a frame."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        frame = source.latest()
        if frame is not None:
            return frame
        time.sleep(0.002)
    return None


def test_slow_consumer_only_ever_sees_the_newest_frame() -> None:
    buffer = LatestFrame()
    assert buffer.latest() is None
    for seq in range(50):
        buffer.publish(make_frame(seq, float(seq)))
    newest = buffer.latest()
    assert newest is not None and newest.seq == 49
    buffer.publish(make_frame(50, 50.0))
    after = buffer.latest()
    assert after is not None and after.seq == 50


def test_stall_detection_uses_the_newest_receipt_time() -> None:
    buffer = LatestFrame()
    assert buffer.stalled(now=10.0, timeout=1.0)
    buffer.publish(make_frame(0, timestamp=10.0))
    assert not buffer.stalled(now=10.9, timeout=1.0)
    assert buffer.stalled(now=11.1, timeout=1.0)


def test_a_dead_reader_surfaces_from_stalled() -> None:
    buffer = LatestFrame()
    buffer.publish(make_frame(0, timestamp=0.0))
    buffer.fail(ValueError("device vanished"))
    with pytest.raises(RuntimeError, match="capture reader failed") as raised:
        buffer.stalled(now=1.0, timeout=1.0)
    assert isinstance(raised.value.__cause__, ValueError)


def test_v4l2_source_rejects_a_device_it_cannot_open(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="cannot open capture device"):
        V4L2Source(str(tmp_path / "no-such-video"))


def test_v4l2_source_publishes_frames_then_stops_after_close(tmp_path: Path) -> None:
    # A tiny mp4 stands in for the device: cv2 drives the same capture path, no hardware needed.
    recorder = VideoRecorder(tmp_path)
    for seq in range(5):
        recorder.write(make_frame(seq, timestamp=float(seq), shade=seq * 10))
    recorder.close()
    source: FrameSource = V4L2Source(str(tmp_path / "video.mp4"))
    first = wait_for(source, 0.5)
    assert first is not None
    assert (first.width, first.height, first.image.dtype) == (WIDTH, HEIGHT, np.uint8)
    source.close()
    assert source.latest() is None


def test_recorder_and_replay_round_trip_the_recorded_cadence(tmp_path: Path) -> None:
    recorded = (0.0, 0.25, 0.3)
    recorder = VideoRecorder(tmp_path)
    for seq, timestamp in enumerate(recorded):
        recorder.write(make_frame(seq, timestamp=timestamp, shade=40 * seq))
    recorder.close()

    assert (tmp_path / "video.mp4").stat().st_size > 0
    assert load_frames(tmp_path) == tuple(FrameStamp(seq=seq, timestamp=ts) for seq, ts in enumerate(recorded))

    source: FrameSource = ReplaySource(tmp_path)
    first = source.latest()
    assert first is not None and (first.seq, first.timestamp) == (0, 0.0)
    assert source.latest() is None  # 0.25 s of recorded time is not due yet
    second = wait_for(source, 0.6)
    assert second is not None and second.seq == 1
    third = wait_for(source, 0.2)
    assert third is not None and third.seq == 2
    assert source.latest() is None  # the recorded run is exhausted
    source.close()
    assert source.latest() is None


def test_load_frames_keeps_the_complete_lines_of_a_truncated_run(tmp_path: Path) -> None:
    (tmp_path / "frames.jsonl").write_text('{"seq": 0, "timestamp": 1.5}\n{"seq": 1, "time', encoding="utf-8")
    assert load_frames(tmp_path) == (FrameStamp(seq=0, timestamp=1.5),)


def test_replay_rejects_a_run_dir_without_video(tmp_path: Path) -> None:
    (tmp_path / "frames.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot open"):
        ReplaySource(tmp_path)


def test_adb_screencap_source_decodes_png_frames(tmp_path: Path) -> None:
    png = tmp_path / "frame.png"
    _ = cv2.imwrite(str(png), np.full((90, 160, 3), 77, dtype=np.uint8))
    adb = tmp_path / "fake-adb"
    adb.write_text(f'#!/bin/sh\nif [ "$3" = "get-state" ]; then echo device; exit 0; fi\nexec cat "{png}"\n', encoding="utf-8")
    adb.chmod(0o755)

    source = AdbScreencapSource("serial", adb=str(adb))
    frame: Frame | None = None
    for _ in range(200):
        frame = source.latest()
        if frame is not None:
            break
        time.sleep(0.01)
    source.close()

    assert frame is not None, "the reader must publish a decoded frame"
    assert (frame.width, frame.height) == (160, 90)
    assert int(frame.image[0, 0, 0]) == 77
    assert source.latest() is None, "a closed source hands out nothing"


def test_adb_screencap_source_ignores_stderr_prefix_before_png(tmp_path: Path) -> None:
    png = tmp_path / "frame.png"
    _ = cv2.imwrite(str(png), np.full((60, 80, 3), 33, dtype=np.uint8))
    adb = tmp_path / "fake-adb"
    adb.write_text(
        f'#!/bin/sh\nif [ "$3" = "get-state" ]; then echo device; exit 0; fi\n'
        f'printf "/vendor/etc/hwdata/amdgpu.ids: No such file or directory\\n"\n'
        f'exec cat "{png}"\n',
        encoding="utf-8",
    )
    adb.chmod(0o755)

    source = AdbScreencapSource("serial", adb=str(adb))
    frame = wait_for(source, 2.0)
    source.close()

    assert frame is not None
    assert (frame.width, frame.height) == (80, 60)
    assert int(frame.image[0, 0, 0]) == 33


def test_adb_screencap_source_names_an_unauthorised_device(tmp_path: Path) -> None:
    adb = tmp_path / "fake-adb"
    adb.write_text('#!/bin/sh\necho unauthorized\nexit 0\n', encoding="utf-8")
    adb.chmod(0o755)
    with pytest.raises(RuntimeError, match="accept the debugging key"):
        _ = AdbScreencapSource("serial", adb=str(adb))
