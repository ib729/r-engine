from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from detector import Detection, Detector, Tracker, decode_yolo_output, letterbox, undo_letterbox
from frame import Frame
from state import ARENA_COLS, ARENA_ROWS, Pixel, Tile, Unit

LABELS = {0: "knight", 1: "tower"}


def output_of(*anchors: tuple[float, float, float, float, float, float]) -> npt.NDArray[np.float32]:
    """(cx, cy, w, h, knight score, tower score) rows in the export layout."""
    return np.array(anchors, dtype=np.float32).T[None]


def hit(label: str, x: float, y: float) -> Detection:
    """A 20x20 detection whose floor point sits at (x, y)."""
    return Detection(
        class_id=0,
        label=label,
        confidence=0.9,
        box=(x - 10, y - 10, x + 10, y + 10),
        ground=Pixel(x=x, y=y),
    )


def to_tile(pixel: Pixel) -> Tile | None:
    return Tile(col=int(pixel.x // 10) % ARENA_COLS, row=int(pixel.y // 10) % ARENA_ROWS)


class FakeSession:
    """Stands in for onnxruntime.InferenceSession and records what it was fed."""

    def __init__(self, output: npt.NDArray[np.float32]) -> None:
        self.output = output
        self.fed: dict[str, npt.NDArray[np.float32]] = {}

    def run(
        self, output_names: None, input_feed: dict[str, npt.NDArray[np.float32]]
    ) -> list[npt.NDArray[np.float32]]:
        self.fed = input_feed
        return [self.output]


def test_letterbox_pads_a_portrait_image_on_the_short_axis() -> None:
    canvas, scale, pad = letterbox(np.full((80, 120, 3), 255, dtype=np.uint8), (64, 64))
    assert canvas.shape == (64, 64, 3)
    assert (scale, pad) == (64 / 120, (0.0, 10.0))
    assert np.all(canvas[:10] == 114)
    assert np.all(canvas[10:53] == 255)
    assert np.all(canvas[53:] == 114)


def test_undo_letterbox_round_trips_a_box() -> None:
    _, scale, pad = letterbox(np.zeros((120, 80, 3), dtype=np.uint8), (64, 64))
    assert pad == (10.0, 0.0)
    box = (10.0, 20.0, 30.0, 60.0)
    letterboxed = (
        box[0] * scale + pad[0],
        box[1] * scale + pad[1],
        box[2] * scale + pad[0],
        box[3] * scale + pad[1],
    )
    assert undo_letterbox(letterboxed, scale, pad) == pytest.approx(box)


def test_decode_reads_two_anchors_in_frame_pixels() -> None:
    detections = decode_yolo_output(
        output_of(
            (32.0, 32.0, 16.0, 16.0, 0.9, 0.1),
            (100.0, 50.0, 10.0, 10.0, 0.1, 0.8),
        ),
        1.0,
        (0.0, 0.0),
        LABELS,
    )
    assert [detection.label for detection in detections] == ["knight", "tower"]
    assert [detection.confidence for detection in detections] == pytest.approx([0.9, 0.8])
    assert detections[0].box == (24.0, 24.0, 40.0, 40.0)
    assert detections[0].ground == Pixel(x=32.0, y=40.0)
    assert detections[1].box == (95.0, 45.0, 105.0, 55.0)
    assert detections[1].ground == Pixel(x=100.0, y=55.0)


def test_decode_drops_anchors_under_the_confidence_threshold() -> None:
    quiet = output_of((32.0, 32.0, 16.0, 16.0, 0.2, 0.1))
    assert decode_yolo_output(quiet, 1.0, (0.0, 0.0), LABELS) == ()
    assert len(decode_yolo_output(quiet, 1.0, (0.0, 0.0), LABELS, confidence=0.1)) == 1


def test_nms_keeps_the_stronger_duplicate_and_other_classes() -> None:
    duplicated = output_of(
        (30.0, 30.0, 40.0, 40.0, 0.9, 0.0),
        (32.0, 32.0, 40.0, 40.0, 0.6, 0.0),
    )
    kept = decode_yolo_output(duplicated, 1.0, (0.0, 0.0), LABELS)
    assert [detection.confidence for detection in kept] == pytest.approx([0.9])
    mixed = output_of(
        (30.0, 30.0, 40.0, 40.0, 0.9, 0.0),
        (32.0, 32.0, 40.0, 40.0, 0.0, 0.6),
    )
    assert len(decode_yolo_output(mixed, 1.0, (0.0, 0.0), LABELS)) == 2


def test_decode_offsets_into_frame_pixels_and_clips_to_the_crop() -> None:
    crop = (100.0, 200.0, 150.0, 250.0)
    inside = decode_yolo_output(output_of((0.0, 0.0, 20.0, 20.0, 0.9, 0.0)), 1.0, (0.0, 0.0), LABELS, crop=crop)
    assert inside[0].box == (100.0, 200.0, 110.0, 210.0)
    assert inside[0].ground == Pixel(x=105.0, y=210.0)
    gone = decode_yolo_output(output_of((-40.0, -40.0, 20.0, 20.0, 0.9, 0.0)), 1.0, (0.0, 0.0), LABELS, crop=crop)
    assert gone == ()


def test_detector_feeds_a_letterboxed_rgb_crop_and_lands_boxes_in_frame_pixels() -> None:
    session = FakeSession(output_of((32.0, 32.0, 8.0, 8.0, 0.9, 0.0)))
    detector = Detector(session, LABELS, (64, 64))
    frame = Frame(seq=1, timestamp=0.0, image=np.full((100, 100, 3), (10, 20, 30), dtype=np.uint8))
    detected = detector.detect(frame, (0, 0, 100, 50))
    blob = session.fed["images"]
    assert blob.shape == (1, 3, 64, 64)
    assert float(blob[0, 0, 0, 0]) == pytest.approx(114 / 255)
    assert [float(blob[0, channel, 32, 0]) for channel in range(3)] == pytest.approx(
        [30 / 255, 20 / 255, 10 / 255]
    )
    assert detected[0].box == pytest.approx((43.75, 18.75, 56.25, 31.25))
    assert detected[0].ground == Pixel(x=50.0, y=31.25)


def test_tracker_follows_a_unit_through_a_missed_frame() -> None:
    tracker = Tracker()
    first = {
        unit.kind: unit
        for unit in tracker.update((hit("knight", 100, 205), hit("tower", 40, 45)), 1.0, to_tile)
    }
    assert (first["knight"].side, first["knight"].tile) == ("enemy", Tile(10, 20))
    assert (first["tower"].side, first["tower"].tile) == ("own", Tile(4, 4))

    second = {
        unit.kind: unit
        for unit in tracker.update((hit("knight", 105, 205), hit("tower", 40, 45)), 2.0, to_tile)
    }
    assert (second["knight"].pos.x, second["knight"].last_seen) == (105.0, 2.0)

    third = {
        unit.kind: unit
        for unit in tracker.update((hit("tower", 40, 45),), 3.0, to_tile)
    }
    assert sorted(third) == ["knight", "tower"]
    assert third["knight"].pos.x == 105.0
    assert third["knight"].last_seen == 2.0
    assert third["tower"].last_seen == 3.0


def test_tracker_forgets_a_unit_after_enough_missed_updates() -> None:
    tracker = Tracker()
    tracker.update((hit("knight", 100, 205),), 1.0, to_tile)
    units: tuple[Unit, ...] = ()
    for step in range(10):
        units = tracker.update((), 2.0 + step, to_tile)
    assert units == ()


def body(label: str, x: float, y: float, size: float = 60.0) -> Detection:
    """A tall detection whose floor point sits at (x, y)."""
    return Detection(
        class_id=0,
        label=label,
        confidence=0.9,
        box=(x - size / 2, y - size / 2, x + size / 2, y + size / 2),
        ground=Pixel(x=x, y=y),
    )


def test_tracker_calls_a_troop_that_advanced_toward_us_enemy() -> None:
    """Row 0 is our end, so a troop whose row fell is theirs even once it stands on our half."""
    tracker = Tracker()
    seen: list[tuple[int, str]] = []
    for step in range(9):
        units = tracker.update((body("knight", 700, 180 - 10 * step),), 1.0 + step, to_tile)
        row = units[0].tile.row if units[0].tile else -1
        seen.append((row, units[0].side))
    assert seen[0] == (18, "enemy")
    assert seen[-1] == (10, "enemy"), seen


def test_tracker_calls_a_troop_that_advanced_away_own() -> None:
    tracker = Tracker()
    seen: list[tuple[int, str]] = []
    for step in range(9):
        units = tracker.update((body("knight", 700, 80 + 10 * step),), 1.0 + step, to_tile)
        row = units[0].tile.row if units[0].tile else -1
        seen.append((row, units[0].side))
    assert seen[0] == (8, "own")
    assert seen[-1] == (16, "own"), seen
