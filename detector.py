"""Battlefield vision: letterboxed ONNX detection plus greedy unit tracking."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from frame import Frame
from state import ARENA_ROWS, Pixel, Side, Tile, Unit

Box = tuple[float, float, float, float]

_INPUT_NAME = "images"  # the only input name ultralytics exports use
_NMS_IOU = 0.45
_TRACK_IOU = 0.3
_MAX_MISSED = 5


@dataclass(frozen=True, slots=True)
class Detection:
    """One model hit: box in frame pixels and the arena floor point under it."""

    class_id: int
    label: str
    confidence: float
    box: Box
    ground: Pixel


def letterbox(
    image: npt.NDArray[np.uint8], size: tuple[int, int]
) -> tuple[npt.NDArray[np.uint8], float, tuple[float, float]]:
    """Fit ``image`` into a grey ``(width, height)`` canvas, keeping its aspect."""
    height, width = image.shape[:2]
    target_width, target_height = size
    scale = min(target_width / width, target_height / height)
    new_width, new_height = round(width * scale), round(height * scale)
    pad_x, pad_y = (target_width - new_width) // 2, (target_height - new_height) // 2
    canvas = np.full((target_height, target_width, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )
    return canvas, scale, (float(pad_x), float(pad_y))


def undo_letterbox(box: Box, scale: float, pad: tuple[float, float]) -> Box:
    """Map a letterboxed box back to the pixels the model was shown."""
    x1, y1, x2, y2 = box
    return (
        (x1 - pad[0]) / scale,
        (y1 - pad[1]) / scale,
        (x2 - pad[0]) / scale,
        (y2 - pad[1]) / scale,
    )


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def _clip_to_crop(box: Box, crop: Box) -> Box | None:
    """Move a crop-local box into frame pixels and cut it down to the crop."""
    x1 = min(max(box[0] + crop[0], crop[0]), crop[2])
    y1 = min(max(box[1] + crop[1], crop[1]), crop[3])
    x2 = min(max(box[2] + crop[0], crop[0]), crop[2])
    y2 = min(max(box[3] + crop[1], crop[1]), crop[3])
    return None if x2 <= x1 or y2 <= y1 else (x1, y1, x2, y2)


def decode_yolo_output(
    output: npt.NDArray[np.float32],
    scale: float,
    pad: tuple[float, float],
    labels: Mapping[int, str],
    confidence: float = 0.25,
    crop: Box | None = None,
) -> tuple[Detection, ...]:
    """Decode a ``(1, 4 + classes, anchors)`` YOLOv8/11 export into detections.

    ``crop`` is the ``x1, y1, x2, y2`` frame region the model saw: boxes come back
    in frame pixels, clipped to it. Greedy class-aware NMS, because the raw graph
    carries every anchor.
    """
    candidates: list[Detection] = []
    for row in output[0].T:
        class_id = int(np.argmax(row[4:]))
        score = float(row[4 + class_id])
        if score < confidence:
            continue
        cx, cy, width, height = (float(value) for value in row[:4])
        box = undo_letterbox(
            (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), scale, pad
        )
        if crop is not None:
            clipped = _clip_to_crop(box, crop)
            if clipped is None:
                continue
            box = clipped
        candidates.append(
            Detection(
                class_id=class_id,
                label=labels.get(class_id, str(class_id)),
                confidence=score,
                box=box,
                ground=Pixel(x=(box[0] + box[2]) / 2, y=box[3]),
            )
        )
    kept: list[Detection] = []
    for detection in sorted(candidates, key=lambda item: -item.confidence):
        rival = any(
            other.class_id == detection.class_id and iou(detection.box, other.box) > _NMS_IOU
            for other in kept
        )
        if not rival:
            kept.append(detection)
    return tuple(kept)


class Session(Protocol):
    """The slice of onnxruntime.InferenceSession this module needs."""

    def run(
        self, output_names: None, input_feed: dict[str, npt.NDArray[np.float32]]
    ) -> list[npt.NDArray[np.float32]]: ...


class Detector:
    """One ONNX Runtime CPU session, run on one letterboxed crop at a time."""

    def __init__(
        self,
        model: str | Path | Session,
        labels: Mapping[int, str],
        input_size: tuple[int, int],
    ) -> None:
        self._labels = dict(labels)
        self._input_size = input_size
        # cast: ort's stub widens the single output to a union, but a float32 model yields arrays.
        self._session: Session = (
            cast(Session, ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]))
            if isinstance(model, (str, Path))
            else model
        )

    def detect(
        self, frame: Frame, crop: tuple[int, int, int, int], confidence: float = 0.25
    ) -> tuple[Detection, ...]:
        """Detect inside the ``x1, y1, x2, y2`` crop and report in frame pixels."""
        x1, y1, x2, y2 = crop
        image, scale, pad = letterbox(frame.image[y1:y2, x1:x2], self._input_size)
        blob = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self._session.run(None, {_INPUT_NAME: blob})[0]
        return decode_yolo_output(output, scale, pad, self._labels, confidence, crop=crop)


@dataclass(frozen=True, slots=True)
class _Track:
    kind: str
    side: Side
    box: Box
    pos: Pixel
    tile: Tile | None
    confidence: float
    last_seen: float
    missed: int
    birth_row: int | None


def _side(tile: Tile | None, birth_row: int | None) -> Side:
    """Side from where the track came from, because one frame cannot say whose troop it is.

    Row 0 is the own-tower end, so a track whose row fell has advanced toward us and is theirs.
    shortcut: a track unseen for _MAX_MISSED updates is reborn without its birth row; upgrade if a lost troop ever reads as ours.
    """
    if tile is None:
        return "enemy"
    if birth_row is not None and tile.row < birth_row:
        return "enemy"
    if birth_row is not None and tile.row > birth_row:
        return "own"
    return "own" if tile.row < ARENA_ROWS // 2 else "enemy"


def _observe(
    detection: Detection, now: float, to_tile: Callable[[Pixel], Tile | None], birth_row: int | None = None
) -> _Track:
    tile = to_tile(detection.ground)
    born = birth_row if birth_row is not None else (tile.row if tile is not None else None)
    return _Track(
        kind=detection.label,
        side=_side(tile, born),
        box=detection.box,
        pos=detection.ground,
        tile=tile,
        confidence=detection.confidence,
        last_seen=now,
        missed=0,
        birth_row=born,
    )


class Tracker:
    """Greedy IoU association; a unit outlives ``_MAX_MISSED`` unseen updates."""

    def __init__(self) -> None:
        self._tracks: list[_Track] = []

    def update(
        self,
        detections: Sequence[Detection],
        now: float,
        to_tile: Callable[[Pixel], Tile | None],
    ) -> tuple[Unit, ...]:
        pairs = sorted(
            (
                (iou(track.box, detection.box), track_index, detection_index)
                for track_index, track in enumerate(self._tracks)
                for detection_index, detection in enumerate(detections)
            ),
            key=lambda pair: (-pair[0], pair[1], pair[2]),
        )
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        seen: list[_Track] = []
        for overlap, track_index, detection_index in pairs:
            if (
                overlap < _TRACK_IOU
                or track_index in matched_tracks
                or detection_index in matched_detections
            ):
                continue
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)
            seen.append(
                _observe(
                    detections[detection_index], now, to_tile, self._tracks[track_index].birth_row
                )
            )
        coasting = [
            replace(track, missed=track.missed + 1)
            for index, track in enumerate(self._tracks)
            if index not in matched_tracks and track.missed < _MAX_MISSED
        ]
        born = [
            _observe(detection, now, to_tile)
            for index, detection in enumerate(detections)
            if index not in matched_detections
        ]
        self._tracks = seen + coasting + born
        return tuple(
            Unit(
                kind=track.kind,
                side=track.side,
                pos=track.pos,
                tile=track.tile,
                confidence=track.confidence,
                last_seen=track.last_seen,
            )
            for track in self._tracks
        )
