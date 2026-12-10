"""Detector training, ONNX export and held-out evaluation, driven by the parent CLI."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import onnxruntime as ort

from detector import Detection, Detector, Session, iou
from frame import Frame
from state import Pixel

_HIT_IOU = 0.5


def train(data: Path, out: Path, base: str = "yolov8n.pt", epochs: int = 60) -> Path:
    """Fine-tune on a data.yaml whose frames are split by match, so one match never spans train and val."""
    # optional dependency: only the 'detector' group installs ultralytics.
    from ultralytics import YOLO  # pyright: ignore[reportMissingImports]

    model = YOLO(base)
    # shortcut: this assumes a frame belongs to one match only, upgrade once captures share frames
    model.train(data=str(data), epochs=epochs, project=str(out), name="train", exist_ok=True)
    return out / "train" / "weights" / "best.pt"


def export(weights: Path, out: Path, imgsz: int = 640) -> Path:
    """Export NMS-free ONNX, because decode_yolo_output runs its own greedy NMS."""
    # optional dependency: only the 'detector' group installs ultralytics.
    from ultralytics import YOLO  # pyright: ignore[reportMissingImports]

    produced = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, nms=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    if produced != out:
        shutil.copyfile(produced, out)
    shape = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).get_outputs()[0].shape
    if not is_raw_layout(shape):
        raise ValueError(f"export is {shape}; decode_yolo_output reads (1, 4 + classes, anchors)")
    return out


def evaluate(
    model: Path | Session,
    manifest: Path,
    confidence: float = 0.25,
    input_size: tuple[int, int] = (640, 640),
) -> dict[str, float]:
    """Recall at IoU 0.5, mean matched IoU and p95 detection time over held-out frames."""
    detector = Detector(model, {}, input_size)
    targets = 0
    overlaps: list[float] = []
    timings: list[float] = []
    for seq, (image_path, truth) in enumerate(_read_manifest(manifest)):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"unreadable image: {image_path}")
        frame = Frame(seq=seq, timestamp=0.0, image=np.asarray(image, dtype=np.uint8))
        started = time.perf_counter()
        found = detector.detect(frame, (0, 0, frame.width, frame.height), confidence)
        timings.append((time.perf_counter() - started) * 1000)
        targets += len(truth)
        overlaps.extend(_matched_iou(truth, found))
    return {
        "recall": len(overlaps) / targets if targets else 0.0,
        "mean_iou": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "p95_ms": sorted(timings)[math.ceil(0.95 * len(timings)) - 1] if timings else 0.0,
    }


def is_raw_layout(shape: Sequence[object]) -> bool:
    """True for (1, 4 + classes, anchors), the layout decode_yolo_output reads."""
    if len(shape) != 3 or shape[0] != 1:
        return False
    classes, anchors = shape[1], shape[2]
    if not isinstance(classes, int) or classes <= 4:
        return False
    return not isinstance(anchors, int) or anchors > classes


def _read_manifest(path: Path) -> tuple[tuple[Path, tuple[Detection, ...]], ...]:
    """Ground truth per frame; image paths resolve against the manifest's own folder."""
    frames: list[tuple[Path, tuple[Detection, ...]]] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        record = cast(dict[str, object], json.loads(line))
        image = record.get("image")
        if not isinstance(image, str):
            raise ValueError(f"{path}:{number}: image must be a string")
        labels = cast(list[dict[str, object]], record.get("labels", []))
        frames.append((path.parent / image, tuple(_truth(label, number) for label in labels)))
    return tuple(frames)


def _truth(raw: dict[str, object], number: int) -> Detection:
    """A held-out box, carried as a Detection so matching reads one type."""
    class_id, box = raw.get("class_id"), raw.get("box")
    if not isinstance(class_id, int) or not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"manifest line {number}: needs an int class_id and a four-number box")
    x1, y1, x2, y2 = cast(list[float], box)
    return Detection(
        class_id=class_id,
        label=str(class_id),
        confidence=1.0,
        box=(x1, y1, x2, y2),
        ground=Pixel(x=(x1 + x2) / 2, y=y2),
    )


def _matched_iou(truth: Sequence[Detection], found: Sequence[Detection]) -> list[float]:
    """Greedy one-to-one same-class matches at IoU 0.5, as their IoUs."""
    pairs = sorted(
        (
            (iou(target.box, prediction.box), target_index, prediction_index)
            for target_index, target in enumerate(truth)
            for prediction_index, prediction in enumerate(found)
            if target.class_id == prediction.class_id
        ),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    taken_truth: set[int] = set()
    taken_found: set[int] = set()
    overlaps: list[float] = []
    for overlap, target_index, prediction_index in pairs:
        if overlap < _HIT_IOU or target_index in taken_truth or prediction_index in taken_found:
            continue
        taken_truth.add(target_index)
        taken_found.add(prediction_index)
        overlaps.append(overlap)
    return overlaps
