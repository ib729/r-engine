from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest

import train_detector
from train_detector import is_raw_layout, evaluate


class FakeSession:
    """Stands in for onnxruntime.InferenceSession through the Session protocol."""

    def __init__(self, output: npt.NDArray[np.float32]) -> None:
        self.output = output
        self.calls = 0

    def run(
        self, output_names: None, input_feed: dict[str, npt.NDArray[np.float32]]
    ) -> list[npt.NDArray[np.float32]]:
        self.calls += 1
        return [self.output]


def output_of(*anchors: tuple[float, ...]) -> npt.NDArray[np.float32]:
    """(cx, cy, w, h, class scores...) rows in the export layout."""
    return np.array(anchors, dtype=np.float32).T[None]


def write_frame(folder: Path, name: str, boxes: list[list[float]]) -> str:
    """A black 64x64 png plus the manifest line that points at it."""
    assert cv2.imwrite(str(folder / name), np.zeros((64, 64, 3), dtype=np.uint8))
    return json.dumps({"image": name, "labels": [{"class_id": 0, "box": box} for box in boxes]})


def test_evaluate_scores_recall_and_iou_over_generated_frames(tmp_path: Path) -> None:
    lines = [
        write_frame(tmp_path, "hit.png", [[40, 40, 60, 60]]),
        write_frame(tmp_path, "miss.png", [[5, 5, 15, 15]]),
        write_frame(tmp_path, "half.png", [[40, 40, 60, 60], [5, 5, 15, 15]]),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n")
    session = FakeSession(output_of((50.0, 50.0, 20.0, 20.0, 0.9)))

    stats = evaluate(session, manifest, input_size=(64, 64))

    assert set(stats) == {"recall", "mean_iou", "p95_ms"}
    assert stats["recall"] == 0.5
    assert stats["mean_iou"] == pytest.approx(1.0)
    assert stats["p95_ms"] >= 0.0
    assert session.calls == 3


def test_evaluate_honours_the_confidence_argument(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(write_frame(tmp_path, "one.png", [[40, 40, 60, 60]]) + "\n")
    session = FakeSession(output_of((50.0, 50.0, 20.0, 20.0, 0.3)))

    assert evaluate(session, manifest, confidence=0.5, input_size=(64, 64))["recall"] == 0.0
    assert evaluate(session, manifest, confidence=0.2, input_size=(64, 64))["recall"] == 1.0


def test_evaluate_rejects_a_frame_it_cannot_read(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"image": "missing.png", "labels": []}) + "\n")
    session = FakeSession(output_of((50.0, 50.0, 20.0, 20.0, 0.9)))

    with pytest.raises(ValueError, match="unreadable image"):
        evaluate(session, manifest, input_size=(64, 64))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((1, 84, 8400), True), ((1, 84, "anchors"), True), ((1, 300, 6), False), ((8400, 84), False)],
)
def test_is_raw_layout_accepts_only_the_anchor_last_export(
    shape: tuple[int | str, ...], expected: bool
) -> None:
    assert is_raw_layout(shape) is expected


def test_module_loads_while_ultralytics_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """train and export import ultralytics when called, so evaluate never needs it."""
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    importlib.reload(train_detector)
    assert callable(train_detector.evaluate)


def test_train_and_export_exist_when_the_optional_group_is_installed() -> None:
    pytest.importorskip("ultralytics")
    assert callable(train_detector.train)
    assert callable(train_detector.export)
