from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
import pytest

from frame import Frame
from match_screen import (
    Region,
    ScreenSignatures,
    classify_screen,
    default_signatures,
    load_signatures,
    save_signatures,
)

BLUE = (110, 200, 220)
ORANGE = (20, 220, 240)
DARK = (0, 0, 40)
PANEL = (30, 40, 200)
GRASS = (55, 160, 120)
PURPLE = (145, 160, 210)
BANNER = (35, 40, 240)
RED = (0, 255, 255)

RECT_A = (0.0, 0.0, 0.2, 0.2)
RECT_B = (0.8, 0.8, 0.2, 0.2)

COLOURS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "ready": (BLUE, ORANGE),
    "entering": (DARK, PANEL),
    "playing": (GRASS, PURPLE),
    "results": (BANNER, RED),
}


def region(rect: tuple[float, float, float, float], hsv: tuple[int, int, int]) -> Region:
    hue, saturation, value = hsv
    return Region(x=rect[0], y=rect[1], w=rect[2], h=rect[3], hsv=(float(hue), float(saturation), float(value)))


def signatures(per_screen: dict[str, tuple[Region, ...]], tolerance: float = 6.0) -> ScreenSignatures:
    return ScreenSignatures(
        ready=per_screen.get("ready", ()),
        entering=per_screen.get("entering", ()),
        playing=per_screen.get("playing", ()),
        results=per_screen.get("results", ()),
        tolerance=tolerance,
    )


def bgr_of(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = cv2.cvtColor(np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return (int(blue), int(green), int(red))


def painted(size: tuple[int, int], fills: tuple[tuple[tuple[float, float, float, float], tuple[int, int, int]], ...]) -> Frame:
    """Black frame with each fractional rect painted in the given HSV."""
    height, width = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for (x, y, w, h), hsv in fills:
        image[int(y * height) : int((y + h) * height), int(x * width) : int((x + w) * width)] = bgr_of(hsv)
    return Frame(seq=1, timestamp=0.0, image=image)


FULL_SIGNATURES = signatures(
    {
        name: (region(RECT_A, first), region(RECT_B, second))
        for name, (first, second) in COLOURS.items()
    }
)


@pytest.mark.parametrize("name", ["ready", "entering", "playing", "results"])
@pytest.mark.parametrize("size", [(90, 160), (180, 320)])
def test_each_screen_is_classified_from_its_own_colours(name: str, size: tuple[int, int]) -> None:
    first, second = COLOURS[name]
    frame = painted(size, ((RECT_A, first), (RECT_B, second)))
    assert classify_screen(frame, FULL_SIGNATURES) == name


def test_unrelated_frame_is_unknown() -> None:
    grey = Frame(seq=0, timestamp=0.0, image=np.full((90, 160, 3), 128, dtype=np.uint8))
    assert classify_screen(grey, FULL_SIGNATURES) == "unknown"


def test_two_weak_matches_are_unknown_and_empty_screens_never_win() -> None:
    ambiguous = signatures(
        {
            "ready": (region(RECT_A, BANNER), region(RECT_B, BLUE)),
            "playing": (region(RECT_A, BANNER), region(RECT_B, GRASS)),
        }
    )
    assert classify_screen(painted((90, 160), ((RECT_A, BANNER),)), ambiguous) == "unknown"
    assert classify_screen(painted((90, 160), ((RECT_A, BANNER), (RECT_B, BLUE))), ambiguous) == "ready"


def test_hue_matches_across_the_wrap_point() -> None:
    near_red = signatures({"ready": (region(RECT_A, (2, 255, 255)),)})
    assert classify_screen(painted((90, 160), ((RECT_A, (178, 255, 255)),)), near_red) == "ready"


def test_colour_just_outside_tolerance_does_not_match() -> None:
    off_by_ten = signatures({"ready": (region(RECT_A, (100, 200, 220)),)})
    assert classify_screen(painted((90, 160), ((RECT_A, (110, 200, 220)),)), off_by_ten) == "unknown"


def test_region_hanging_over_the_edge_samples_the_clamped_area() -> None:
    overhanging = (0.9, 0.9, 0.2, 0.2)
    sig = signatures({"playing": (region(overhanging, GRASS),)})
    assert classify_screen(painted((90, 160), ((overhanging, GRASS),)), sig) == "playing"


def test_signatures_round_trip_through_json(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "signatures.json"
    save_signatures(FULL_SIGNATURES, path)
    assert load_signatures(path) == FULL_SIGNATURES
    edit = {
        "tolerance": 6.0,
        "min_score": 1.0,
        "ready": [{"rect": [0.0, 0.0, 0.2, 0.2], "hsv": [10, 20, 30]}],
        "entering": [],
        "playing": [],
        "results": [],
    }
    path.write_text(json.dumps(edit))
    assert load_signatures(path).ready == (Region(x=0.0, y=0.0, w=0.2, h=0.2, hsv=(10.0, 20.0, 30.0)),)


def test_malformed_signature_file_is_rejected(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        load_signatures(path)
    broken = {"tolerance": 6, "min_score": 1, "ready": [{"rect": [0.0, 0.0, 0.2], "hsv": [0, 0, 0]}]}
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        load_signatures(path)
    not_a_number = {"tolerance": 6, "min_score": 1, "ready": [{"rect": [0.0, 0.0, 0.2, 0.2], "hsv": [0, "x", 0]}]}
    path.write_text(json.dumps(not_a_number))
    with pytest.raises(ValueError):
        load_signatures(path)


def test_default_signatures_cover_every_screen() -> None:
    defaults = default_signatures()
    assert list(defaults.by_screen()) == ["ready", "entering", "playing", "results"]
    assert all(defaults.by_screen().values())
