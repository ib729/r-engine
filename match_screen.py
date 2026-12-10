"""Frame-to-screen classifier from a handful of mean HSV region samples."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import cv2

from frame import Frame
from state import MatchScreen

HUE_SCALE = 180.0


@dataclass(frozen=True, slots=True)
class Region:
    """Fractional frame rect plus the mean HSV it shows on one screen."""

    x: float
    y: float
    w: float
    h: float
    hsv: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ScreenSignatures:
    """Per-screen evidence. HSV is OpenCV scale: H 0-180, S and V 0-255."""

    ready: tuple[Region, ...]
    entering: tuple[Region, ...]
    playing: tuple[Region, ...]
    results: tuple[Region, ...]
    tolerance: float = 24.0
    min_score: float = 1.0

    def by_screen(self) -> dict[MatchScreen, tuple[Region, ...]]:
        """Every screen with its evidence, in classification order."""
        return {
            "ready": self.ready,
            "entering": self.entering,
            "playing": self.playing,
            "results": self.results,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ScreenSignatures:
        """Rebuild the shape ``to_dict`` writes, rejecting anything malformed."""
        return cls(
            ready=_regions(data.get("ready")),
            entering=_regions(data.get("entering")),
            playing=_regions(data.get("playing")),
            results=_regions(data.get("results")),
            tolerance=_number(data.get("tolerance")),
            min_score=_number(data.get("min_score")),
        )

    def to_dict(self) -> dict[str, object]:
        """Plain JSON-friendly form, so a device can be tuned without editing code."""
        data: dict[str, object] = {"tolerance": self.tolerance, "min_score": self.min_score}
        for screen, regions in self.by_screen().items():
            data[screen] = [_region_dict(region) for region in regions]
        return data


def _number(raw: object) -> float:
    if not isinstance(raw, int | float):
        raise ValueError(f"expected a number, got {raw!r}")
    return float(raw)


def _numbers(raw: object, count: int) -> tuple[float, ...]:
    if not isinstance(raw, list) or len(raw) != count:
        raise ValueError(f"expected {count} numbers, got {raw!r}")
    return tuple(_number(value) for value in raw)


def _regions(raw: object) -> tuple[Region, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"expected a list of regions, got {raw!r}")
    regions: list[Region] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"expected a region object, got {item!r}")
        x, y, w, h = _numbers(item.get("rect"), 4)
        hue, saturation, value = _numbers(item.get("hsv"), 3)
        regions.append(Region(x=x, y=y, w=w, h=h, hsv=(hue, saturation, value)))
    return tuple(regions)


def _region_dict(region: Region) -> dict[str, object]:
    return {"rect": [region.x, region.y, region.w, region.h], "hsv": list(region.hsv)}


def save_signatures(signatures: ScreenSignatures, path: pathlib.Path) -> None:
    path.write_text(json.dumps(signatures.to_dict(), indent=2) + "\n")


def load_signatures(path: pathlib.Path) -> ScreenSignatures:
    data: object = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}, got {data!r}")
    return ScreenSignatures.from_dict(data)


def _mean_hsv(frame: Frame, region: Region) -> tuple[float, float, float]:
    # Clamped so a mistuned rect samples the edge instead of raising.
    left = min(frame.width - 1, max(0, int(region.x * frame.width)))
    top = min(frame.height - 1, max(0, int(region.y * frame.height)))
    right = min(frame.width, max(left + 1, int((region.x + region.w) * frame.width)))
    bottom = min(frame.height, max(top + 1, int((region.y + region.h) * frame.height)))
    hsv = cv2.cvtColor(frame.image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    mean = hsv.reshape(-1, 3).mean(axis=0)
    return (float(mean[0]), float(mean[1]), float(mean[2]))


def _hue_gap(seen: float, want: float) -> float:
    gap = abs(seen - want) % HUE_SCALE
    return min(gap, HUE_SCALE - gap)


def _within(seen: tuple[float, float, float], want: tuple[float, float, float], tolerance: float) -> bool:
    return (
        _hue_gap(seen[0], want[0]) <= tolerance
        and abs(seen[1] - want[1]) <= tolerance
        and abs(seen[2] - want[2]) <= tolerance
    )


def _score(frame: Frame, regions: tuple[Region, ...], tolerance: float) -> float:
    """Share of the screen's regions that show the colour they should."""
    if not regions:
        return 0.0  # a screen with nothing painted must never win
    hits = sum(1 for region in regions if _within(_mean_hsv(frame, region), region.hsv, tolerance))
    return hits / len(regions)


def classify_screen(frame: Frame, signatures: ScreenSignatures) -> MatchScreen:
    """The single screen scoring at least ``min_score``, otherwise "unknown"."""
    matched: list[MatchScreen] = [
        screen
        for screen, regions in signatures.by_screen().items()
        if _score(frame, regions, signatures.tolerance) >= signatures.min_score
    ]
    if len(matched) == 1:
        return matched[0]
    return "unknown"


def default_signatures() -> ScreenSignatures:
    """Best-effort Null's Royale 16:9 layout; every colour needs on-device tuning."""
    # shortcut: these means are eyeballed, not sampled from a device; re-tune from captures.
    return ScreenSignatures(
        ready=(
            Region(x=0.42, y=0.78, w=0.16, h=0.14, hsv=(22.0, 210.0, 245.0)),  # battle button
            Region(x=0.04, y=0.04, w=0.20, h=0.10, hsv=(112.0, 170.0, 190.0)),  # top bar
        ),
        entering=(
            Region(x=0.44, y=0.44, w=0.12, h=0.12, hsv=(0.0, 0.0, 40.0)),  # splash behind the spinner
            Region(x=0.08, y=0.08, w=0.20, h=0.10, hsv=(30.0, 40.0, 200.0)),  # loading panel
        ),
        playing=(
            Region(x=0.34, y=0.34, w=0.32, h=0.20, hsv=(55.0, 160.0, 120.0)),  # arena grass
            Region(x=0.30, y=0.93, w=0.40, h=0.05, hsv=(145.0, 160.0, 210.0)),  # elixir bar
        ),
        results=(
            Region(x=0.34, y=0.28, w=0.32, h=0.16, hsv=(35.0, 40.0, 240.0)),  # crown banner
            Region(x=0.40, y=0.74, w=0.20, h=0.10, hsv=(110.0, 150.0, 210.0)),  # confirm button
        ),
        tolerance=30.0,
    )
