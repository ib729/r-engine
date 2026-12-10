"""HUD reading: elixir bar, card hand and tower numbers straight from frame pixels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from frame import Frame
from state import HandSlot, TowerHealth

# HSV windows for the magenta elixir fill and the grey or dark-blue trough it rises out of.
# shortcut: fixed windows, retune them if the client skin or the capture colour profile changes
_FILL_LOW = (130, 110, 130)
_FILL_HIGH = (170, 255, 255)
_TROUGH_LOW = (0, 0, 25)
_TROUGH_HIGH = (179, 90, 110)
_BLUE_TROUGH_LOW = (100, 120, 80)
_BLUE_TROUGH_HIGH = (135, 255, 190)
_BAR_SEEN = 0.6  # share of the bar showing fill or trough; less means we are not in a match
_TEXT_MIN = 150  # grey level of the white tower numbers
_DIGIT_SCORE = 0.6
_GLYPH_MIN = 0.25  # glyph height as a share of the region, below it the blob is noise
_GLYPH_SPREAD = 0.2  # digits of one number are the same size


@dataclass(frozen=True, slots=True)
class Region:
    """Viewport-pixel rectangle with its top-left corner at ``x``, ``y``."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class HudRegions:
    """Where every readable HUD element sits on the current viewport."""

    elixir_bar: Region
    hand: tuple[Region, Region, Region, Region]
    own_king: Region
    own_left: Region
    own_right: Region
    enemy_king: Region
    enemy_left: Region
    enemy_right: Region


@dataclass(frozen=True, slots=True)
class DigitTemplates:
    """Grayscale glyph images keyed by the digit they show."""

    digits: Mapping[str, npt.NDArray[np.uint8]]

    def best(self, glyph: cv2.typing.MatLike) -> str | None:
        """Digit the glyph shows, ``None`` when no template matches well enough."""
        char, score = _best(glyph, self.digits)
        return char if score >= _DIGIT_SCORE else None


def read_elixir(frame: Frame, regions: HudRegions) -> float | None:
    """Unspent elixir 0-10, or ``None`` when the bar is clipped, absent or unreadable."""
    crop = _crop(frame, regions.elixir_bar)
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    fill = cv2.inRange(hsv, _FILL_LOW, _FILL_HIGH)
    trough = cv2.bitwise_or(
        cv2.inRange(hsv, _TROUGH_LOW, _TROUGH_HIGH),
        cv2.inRange(hsv, _BLUE_TROUGH_LOW, _BLUE_TROUGH_HIGH),
    )
    if np.count_nonzero(fill) + np.count_nonzero(trough) < _BAR_SEEN * fill.size:
        return None
    # Elixir fills left to right, so the rightmost lit column is the level.
    lit = np.flatnonzero(np.count_nonzero(fill, axis=0) * 2 >= fill.shape[0])
    if lit.size == 0:
        return 0.0
    return 10.0 * float(lit[-1] + 1) / fill.shape[1]


def read_hand(
    frame: Frame,
    regions: HudRegions,
    templates: Mapping[str, npt.NDArray[np.uint8]],
    threshold: float = 0.7,
) -> tuple[HandSlot, ...]:
    """Four slots in tap order; ``card`` is ``None`` where the art is hidden or off."""
    slots: list[HandSlot] = []
    for index, region in enumerate(regions.hand):
        crop = _crop(frame, region)
        card: str | None = None
        if crop is not None:
            name, score = _best(crop, templates)
            card = name if score >= threshold else None
        slots.append(HandSlot(index=index, card=card))
    return tuple(slots)


def read_tower_health(frame: Frame, regions: HudRegions, digits: DigitTemplates) -> tuple[TowerHealth, TowerHealth]:
    """Own and enemy towers; ``None`` per tower whose number is hidden or not legible."""
    return (
        _health(frame, regions.own_king, regions.own_left, regions.own_right, digits),
        _health(frame, regions.enemy_king, regions.enemy_left, regions.enemy_right, digits),
    )


def _health(frame: Frame, king: Region, left: Region, right: Region, digits: DigitTemplates) -> TowerHealth:
    return TowerHealth(
        king=_number(frame, king, digits),
        left=_number(frame, left, digits),
        right=_number(frame, right, digits),
    )


def _number(frame: Frame, region: Region, digits: DigitTemplates) -> int | None:
    crop = _crop(frame, region)
    if crop is None:
        return None
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(grey, _TEXT_MIN, 255)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    boxes = [cv2.boundingRect(contour) for contour in contours]
    glyphs = sorted((box for box in boxes if box[3] >= _GLYPH_MIN * crop.shape[0]), key=lambda box: box[0])
    heights = [box[3] for box in glyphs]
    if not heights or max(heights) - min(heights) > _GLYPH_SPREAD * max(heights):
        return None
    # shortcut: a digit hidden whole at either end reads as a shorter number, split the region into digit cells once the client font is measured
    text = ""
    for x, y, width, height in glyphs:
        char = digits.best(grey[y : y + height, x : x + width])
        if char is None:
            return None
        text += char
    return int(text)


def _crop(frame: Frame, region: Region) -> npt.NDArray[np.uint8] | None:
    """Pixels under the region, clipped to the frame, or ``None`` when almost none are left."""
    x0, y0 = max(region.x, 0), max(region.y, 0)
    x1, y1 = min(region.x + region.width, frame.width), min(region.y + region.height, frame.height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return frame.image[y0:y1, x0:x1]


def _score(crop: cv2.typing.MatLike, template: npt.NDArray[np.uint8]) -> float:
    """Correlation of the crop with one template, ``-1`` when a flat crop leaves it undefined."""
    scaled = cv2.resize(crop, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
    score = float(np.max(cv2.matchTemplate(scaled, template, cv2.TM_CCOEFF_NORMED)))
    return score if np.isfinite(score) else -1.0


def _best(crop: cv2.typing.MatLike, templates: Mapping[str, npt.NDArray[np.uint8]]) -> tuple[str, float]:
    scores = ((name, _score(crop, template)) for name, template in templates.items())
    return max(scores, key=lambda pair: pair[1], default=("", 0.0))
