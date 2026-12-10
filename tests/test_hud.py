"""HUD reading against frames we can compute the answer for: a known bar, cards and digits."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from frame import Frame
from hud import DigitTemplates, HudRegions, Region, read_elixir, read_hand, read_tower_health
from state import HandSlot, TowerHealth

WIDTH, HEIGHT = 1600, 900
ARENA = (40, 90, 40)  # BGR ground neither the elixir nor the text thresholds may swallow
CARD_WIDTH, CARD_HEIGHT = 120, 70
BAR = Region(x=400, y=60, width=800, height=24)


def slot(index: int) -> Region:
    return Region(x=200 + 140 * index, y=800, width=CARD_WIDTH + 4, height=CARD_HEIGHT + 4)


REGIONS = HudRegions(
    elixir_bar=BAR,
    hand=(slot(0), slot(1), slot(2), slot(3)),
    own_king=Region(x=700, y=620, width=90, height=34),
    own_left=Region(x=430, y=540, width=90, height=34),
    own_right=Region(x=1080, y=540, width=90, height=34),
    enemy_king=Region(x=700, y=120, width=90, height=34),
    enemy_left=Region(x=430, y=200, width=90, height=34),
    enemy_right=Region(x=1080, y=200, width=90, height=34),
)


def arena_image() -> npt.NDArray[np.uint8]:
    return np.full((HEIGHT, WIDTH, 3), ARENA, dtype=np.uint8)


def frame_of(image: npt.NDArray[np.uint8]) -> Frame:
    return Frame(seq=1, timestamp=0.0, image=image)


def with_bar(fraction: float) -> npt.NDArray[np.uint8]:
    image = arena_image()
    rows = slice(BAR.y, BAR.y + BAR.height)
    image[rows, BAR.x : BAR.x + BAR.width] = (70, 70, 70)
    image[rows, BAR.x : BAR.x + round(BAR.width * fraction)] = (255, 0, 230)
    return image


def card_patch(colour: tuple[int, int, int], marker: int) -> npt.NDArray[np.uint8]:
    patch = np.full((CARD_HEIGHT, CARD_WIDTH, 3), colour, dtype=np.uint8)
    cv2.circle(patch, (30 + 20 * marker, 35), 18, (255, 255, 255), -1)
    cv2.rectangle(patch, (10, 10 + 8 * marker), (110, 18 + 8 * marker), (0, 0, 0), -1)
    return patch


CARDS = {
    "knight": card_patch((200, 120, 40), 0),
    "archer": card_patch((40, 90, 200), 1),
    "giant": card_patch((90, 200, 60), 2),
    "fireball": card_patch((60, 60, 200), 3),
}
HAND_ORDER = ("fireball", "knight", "giant", "archer")


def hand_image() -> npt.NDArray[np.uint8]:
    image = arena_image()
    for region, name in zip(REGIONS.hand, HAND_ORDER, strict=True):
        rows = slice(region.y + 2, region.y + 2 + CARD_HEIGHT)
        image[rows, region.x + 2 : region.x + 2 + CARD_WIDTH] = CARDS[name]
    return image


def digit_glyph(char: str, scale: float = 1.2) -> npt.NDArray[np.uint8]:
    canvas = np.zeros((40, 32), dtype=np.uint8)
    cv2.putText(canvas, char, (4, 32), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 2)
    ys, xs = np.nonzero(canvas)
    return canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


DIGITS = DigitTemplates(digits={char: digit_glyph(char) for char in "0123456789"})


def paint_number(image: npt.NDArray[np.uint8], region: Region, text: str) -> None:
    origin = (region.x + 6, region.y + region.height - 8)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)


@pytest.mark.parametrize(("fraction", "elixir"), [(0.0, 0.0), (0.35, 3.5), (0.6, 6.0), (1.0, 10.0)])
def test_elixir_reads_the_unspent_share_of_the_bar(fraction: float, elixir: float) -> None:
    read = read_elixir(frame_of(with_bar(fraction)), REGIONS)
    assert read is not None
    assert abs(read - elixir) <= 0.5


def test_elixir_reads_dark_blue_client_trough() -> None:
    image = arena_image()
    rows = slice(BAR.y, BAR.y + BAR.height)
    trough_bgr = cv2.cvtColor(np.array([[[108, 248, 118]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    fill_bgr = cv2.cvtColor(np.array([[[145, 122, 224]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    image[rows, BAR.x : BAR.x + BAR.width] = trough_bgr
    image[rows, BAR.x : BAR.x + round(BAR.width * 0.6)] = fill_bgr
    read = read_elixir(frame_of(image), REGIONS)
    assert read is not None
    assert abs(read - 6.0) <= 0.2


def test_elixir_is_none_when_the_bar_is_not_on_screen() -> None:
    assert read_elixir(frame_of(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)), REGIONS) is None
    off_frame = replace(REGIONS, elixir_bar=Region(x=WIDTH + 10, y=BAR.y, width=BAR.width, height=BAR.height))
    assert read_elixir(frame_of(with_bar(0.5)), off_frame) is None


def test_hand_reports_tap_order_and_card_identity() -> None:
    hand = read_hand(frame_of(hand_image()), REGIONS, CARDS)
    assert hand == tuple(HandSlot(index=index, card=name) for index, name in enumerate(HAND_ORDER))


def test_hand_slot_hidden_by_a_card_animation_is_none() -> None:
    image = hand_image()
    hidden = REGIONS.hand[2]
    shape = (hidden.height, hidden.width, 3)
    image[hidden.y : hidden.y + hidden.height, hidden.x : hidden.x + hidden.width] = np.random.default_rng(7).integers(
        0, 256, shape, dtype=np.uint8
    )
    assert [slot.card for slot in read_hand(frame_of(image), REGIONS, CARDS)] == [
        "fireball",
        "knight",
        None,
        "archer",
    ]


def test_tower_health_reads_the_numbers_on_screen() -> None:
    image = arena_image()
    paint_number(image, REGIONS.own_king, "2568")
    paint_number(image, REGIONS.own_left, "1400")
    paint_number(image, REGIONS.enemy_left, "901")
    own, enemy = read_tower_health(frame_of(image), REGIONS, DIGITS)
    assert own == TowerHealth(king=2568, left=1400, right=None)
    assert enemy == TowerHealth(king=None, left=901, right=None)


def test_tower_health_is_none_when_a_digit_cannot_be_read() -> None:
    image = arena_image()
    paint_number(image, REGIONS.own_right, "1400")
    smudge = REGIONS.own_right
    image[smudge.y + 3 : smudge.y + 27, smudge.x + 60 : smudge.x + 84] = (255, 255, 255)
    assert read_tower_health(frame_of(image), REGIONS, DIGITS)[0].right is None


def test_tower_health_is_none_outside_the_frame() -> None:
    off_frame = replace(REGIONS, own_king=Region(x=-200, y=REGIONS.own_king.y, width=90, height=34))
    assert read_tower_health(frame_of(arena_image()), off_frame, DIGITS)[0].king is None
