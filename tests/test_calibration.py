from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from calibration import (
    ArenaProfile,
    fit_profile,
    load_profile,
    max_error_tiles,
    pixel_to_tile,
    save_profile,
    tile_to_pixel,
)
from state import Pixel, Tile

# Ground truth: 1600x900 viewport, own-left corner at (312, 268), sheared and tilted.
ORIGIN = (312.0, 268.0)
COL_STEP = (44.0, 3.5)
ROW_STEP = (4.0, 17.0)
JITTER = ((0.7, -1.1), (-1.2, 0.5), (0.9, 0.8), (-0.6, -1.3), (1.1, -0.4), (-0.9, 1.2), (0.4, -0.8))
FIT_TILES = (Tile(0, 0), Tile(17, 0), Tile(0, 31), Tile(17, 31), Tile(8, 15), Tile(4, 7), Tile(13, 24))
HELD_OUT_TILES = (Tile(2, 3), Tile(15, 28), Tile(9, 2), Tile(6, 20), Tile(11, 11), Tile(1, 25), Tile(16, 9))


def sheared_pixel(tile: Tile) -> Pixel:
    u, v = tile.col + 0.5, tile.row + 0.5
    return Pixel(x=ORIGIN[0] + u * COL_STEP[0] + v * ROW_STEP[0], y=ORIGIN[1] + u * COL_STEP[1] + v * ROW_STEP[1])


def measured(tiles: tuple[Tile, ...]) -> list[tuple[Pixel, Tile]]:
    out: list[tuple[Pixel, Tile]] = []
    for index, tile in enumerate(tiles):
        centre = sheared_pixel(tile)
        dx, dy = JITTER[index % len(JITTER)]
        out.append((Pixel(x=centre.x + dx, y=centre.y + dy), tile))
    return out


def test_sheared_fit_predicts_held_out_landmarks_within_half_a_tile() -> None:
    profile = fit_profile(1600, 900, measured(FIT_TILES))
    assert (profile.frame_width, profile.frame_height) == (1600, 900)
    assert max_error_tiles(profile, measured(HELD_OUT_TILES)) < 0.5
    assert profile.own_left_x == pytest.approx(ORIGIN[0], abs=3.0)
    assert profile.own_left_y == pytest.approx(ORIGIN[1], abs=3.0)
    assert profile.enemy_right_y == pytest.approx(ORIGIN[1] + 18 * COL_STEP[1] + 32 * ROW_STEP[1], abs=3.0)


def test_axis_aligned_scale_recovers_the_corners_exactly() -> None:
    def at(tile: Tile) -> Pixel:
        return Pixel(x=320.0 + (tile.col + 0.5) * (960.0 / 18.0), y=130.0 + (tile.row + 0.5) * 20.0)

    tiles = (Tile(0, 0), Tile(17, 0), Tile(0, 31), Tile(17, 31), Tile(9, 16))
    profile = fit_profile(1600, 900, [(at(tile), tile) for tile in tiles])
    assert profile.own_left_x == pytest.approx(320.0, abs=1e-6)
    assert profile.own_left_y == pytest.approx(130.0, abs=1e-6)
    assert profile.enemy_right_x == pytest.approx(1280.0, abs=1e-6)
    assert profile.enemy_right_y == pytest.approx(770.0, abs=1e-6)
    assert max_error_tiles(profile, [(at(tile), tile) for tile in tiles]) == pytest.approx(0.0, abs=1e-6)


def test_pixel_to_tile_round_trips_through_tile_centres() -> None:
    profile = fit_profile(1600, 900, measured(FIT_TILES))
    for tile in HELD_OUT_TILES:
        centre = tile_to_pixel(profile, tile)
        assert pixel_to_tile(profile, centre) == tile
        assert centre.x == pytest.approx(sheared_pixel(tile).x, abs=1.0)
        assert centre.y == pytest.approx(sheared_pixel(tile).y, abs=1.0)


def test_pixels_outside_the_arena_have_no_tile() -> None:
    profile = fit_profile(1600, 900, measured(FIT_TILES))
    for outside in (Tile(-1, 5), Tile(18, 5), Tile(5, -1), Tile(5, 32)):
        assert pixel_to_tile(profile, tile_to_pixel(profile, outside)) is None
    assert pixel_to_tile(profile, Pixel(x=profile.enemy_left_x, y=profile.enemy_left_y)) is None
    assert pixel_to_tile(profile, Pixel(x=10.0, y=10.0)) is None
    assert pixel_to_tile(profile, Pixel(x=profile.own_left_x, y=profile.own_left_y)) == Tile(0, 0)


def test_a_flat_profile_maps_nothing() -> None:
    flat = ArenaProfile(1600, 900, 0.0, 0.0, 100.0, 0.0, 200.0, 0.0, 100.0, 0.0)
    assert pixel_to_tile(flat, Pixel(x=50.0, y=50.0)) is None
    assert max_error_tiles(flat, [(Pixel(x=50.0, y=50.0), Tile(0, 0))]) == math.inf
    assert max_error_tiles(flat, []) == 0.0


def test_fit_needs_three_landmarks() -> None:
    with pytest.raises(ValueError):
        fit_profile(1600, 900, [(Pixel(x=1.0, y=2.0), Tile(0, 0)), (Pixel(x=3.0, y=4.0), Tile(1, 1))])


def test_save_and_load_round_trip_the_profile(tmp_path: Path) -> None:
    profile = fit_profile(1600, 900, measured(FIT_TILES))
    path = tmp_path / "arena.json"
    save_profile(profile, path)
    assert load_profile(path) == profile
    assert json.loads(path.read_text(encoding="utf-8"))["frame_width"] == 1600
