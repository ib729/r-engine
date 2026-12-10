"""Arena geometry: the only pixel <-> tile transform in the project."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from state import ARENA_COLS, ARENA_ROWS, Pixel, Tile


@dataclass(frozen=True, slots=True)
class ArenaProfile:
    """Arena corners as viewport pixels, the own end at the bottom of the frame."""

    frame_width: int
    frame_height: int
    own_left_x: float
    own_left_y: float
    own_right_x: float
    own_right_y: float
    enemy_right_x: float
    enemy_right_y: float
    enemy_left_x: float
    enemy_left_y: float


def _corners(profile: ArenaProfile) -> tuple[Pixel, Pixel, Pixel, Pixel]:
    return (
        Pixel(profile.own_left_x, profile.own_left_y),
        Pixel(profile.own_right_x, profile.own_right_y),
        Pixel(profile.enemy_right_x, profile.enemy_right_y),
        Pixel(profile.enemy_left_x, profile.enemy_left_y),
    )


def _basis(profile: ArenaProfile) -> tuple[float, float, float, float, float, float]:
    """Own-left origin, then the whole-arena column and row vectors, averaged over both ends."""
    own_left, own_right, enemy_right, enemy_left = _corners(profile)
    return (
        own_left.x,
        own_left.y,
        (own_right.x - own_left.x + enemy_right.x - enemy_left.x) / 2,
        (own_right.y - own_left.y + enemy_right.y - enemy_left.y) / 2,
        (enemy_left.x - own_left.x + enemy_right.x - own_right.x) / 2,
        (enemy_left.y - own_left.y + enemy_right.y - own_right.y) / 2,
    )


def _fractions(profile: ArenaProfile, point: Pixel) -> tuple[float, float] | None:
    """Arena position of a pixel as 0-1 column and row fractions, None for a flat profile."""
    ox, oy, cx, cy, rx, ry = _basis(profile)
    det = cx * ry - cy * rx
    if det == 0.0:
        return None
    dx, dy = point.x - ox, point.y - oy
    return ((dx * ry - dy * rx) / det, (cx * dy - cy * dx) / det)


def pixel_to_tile(profile: ArenaProfile, point: Pixel) -> Tile | None:
    """Tile whose centre is nearest to a viewport pixel, None outside the arena."""
    fractions = _fractions(profile, point)
    if fractions is None:
        return None
    u, v = fractions
    if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
        return None
    return Tile(col=int(u * ARENA_COLS), row=int(v * ARENA_ROWS))


def tile_to_pixel(profile: ArenaProfile, tile: Tile) -> Pixel:
    """Tile centre in viewport pixels; off-arena tiles extrapolate the same map."""
    ox, oy, cx, cy, rx, ry = _basis(profile)
    u = (tile.col + 0.5) / ARENA_COLS
    v = (tile.row + 0.5) / ARENA_ROWS
    return Pixel(x=ox + u * cx + v * rx, y=oy + u * cy + v * ry)


# shortcut: affine fit only, upgrade to a homography if a device viewport is visibly keystoned.
def fit_profile(width: int, height: int, landmarks: Sequence[tuple[Pixel, Tile]]) -> ArenaProfile:
    """Least-squares affine fit of measured tile centres to their pixels, three landmarks minimum."""
    if len(landmarks) < 3:
        raise ValueError("an affine fit needs at least three landmarks")
    design = np.array([[tile.col + 0.5, tile.row + 0.5, 1.0] for _, tile in landmarks])
    target = np.array([[point.x, point.y] for point, _ in landmarks])
    params: npt.NDArray[np.float64] = np.linalg.lstsq(design, target, rcond=None)[0]
    ax, bx, cx = float(params[0, 0]), float(params[1, 0]), float(params[2, 0])
    ay, by, cy = float(params[0, 1]), float(params[1, 1]), float(params[2, 1])

    def at(col: float, row: float) -> Pixel:
        return Pixel(x=ax * col + bx * row + cx, y=ay * col + by * row + cy)

    own_left, own_right = at(0.0, 0.0), at(ARENA_COLS, 0.0)
    enemy_right, enemy_left = at(ARENA_COLS, ARENA_ROWS), at(0.0, ARENA_ROWS)
    return ArenaProfile(
        frame_width=width,
        frame_height=height,
        own_left_x=own_left.x,
        own_left_y=own_left.y,
        own_right_x=own_right.x,
        own_right_y=own_right.y,
        enemy_right_x=enemy_right.x,
        enemy_right_y=enemy_right.y,
        enemy_left_x=enemy_left.x,
        enemy_left_y=enemy_left.y,
    )


def max_error_tiles(profile: ArenaProfile, landmarks: Sequence[tuple[Pixel, Tile]]) -> float:
    """Worst landmark error in tiles, measured from the labelled tile's centre."""
    errors: list[float] = []
    for point, tile in landmarks:
        fractions = _fractions(profile, point)
        if fractions is None:
            return math.inf
        u, v = fractions
        errors.append(math.hypot(u * ARENA_COLS - (tile.col + 0.5), v * ARENA_ROWS - (tile.row + 0.5)))
    return max(errors, default=0.0)


def save_profile(profile: ArenaProfile, path: Path) -> None:
    """Write the profile as flat json so a measurement session can be replayed."""
    path.write_text(json.dumps(asdict(profile), indent=2), encoding="utf-8")


def load_profile(path: Path) -> ArenaProfile:
    """Read what save_profile wrote; a missing key or an unparsable number raises."""
    data: dict[str, int | float] = json.loads(path.read_text(encoding="utf-8"))
    return ArenaProfile(
        frame_width=int(data["frame_width"]),
        frame_height=int(data["frame_height"]),
        own_left_x=float(data["own_left_x"]),
        own_left_y=float(data["own_left_y"]),
        own_right_x=float(data["own_right_x"]),
        own_right_y=float(data["own_right_y"]),
        enemy_right_x=float(data["enemy_right_x"]),
        enemy_right_y=float(data["enemy_right_y"]),
        enemy_left_x=float(data["enemy_left_x"]),
        enemy_left_y=float(data["enemy_left_y"]),
    )
