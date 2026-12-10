"""Observation contract shared by capture, perception, policy and the runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["own", "enemy"]
MatchScreen = Literal["ready", "entering", "playing", "results", "unknown"]

ARENA_COLS = 18
ARENA_ROWS = 32


@dataclass(frozen=True, slots=True)
class Pixel:
    """Fractional viewport position, origin at the frame's top-left corner."""

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Tile:
    """Arena tile: column 0-17, row 0-31 with row 0 at the own-tower end."""

    col: int
    row: int

    def in_arena(self) -> bool:
        return 0 <= self.col < ARENA_COLS and 0 <= self.row < ARENA_ROWS


@dataclass(frozen=True, slots=True)
class Unit:
    kind: str
    side: Side
    pos: Pixel
    tile: Tile | None
    confidence: float
    last_seen: float


@dataclass(frozen=True, slots=True)
class HandSlot:
    index: int
    card: str | None


@dataclass(frozen=True, slots=True)
class TowerHealth:
    king: int | None = None
    left: int | None = None
    right: int | None = None


@dataclass(frozen=True, slots=True)
class BattleState:
    """One observation. ``None`` means the value was visible but unreadable."""

    timestamp: float
    frame_seq: int
    units: tuple[Unit, ...]
    hand: tuple[HandSlot, ...]
    elixir: float | None
    own_towers: TowerHealth
    enemy_towers: TowerHealth
    screen: MatchScreen = "playing"
