"""Rule brain: cheapest answer to the soonest threat, else one centre pull, else wait."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from actions import Deck, Play, is_legal
from state import ARENA_COLS, BattleState, Tile, Unit

Lane = Literal["left", "right"]
_LANE_RANK: dict[Lane, int] = {"left": 0, "right": 1}


@dataclass(frozen=True, slots=True)
class Tactics:
    """Every tunable number, so a tuning change is an edit here rather than in code."""

    speeds: tuple[tuple[str, float], ...] = (
        ("hog rider", 2.0),
        ("skeleton", 1.5),
        ("musketeer", 1.0),
        ("knight", 1.0),
        ("giant", 0.75),
    )
    default_speed: float = 1.0
    tower_row: int = 6
    tower_cols: tuple[tuple[Lane, int], ...] = (("left", 3), ("right", 14))
    threat_row: int = 16
    defend_lead: int = 3
    kite_distance: int = 6
    kiteable: tuple[str, ...] = ("hog rider", "knight", "skeleton")
    kite_threshold: float = 4.0
    reserve: float = 1.0
    stale_after: float = 6.0


TACTICS = Tactics()


@dataclass(frozen=True, slots=True)
class _Threat:
    """An enemy unit that has crossed onto our half, with its lane and arrival time."""

    kind: str
    lane: Lane
    arrival: float


def _normalise(kind: str) -> str:
    """Card keys, display names and model labels all reach this module; compare them one way."""
    return kind.strip().lower().replace("-", " ")


def _speed(kind: str, tactics: Tactics) -> float:
    wanted = _normalise(kind)
    return next((speed for name, speed in tactics.speeds if _normalise(name) == wanted), tactics.default_speed)


def _tower_col(lane: Lane, tactics: Tactics) -> int:
    return next(col for side, col in tactics.tower_cols if side == lane)


def threat_lane(unit: Unit, tactics: Tactics = TACTICS) -> Lane | None:
    """Lane the unit marches into, or None while it is not yet an enemy on our half."""
    if unit.side != "enemy" or unit.tile is None or unit.tile.row > tactics.threat_row:
        return None
    return "left" if unit.tile.col < ARENA_COLS // 2 else "right"


def arrival_seconds(tile: Tile, kind: str, tactics: Tactics = TACTICS) -> float:
    """Seconds until the unit reaches our tower row at its assumed per-kind speed."""
    return max(0, tile.row - tactics.tower_row) / _speed(kind, tactics)


def _threat(unit: Unit, now: float, tactics: Tactics) -> _Threat | None:
    """A threat worth answering: an enemy on our half that perception still sees."""
    lane = threat_lane(unit, tactics)
    if lane is None or unit.tile is None or now - unit.last_seen > tactics.stale_after:
        return None
    return _Threat(kind=_normalise(unit.kind), lane=lane, arrival=arrival_seconds(unit.tile, unit.kind, tactics))


def _cheapest(state: BattleState, deck: Deck, tile: Tile) -> Play | None:
    """Cheapest legal card on exactly this tile, lowest slot breaking the cost tie."""
    known = deck.by_name()
    plays = [
        Play(slot=slot.index, tile=tile, card=card)
        for slot in state.hand
        if (card := slot.card) is not None
    ]
    legal = [play for play in plays if is_legal(play, state, deck)]
    return min(legal, key=lambda play: (known[play.card].cost, play.slot), default=None)


def _defence_tile(lane: Lane, tactics: Tactics) -> Tile:
    """A few tiles in front of the threatened tower, on its enemy-facing side."""
    return Tile(_tower_col(lane, tactics), tactics.tower_row + tactics.defend_lead)


def _kite(state: BattleState, deck: Deck, threats: list[_Threat], tactics: Tactics) -> Play | None:
    """Centre pull when a kiteable troop is coming, kept above the elixir reserve."""
    if not any(threat.kind in tactics.kiteable for threat in threats):
        return None
    tile = Tile(ARENA_COLS // 2, tactics.tower_row + tactics.kite_distance)
    play = _cheapest(state, deck, tile)
    if play is None:
        return None
    if state.elixir is not None and state.elixir - deck.by_name()[play.card].cost < tactics.reserve:
        return None
    return play


def choose_action(state: BattleState, deck: Deck, now: float, tactics: Tactics = TACTICS) -> Play | None:
    """Soonest threat answered by the cheapest card, else one centre pull, else wait."""
    if state.screen != "playing":
        return None
    threats = [threat for unit in state.units if (threat := _threat(unit, now, tactics)) is not None]
    if not threats:
        return None
    # Lanes rank by their soonest threat, so the tie-break is (threat time, lane, cost, slot, row, col).
    threat = min(threats, key=lambda t: (t.arrival, _LANE_RANK[t.lane]))
    defence = _cheapest(state, deck, _defence_tile(threat.lane, tactics))
    if defence is not None and threat.arrival > tactics.kite_threshold:
        return defence
    kite = _kite(state, deck, threats, tactics)
    return defence if kite is None else kite
