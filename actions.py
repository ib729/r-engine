"""Play request plus the single legality check every policy must pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from state import ARENA_COLS, BattleState, Tile

Placement = Literal["ground", "anywhere"]
PlayOutcome = Literal["confirmed", "rejected", "unknown"]


@dataclass(frozen=True, slots=True)
class CardSpec:
    """Deck entry. Rows are arena rows the engine will allow a tap on."""

    name: str
    cost: int
    min_row: int = 0
    max_row: int = 31
    placement: Placement = "ground"


@dataclass(frozen=True, slots=True)
class Deck:
    cards: tuple[CardSpec, ...]

    def by_name(self) -> dict[str, CardSpec]:
        return {card.name: card for card in self.cards}


@dataclass(frozen=True, slots=True)
class Play:
    slot: int
    tile: Tile
    card: str


def is_legal(play: Play, state: BattleState, deck: Deck) -> bool:
    """Affordability, hand slot and placement window in one place."""
    if state.screen != "playing" or not play.tile.in_arena():
        return False
    spec = deck.by_name().get(play.card)
    if spec is None:
        return False
    if state.elixir is not None and state.elixir < spec.cost:
        return False
    if not spec.min_row <= play.tile.row <= spec.max_row:
        return False
    return any(slot.index == play.slot and slot.card == play.card for slot in state.hand)


def candidate_plays(state: BattleState, deck: Deck) -> tuple[Play, ...]:
    """Every legal play, cheapest-first in card order for stable iteration."""
    known = deck.by_name()
    plays: list[Play] = []
    for slot in state.hand:
        spec = known.get(slot.card) if slot.card is not None else None
        if spec is None:
            continue
        for row in range(spec.min_row, spec.max_row + 1):
            for col in range(ARENA_COLS):
                plays.append(Play(slot=slot.index, tile=Tile(col, row), card=spec.name))
    return tuple(play for play in plays if is_legal(play, state, deck))
