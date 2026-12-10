"""Card facts from RoyaleAPI's game data, vendored so a match needs no network."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from actions import CardSpec
from state import ARENA_ROWS

CardType = Literal["Troop", "Building", "Spell"]
SPELL = "Spell"
OUR_HALF_LAST_ROW = ARENA_ROWS // 2 - 1
CARDS = Path(__file__).with_name("data") / "cards.json"


@dataclass(frozen=True, slots=True)
class CardData:
    """One card as the game publishes it. ``speed`` is tiles per second, null when unknown."""

    key: str
    name: str
    elixir: int
    type: CardType
    speed: float | None


def load_cards(path: Path = CARDS) -> dict[str, CardData]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: CardData(key=key, name=card["name"], elixir=card["elixir"], type=card["type"], speed=card["speed"])
        for key, card in raw.items()
    }


def spec_for(card: CardData) -> CardSpec:
    """Placement from the card type: a spell lands anywhere, everything else on our half."""
    return CardSpec(
        name=card.key,
        cost=card.elixir,
        min_row=0,
        max_row=ARENA_ROWS - 1 if card.type == SPELL else OUR_HALF_LAST_ROW,
        placement="anywhere" if card.type == SPELL else "ground",
    )


def speed_table(cards: Mapping[str, CardData]) -> tuple[tuple[str, float], ...]:
    """Walking speeds keyed the way detector labels read, so policy can look them up."""
    return tuple(
        (card.key.replace("-", " "), card.speed) for card in cards.values() if card.speed is not None and card.speed > 0
    )
