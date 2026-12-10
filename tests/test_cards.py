"""Card facts are vendored, so these tests never touch the network."""

from __future__ import annotations

from pathlib import Path

import pytest

import cards
import fetch_cards
import main
from cards import CardData
from actions import CardSpec

CARD_LIST = [
    {"key": "knight", "name": "Knight", "elixir": 3, "type": "Troop", "id": 1},
    {"key": "giant", "name": "Giant", "elixir": 5, "type": "Troop", "id": 2},
    {"key": "archers", "name": "Archers", "elixir": 3, "type": "Troop", "id": 3},
    {"key": "hog-rider", "name": "Hog Rider", "elixir": 4, "type": "Troop", "id": 4},
    {"key": "arrows", "name": "Arrows", "elixir": 3, "type": "Spell", "id": 5},
    {"key": "cannon", "name": "Cannon", "elixir": 3, "type": "Building", "id": 6},
]
CHARACTERS = [
    {"id": 1, "name": "Knight", "speed": 60},
    {"id": 2, "name": "Giant", "speed": 45},
    {"id": None, "name": "Archer", "speed": 60},
    {"id": None, "name": "Hog Rider", "speed": 90},
    {"id": None, "name": "Hog Rider", "speed": 120},
    {"id": 6, "name": "Cannon", "speed": 0},
]


def test_projection_takes_the_id_speed_before_a_name() -> None:
    facts = fetch_cards.project(CARD_LIST, CHARACTERS)
    assert facts["knight"]["speed"] == pytest.approx(1.0)
    assert facts["giant"]["speed"] == pytest.approx(0.75)


def test_projection_falls_back_to_the_singular_name() -> None:
    assert fetch_cards.project(CARD_LIST, CHARACTERS)["archers"]["speed"] == pytest.approx(1.0)


def test_projection_leaves_a_disputed_or_missing_speed_unknown() -> None:
    facts = fetch_cards.project(CARD_LIST, CHARACTERS)
    assert facts["hog-rider"]["speed"] is None, "two records disagree, so the speed is not known"
    assert facts["arrows"]["speed"] is None


def test_a_building_stands_still() -> None:
    assert fetch_cards.project(CARD_LIST, CHARACTERS)["cannon"]["speed"] == 0.0


def test_vendored_file_carries_every_card() -> None:
    table = cards.load_cards()
    assert len(table) > 100
    assert table["hog-rider"].elixir == 4
    assert table["arrows"].type == "Spell"
    assert all(card.elixir >= 0 for card in table.values())


def test_placement_comes_from_the_card_type() -> None:
    table = cards.load_cards()
    assert cards.spec_for(table["knight"]) == CardSpec(
        name="knight", cost=3, min_row=0, max_row=15, placement="ground"
    )
    arrows = cards.spec_for(table["arrows"])
    assert (arrows.max_row, arrows.placement) == (31, "anywhere")


def test_speed_table_is_keyed_like_a_detector_label_and_skips_the_still() -> None:
    table = {
        "hog-rider": CardData(key="hog-rider", name="Hog Rider", elixir=4, type="Troop", speed=2.0),
        "cannon": CardData(key="cannon", name="Cannon", elixir=3, type="Building", speed=0.0),
        "arrows": CardData(key="arrows", name="Arrows", elixir=3, type="Spell", speed=None),
    }
    assert cards.speed_table(table) == (("hog rider", 2.0),)


def test_hog_26_deck_file_matches_the_real_costs() -> None:
    deck = main.load_deck(Path(__file__).parent.parent / "decks" / "hog-2.6.json", cards.load_cards())
    assert [spec.name for spec in deck.cards] == [
        "hog-rider", "musketeer", "ice-golem", "skeletons", "cannon", "fireball", "the-log", "ice-spirit",
    ]
    assert sum(spec.cost for spec in deck.cards) / len(deck.cards) == pytest.approx(2.625)
    rows = {spec.name: spec.max_row for spec in deck.cards}
    assert (rows["fireball"], rows["the-log"]) == (31, 31), "a spell may be cast anywhere"
    assert (rows["hog-rider"], rows["cannon"]) == (15, 15), "a troop and a building stay on our half"
