from __future__ import annotations

import numpy as np
import pytest

from actions import CardSpec, Deck, Play, candidate_plays, is_legal
from frame import Frame
from state import ARENA_COLS, ARENA_ROWS, BattleState, HandSlot, Pixel, Tile, TowerHealth

DECK = Deck(
    cards=(
        CardSpec(name="knight", cost=3),
        CardSpec(name="arrows", cost=3, min_row=4, max_row=27, placement="anywhere"),
    )
)


def make_state(elixir: float | None = 5.0, hand: tuple[str | None, ...] = ("knight", "arrows")) -> BattleState:
    return BattleState(
        timestamp=0.0,
        frame_seq=1,
        units=(),
        hand=tuple(HandSlot(index=i, card=card) for i, card in enumerate(hand)),
        elixir=elixir,
        own_towers=TowerHealth(),
        enemy_towers=TowerHealth(),
    )


def test_tile_bounds_cover_the_arena() -> None:
    assert Tile(0, 0).in_arena()
    assert Tile(ARENA_COLS - 1, ARENA_ROWS - 1).in_arena()
    assert not Tile(ARENA_COLS, 0).in_arena()
    assert not Tile(-1, 0).in_arena()


def test_frame_reports_image_size() -> None:
    frame = Frame(seq=3, timestamp=1.5, image=np.zeros((900, 1600, 3), dtype=np.uint8))
    assert (frame.width, frame.height, frame.seq) == (1600, 900, 3)


def test_legal_play_needs_the_card_in_that_slot() -> None:
    state = make_state()
    assert is_legal(Play(slot=0, tile=Tile(3, 10), card="knight"), state, DECK)
    assert not is_legal(Play(slot=1, tile=Tile(3, 10), card="knight"), state, DECK)


@pytest.mark.parametrize(
    ("elixir", "expected"),
    [(2.9, False), (3.0, True), (None, True)],
)
def test_elixir_gates_affordability(elixir: float | None, expected: bool) -> None:
    play = Play(slot=0, tile=Tile(3, 10), card="knight")
    assert is_legal(play, make_state(elixir=elixir), DECK) is expected


def test_placement_window_and_unknown_hand_are_rejected() -> None:
    state = make_state()
    assert not is_legal(Play(slot=1, tile=Tile(3, 2), card="arrows"), state, DECK)
    assert is_legal(Play(slot=1, tile=Tile(3, 10), card="arrows"), state, DECK)
    blind = make_state(hand=(None, None))
    assert candidate_plays(blind, DECK) == ()


def test_candidates_are_all_legal_and_cover_both_cards() -> None:
    plays = candidate_plays(make_state(), DECK)
    state = make_state()
    assert {play.card for play in plays} == {"knight", "arrows"}
    assert all(is_legal(play, state, DECK) for play in plays)
    assert len(plays) == ARENA_COLS * ARENA_ROWS + ARENA_COLS * 24


def test_illegal_when_not_on_the_battle_screen() -> None:
    state = BattleState(
        timestamp=0.0,
        frame_seq=1,
        units=(),
        hand=(HandSlot(index=0, card="knight"),),
        elixir=10.0,
        own_towers=TowerHealth(),
        enemy_towers=TowerHealth(),
        screen="results",
    )
    assert candidate_plays(state, DECK) == ()
    assert Pixel(x=1.0, y=2.0).x == 1.0
