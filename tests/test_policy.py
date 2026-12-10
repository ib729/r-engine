from __future__ import annotations

from actions import CardSpec, Deck, Play, is_legal
from policy import TACTICS, arrival_seconds, choose_action, threat_lane
from state import ARENA_COLS, BattleState, HandSlot, MatchScreen, Pixel, Tile, TowerHealth, Unit

NOW = 100.0

DECK = Deck(
    cards=(
        CardSpec(name="knight", cost=3),
        CardSpec(name="spear goblins", cost=2),
        CardSpec(name="arrows", cost=4, min_row=4, max_row=27, placement="anywhere"),
    )
)


def enemy(kind: str, col: int, row: int, seen: float = NOW) -> Unit:
    return Unit(
        kind=kind,
        side="enemy",
        pos=Pixel(x=float(col), y=float(row)),
        tile=Tile(col, row),
        confidence=1.0,
        last_seen=seen,
    )


def make_state(
    units: tuple[Unit, ...] = (),
    hand: tuple[str | None, ...] = ("knight", "spear goblins", "arrows"),
    elixir: float | None = 10.0,
    screen: MatchScreen = "playing",
) -> BattleState:
    return BattleState(
        timestamp=NOW,
        frame_seq=1,
        units=units,
        hand=tuple(HandSlot(index=index, card=card) for index, card in enumerate(hand)),
        elixir=elixir,
        own_towers=TowerHealth(king=2000, left=1400, right=1400),
        enemy_towers=TowerHealth(),
        screen=screen,
    )


def test_threat_lane_splits_on_the_mid_column() -> None:
    assert threat_lane(enemy("knight", 3, 14)) == "left"
    assert threat_lane(enemy("knight", 14, 14)) == "right"
    assert threat_lane(enemy("knight", 3, 20)) is None
    own = Unit(kind="knight", side="own", pos=Pixel(x=3.0, y=14.0), tile=Tile(3, 14), confidence=1.0, last_seen=NOW)
    assert threat_lane(own) is None
    unplaced = Unit(kind="knight", side="enemy", pos=Pixel(x=0.0, y=0.0), tile=None, confidence=1.0, last_seen=NOW)
    assert threat_lane(unplaced) is None


def test_arrival_seconds_divides_rows_by_kind_speed() -> None:
    assert arrival_seconds(Tile(5, 14), "knight") == 8.0
    assert arrival_seconds(Tile(5, 12), "hog rider") == 3.0
    assert arrival_seconds(Tile(5, 12), "Hog-Rider") == 3.0
    assert arrival_seconds(Tile(5, 2), "knight") == 0.0


def test_lane_threat_gets_a_defender_in_front_of_that_tower() -> None:
    for col in (3, 14):
        state = make_state(units=(enemy("knight", col, 14),))
        play = choose_action(state, DECK, NOW)
        assert play is not None
        assert play.tile == Tile(col, TACTICS.tower_row + TACTICS.defend_lead)
        assert is_legal(play, state, DECK)


def test_cheapest_card_answers_the_threat() -> None:
    play = choose_action(make_state(units=(enemy("knight", 3, 14),)), DECK, NOW)
    assert play == Play(slot=1, tile=Tile(3, TACTICS.tower_row + TACTICS.defend_lead), card="spear goblins")


def test_nothing_is_played_when_the_cheapest_answer_is_unaffordable() -> None:
    assert choose_action(make_state(units=(enemy("knight", 3, 14),), elixir=1.0), DECK, NOW) is None


def test_kite_pull_when_the_threat_arrives_inside_the_threshold() -> None:
    state = make_state(units=(enemy("hog rider", 3, 8),))
    play = choose_action(state, DECK, NOW)
    assert play is not None
    assert play.tile == Tile(ARENA_COLS // 2, TACTICS.tower_row + TACTICS.kite_distance)
    assert is_legal(play, state, DECK)


def test_a_kite_keeps_the_elixir_reserve_and_falls_back_to_defence() -> None:
    state = make_state(units=(enemy("hog rider", 3, 8),), hand=("knight",), elixir=3.0)
    play = choose_action(state, DECK, NOW)
    assert play is not None
    assert play.tile == Tile(3, TACTICS.tower_row + TACTICS.defend_lead)
    assert is_legal(play, state, DECK)


def test_no_threat_returns_none() -> None:
    assert choose_action(make_state(), DECK, NOW) is None
    assert choose_action(make_state(units=(enemy("knight", 3, 24),)), DECK, NOW) is None


def test_unusable_hand_returns_none() -> None:
    assert choose_action(make_state(units=(enemy("knight", 3, 14),), hand=(None, None)), DECK, NOW) is None
    assert choose_action(make_state(units=(enemy("knight", 3, 14),), screen="results"), DECK, NOW) is None


def test_a_unit_perception_lost_is_ignored() -> None:
    ghost = enemy("knight", 3, 14, seen=NOW - TACTICS.stale_after - 1.0)
    assert choose_action(make_state(units=(ghost,)), DECK, NOW) is None


def test_identical_state_gives_the_same_play_whatever_the_unit_order() -> None:
    units = (enemy("hog rider", 3, 9), enemy("knight", 14, 14), enemy("musketeer", 9, 12))
    expected = choose_action(make_state(units=units), DECK, NOW)
    assert expected is not None
    for order in ((2, 1, 0), (1, 0, 2), (1, 2, 0)):
        assert choose_action(make_state(units=tuple(units[i] for i in order)), DECK, NOW) == expected
