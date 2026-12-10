from __future__ import annotations

import time
from pathlib import Path

import pytest

from actions import CardSpec, Deck, Play
from android_input import AdbShell, PlayTransaction
from state import BattleState, HandSlot, MatchScreen, Pixel, Tile, TowerHealth

DECK = Deck(cards=(CardSpec(name="knight", cost=3), CardSpec(name="giant", cost=5)))
PLAY = Play(slot=0, tile=Tile(5, 12), card="knight")
TAP = Pixel(x=120.4, y=640.6)


class FakeShell:
    """ShellLike that records every tap instead of talking to adb."""

    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []
        self.closed = False

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def close(self) -> None:
        self.closed = True


def make_state(
    elixir: float | None = 6.0,
    hand: tuple[str | None, ...] = ("knight", "giant"),
    timestamp: float = 100.0,
    screen: MatchScreen = "playing",
) -> BattleState:
    return BattleState(
        timestamp=timestamp,
        frame_seq=2,
        units=(),
        hand=tuple(HandSlot(index=i, card=card) for i, card in enumerate(hand)),
        elixir=elixir,
        own_towers=TowerHealth(),
        enemy_towers=TowerHealth(),
        screen=screen,
    )


def test_one_tap_per_begin_and_a_second_begin_raises() -> None:
    shell = FakeShell()
    transaction = PlayTransaction(DECK)
    transaction.begin(PLAY, make_state(), shell, TAP)
    assert shell.taps == [(120, 641)]
    assert transaction.in_flight()
    with pytest.raises(RuntimeError):
        transaction.begin(PLAY, make_state(), shell, TAP)
    assert shell.taps == [(120, 641)]


def test_begin_taps_hand_slot_before_arena_tile() -> None:
    shell = FakeShell()
    transaction = PlayTransaction(DECK)
    transaction.begin(PLAY, make_state(), shell, TAP, slot_point=Pixel(x=838.0, y=1019.0))
    assert shell.taps == [(838, 1019), (120, 641)]


def test_hand_change_confirms_and_frees_the_slot() -> None:
    shell = FakeShell()
    transaction = PlayTransaction(DECK)
    transaction.begin(PLAY, make_state(), shell, TAP)
    moved = make_state(hand=("giant", "knight"), timestamp=100.2)
    assert transaction.resolve(moved, 100.2, 1.0) == "confirmed"
    assert not transaction.in_flight()
    transaction.begin(PLAY, make_state(timestamp=100.3), shell, TAP)
    assert shell.taps == [(120, 641), (120, 641)]


def test_elixir_drop_of_the_card_cost_confirms() -> None:
    transaction = PlayTransaction(DECK)
    shell = FakeShell()
    transaction.begin(PLAY, make_state(elixir=6.0), shell, TAP)
    assert transaction.resolve(make_state(elixir=3.0, timestamp=100.1), 100.1, 1.0) == "confirmed"
    assert shell.taps == [(120, 641)]


def test_unchanged_slot_and_elixir_rejects_only_after_the_timeout() -> None:
    shell = FakeShell()
    transaction = PlayTransaction(DECK)
    transaction.begin(PLAY, make_state(elixir=6.0), shell, TAP)
    assert transaction.resolve(make_state(elixir=5.5, timestamp=100.1), 100.1, 1.0) is None
    assert transaction.in_flight()
    assert transaction.resolve(make_state(elixir=6.5, timestamp=101.5), 101.5, 1.0) == "rejected"
    assert not transaction.in_flight()
    assert shell.taps == [(120, 641)]


@pytest.mark.parametrize(
    "state",
    [
        make_state(hand=(None, "giant"), timestamp=100.1),
        make_state(timestamp=100.0),
        make_state(timestamp=100.1, screen="results"),
    ],
    ids=["unreadable-slot", "stale-frame", "not-playing"],
)
def test_unusable_observation_is_unknown_and_stays_in_flight(state: BattleState) -> None:
    shell = FakeShell()
    transaction = PlayTransaction(DECK)
    transaction.begin(PLAY, make_state(), shell, TAP)
    assert transaction.resolve(state, 500.0, 1.0) == "unknown"
    assert transaction.in_flight()
    assert shell.taps == [(120, 641)]


def test_resolve_with_nothing_in_flight_raises() -> None:
    with pytest.raises(RuntimeError):
        PlayTransaction(DECK).resolve(make_state(), 100.0, 1.0)


def _lines(path: Path, count: int) -> list[str]:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        lines = path.read_text().splitlines() if path.exists() else []
        if len(lines) >= count:
            return lines
        time.sleep(0.01)
    return []


def test_adb_shell_sends_tap_lines_to_one_persistent_process(tmp_path: Path) -> None:
    taps = tmp_path / "taps.txt"
    args = tmp_path / "args.txt"
    script = tmp_path / "adb"
    script.write_text(
        f'#!/bin/sh\nprintf \'%s\\n\' "$*" > "{args}"\n'
        f'while read -r line; do printf \'%s\\n\' "$line" >> "{taps}"; done\n'
    )
    script.chmod(0o755)
    shell = AdbShell(serial="R58M12345", adb=str(script))
    try:
        shell.tap(100, 200)
        shell.tap(5, 7)
        assert _lines(taps, 2) == ["input tap 100 200", "input tap 5 7"]
    finally:
        shell.close()
    assert args.read_text().split() == ["-s", "R58M12345", "shell"]
