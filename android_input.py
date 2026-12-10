"""Tap delivery to the emulator plus the one-in-flight play transaction."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol

from actions import Deck, Play, PlayOutcome
from state import BattleState, Pixel


class ShellLike(Protocol):
    def tap(self, x: int, y: int) -> None: ...

    def close(self) -> None: ...


class AdbShell:
    """One persistent `adb -s SERIAL shell`; a tap is a line on its stdin."""

    def __init__(self, serial: str, adb: str = "adb") -> None:
        self._process: subprocess.Popen[str] = subprocess.Popen(
            [adb, "-s", serial, "shell"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def tap(self, x: int, y: int) -> None:
        # Adb swallowing the line is not evidence the card landed; PlayTransaction.resolve decides that.
        stdin = self._process.stdin
        assert stdin is not None
        stdin.write(f"input tap {x} {y}\n")
        stdin.flush()

    def close(self) -> None:
        # shortcut: waits until adb exits, add a timeout if adb ever wedges
        self._process.terminate()
        self._process.wait()


@dataclass(frozen=True, slots=True)
class PendingPlay:
    """The tap that was sent plus the observation it was sent against."""

    play: Play
    started: float
    elixir_before: float | None
    hand_before: tuple[str | None, ...]


class PlayTransaction:
    """At most one play in the air; its fate is read from later observations."""

    def __init__(self, deck: Deck) -> None:
        self._deck = deck
        self._pending: PendingPlay | None = None

    def in_flight(self) -> bool:
        return self._pending is not None

    def begin(
        self, play: Play, state: BattleState, shell: ShellLike, tap_point: Pixel, slot_point: Pixel | None = None
    ) -> None:
        """Record the baseline, then tap the hand slot (if given) and the target tile."""
        if self._pending is not None:
            raise RuntimeError(f"a play is already in flight: {self._pending.play}")
        # shortcut: started is the observation time, not the tap time, so the timeout runs a frame early
        self._pending = PendingPlay(
            play=play,
            started=state.timestamp,
            elixir_before=state.elixir,
            hand_before=tuple(slot.card for slot in state.hand),
        )
        if slot_point is not None:
            shell.tap(round(slot_point.x), round(slot_point.y))
        shell.tap(round(tap_point.x), round(tap_point.y))

    def resolve(self, state: BattleState, now: float, timeout: float) -> PlayOutcome | None:
        """Settle the play from one observation, or return None to keep waiting."""
        pending = self._pending
        if pending is None:
            raise RuntimeError("no play in flight")
        position = next((i for i, slot in enumerate(state.hand) if slot.index == pending.play.slot), None)
        if state.screen != "playing" or state.timestamp <= pending.started or position is None:
            return "unknown"
        card = state.hand[position].card
        before = pending.hand_before[position] if position < len(pending.hand_before) else None
        if card is None or before is None:
            return "unknown"
        cost = self._deck.by_name()[pending.play.card].cost
        if card != before or (
            pending.elixir_before is not None
            and state.elixir is not None
            and pending.elixir_before - state.elixir >= cost
        ):
            self._pending = None
            return "confirmed"
        if now - pending.started > timeout:
            self._pending = None
            return "rejected"
        return None
