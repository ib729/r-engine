"""Unattended batch loop: one play in flight, a deadline per stage, a hard stop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from actions import Deck, Play, PlayOutcome, is_legal
from frame import Frame, FrameSource
from state import BattleState, MatchScreen

Event = dict[str, object]
NotifyAction = Literal["enter", "reset"]
Stage = Literal["ready", "entering", "playing", "results", "reset"]

POLL_SECONDS = 0.05

# stage -> (screen that confirms it, stage it advances to)
_STAGES: dict[Stage, tuple[MatchScreen, Stage]] = {
    "ready": ("ready", "entering"),
    "entering": ("playing", "playing"),
    "playing": ("results", "results"),
    "results": ("results", "reset"),
    "reset": ("ready", "ready"),
}


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """``enable_input`` gates placement taps only; entering and resetting still run."""

    matches: int
    stage_timeout: float
    max_recovery_attempts: int
    deck: Deck
    stale_after: float
    enable_input: bool = False


@dataclass(frozen=True, slots=True)
class Deps:
    """Every side effect the loop needs, injected so a test needs no device."""

    source: FrameSource
    observe: Callable[[Frame], BattleState]
    classify: Callable[[Frame], MatchScreen]
    choose_action: Callable[[BattleState, Deck, float], Play | None]
    send_tap: Callable[[Play], PlayOutcome]
    notify: Callable[[NotifyAction], None]
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    write_event: Callable[[Event], None]


@dataclass(frozen=True, slots=True)
class BatchSummary:
    matches_completed: int
    placements_confirmed: int
    placements_rejected: int
    placements_unknown: int
    recoveries: int
    stops: int
    reason: str


@dataclass(slots=True)
class _Progress:
    matches: int = 0
    recoveries: int = 0
    outcomes: dict[PlayOutcome, int] = field(
        default_factory=lambda: {"confirmed": 0, "rejected": 0, "unknown": 0}
    )


def run_batch(config: RunnerConfig, deps: Deps) -> BatchSummary:
    """Play ``config.matches`` matches unattended and stop honestly when blind."""
    progress = _Progress()
    stage: Stage = "ready"
    deadline = deps.clock() + config.stage_timeout
    acted = -1
    reason, stopped = "completed", False
    while True:
        if progress.matches >= config.matches and stage == "ready":
            break
        frame = deps.source.latest()
        now = deps.clock()
        if frame is None or now - frame.timestamp > config.stale_after:
            stop = _recover(config, deps, progress, stage, "capture stalled")
            if stop is not None:
                reason, stopped = stop, True
                break
            stage, deadline = "ready", now + config.stage_timeout
        else:
            screen = deps.classify(frame)
            expected, nxt = _STAGES[stage]
            if stage == "playing" and screen == expected:
                progress.matches += 1
                deps.write_event({"event": "match", "index": progress.matches})
                stage, deadline = _advance(config, deps, stage, nxt, now)
                stage, deadline = _advance(config, deps, stage, "reset", now)
                deps.notify("reset")
            elif screen == expected:
                if stage == "ready":
                    deps.notify("enter")
                stage, deadline = _advance(config, deps, stage, nxt, now)
            elif stage == "playing" and screen == "playing":
                acted = _play(config, deps, progress, frame, acted)
            elif now >= deadline:
                stop = _recover(config, deps, progress, stage, f"{stage} not confirmed")
                if stop is not None:
                    reason, stopped = stop, True
                    break
                stage, deadline = "ready", now + config.stage_timeout
        deps.sleep(POLL_SECONDS)
    deps.write_event({"event": "stop", "reason": reason, "matches": progress.matches})
    return BatchSummary(
        matches_completed=progress.matches,
        placements_confirmed=progress.outcomes["confirmed"],
        placements_rejected=progress.outcomes["rejected"],
        placements_unknown=progress.outcomes["unknown"],
        recoveries=progress.recoveries,
        stops=1 if stopped else 0,
        reason=reason,
    )


def _advance(config: RunnerConfig, deps: Deps, stage: Stage, nxt: Stage, now: float) -> tuple[Stage, float]:
    deps.write_event({"event": "transition", "from": stage, "to": nxt})
    return nxt, now + config.stage_timeout


def _recover(config: RunnerConfig, deps: Deps, progress: _Progress, stage: Stage, note: str) -> str | None:
    """Log one attempt and press reset; a reason means the attempts are spent."""
    progress.recoveries += 1
    deps.write_event({"event": "recovery", "stage": stage, "attempt": progress.recoveries, "note": note})
    if progress.recoveries >= config.max_recovery_attempts:
        return f"stopped after {progress.recoveries} recovery attempts: {note}"
    deps.notify("reset")
    return None


def _play(config: RunnerConfig, deps: Deps, progress: _Progress, frame: Frame, acted: int) -> int:
    """One decision, at most one tap, never twice from the same frame."""
    if frame.seq == acted:
        return acted
    started = deps.clock()
    state = deps.observe(frame)
    play = deps.choose_action(state, config.deck, started)
    if play is None:
        return acted
    legal = is_legal(play, state, config.deck)
    deps.write_event(
        {
            "event": "decision",
            "frame_seq": frame.seq,
            "card": play.card,
            "slot": play.slot,
            "col": play.tile.col,
            "row": play.tile.row,
            "legal": legal,
            "dry_run": not config.enable_input,
            "duration_ms": round((deps.clock() - started) * 1000.0, 3),
        }
    )
    if not legal or not config.enable_input:
        return frame.seq
    outcome = deps.send_tap(play)
    progress.outcomes[outcome] += 1
    deps.write_event({"event": "outcome", "outcome": outcome, "card": play.card, "slot": play.slot})
    return frame.seq
