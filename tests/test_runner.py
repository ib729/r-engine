from __future__ import annotations

import json
import pathlib

import numpy as np

from actions import CardSpec, Deck, Play, PlayOutcome
from frame import Frame
from report import write_report
from runner import Deps, NotifyAction, RunnerConfig, run_batch
from state import BattleState, HandSlot, MatchScreen, Tile, TowerHealth

DECK = Deck(cards=(CardSpec(name="knight", cost=3),))
BLANK = np.zeros((2, 2, 3), dtype=np.uint8)


def make_config(matches: int = 3, max_recovery_attempts: int = 3, enable_input: bool = True) -> RunnerConfig:
    return RunnerConfig(
        matches=matches,
        stage_timeout=100.0,
        max_recovery_attempts=max_recovery_attempts,
        deck=DECK,
        stale_after=100.0,
        enable_input=enable_input,
    )


class FakeDevice:
    """Capture, classifier, tap target and menu buttons scripted into one gadget."""

    def __init__(self, outcome: PlayOutcome = "confirmed", holding: int = 0) -> None:
        self.now = 0.0
        self.seq = 0
        self.screen: MatchScreen = "ready"
        self.outcome: PlayOutcome = outcome
        self.holding = holding  # how many extra polls a frame seq is served
        self.held = 0
        self.frozen = False
        self.entering_polls = 0
        self.playing_polls = 0
        self.taps: list[Play] = []
        self.buttons: list[NotifyAction] = []
        self.events: list[dict[str, object]] = []

    def deps(self) -> Deps:
        return Deps(
            source=self,
            observe=self.observe,
            classify=self.classify,
            choose_action=self.choose,
            send_tap=self.tap,
            notify=self.notify,
            clock=self.clock,
            sleep=self.sleep,
            write_event=self.events.append,
        )

    def latest(self) -> Frame | None:
        if self.frozen:
            return Frame(seq=0, timestamp=-1e6, image=BLANK)
        if self.held < self.holding:
            self.held += 1
        else:
            self.held = 0
            self.seq += 1
        return Frame(seq=self.seq, timestamp=self.now, image=BLANK)

    def close(self) -> None:
        return None

    def classify(self, frame: Frame) -> MatchScreen:
        if self.screen == "entering":
            self.entering_polls += 1
            if self.entering_polls >= 2:
                self.screen, self.playing_polls = "playing", 0
            return "entering"
        if self.screen == "playing":
            self.playing_polls += 1
            if self.playing_polls > 8:  # a match that ends on its own
                self.screen = "results"
            return "playing"
        return self.screen

    def observe(self, frame: Frame) -> BattleState:
        return BattleState(
            timestamp=frame.timestamp,
            frame_seq=frame.seq,
            units=(),
            hand=(HandSlot(index=0, card="knight"),),
            elixir=10.0,
            own_towers=TowerHealth(),
            enemy_towers=TowerHealth(),
            screen="playing",
        )

    def choose(self, state: BattleState, deck: Deck, now: float) -> Play | None:
        return Play(slot=0, tile=Tile(4, 10), card="knight")

    def tap(self, play: Play) -> PlayOutcome:
        self.taps.append(play)
        if self.outcome == "confirmed":
            self.screen = "results"
        return self.outcome

    def notify(self, action: NotifyAction) -> None:
        self.buttons.append(action)
        self.entering_polls = 0
        self.screen = "entering" if action == "enter" else "ready"

    def clock(self) -> float:
        self.now += 0.1
        return self.now

    def sleep(self, seconds: float) -> None:
        return None


def test_clean_batch_completes_three_matches() -> None:
    fake = FakeDevice()
    summary = run_batch(make_config(matches=3), fake.deps())
    assert (summary.matches_completed, summary.placements_confirmed) == (3, 3)
    assert (summary.placements_rejected, summary.placements_unknown) == (0, 0)
    assert (summary.stops, summary.reason) == (0, "completed")
    assert fake.buttons == ["enter", "reset"] * 3
    assert [e["to"] for e in fake.events if e["event"] == "transition"] == [
        "entering",
        "playing",
        "results",
        "reset",
        "ready",
    ] * 3


def test_frozen_capture_recovers_then_stops_at_the_attempt_limit() -> None:
    fake = FakeDevice()
    fake.frozen = True
    summary = run_batch(make_config(matches=1, max_recovery_attempts=3), fake.deps())
    assert (summary.matches_completed, summary.recoveries, summary.stops) == (0, 3, 1)
    assert summary.reason == "stopped after 3 recovery attempts: capture stalled"
    assert [e["attempt"] for e in fake.events if e["event"] == "recovery"] == [1, 2, 3]
    assert fake.buttons == ["reset", "reset"]


def test_rejected_play_is_logged_once_per_frame_and_never_duplicated() -> None:
    fake = FakeDevice(outcome="rejected", holding=1)
    summary = run_batch(make_config(matches=1), fake.deps())
    decisions = [e for e in fake.events if e["event"] == "decision"]
    outcomes = [e for e in fake.events if e["event"] == "outcome"]
    assert len(fake.taps) == len(decisions) == len(outcomes) > 1
    assert len({e["frame_seq"] for e in decisions}) == len(decisions)
    assert [e["outcome"] for e in outcomes] == ["rejected"] * len(outcomes)
    assert (summary.placements_rejected, summary.placements_confirmed) == (len(outcomes), 0)


def test_dry_run_logs_the_decision_and_sends_no_tap() -> None:
    fake = FakeDevice()
    summary = run_batch(make_config(matches=1, enable_input=False), fake.deps())
    decisions = [e for e in fake.events if e["event"] == "decision"]
    assert fake.taps == []
    assert decisions and all(e["dry_run"] is True for e in decisions)
    assert (summary.matches_completed, summary.placements_confirmed) == (1, 0)
    assert fake.buttons == ["enter", "reset"]


def test_report_summarises_a_hand_written_run(tmp_path: pathlib.Path) -> None:
    events: list[dict[str, object]] = [
        {"event": "transition", "from": "ready", "to": "entering"},
        {"event": "match", "index": 1},
        {"event": "match", "index": 2},
        {"event": "match", "index": 3},
        {"event": "outcome", "outcome": "confirmed"},
        {"event": "outcome", "outcome": "confirmed"},
        {"event": "outcome", "outcome": "confirmed"},
        {"event": "outcome", "outcome": "rejected"},
        {"event": "outcome", "outcome": "unknown"},
        {"event": "recovery", "stage": "playing", "attempt": 1, "note": "capture stalled"},
        {"event": "stop", "reason": "stopped after 3 recovery attempts: capture stalled"},
    ]
    for n in range(1, 11):
        events.append({"event": "decision", "duration_ms": float(10 * n)})
    body = "\n".join(json.dumps(event) for event in events) + "\n{truncated"
    (tmp_path / "events.jsonl").write_text(body, encoding="utf-8")

    text = pathlib.Path(write_report(tmp_path)).read_text(encoding="utf-8")

    assert "- events: 21" in text
    assert "- matches completed: 3" in text
    assert "- decisions: 10" in text
    assert "- confirmed: 3" in text
    assert "- rejected: 1" in text
    assert "- unknown: 1" in text
    assert "- recoveries: 1" in text
    assert "- stops: 1" in text
    assert "- reason: stopped after 3 recovery attempts: capture stalled" in text
    assert "- samples: 10" in text
    assert "- p50: 50.0" in text
    assert "- p95: 100.0" in text


def test_report_without_latency_says_n_a(tmp_path: pathlib.Path) -> None:
    (tmp_path / "events.jsonl").write_text('{"event": "match"}\n', encoding="utf-8")
    text = pathlib.Path(write_report(tmp_path)).read_text(encoding="utf-8")
    assert "- p50: n/a" in text
    assert "- p95: n/a" in text
    assert "- matches completed: 1" in text
