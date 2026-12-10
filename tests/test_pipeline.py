"""One scripted match driven through the real engine, with no device and no model file."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

import calibration
import cards as carddb
import hud
import main
import match_screen
import policy
import report
import runner
from actions import CardSpec, Deck, Play, PlayOutcome
from android_input import PlayTransaction
from detector import Detector
from frame import Frame
from state import MatchScreen, Tile

WIDTH, HEIGHT = 1600, 900
CROP = (400, 50, 1200, 850)
BAR = hud.Region(x=640, y=760, width=320, height=24)
CARD_W, CARD_H = 60, 80
HAND: tuple[hud.Region, hud.Region, hud.Region, hud.Region] = (
    hud.Region(x=400, y=780, width=CARD_W, height=CARD_H),
    hud.Region(x=540, y=780, width=CARD_W, height=CARD_H),
    hud.Region(x=680, y=780, width=CARD_W, height=CARD_H),
    hud.Region(x=820, y=780, width=CARD_W, height=CARD_H),
)
OFFSCREEN = hud.Region(x=5000, y=5000, width=8, height=8)
MARK = (0.02, 0.02, 0.05, 0.05)
READY, PLAYING, RESULTS = (0, 255, 0), (255, 0, 0), (0, 0, 255)
FRAME_SECONDS = 1.0 / 30.0


def card_art(shift: int) -> npt.NDArray[np.uint8]:
    ramp = np.linspace(20.0, 230.0, CARD_W * CARD_H, dtype=np.float32).reshape(CARD_H, CARD_W)
    art = np.stack([ramp, np.roll(ramp, shift, axis=0), np.flipud(ramp)], axis=-1)
    return np.clip(art, 0, 255).astype(np.uint8)


TEMPLATES = {"knight": card_art(7), "arrows": card_art(23)}


def bgr_of(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
    pixel = np.array([[hsv]], dtype=np.uint8)
    blue, green, red = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(blue), int(green), int(red)


def render(screen: MatchScreen, elixir: float, troop_y: float | None, hand: tuple[str | None, ...]) -> npt.NDArray[np.uint8]:
    image = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (CROP[0], CROP[1]), (CROP[2], CROP[3]), (60, 110, 90), -1)
    colour = {"ready": READY, "playing": PLAYING, "results": RESULTS}[screen if screen in {"ready", "playing", "results"} else "playing"]
    left, top = int(MARK[0] * WIDTH), int(MARK[1] * HEIGHT)
    image[top : top + int(MARK[3] * HEIGHT), left : left + int(MARK[2] * WIDTH)] = colour
    bar = image[BAR.y : BAR.y + BAR.height, BAR.x : BAR.x + BAR.width]
    bar[:] = bgr_of((0, 40, 60))
    bar[:, : int(round(BAR.width * elixir / 10.0))] = bgr_of((150, 200, 200))
    for index, card in enumerate(hand):
        if card is not None:
            region = HAND[index]
            image[region.y : region.y + region.height, region.x : region.x + region.width] = TEMPLATES[card]
    if troop_y is not None:
        cv2.circle(image, (700, int(troop_y)), 22, (20, 20, 200), -1)
    return image


@dataclass
class FakeModel:
    """Stands in for the ONNX session and answers with one anchor where the troop was drawn."""

    ground_y: float | None = None

    def run(self, output_names: None, input_feed: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        _ = output_names, input_feed
        if self.ground_y is None:
            return [np.zeros((1, 6, 1), dtype=np.float32)]
        height = 60.0
        anchor = [[300.0, self.ground_y - CROP[1] - height / 2, 60.0, height, 0.95, 0.0]]
        return [np.array(anchor, dtype=np.float32).T[None]]


@dataclass
class ScriptedDevice:
    """Frame source whose clock is the frame it last handed out, so nothing waits in real time."""

    frames: list[Frame]
    troop_rows: list[float | None]
    model: FakeModel
    index: int = -1

    def latest(self) -> Frame | None:
        if self.index + 1 >= len(self.frames):
            return None
        self.index += 1
        self.model.ground_y = self.troop_rows[self.index]
        return self.frames[self.index]

    def clock(self) -> float:
        return self.frames[max(self.index, 0)].timestamp

    def close(self) -> None:
        self.index = len(self.frames)


@dataclass
class FakeShell:
    taps: list[tuple[int, int]] = field(default_factory=list)

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def close(self) -> None:
        return None


def profile() -> calibration.ArenaProfile:
    return calibration.ArenaProfile(
        frame_width=WIDTH,
        frame_height=HEIGHT,
        own_left_x=400.0,
        own_left_y=850.0,
        own_right_x=1200.0,
        own_right_y=850.0,
        enemy_right_x=1200.0,
        enemy_right_y=50.0,
        enemy_left_x=400.0,
        enemy_left_y=50.0,
    )


def signatures() -> match_screen.ScreenSignatures:
    def mark(colour: tuple[int, int, int]) -> tuple[match_screen.Region, ...]:
        hue, saturation, value = cv2.cvtColor(np.array([[colour]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        hsv = (float(hue), float(saturation), float(value))
        return (match_screen.Region(x=MARK[0], y=MARK[1], w=MARK[2], h=MARK[3], hsv=hsv),)

    return match_screen.ScreenSignatures(ready=mark(READY), entering=(), playing=mark(PLAYING), results=mark(RESULTS))


def config(model: Detector | None) -> main.Config:
    return main.Config(
        profile=profile(),
        signatures=signatures(),
        deck=Deck(cards=(CardSpec(name="knight", cost=3), CardSpec(name="arrows", cost=3, min_row=4, max_row=27))),
        regions=hud.HudRegions(
            elixir_bar=BAR,
            hand=HAND,
            own_king=OFFSCREEN,
            own_left=OFFSCREEN,
            own_right=OFFSCREEN,
            enemy_king=OFFSCREEN,
            enemy_left=OFFSCREEN,
            enemy_right=OFFSCREEN,
        ),
        templates=TEMPLATES,
        digits=hud.DigitTemplates(digits={}),
        cards=carddb.load_cards(),
        model=model,
    )


def match_frames() -> tuple[list[Frame], list[float | None]]:
    script: list[tuple[MatchScreen, float, float | None]] = []
    for _ in range(3):
        script.append(("ready", 6.0, None))
    for step in range(8):
        troop = 480.0 + 20.0 * step
        script.append(("playing", 6.0 if step < 3 else 0.5, troop))
    for _ in range(3):
        script.append(("results", 6.0, None))
    for _ in range(3):
        script.append(("ready", 6.0, None))
    hand: tuple[str | None, ...] = ("knight", "arrows", None, None)
    frames = [
        Frame(seq=index, timestamp=index * FRAME_SECONDS, image=render(screen, elixir, troop, hand))
        for index, (screen, elixir, troop) in enumerate(script)
    ]
    return frames, [troop for _screen, _elixir, troop in script]


def drive(device: ScriptedDevice, cfg: main.Config, events: Path, matches: int) -> tuple[runner.BatchSummary, FakeShell]:
    perception = main.Perception(cfg)
    shell = FakeShell()
    transaction = PlayTransaction(cfg.deck)
    notified: list[str] = []

    def send_tap(play: Play) -> PlayOutcome:
        state = perception.last
        assert state is not None
        transaction.begin(play, state, shell, calibration.tile_to_pixel(cfg.profile, play.tile))
        return main.settle_play(transaction, perception, device, state, 2.0, device.clock)

    def write_event(event: runner.Event) -> None:
        with events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    summary = runner.run_batch(
        runner.RunnerConfig(
            matches=matches,
            stage_timeout=10.0,
            max_recovery_attempts=2,
            deck=cfg.deck,
            stale_after=0.5,
            enable_input=True,
        ),
        runner.Deps(
            source=device,
            observe=perception,
            classify=lambda frame: match_screen.classify_screen(frame, cfg.signatures),
            choose_action=policy.choose_action,
            send_tap=send_tap,
            notify=notified.append,
            clock=device.clock,
            sleep=lambda _seconds: None,
            write_event=write_event,
        ),
    )
    return summary, shell


def test_one_scripted_match_plays_the_kite_and_confirms_it(tmp_path: Path) -> None:
    frames, troops = match_frames()
    model = FakeModel()
    cfg = config(Detector(model, {0: "hog rider", 1: "tower"}, (800, 800)))
    events = tmp_path / "events.jsonl"
    summary, shell = drive(ScriptedDevice(frames, troops, model), cfg, events, matches=1)

    assert summary.matches_completed == 1
    assert (summary.placements_confirmed, summary.placements_rejected, summary.placements_unknown) == (1, 0, 0)
    assert (summary.stops, summary.reason) == (0, "completed")

    kite = calibration.tile_to_pixel(cfg.profile, Tile(col=9, row=12))
    assert shell.taps == [(round(kite.x), round(kite.y))], shell.taps
    decisions = [event for event in map(json.loads, events.read_text(encoding="utf-8").splitlines()) if event["event"] == "decision"]
    assert [decision["card"] for decision in decisions] == ["knight"]
    assert decisions[0]["dry_run"] is False

    text = Path(report.write_report(tmp_path)).read_text(encoding="utf-8")
    assert "matches completed: 1" in text
    assert "- stops: 0" in text
    assert "p95" in text


def test_a_frozen_capture_stops_instead_of_playing_blind(tmp_path: Path) -> None:
    frames, troops = match_frames()
    device = ScriptedDevice(frames[:2], troops[:2], FakeModel())
    summary, shell = drive(device, config(None), tmp_path / "events.jsonl", matches=3)
    assert summary.stops == 1
    assert summary.matches_completed == 0
    assert "recovery" in summary.reason
    assert shell.taps == []
