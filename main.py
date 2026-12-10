"""Command line: record, calibrate, observe, run batches and report."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

import calibration
import cards as carddb
import cr_api
import hud
import match_screen
import policy
import recording
import report
import runner
from actions import CardSpec, Deck, Play, PlayOutcome
from android_input import AdbShell, PlayTransaction
from capture import AdbScreencapSource, V4L2Source
from detector import Detector, Tracker
from cards import CardData
from frame import Frame, FrameSource
from learned_policy import OnnxPolicy, Session
from state import BattleState, Pixel, Tile, Unit


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _field(data: Mapping[str, object], key: str) -> object:
    try:
        return data[key]
    except KeyError:
        raise SystemExit(f"{key!r} is missing") from None


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{what} must be a number")
    return float(value)


def _region(raw: object, what: str) -> hud.Region:
    if not isinstance(raw, list) or len(raw) != 4:
        raise SystemExit(f"{what} must be [x, y, width, height]")
    values = [_number(value, what) for value in raw]
    return hud.Region(x=int(values[0]), y=int(values[1]), width=int(values[2]), height=int(values[3]))


def load_deck(path: Path, table: Mapping[str, CardData]) -> Deck:
    """A deck file lists card keys; an object entry keeps its own cost and rows for overrides."""
    raw = _json(path)
    if not isinstance(raw, list):
        raise SystemExit(f"{path}: expected a list of cards")
    specs: list[CardSpec] = []
    for item in raw:
        if isinstance(item, str):
            card = table.get(item)
            if card is None:
                raise SystemExit(f"{path}: unknown card {item!r}, keys are in data/cards.json")
            specs.append(carddb.spec_for(card))
            continue
        if not isinstance(item, dict):
            raise SystemExit(f"{path}: each card is a key or an object")
        name = _field(item, "name")
        if not isinstance(name, str):
            raise SystemExit(f"{path}: card name must be a string")
        specs.append(
            CardSpec(
                name=name,
                cost=int(_number(_field(item, "cost"), "cost")),
                min_row=int(_number(item.get("min_row", 0), "min_row")),
                max_row=int(_number(item.get("max_row", 31), "max_row")),
            )
        )
    return Deck(cards=tuple(specs))


def load_hud(path: Path) -> hud.HudRegions:
    raw = _json(path)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected an object")
    hand = _field(raw, "hand")
    if not isinstance(hand, list) or len(hand) != 4:
        raise SystemExit(f"{path}: hand needs four regions")

    def one(key: str) -> hud.Region:
        return _region(_field(raw, key), key)

    return hud.HudRegions(
        elixir_bar=one("elixir_bar"),
        hand=(
            _region(hand[0], "hand[0]"),
            _region(hand[1], "hand[1]"),
            _region(hand[2], "hand[2]"),
            _region(hand[3], "hand[3]"),
        ),
        own_king=one("own_king"),
        own_left=one("own_left"),
        own_right=one("own_right"),
        enemy_king=one("enemy_king"),
        enemy_left=one("enemy_left"),
        enemy_right=one("enemy_right"),
    )


def load_images(directory: Path, flags: int) -> dict[str, npt.NDArray[np.uint8]]:
    images: dict[str, npt.NDArray[np.uint8]] = {}
    for path in sorted(directory.glob("*.png")):
        image = cv2.imread(str(path), flags)
        if image is None:
            raise SystemExit(f"cannot read {path}")
        images[path.stem] = np.asarray(image, dtype=np.uint8)
    return images


@dataclass(frozen=True, slots=True)
class Config:
    """Everything one device needs, loaded once from a json file."""

    profile: calibration.ArenaProfile
    signatures: match_screen.ScreenSignatures
    deck: Deck
    regions: hud.HudRegions
    templates: Mapping[str, npt.NDArray[np.uint8]]
    digits: hud.DigitTemplates
    cards: Mapping[str, CardData]
    model: Detector | None


def load_config(path: Path) -> Config:
    raw = _json(path)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected an object")
    base = path.parent
    digits_dir = raw.get("digits")
    model = raw.get("model")
    labels = raw.get("labels")
    cards_path = raw.get("cards")
    table = carddb.load_cards(base / str(cards_path)) if cards_path else carddb.load_cards()
    return Config(
        profile=calibration.load_profile(base / str(_field(raw, "profile"))),
        signatures=match_screen.load_signatures(base / str(_field(raw, "signatures"))),
        deck=load_deck(base / str(_field(raw, "deck")), table),
        regions=load_hud(base / str(_field(raw, "hud"))),
        templates=load_images(base / str(_field(raw, "templates")), cv2.IMREAD_COLOR),
        digits=hud.DigitTemplates(digits=load_images(base / str(digits_dir), cv2.IMREAD_GRAYSCALE) if digits_dir else {}),
        cards=table,
        model=load_detector(base / str(model), labels) if model else None,
    )


def load_detector(model: Path, labels: object) -> Detector:
    if not isinstance(labels, dict):
        raise SystemExit(f"{model}: labels must map class indices to names")
    names = {int(_number(key, "class index")): str(name) for key, name in labels.items()}
    return Detector(model=model, labels=names, input_size=(640, 640))


@dataclass(slots=True)
class Perception:
    """The frame-to-state chain the runner and the observe command share."""

    config: Config
    tracker: Tracker = dataclasses.field(default_factory=Tracker)
    last: BattleState | None = None

    def __call__(self, frame: Frame) -> BattleState:
        config = self.config
        own, enemy = hud.read_tower_health(frame, config.regions, config.digits)
        state = BattleState(
            timestamp=frame.timestamp,
            frame_seq=frame.seq,
            units=self._units(frame),
            hand=hud.read_hand(frame, config.regions, config.templates),
            elixir=hud.read_elixir(frame, config.regions),
            own_towers=own,
            enemy_towers=enemy,
            screen=match_screen.classify_screen(frame, config.signatures),
        )
        self.last = state
        return state

    def _units(self, frame: Frame) -> tuple[Unit, ...]:
        model = self.config.model
        if model is None:
            return ()
        detections = model.detect(frame, self._crop(frame))
        return self.tracker.update(
            detections, frame.timestamp, lambda point: calibration.pixel_to_tile(self.config.profile, point)
        )

    def _crop(self, frame: Frame) -> tuple[int, int, int, int]:
        profile = self.config.profile
        xs = (profile.own_left_x, profile.own_right_x, profile.enemy_right_x, profile.enemy_left_x)
        ys = (profile.own_left_y, profile.own_right_y, profile.enemy_right_y, profile.enemy_left_y)
        return (
            max(0, int(min(xs))),
            max(0, int(min(ys))),
            min(frame.width, int(max(xs))),
            min(frame.height, int(max(ys))),
        )


def load_landmarks(path: Path) -> list[tuple[Pixel, Tile]]:
    landmarks: list[tuple[Pixel, Tile]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise SystemExit(f"{path}: each landmark is an object")
        landmarks.append(
            (
                Pixel(x=_number(_field(item, "x"), "x"), y=_number(_field(item, "y"), "y")),
                Tile(col=int(_number(_field(item, "col"), "col")), row=int(_number(_field(item, "row"), "row"))),
            )
        )
    return landmarks


def cmd_record(args: argparse.Namespace) -> int:
    run_dir = Path(args.out)
    recorder = recording.VideoRecorder(run_dir=run_dir)
    source: V4L2Source | AdbScreencapSource = (
        AdbScreencapSource(args.serial) if args.serial else V4L2Source(args.device)
    )
    written = 0
    seen = -1
    started = time.monotonic()
    deadline = started + args.seconds
    try:
        while time.monotonic() < deadline:
            frame = source.latest()
            if frame is None or frame.seq == seen:
                now = time.monotonic()
                # Wait for the reader thread's first frame before declaring a stall.
                if (seen >= 0 or now - started > 2.0) and source.stalled(now, 1.0):
                    raise SystemExit("capture stalled")
                time.sleep(0.005)
                continue
            seen = frame.seq
            recorder.write(frame)
            written += 1
    finally:
        source.close()
        recorder.close()
    print(f"recorded {written} frames into {run_dir}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    stamps = recording.load_frames(run_dir)
    source = recording.ReplaySource(run_dir)
    drawn = 0
    try:
        while drawn < len(stamps):
            if source.latest() is None:
                time.sleep(0.005)
                continue
            drawn += 1
    finally:
        source.close()
    gaps = [later.timestamp - earlier.timestamp for earlier, later in zip(stamps, stamps[1:])]
    mean = 1000.0 * sum(gaps) / len(gaps) if gaps else 0.0
    print(f"replayed {drawn} frames, mean recorded gap {mean:.1f} ms")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    landmarks = load_landmarks(Path(args.landmarks))
    profile = calibration.fit_profile(args.width, args.height, landmarks)
    out = Path(args.out)
    calibration.save_profile(profile, out)
    print(f"wrote {out}, held-out landmark error {calibration.max_error_tiles(profile, landmarks):.3f} tiles")
    return 0


def cmd_observe(args: argparse.Namespace) -> int:
    image = cv2.imread(args.frame)
    if image is None:
        raise SystemExit(f"cannot read {args.frame}")
    state = Perception(load_config(Path(args.config)))(Frame(seq=0, timestamp=time.monotonic(), image=np.asarray(image, dtype=np.uint8)))
    print(json.dumps(dataclasses.asdict(state), indent=2))
    return 0


def _chooser(model: str | None, config: Config) -> Callable[[BattleState, Deck, float], Play | None]:
    speeds = carddb.speed_table(config.cards) + policy.TACTICS.speeds
    tactics = dataclasses.replace(policy.TACTICS, speeds=speeds)
    if model is None:
        return lambda state, deck, now: policy.choose_action(state, deck, now, tactics)
    import onnxruntime

    # onnxruntime declares a wider run() than the policy needs; the export emits one float32 tensor.
    session = cast(Session, onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"]))
    learned = OnnxPolicy(session, config.deck)
    return lambda state, deck, now: learned(state, deck)


def settle_play(
    transaction: PlayTransaction,
    perception: Perception,
    source: FrameSource,
    started: BattleState,
    timeout: float,
    clock: Callable[[], float],
) -> PlayOutcome:
    """Poll frames until the play's fate is readable, then trust an unchanged hand."""
    deadline = clock() + timeout
    while transaction.in_flight():
        frame = source.latest()
        if frame is not None and frame.timestamp > started.timestamp:
            outcome = transaction.resolve(perception(frame), clock(), timeout)
            if outcome is not None:
                return outcome
        if clock() >= deadline:
            break
        time.sleep(0.01)
    # Nothing new arrived before the deadline, so settle from the last view; an unchanged hand is a rejection.
    settled = transaction.resolve(
        dataclasses.replace(perception.last or started, timestamp=clock() + 1e-6), clock(), 0.0
    )
    return settled if settled is not None else "unknown"


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "events.jsonl").open("a", encoding="utf-8")
    perception = Perception(config)
    source: FrameSource = V4L2Source(args.device)
    shell = AdbShell(args.serial) if args.enable_input else None
    transaction = PlayTransaction(config.deck)

    def write_event(event: runner.Event) -> None:
        log.write(json.dumps(event) + "\n")
        log.flush()

    def notify(action: runner.NotifyAction) -> None:
        point = args.enter_tap if action == "enter" else args.reset_tap
        if shell is None or point is None:
            write_event({"event": "lifecycle", "action": action, "pressed": False})
            return
        shell.tap(point[0], point[1])
        write_event({"event": "lifecycle", "action": action, "pressed": True})

    def send_tap(play: Play) -> PlayOutcome:
        if shell is None:
            raise RuntimeError("send_tap called without a shell")
        state = perception.last
        if state is None:
            raise RuntimeError("send_tap called before any observation")
        slot = config.regions.hand[play.slot]
        slot_point = Pixel(x=slot.x + slot.width / 2, y=slot.y + slot.height / 2)
        transaction.begin(play, state, shell, calibration.tile_to_pixel(config.profile, play.tile), slot_point)
        return settle_play(transaction, perception, source, state, args.play_timeout, time.monotonic)

    try:
        batch = runner.run_batch(
            runner.RunnerConfig(
                matches=args.matches,
                stage_timeout=args.stage_timeout,
                max_recovery_attempts=args.max_recoveries,
                deck=config.deck,
                stale_after=args.stale_after,
                enable_input=args.enable_input,
            ),
            runner.Deps(
                source=source,
                observe=perception,
                classify=lambda frame: match_screen.classify_screen(frame, config.signatures),
                choose_action=_chooser(args.policy_model, config),
                send_tap=send_tap,
                notify=notify,
                clock=time.monotonic,
                sleep=time.sleep,
                write_event=write_event,
            ),
        )
    finally:
        source.close()
        if shell is not None:
            shell.close()
        log.close()
    print(json.dumps(dataclasses.asdict(batch), indent=2))
    print(report.write_report(run_dir))
    return 0 if batch.stops == 0 else 1


def cmd_harvest(args: argparse.Namespace) -> int:
    """Official API: check our costs, then collect real decks through clan members."""
    token = os.environ.get("CR_API_TOKEN")
    if not token:
        raise SystemExit("CR_API_TOKEN is not set")
    api = cr_api.Api(cr_api.http_transport(token))
    table = carddb.load_cards(Path(args.cards) if args.cards else carddb.CARDS)
    costs = cr_api.card_costs(api)
    mismatches = cr_api.cost_mismatches(costs, table)
    harvest = cr_api.harvest(api, args.clans, players_per_clan=args.players)
    deck = load_deck(Path(args.deck), table)
    wanted = [table[spec.name].name for spec in deck.cards]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "clans": args.clans,
        "players_per_clan": args.players,
        "official_cards": len(costs),
        "vendored_cards": len(table),
        "cost_mismatches": list(mismatches),
        "games": harvest.games,
        "decks": len(harvest.decks),
        "deck": wanted,
        "deck_count": harvest.decks_equal_to(wanted),
        "top_decks": [{"cards": list(found), "count": count} for found, count in harvest.deck_counts()[:10]],
        "card_usage": harvest.card_counts(),
    }
    (out / "harvest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"{harvest.games} games, {len(harvest.decks)} decks, {len(costs)} official cards, "
          f"{len(mismatches)} cost mismatches")
    print(f"{wanted[0]} deck seen {payload['deck_count']} times; wrote {out / 'harvest.json'}")
    for message in mismatches:
        print(f"  mismatch: {message}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(report.write_report(Path(args.run)))
    return 0


def cmd_train_detector(args: argparse.Namespace) -> int:
    import train_detector

    if args.step == "train":
        if not args.data:
            raise SystemExit("--step train needs --data")
        print(train_detector.train(Path(args.data), Path(args.out), base=args.base, epochs=args.epochs))
    elif args.step == "export":
        if not args.weights:
            raise SystemExit("--step export needs --weights")
        print(train_detector.export(Path(args.weights), Path(args.out)))
    else:
        if not args.manifest:
            raise SystemExit("--step evaluate needs --manifest")
        print(json.dumps(train_detector.evaluate(Path(args.model), Path(args.manifest)), indent=2))
    return 0


def cmd_train_policy(args: argparse.Namespace) -> int:
    import train_policy

    print(f"validation loss {train_policy.fit(args.manifest, args.validation, args.out, epochs=args.epochs):.4f}")
    return 0


def cmd_train_ppo(args: argparse.Namespace) -> int:
    import train_ppo
    import sim_env

    config = load_config(Path(args.config))
    print(train_ppo.train(sim_env.SimConfig(), config.deck, steps=args.steps, seed=args.seed, out=Path(args.out)))
    return 0


def _point(raw: str) -> tuple[int, int]:
    x, _, y = raw.partition(",")
    return int(x), int(y)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="main.py", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record", help="record a scrcpy v4l2 stream into a run directory")
    record.add_argument("--device", default="/dev/video0")
    record.add_argument("--serial", default="", help="take frames from adb instead of a v4l2 device")
    record.add_argument("--seconds", type=float, default=120.0)
    record.add_argument("--out", required=True)
    record.set_defaults(handler=cmd_record)

    replay = sub.add_parser("replay", help="consume a recorded run at its recorded cadence")
    replay.add_argument("--run", required=True)
    replay.set_defaults(handler=cmd_replay)

    calibrate = sub.add_parser("calibrate", help="fit the arena transform from json-line landmarks")
    calibrate.add_argument("--landmarks", required=True)
    calibrate.add_argument("--width", type=int, required=True)
    calibrate.add_argument("--height", type=int, required=True)
    calibrate.add_argument("--out", required=True)
    calibrate.set_defaults(handler=cmd_calibrate)

    observe = sub.add_parser("observe", help="print the BattleState for one frame")
    observe.add_argument("--config", required=True)
    observe.add_argument("--frame", required=True)
    observe.set_defaults(handler=cmd_observe)

    run = sub.add_parser("run", help="play a batch unattended; dry run unless --enable-input")
    run.add_argument("--config", required=True)
    run.add_argument("--serial", default="")
    run.add_argument("--device", default="/dev/video0")
    run.add_argument("--out", required=True)
    run.add_argument("--matches", type=int, default=1)
    run.add_argument("--stage-timeout", type=float, default=90.0)
    run.add_argument("--max-recoveries", type=int, default=3)
    run.add_argument("--stale-after", type=float, default=0.5)
    run.add_argument("--play-timeout", type=float, default=3.0)
    run.add_argument("--enter-tap", type=_point)
    run.add_argument("--reset-tap", type=_point)
    run.add_argument("--policy-model")
    run.add_argument("--enable-input", action="store_true")
    run.set_defaults(handler=cmd_run)

    harvest = sub.add_parser("harvest", help="official API: check costs and collect real decks")
    harvest.add_argument("--clans", nargs="+", default=["reddit"])
    harvest.add_argument("--players", type=int, default=10)
    harvest.add_argument("--deck", default="decks/hog-2.6.json")
    harvest.add_argument("--cards", default="")
    harvest.add_argument("--out", default="artifacts/battlelog")
    harvest.set_defaults(handler=cmd_harvest)

    summary = sub.add_parser("report", help="summarise a run directory")
    summary.add_argument("--run", required=True)
    summary.set_defaults(handler=cmd_report)

    det = sub.add_parser("train-detector", help="train, export or evaluate the battlefield detector")
    det.add_argument("--step", choices=("train", "export", "evaluate"), required=True)
    det.add_argument("--data", default="")
    det.add_argument("--weights", default="")
    det.add_argument("--model", default="artifacts/detector.onnx")
    det.add_argument("--manifest", default="")
    det.add_argument("--out", default="artifacts/detector")
    det.add_argument("--base", default="yolov8n.pt")
    det.add_argument("--epochs", type=int, default=60)
    det.set_defaults(handler=cmd_train_detector)

    fit = sub.add_parser("train-policy", help="fit the imitation policy and export ONNX")
    fit.add_argument("--manifest", required=True)
    fit.add_argument("--validation", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--epochs", type=int, default=200)
    fit.set_defaults(handler=cmd_train_policy)

    ppo = sub.add_parser("train-ppo", help="train masked PPO in the simulator and export ONNX")
    ppo.add_argument("--config", required=True)
    ppo.add_argument("--out", default="runs/policy.onnx")
    ppo.add_argument("--steps", type=int, default=100_000)
    ppo.add_argument("--seed", type=int, default=0)
    ppo.set_defaults(handler=cmd_train_ppo)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "run" and args.enable_input and not args.serial:
        raise SystemExit("--enable-input needs --serial")
    command: Callable[[argparse.Namespace], int] = args.handler
    return command(args)


if __name__ == "__main__":
    raise SystemExit(main())
