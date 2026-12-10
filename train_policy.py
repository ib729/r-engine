"""Offline imitation training for the ONNX policy network."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from actions import CardSpec, Deck, Play
from learned_policy import (
    CHANNELS,
    FEATURE_DIM,
    GRID_DIM,
    HAND_SLOTS,
    LOGIT_COUNT,
    ONNX_INPUT,
    ONNX_OUTPUT,
    encode_state,
    legal_mask,
    play_index,
)
from state import ARENA_COLS, ARENA_ROWS, BattleState, HandSlot, Pixel, Side, Tile, TowerHealth, Unit

Demo = tuple[BattleState, Play]

# Manifest: {"deck": [{"name": "knight", "cost": 3, "min_row": 0, "max_row": 31}], "demos": [demo, ...]}.
# Demo: {"hand": [card or null, ...], "elixir": 5.0, "units": [{"side", "col", "row"}],
#        "towers": {"own": [king, left, right], "enemy": [king, left, right]}, "play": [slot, col, row]}.


def load_manifest(path: str | Path) -> tuple[Deck, tuple[Demo, ...]]:
    """Parse a manifest file into its deck and its demonstrations."""
    data = _object(json.loads(Path(path).read_text(encoding="utf-8")))
    deck = Deck(cards=tuple(_card(card) for card in _list(data["deck"])))
    return deck, tuple(_demo(demo) for demo in _list(data["demos"]))


def fit(manifest: str | Path, validation: str | Path, out: str | Path, epochs: int = 200) -> float:
    """Train on json demonstrations, export ONNX to ``out`` and return validation accuracy.

    The exported graph takes "state" (1, STATE_DIM) float32 and returns "logits"
    (1, 1 + HAND_SLOTS, ARENA_ROWS, ARENA_COLS) float32, the layout ``encode_state`` defines.
    """
    deck, demos = load_manifest(manifest)
    _, validation_demos = load_manifest(validation)
    xs, masks, target = examples(demos, deck)
    vx, vmasks, vtarget = examples(validation_demos, deck)
    # torch is a training extra missing from the dev venv, so its types are unpublished here:
    # tensor parameters are annotated as ndarray, the shapes are the real contract.
    torch = importlib.import_module("torch")

    class Net(torch.nn.Module):
        """Two convs over the arena grid, a linear wait head, one tile map per hand slot."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = torch.nn.Conv2d(CHANNELS, 16, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(16, HAND_SLOTS, 3, padding=1)
            self.wait = torch.nn.Linear(FEATURE_DIM, 1)

        def forward(self, state: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
            grid = state[:, :GRID_DIM].reshape(-1, CHANNELS, ARENA_ROWS, ARENA_COLS)
            tiles = self.conv2(torch.relu(self.conv1(grid)))
            wait = self.wait(state[:, GRID_DIM:]).unsqueeze(-1).unsqueeze(-1)
            return torch.cat((wait.expand(-1, 1, ARENA_ROWS, ARENA_COLS), tiles), dim=1)

    net = Net()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3)
    keep = torch.from_numpy(masks)
    for _ in range(epochs):
        for start in range(0, len(xs), 64):
            logits = net(torch.from_numpy(xs[start : start + 64])).reshape(-1, LOGIT_COUNT)
            loss = torch.nn.functional.cross_entropy(
                logits.masked_fill(~keep[start : start + 64], float("-inf")),
                torch.from_numpy(target[start : start + 64]),
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        logits = net(torch.from_numpy(vx)).reshape(-1, LOGIT_COUNT)
        logits = logits.masked_fill(~torch.from_numpy(vmasks), float("-inf"))
    accuracy = float((logits.argmax(dim=1).numpy() == vtarget).mean())
    torch.onnx.export(
        net,
        (torch.from_numpy(xs[:1]),),
        str(out),
        input_names=[ONNX_INPUT],
        output_names=[ONNX_OUTPUT],
        opset_version=17,
        dynamo=False,
    )
    return accuracy


def examples(
    demos: tuple[Demo, ...], deck: Deck
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Stacked states, legality masks and target positions; demonstrations of illegal taps are dropped."""
    xs: list[npt.NDArray[np.float32]] = []
    masks: list[npt.NDArray[np.bool_]] = []
    targets: list[int] = []
    for state, play in demos:
        mask = legal_mask(state, deck)
        target = play_index(play)
        if not mask[target]:
            continue
        xs.append(encode_state(state, deck))
        masks.append(mask)
        targets.append(target)
    if not xs:
        raise ValueError("no demonstration has a legal play")
    return np.stack(xs), np.stack(masks), np.array(targets, dtype=np.int64)


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, got {value!r}")
    return {str(key): item for key, item in value.items()}


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"expected a JSON list, got {value!r}")
    return list(value)


def _number(value: object) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)


def _maybe_number(value: object) -> float | None:
    return None if value is None else _number(value)


def _int_or(value: object, default: int) -> int:
    return default if value is None else int(_number(value))


def _card(value: object) -> CardSpec:
    item = _object(value)
    return CardSpec(
        name=str(item["name"]),
        cost=int(_number(item["cost"])),
        min_row=_int_or(item.get("min_row"), 0),
        max_row=_int_or(item.get("max_row"), ARENA_ROWS - 1),
    )


def _unit(value: object) -> Unit:
    item = _object(value)
    side: Side = "enemy" if item.get("side") == "enemy" else "own"
    tile = Tile(col=int(_number(item["col"])), row=int(_number(item["row"])))
    return Unit(kind="unit", side=side, pos=Pixel(x=0.0, y=0.0), tile=tile, confidence=1.0, last_seen=0.0)


def _health(value: object) -> TowerHealth:
    if value is None:
        return TowerHealth()
    king, left, right = (_int_or(hp, 0) for hp in _list(value))
    return TowerHealth(king=king, left=left, right=right)


def _demo(value: object) -> Demo:
    item = _object(value)
    hand = tuple(
        HandSlot(index=index, card=None if card is None else str(card))
        for index, card in enumerate(_list(item["hand"]))
    )
    play = _list(item["play"])
    slot, col, row = (int(_number(part)) for part in play)
    card = hand[slot].card
    if card is None:
        raise ValueError(f"demonstration taps empty hand slot {slot}")
    towers = _object(item.get("towers", {}))
    state = BattleState(
        timestamp=0.0,
        frame_seq=0,
        units=tuple(_unit(unit) for unit in _list(item.get("units", []))),
        hand=hand,
        elixir=_maybe_number(item.get("elixir")),
        own_towers=_health(towers.get("own")),
        enemy_towers=_health(towers.get("enemy")),
    )
    return state, Play(slot=slot, tile=Tile(col=col, row=row), card=card)
