"""Observation encoder, logit layout and ONNX policy for imitation play."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from actions import Deck, Play, candidate_plays
from state import ARENA_COLS, ARENA_ROWS, BattleState

HAND_SLOTS = 4  # shortcut: a hand index outside 0-3 raises IndexError, validate perception if it ever fires
CHANNELS = 3 + HAND_SLOTS  # enemy units, own units, enemy threat, one legal-tile mask per hand slot
GRID_DIM = CHANNELS * ARENA_ROWS * ARENA_COLS
FEATURE_DIM = 1 + HAND_SLOTS + 6  # elixir, one flag per slot, then own and enemy king/left/right health
STATE_DIM = GRID_DIM + FEATURE_DIM
LOGIT_SHAPE = (1 + HAND_SLOTS, ARENA_ROWS, ARENA_COLS)  # channel 0 waits, channels 1-4 are slot 0-3 tile maps
LOGIT_COUNT = (1 + HAND_SLOTS) * ARENA_ROWS * ARENA_COLS
WAIT_INDEX = 0
ONNX_INPUT = "state"  # exported as (1, STATE_DIM) float32
ONNX_OUTPUT = "logits"  # exported as (1, 1 + HAND_SLOTS, ARENA_ROWS, ARENA_COLS) float32
TOWER_HP = 6000.0
ELIXIR_MAX = 10.0
THREAT_ROWS = 16.0


def encode_state(state: BattleState, deck: Deck) -> npt.NDArray[np.float32]:
    """(STATE_DIM,) float32: 7 channels of 32x18 (enemy, own, threat, one legal mask per slot), then 11 features."""
    grid = np.zeros((CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
    for unit in state.units:
        if unit.tile is not None and unit.tile.in_arena():
            grid[0 if unit.side == "enemy" else 1, unit.tile.row, unit.tile.col] = 1.0
    # Enemy pressure by the rows left to our tower: row 0 is the urgent end.
    urgency = np.maximum(0.0, 1.0 - np.arange(ARENA_ROWS, dtype=np.float32) / THREAT_ROWS)[:, None]
    grid[2] = grid[0] * urgency
    for play in candidate_plays(state, deck):
        grid[3 + play.slot, play.tile.row, play.tile.col] = 1.0
    return np.concatenate((np.ravel(grid), _features(state, deck)))


def _features(state: BattleState, deck: Deck) -> npt.NDArray[np.float32]:
    known = deck.by_name()
    slots = [0.0] * HAND_SLOTS
    for slot in state.hand:
        if slot.card in known:
            slots[slot.index] = 1.0
    health = [
        0.0 if hp is None else min(hp / TOWER_HP, 1.0)
        for towers in (state.own_towers, state.enemy_towers)
        for hp in (towers.king, towers.left, towers.right)
    ]
    elixir = 0.0 if state.elixir is None else state.elixir / ELIXIR_MAX
    return np.array([elixir, *slots, *health], dtype=np.float32)


def play_index(play: Play) -> int:
    """Position in the flattened LOGIT_SHAPE output; WAIT_INDEX is the wait logit."""
    return (1 + play.slot) * ARENA_ROWS * ARENA_COLS + play.tile.row * ARENA_COLS + play.tile.col


def legal_mask(state: BattleState, deck: Deck) -> npt.NDArray[np.bool_]:
    """LOGIT_COUNT flags: the wait logit plus every legal play position."""
    mask = np.zeros(LOGIT_COUNT, dtype=np.bool_)
    mask[WAIT_INDEX] = True
    for play in candidate_plays(state, deck):
        mask[play_index(play)] = True
    return mask


def masked_choice(logits: npt.NDArray[np.float32], state: BattleState, deck: Deck) -> Play | None:
    """Best legal play if it outscores waiting, else None."""
    flat = np.ravel(logits)
    best: tuple[float, Play] | None = None
    for play in candidate_plays(state, deck):
        score = float(flat[play_index(play)])
        if best is None or score > best[0]:
            best = (score, play)
    if best is None or best[0] <= float(flat[WAIT_INDEX]):
        return None
    return best[1]


class Session(Protocol):
    """The one onnxruntime method this module calls."""

    def run(
        self, output_names: Sequence[str], input_feed: dict[str, npt.NDArray[np.float32]]
    ) -> Sequence[npt.NDArray[np.float32]]: ...


class OnnxPolicy:
    """Encodes one observation, runs the model and returns the masked play."""

    def __init__(self, session: Session, deck: Deck) -> None:
        self._session = session
        self._deck = deck

    def __call__(self, state: BattleState, deck: Deck | None = None) -> Play | None:
        """Deck defaults to the one given at construction."""
        active = self._deck if deck is None else deck
        outputs = self._session.run([ONNX_OUTPUT], {ONNX_INPUT: encode_state(state, active)[None, :]})
        return masked_choice(outputs[0][0], state, active)
