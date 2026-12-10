"""Tests for the imitation policy encoder, masked selection and ONNX wrapper."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from actions import CardSpec, Deck, Play, candidate_plays
from learned_policy import (
    CHANNELS,
    FEATURE_DIM,
    GRID_DIM,
    HAND_SLOTS,
    LOGIT_COUNT,
    LOGIT_SHAPE,
    ONNX_INPUT,
    ONNX_OUTPUT,
    STATE_DIM,
    THREAT_ROWS,
    TOWER_HP,
    OnnxPolicy,
    encode_state,
    legal_mask,
    masked_choice,
    play_index,
)
from state import ARENA_COLS, ARENA_ROWS, BattleState, HandSlot, Pixel, Tile, TowerHealth, Unit
from train_policy import examples, fit, load_manifest

ROOT = Path(__file__).resolve().parents[1]
DECK = Deck(
    cards=(
        CardSpec(name="knight", cost=3),
        CardSpec(name="arrows", cost=3, min_row=4, max_row=27, placement="anywhere"),
    )
)


def make_state(
    elixir: float | None = 5.0, hand: tuple[str | None, ...] = ("knight", "arrows", "knight", None)
) -> BattleState:
    return BattleState(
        timestamp=0.0,
        frame_seq=1,
        units=(),
        hand=tuple(HandSlot(index=index, card=card) for index, card in enumerate(hand)),
        elixir=elixir,
        own_towers=TowerHealth(king=4000, left=2000, right=2000),
        enemy_towers=TowerHealth(king=5000, left=3000),
    )


def grid_of(vector: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return vector[:GRID_DIM].reshape(CHANNELS, ARENA_ROWS, ARENA_COLS)


def logits_with(*entries: tuple[int, int, int, float]) -> npt.NDArray[np.float32]:
    logits = np.zeros(LOGIT_SHAPE, dtype=np.float32)
    for channel, row, col, value in entries:
        logits[channel, row, col] = value
    return logits


def unit(side: str, col: int, row: int) -> Unit:
    return Unit(
        kind="knight",
        side="enemy" if side == "enemy" else "own",
        pos=Pixel(x=0.0, y=0.0),
        tile=Tile(col=col, row=row),
        confidence=1.0,
        last_seen=0.0,
    )


class FakeSession:
    """Session-like stand-in returning fixed logits and keeping the feeds it was given."""

    def __init__(self, logits: npt.NDArray[np.float32]) -> None:
        self.logits = logits
        self.feeds: list[dict[str, npt.NDArray[np.float32]]] = []

    def run(
        self, output_names: Sequence[str], input_feed: dict[str, npt.NDArray[np.float32]]
    ) -> list[npt.NDArray[np.float32]]:
        self.feeds.append(input_feed)
        return [self.logits]


def test_encode_state_shape_dtype_and_determinism() -> None:
    vector = encode_state(make_state(), DECK)
    assert vector.shape == (STATE_DIM,)
    assert vector.dtype == np.float32
    assert STATE_DIM == GRID_DIM + FEATURE_DIM == CHANNELS * ARENA_ROWS * ARENA_COLS + 1 + HAND_SLOTS + 6
    assert LOGIT_COUNT == (1 + HAND_SLOTS) * ARENA_ROWS * ARENA_COLS
    assert np.array_equal(vector, encode_state(make_state(), DECK))


def test_encode_state_marks_units_threat_and_legal_tiles() -> None:
    state = replace(make_state(), units=(unit("enemy", 4, 3), unit("own", 7, 25)))
    grid = grid_of(encode_state(state, DECK))
    assert grid[0, 3, 4] == 1.0 and grid[2, 3, 4] == pytest.approx(1.0 - 3 / THREAT_ROWS)
    assert grid[1, 25, 7] == 1.0 and grid[2, 25, 7] == 0.0
    assert grid[3].all()
    assert grid[4, 4:28].all() and not grid[4, :4].any() and not grid[4, 28:].any()
    assert grid[5].all() and not grid[6].any()


def test_encode_state_features_are_elixir_slots_and_tower_health() -> None:
    features = encode_state(make_state(), DECK)[GRID_DIM:]
    assert features.tolist() == pytest.approx(
        [0.5, 1.0, 1.0, 1.0, 0.0, 4000 / TOWER_HP, 2000 / TOWER_HP, 2000 / TOWER_HP, 5000 / TOWER_HP, 3000 / TOWER_HP, 0.0]
    )


def test_unaffordable_cards_have_no_legal_tiles() -> None:
    grid = grid_of(encode_state(make_state(elixir=2.0), DECK))
    assert not grid[3:].any()


def test_legal_mask_flags_the_wait_logit_and_every_candidate() -> None:
    state = make_state()
    mask = legal_mask(state, DECK)
    assert mask.dtype == np.bool_ and mask[0]
    assert mask.sum() == 1 + len(candidate_plays(state, DECK))
    assert not mask[play_index(Play(slot=1, tile=Tile(col=5, row=2), card="arrows"))]


def test_masked_choice_returns_the_best_legal_play() -> None:
    logits = logits_with((1, 10, 5, 2.0), (2, 12, 6, 1.0))
    assert masked_choice(logits, make_state(), DECK) == Play(slot=0, tile=Tile(col=5, row=10), card="knight")


def test_masked_choice_skips_an_illegal_top_tile() -> None:
    logits = logits_with((2, 2, 5, 5.0), (1, 20, 5, 1.0))
    assert masked_choice(logits, make_state(), DECK) == Play(slot=0, tile=Tile(col=5, row=20), card="knight")


def test_masked_choice_prefers_waiting_when_it_scores_at_least_as_high() -> None:
    logits = logits_with((0, 0, 0, 1.0), (1, 20, 5, 1.0))
    assert masked_choice(logits, make_state(), DECK) is None


def test_masked_choice_returns_none_without_legal_plays() -> None:
    logits = logits_with((1, 20, 5, 5.0))
    assert masked_choice(logits, make_state(elixir=0.0), DECK) is None
    assert masked_choice(logits, replace(make_state(), screen="results"), DECK) is None


def test_onnx_policy_feeds_the_encoded_state() -> None:
    session = FakeSession(np.stack([logits_with((1, 20, 5, 3.0))]))
    state = make_state()
    assert OnnxPolicy(session, DECK)(state) == Play(slot=0, tile=Tile(col=5, row=20), card="knight")
    assert session.feeds[0][ONNX_INPUT].shape == (1, STATE_DIM)
    assert np.array_equal(session.feeds[0][ONNX_INPUT][0], encode_state(state, DECK))


def test_onnx_policy_ignores_an_illegal_top_tile() -> None:
    logits = np.stack([logits_with((2, 2, 5, 9.0), (3, 8, 11, 1.0))])
    assert OnnxPolicy(FakeSession(logits), DECK)(make_state(), DECK) == Play(
        slot=2, tile=Tile(col=11, row=8), card="knight"
    )


def test_onnx_policy_returns_none_when_waiting_scores_highest() -> None:
    session = FakeSession(np.stack([logits_with((0, 0, 0, 9.0), (1, 20, 5, 1.0))]))
    assert OnnxPolicy(session, DECK)(make_state(), DECK) is None


def test_examples_drop_illegal_demonstrations_and_keep_the_mask() -> None:
    state = make_state()
    legal = Play(slot=0, tile=Tile(col=5, row=12), card="knight")
    illegal = Play(slot=1, tile=Tile(col=5, row=2), card="arrows")
    xs, masks, targets = examples(((state, legal), (state, illegal)), DECK)
    assert xs.shape == (1, STATE_DIM) and masks.shape == (1, LOGIT_COUNT)
    assert np.array_equal(xs[0], encode_state(state, DECK))
    assert targets.tolist() == [play_index(legal)] and masks[0, play_index(legal)]
    assert not masks[0, play_index(illegal)]
    with pytest.raises(ValueError):
        examples(((state, illegal),), DECK)


def test_manifest_parses_deck_states_and_plays(tmp_path: Path) -> None:
    manifest = {
        "deck": [{"name": "knight", "cost": 3}, {"name": "arrows", "cost": 3, "min_row": 4, "max_row": 27}],
        "demos": [
            {
                "hand": ["knight", None, None, None],
                "elixir": 6.0,
                "units": [{"side": "enemy", "col": 4, "row": 9}],
                "towers": {"own": [4000, None, 2000]},
                "play": [0, 5, 12],
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    deck, demos = load_manifest(path)
    assert [card.name for card in deck.cards] == ["knight", "arrows"]
    assert (deck.cards[0].min_row, deck.cards[1].max_row) == (0, 27)
    state, play = demos[0]
    assert play == Play(slot=0, tile=Tile(col=5, row=12), card="knight")
    assert state.elixir == 6.0 and state.hand[0] == HandSlot(index=0, card="knight")
    assert state.own_towers == TowerHealth(king=4000, left=0, right=2000)
    assert state.enemy_towers == TowerHealth()
    assert state.units[0].tile == Tile(col=4, row=9) and state.units[0].side == "enemy"


def test_live_modules_never_import_torch_at_module_scope() -> None:
    code = "import sys, learned_policy, train_policy; assert 'torch' not in sys.modules, 'torch at import time'"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_exported_onnx_matches_masked_choice(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    demos = [
        {"hand": ["knight", None, None, None], "elixir": 6.0, "play": [0, 5, 12]},
        {
            "hand": ["knight", None, None, None],
            "elixir": 3.0,
            "units": [{"side": "enemy", "col": 4, "row": 9}],
            "play": [0, 2, 3],
        },
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"deck": [{"name": "knight", "cost": 3}], "demos": demos}), encoding="utf-8")
    out = tmp_path / "policy.onnx"
    assert 0.0 <= fit(manifest, manifest, out, epochs=5) <= 1.0
    assert out.stat().st_size > 0
    session = ort.InferenceSession(str(out))
    state = make_state()
    logits = np.asarray(session.run([ONNX_OUTPUT], {ONNX_INPUT: encode_state(state, DECK)[None, :]})[0])
    assert logits.shape == (1, *LOGIT_SHAPE)
    assert OnnxPolicy(session, DECK)(state, DECK) == masked_choice(logits[0], state, DECK)
