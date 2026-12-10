# torch, gymnasium and sb3-contrib are optional extras, so train() imports them lazily.
# pyright: reportMissingImports=false, reportUntypedBaseClass=false
# pyright: reportUnknownParameterType=false
"""Maskable PPO on SimEnv, exported with the ONNX contract train_policy and the runner share."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from actions import Deck, Play
from learned_policy import (
    LOGIT_COUNT,
    LOGIT_SHAPE,
    ONNX_INPUT,
    ONNX_OUTPUT,
    STATE_DIM,
    WAIT_INDEX,
    encode_state,
    legal_mask,
)
from sim_env import SimConfig, SimEnv
from state import ARENA_COLS, ARENA_ROWS, BattleState, Tile

_TILES_PER_SLOT = ARENA_ROWS * ARENA_COLS


def decode_play(index: int, state: BattleState) -> Play | None:
    """Unflatten a logit index back into a play; the wait channel and an empty slot give None."""
    channel, rest = divmod(index, _TILES_PER_SLOT)  # LOGIT_SHAPE is channel-major, wait first
    row, col = divmod(rest, ARENA_COLS)
    slot = channel - 1 - WAIT_INDEX
    card = state.hand[slot].card if 0 <= slot < len(state.hand) else None
    return None if card is None else Play(slot=slot, tile=Tile(col=col, row=row), card=card)


def train(
    config: SimConfig,
    deck: Deck,
    *,
    steps: int = 100_000,
    seed: int = 0,
    out: Path = Path("runs/policy.onnx"),
) -> Path:
    """Learn on the simulator and write the actor head to ``out``; returns that path."""
    import gymnasium as gym
    import torch
    from gymnasium import spaces
    from sb3_contrib import MaskablePPO

    class SimGym(gym.Env[npt.NDArray[np.float32], np.int64]):
        """Gymnasium view of SimEnv: one action per legal-play logit, the wait logit first."""

        def __init__(self) -> None:
            super().__init__()
            self.sim = SimEnv(config, deck)
            self.seed = seed
            self.episodes = 0
            self.state = self.sim.reset(self.seed)
            self.action_space = spaces.Discrete(LOGIT_COUNT)
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(STATE_DIM,), dtype=np.float32
            )

        def action_masks(self) -> npt.NDArray[np.bool_]:
            return legal_mask(self.state, deck)

        def reset(
            self, *, seed: int | None = None, options: dict[str, float] | None = None
        ) -> tuple[npt.NDArray[np.float32], dict[str, float]]:
            del seed, options  # episodes follow train(seed=...) so a run replays exactly
            self.episodes += 1
            self.state = self.sim.reset(self.seed + self.episodes)
            return encode_state(self.state, deck), {}

        def step(
            self, action: np.int64
        ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, float]]:
            self.state, reward, done, info = self.sim.step(decode_play(int(action), self.state))
            return encode_state(self.state, deck), reward, done, False, info

    env = SimGym()
    model = MaskablePPO(policy="MlpPolicy", env=env, seed=seed, verbose=1)
    model.learn(total_timesteps=steps)

    policy = model.policy

    class Logits(torch.nn.Module):
        """The actor head alone: state in, one logit per play out, shaped like train_policy's graph."""

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            latent = policy.mlp_extractor(policy.extract_features(state))[0]
            return policy.action_net(latent).reshape(-1, *LOGIT_SHAPE)

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Logits(),
        (torch.zeros(1, STATE_DIM),),
        str(out),
        input_names=[ONNX_INPUT],
        output_names=[ONNX_OUTPUT],
        opset_version=17,
        dynamo=False,
    )
    return out
