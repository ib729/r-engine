"""Deterministic numpy simulation of one match, resettable for PPO training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from actions import CardSpec, Deck, Play, is_legal
from state import (
    ARENA_COLS,
    ARENA_ROWS,
    BattleState,
    HandSlot,
    Pixel,
    Side,
    Tile,
    TowerHealth,
    Unit,
)

MAX_ELIXIR = 10.0
HAND_SIZE = 4
REACH = 1.0
TOWER_RANGE = 3.0
# side, key, col, row: row 0 is the own-tower end.
_TOWERS: tuple[tuple[Side, str, int, int], ...] = (
    ("own", "king", 9, 1),
    ("own", "left", 3, 6),
    ("own", "right", 14, 6),
    ("enemy", "king", 9, 30),
    ("enemy", "left", 3, 25),
    ("enemy", "right", 14, 25),
)


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Knobs of the toy match. Damage, hit points and reward are all in tower hp."""

    troop_speed: float = 1.0
    enemy_speed: float = 0.8
    troop_hp: float = 1000.0
    troop_attack: float = 100.0
    tower_hp: int = 1500
    tower_attack: float = 50.0
    elixir_rate: float = 1.0
    start_elixir: float = 5.0
    episode_seconds: float = 60.0
    dt: float = 0.1
    wasted_elixir_penalty: float = 20.0


@dataclass(slots=True)
class _Troop:
    card: str
    side: Side
    x: float
    y: float
    hp: float
    dealt: float = 0.0


@dataclass(slots=True)
class _Tower:
    side: Side
    key: str
    x: float
    y: float
    hp: float


class SimEnv:
    """One match at a time: reset(seed) opens it, step(play) walks it forward."""

    def __init__(self, config: SimConfig, deck: Deck) -> None:
        self.config = config
        self.deck = deck
        self._max_steps = int(round(config.episode_seconds / config.dt))
        self._hand: tuple[CardSpec, ...] = ()
        self._towers: list[_Tower] = []
        self._troops: list[_Troop] = []
        self._steps = 0
        self._elixir = config.start_elixir
        self._dealt = 0.0
        self._taken = 0.0
        self._done = False
        self.reset(0)

    def reset(self, seed: int) -> BattleState:
        # Only the opening hand is random, so a seed replays the same match.
        order = np.random.default_rng(seed).permutation(len(self.deck.cards))
        self._hand = tuple(self.deck.cards[int(index)] for index in order[:HAND_SIZE])
        self._towers = [
            _Tower(side, key, float(col), float(row), float(self.config.tower_hp))
            for side, key, col, row in _TOWERS
        ]
        self._troops = []
        self._steps = 0
        self._elixir = self.config.start_elixir
        self._dealt = 0.0
        self._taken = 0.0
        self._done = False
        return self._observe()

    def step(self, play: Play | None) -> tuple[BattleState, float, bool, dict[str, float]]:
        """Advance one tick. ``play`` is applied first, then the board moves."""
        if self._done:
            raise RuntimeError("episode is over; call reset(seed) before stepping again")
        config = self.config
        self._steps += 1
        self._elixir = min(MAX_ELIXIR, self._elixir + config.elixir_rate * config.dt)
        if play is not None and is_legal(play, self._observe(), self.deck):
            self._play(play)
        for troop in self._troops:
            self._walk(troop)
        reward = self._fight()
        self._done = self._steps >= self._max_steps or self._king_down()
        return self._observe(), reward, self._done, self.score_outcome()

    def score_outcome(self) -> dict[str, float]:
        """Tower hp and damage totals, all in hp so they compare with the reward."""
        enemy_king = next(t for t in self._towers if t.side == "enemy" and t.key == "king")
        return {
            "own_tower_hp": self._side_hp("own"),
            "enemy_tower_hp": self._side_hp("enemy"),
            "damage_dealt": self._dealt,
            "damage_taken": self._taken,
            "won": 1.0 if enemy_king.hp <= 0.0 else 0.0,
        }

    def _play(self, play: Play) -> None:
        self._elixir -= self.deck.by_name()[play.card].cost
        self._spawn("own", play.card, float(play.tile.col), float(play.tile.row))
        # shortcut: the enemy mirrors your card, upgrade when cards get their own stats
        self._spawn(
            "enemy",
            play.card,
            float(ARENA_COLS - 1 - play.tile.col),
            float(ARENA_ROWS - 1 - play.tile.row),
        )

    def _spawn(self, side: Side, card: str, x: float, y: float) -> None:
        self._troops.append(_Troop(card=card, side=side, x=x, y=y, hp=self.config.troop_hp))

    def _walk(self, troop: _Troop) -> None:
        target = self._target(troop)
        dx, dy = target.x - troop.x, target.y - troop.y
        distance = math.hypot(dx, dy)
        if distance <= REACH:
            return
        speed = self.config.troop_speed if troop.side == "own" else self.config.enemy_speed
        stride = min(speed * self.config.dt, distance)
        troop.x += dx / distance * stride
        troop.y += dy / distance * stride

    def _fight(self) -> float:
        """Towers shell the troops in range, troops in reach answer back. Reward is net tower hp."""
        config = self.config
        reward = 0.0
        for tower in self._towers:
            if tower.hp <= 0.0:
                continue
            for troop in self._troops:
                if troop.side != tower.side and _near(troop, tower.x, tower.y, TOWER_RANGE):
                    troop.hp -= config.tower_attack * config.dt
        for troop in self._troops:
            target = self._target(troop)
            if troop.hp <= 0.0 or not _near(troop, target.x, target.y, REACH):
                continue
            damage = min(config.troop_attack * config.dt, max(target.hp, 0.0))
            target.hp -= damage
            troop.dealt += damage
            if troop.side == "own":
                self._dealt += damage
                reward += damage
            else:
                self._taken += damage
                reward -= damage
        survivors: list[_Troop] = []
        for troop in self._troops:
            if troop.hp > 0.0:
                survivors.append(troop)
            elif troop.dealt <= 0.0:
                reward -= config.wasted_elixir_penalty * self.deck.by_name()[troop.card].cost
        self._troops = survivors
        return reward

    def _target(self, troop: _Troop) -> _Tower:
        """Nearest live tower of the troop's lane, the king once the princess is gone."""
        lane = "left" if troop.x < ARENA_COLS / 2 else "right"
        lane_towers = [t for t in self._towers if t.side != troop.side and t.key in (lane, "king")]
        live = [t for t in lane_towers if t.hp > 0.0]
        return min(live or lane_towers, key=lambda t: math.hypot(t.x - troop.x, t.y - troop.y))

    def _king_down(self) -> bool:
        return any(tower.key == "king" and tower.hp <= 0.0 for tower in self._towers)

    def _side_hp(self, side: Side) -> float:
        return float(sum(max(tower.hp, 0.0) for tower in self._towers if tower.side == side))

    def _tower_health(self, side: Side) -> TowerHealth:
        hp = {tower.key: max(int(tower.hp), 0) for tower in self._towers if tower.side == side}
        return TowerHealth(king=hp.get("king"), left=hp.get("left"), right=hp.get("right"))

    def _observe(self) -> BattleState:
        hand = tuple(
            HandSlot(index=index, card=card.name) for index, card in enumerate(self._hand)
        )
        return BattleState(
            timestamp=self._steps * self.config.dt,
            frame_seq=self._steps,
            units=tuple(self._unit(troop) for troop in self._troops),
            hand=hand,
            elixir=self._elixir,
            own_towers=self._tower_health("own"),
            enemy_towers=self._tower_health("enemy"),
            screen="results" if self._done else "playing",
        )

    def _unit(self, troop: _Troop) -> Unit:
        tile = Tile(col=int(round(troop.x)), row=int(round(troop.y)))
        return Unit(
            kind=troop.card,
            side=troop.side,
            pos=Pixel(x=troop.x, y=troop.y),
            tile=tile if tile.in_arena() else None,
            confidence=1.0,
            last_seen=self._steps * self.config.dt,
        )


def _near(troop: _Troop, x: float, y: float, radius: float) -> bool:
    return math.hypot(x - troop.x, y - troop.y) <= radius
