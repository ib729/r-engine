from __future__ import annotations

import pytest

from actions import CardSpec, Deck, Play, candidate_plays
from learned_policy import WAIT_INDEX, play_index
from sim_env import MAX_ELIXIR, SimConfig, SimEnv
from state import BattleState, Tile, TowerHealth

DECK = Deck(
    cards=(
        CardSpec(name="knight", cost=3),
        CardSpec(name="archer", cost=3),
        CardSpec(name="giant", cost=5),
        CardSpec(name="musketeer", cost=4),
        CardSpec(name="goblin", cost=2),
        CardSpec(name="skeleton", cost=1),
    )
)


def first_play(state: BattleState, row: int = 12, col: int = 4) -> Play:
    """Top-of-hand card at a fixed tile; every card in DECK is affordable from the opening elixir."""
    slot = state.hand[0]
    assert slot.card is not None
    return Play(slot=slot.index, tile=Tile(col=col, row=row), card=slot.card)


def side_hp(towers: TowerHealth) -> int:
    return sum(hp for hp in (towers.king, towers.left, towers.right) if hp is not None)


def test_seeded_reset_is_reproducible() -> None:
    env = SimEnv(SimConfig(), DECK)
    assert env.reset(seed=7) == env.reset(seed=7)
    assert env.reset(seed=7) == SimEnv(SimConfig(), DECK).reset(seed=7)


def test_a_play_costs_its_cost_and_elixir_never_goes_negative() -> None:
    config = SimConfig()
    env = SimEnv(config, DECK)
    start = env.reset(seed=1)
    assert start.elixir is not None
    play = first_play(start)
    after, _, _, _ = env.step(play)
    expected = start.elixir + config.elixir_rate * config.dt - DECK.by_name()[play.card].cost
    assert after.elixir == pytest.approx(expected)
    assert after.elixir is not None and after.elixir >= 0.0


def test_an_unaffordable_play_is_refused() -> None:
    config = SimConfig()
    env = SimEnv(config, Deck(cards=(CardSpec(name="golem", cost=8),)))
    env.reset(seed=1)
    state, reward, _, _ = env.step(Play(slot=0, tile=Tile(col=4, row=12), card="golem"))
    assert state.units == ()
    assert state.elixir == pytest.approx(config.start_elixir + config.elixir_rate * config.dt)
    assert reward == 0.0


def test_elixir_stops_at_the_cap() -> None:
    env = SimEnv(SimConfig(), DECK)
    state = env.reset(seed=6)
    for _ in range(100):
        state, _, _, _ = env.step(None)
    assert state.elixir == MAX_ELIXIR


def test_a_troop_advance_damages_an_enemy_tower() -> None:
    env = SimEnv(SimConfig(), DECK)
    state = env.reset(seed=2)
    before = side_hp(state.enemy_towers)
    state, _, done, _ = env.step(first_play(state, row=14, col=4))
    while not done and side_hp(state.enemy_towers) == before:
        state, _, done, _ = env.step(None)
    assert side_hp(state.enemy_towers) < before
    assert env.score_outcome()["damage_dealt"] > 0.0


def test_a_troop_killed_before_it_hits_costs_reward() -> None:
    config = SimConfig(troop_hp=1.0, tower_attack=5000.0)
    env = SimEnv(config, DECK)
    play = first_play(env.reset(seed=5), row=20, col=3)
    _, reward, done, _ = env.step(play)
    while not done and reward >= 0.0:
        _, reward, done, _ = env.step(None)
    assert reward == pytest.approx(-config.wasted_elixir_penalty * DECK.by_name()[play.card].cost)


def test_the_episode_ends_when_the_clock_runs_out() -> None:
    env = SimEnv(SimConfig(episode_seconds=2.0, dt=0.1), DECK)
    env.reset(seed=3)
    steps = 0
    while True:
        state, _, done, info = env.step(None)
        steps += 1
        if done:
            break
    assert steps == 20
    assert state.screen == "results"
    assert info["won"] == 0.0
    with pytest.raises(RuntimeError):
        env.step(None)


def test_two_identical_action_sequences_agree_exactly() -> None:
    def run() -> tuple[BattleState, list[float]]:
        env = SimEnv(SimConfig(), DECK)
        state = env.reset(seed=11)
        rewards: list[float] = []
        actions: list[Play | None] = [first_play(state, row=14, col=4)] + [None] * 60
        for action in actions:
            state, reward, _, _ = env.step(action)
            rewards.append(reward)
        return state, rewards

    assert run() == run()


def test_train_ppo_imports_without_torch() -> None:
    from train_ppo import decode_play, train

    assert callable(train) and callable(decode_play)


def test_an_action_index_round_trips_through_play_index() -> None:
    from train_ppo import decode_play

    state = SimEnv(SimConfig(), DECK).reset(seed=8)
    plays = candidate_plays(state, DECK)
    assert plays
    assert all(decode_play(play_index(play), state) == play for play in plays)
    assert decode_play(WAIT_INDEX, state) is None
