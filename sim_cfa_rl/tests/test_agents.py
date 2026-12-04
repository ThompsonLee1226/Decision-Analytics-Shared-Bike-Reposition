"""Data-free tests for the reference agents and reward function."""

from types import SimpleNamespace

import numpy as np

from cfa_rl.agents import CEMAgent, RandomAgent
from cfa_rl.agents.cem_agent import CEMConfig
from cfa_rl.reward import RewardConfig, RewardFunction


def test_random_agent_shape_and_range():
    ag = RandomAgent(dim=5, seed=0)
    for _ in range(10):
        a = ag.act(np.zeros(4))
        assert a.shape == (5,)
        assert np.all(a >= 0.0) and np.all(a <= 1.0)


def test_cem_updates_toward_reward():
    cfg = CEMConfig(population_size=20, elite_frac=0.25, init_std=0.30, min_std=0.02)
    ag = CEMAgent(dim=4, cfg=cfg, seed=0)
    # Reward rises with the first action coordinate -> elite should shift right.
    for i in range(20):
        a = np.full(4, i / 19.0)
        ag.observe(None, a, float(a[0]), None, True, {})
    assert ag.generation == 1
    assert ag.mean[0] > 0.7
    assert np.all(ag.std >= cfg.min_std - 1e-12)


def test_cem_state_dict_roundtrip():
    cfg = CEMConfig(population_size=4, elite_frac=0.5)
    ag = CEMAgent(dim=3, cfg=cfg, seed=0)
    for i in range(4):
        ag.observe(None, np.full(3, i / 3.0), float(i), None, True, {})
    snap = ag.state_dict()
    ag2 = CEMAgent(dim=3, cfg=cfg, seed=1)
    ag2.load_state_dict(snap)
    assert np.allclose(ag.mean, ag2.mean)
    assert ag2.generation == ag.generation


def test_reward_default_is_lift():
    res = SimpleNamespace(
        mean_lift=10.0,
        mean_travel_min=100.0,
        mean_wait_min=5.0,
        mean_service_rate=0.8,
        mean_demand=900.0,
    )
    r, terms = RewardFunction()(res)
    assert abs(r - 10.0) < 1e-9
    assert terms["travel_min"] == 100.0


def test_reward_penalties_and_service_rate():
    res = SimpleNamespace(
        mean_lift=10.0,
        mean_travel_min=100.0,
        mean_wait_min=5.0,
        mean_service_rate=0.8,
        mean_demand=900.0,
    )
    r_travel, _ = RewardFunction(RewardConfig(travel_weight=0.1))(res)
    assert abs(r_travel - 0.0) < 1e-9
    r_sr, _ = RewardFunction(RewardConfig(service_rate_weight=1.0))(res)
    assert abs(r_sr - 90.0) < 1e-9
    r_norm, _ = RewardFunction(RewardConfig(normalize=True))(res)
    assert abs(r_norm - 10.0 / 900.0) < 1e-9
