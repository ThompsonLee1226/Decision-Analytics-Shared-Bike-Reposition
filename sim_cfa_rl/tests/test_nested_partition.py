"""Data-free tests for the Nested Partition agent (Shi & Olafsson, 2000)."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cfa_rl.agents import NestedPartitionAgent
from cfa_rl.agents.nested_partition_agent import NestedPartitionConfig
from cfa_rl.config import load_rl_config

_NP_7D_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rl_np_7d_deep_init07.yaml"


def _run_episodes(agent, reward_fn, n_episodes):
    for _ in range(n_episodes):
        action = agent.act(np.zeros(4))
        reward = float(reward_fn(action))
        agent.observe(np.zeros(4), action, reward, np.zeros(4), True, {})


def test_batch_structure_and_action_range():
    cfg = NestedPartitionConfig(n_promising=4, n_complementary=3, n_subregions=2)
    ag = NestedPartitionAgent(dim=3, cfg=cfg, seed=0)
    for i in range(4):
        a = ag.act(np.zeros(4))
        assert a.shape == (3,)
        assert np.all(a >= 0.0) and np.all(a <= 1.0)
        # First iteration runs at the root: no complementary region exists yet
        assert len(ag._batch) == 4
        assert all(s.source == "promising" for s in ag._batch)
        ag.observe(None, a, float(i), None, True, {})
    assert ag.generation == 1
    assert ag.depth == 1  # best promising sample promoted a subregion

    ag.act(np.zeros(4))
    assert len(ag._batch) == 7
    sources = [s.source for s in ag._batch]
    assert sources.count("promising") == 4
    assert sources.count("complementary") == 3


@pytest.mark.parametrize("n_subregions,per_child", [(2, 4), (4, 2)])
def test_promising_samples_cover_every_child_each_batch(n_subregions, per_child):
    cfg = NestedPartitionConfig(n_promising=8, n_subregions=n_subregions)
    ag = NestedPartitionAgent(dim=7, cfg=cfg, seed=0)
    obs = np.zeros(4)
    for _ in range(256):
        counts = [0] * n_subregions
        ag._begin_iteration()
        for sample in ag._batch:
            action = ag.act(obs)
            if sample.source == "promising":
                child = ag._subregion_of(action)
                assert child == sample.subregion
                counts[child] += 1
            ag.observe(obs, action, float(sample.source == "promising"), obs, True, {})
        assert counts == [per_child] * n_subregions


def test_act_twice_without_observe_raises():
    ag = NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(n_promising=2), seed=0)
    ag.act(np.zeros(4))
    ag.act(np.zeros(4))
    with pytest.raises(RuntimeError, match="observe"):
        ag.act(np.zeros(4))


def test_backtracks_when_complementary_sample_wins():
    cfg = NestedPartitionConfig(n_promising=3, n_complementary=2, n_subregions=2)
    ag = NestedPartitionAgent(dim=2, cfg=cfg, seed=0)
    for i in range(3):
        a = ag.act(np.zeros(4))
        ag.observe(None, a, float(i), None, True, {})
    assert ag.depth == 1 and ag.n_backtracks == 0

    # Iteration 2: force the best reward onto a complementary sample
    actions = [ag.act(np.zeros(4)) for _ in range(5)]
    batch = list(ag._batch)
    assert len(batch) == 5
    for a, sample in zip(actions, batch):
        reward = 10.0 if sample.source == "complementary" else 0.0
        ag.observe(None, a, reward, None, True, {})
    assert ag.generation == 2
    assert ag.n_backtracks == 1
    assert ag.depth == 0
    assert np.allclose(ag.region_low, 0.0) and np.allclose(ag.region_high, 1.0)
    best_complementary = next(s.action for s in batch if s.source == "complementary")
    assert np.allclose(ag.best_action, best_complementary)


def test_converges_to_noisy_optimum():
    target = np.array([0.8, 0.2, 0.5, 0.9])
    noise_rng = np.random.default_rng(123)

    def f(a):
        return -float(np.sum((a - target) ** 2)) + 0.02 * float(noise_rng.standard_normal())

    cfg = NestedPartitionConfig(
        n_promising=8, n_complementary=7, n_subregions=2, split_rule="longest", max_depth=12
    )
    ag = NestedPartitionAgent(dim=4, cfg=cfg, seed=0)
    _run_episodes(ag, f, 600)
    assert ag.generation >= 40  # ~15 episodes per iteration (8 at the root)
    assert ag.n_restarts >= 1  # 40 levels with max_depth=12 must have restarted
    assert np.linalg.norm(ag.best_action - target) < 0.25
    assert ag.best_reward > -0.05


@pytest.mark.parametrize("split_rule", ["longest", "random", "cycle"])
@pytest.mark.parametrize("n_subregions", [2, 4])
def test_split_rules_and_subregion_counts(split_rule, n_subregions):
    cfg = NestedPartitionConfig(
        n_promising=5, n_complementary=4, n_subregions=n_subregions, split_rule=split_rule
    )
    ag = NestedPartitionAgent(dim=3, cfg=cfg, seed=0)
    _run_episodes(ag, lambda a: -float(np.sum((a - 0.3) ** 2)), 9 * 7)
    assert ag.generation >= 6
    assert ag.best_action is not None
    assert ag.best_action.shape == (3,)


def test_checkpoint_includes_improvement_in_unfinished_batch():
    ag = NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(n_promising=2), seed=0)
    _run_episodes(ag, lambda a: 1.0, 2)
    action = ag.act(np.zeros(4))
    ag.observe(None, action, 2.0, None, True, {})
    snap = ag.state_dict()
    assert snap["generation"] == 1
    assert snap["best_reward"] == 2.0
    assert snap["best_action"] == action.tolist()


def test_state_dict_json_roundtrip_and_deterministic_continuation():
    cfg = NestedPartitionConfig(n_promising=4, n_complementary=3, n_subregions=2)
    ag = NestedPartitionAgent(dim=2, cfg=cfg, seed=0)
    _run_episodes(ag, lambda a: -float(np.sum((a - 0.3) ** 2)), 9)  # stop mid-batch
    snap = json.loads(json.dumps(ag.state_dict()))

    ag2 = NestedPartitionAgent(dim=2, cfg=cfg, seed=99)
    ag2.load_state_dict(snap)
    rewards = np.random.default_rng(7).standard_normal(40)
    for r in rewards:
        a1 = ag.act(np.zeros(4))
        a2 = ag2.act(np.zeros(4))
        assert np.allclose(a1, a2)
        ag.observe(None, a1, float(r), None, True, {})
        ag2.observe(None, a2, float(r), None, True, {})
    assert ag.generation == ag2.generation
    assert ag.depth == ag2.depth
    assert ag.n_backtracks == ag2.n_backtracks
    assert np.allclose(ag.best_action, ag2.best_action)
    assert ag.best_reward == pytest.approx(ag2.best_reward)


def test_config_validation():
    with pytest.raises(ValueError, match="n_promising"):
        NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(n_promising=3, n_subregions=4))
    with pytest.raises(ValueError, match="power of two"):
        NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(n_subregions=3))
    with pytest.raises(ValueError, match="n_subregions"):
        NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(n_subregions=8))
    with pytest.raises(ValueError, match="split_rule"):
        NestedPartitionAgent(dim=2, cfg=NestedPartitionConfig(split_rule="bogus"))


def test_build_agent_registers_nested_partition():
    from cfa_rl.train import build_agent

    ag = build_agent(
        "nested_partition",
        dim=8,
        cfg={"nested_partition": {"n_promising": 6, "split_rule": "random"}},
        warm_start=None,
    )
    assert isinstance(ag, NestedPartitionAgent)
    assert ag.name == "nested_partition"
    assert ag.dim == 8
    assert ag.cfg.n_promising == 6
    assert ag.cfg.split_rule == "random"


def test_nested_partition_yaml_config_loads():
    path = Path(__file__).resolve().parents[1] / "configs" / "rl_nested_partition.yaml"
    cfg = load_rl_config(path)
    assert cfg["agent"]["name"] == "nested_partition"
    assert cfg["agent"]["nested_partition"]["n_promising"] == 8
    assert cfg["evaluation"]["tag"] == "rl_np"
    # CEM defaults stay intact for the existing CEM pipeline
    assert load_rl_config(
        Path(__file__).resolve().parents[1] / "configs" / "rl_default.yaml"
    )["agent"]["name"] == "cem"


def test_np_7d_deep_init07_config():
    cfg = load_rl_config(_NP_7D_CONFIG)
    assert cfg["param_space"]["track"] == "standard_7d"
    assert cfg["agent"]["name"] == "nested_partition"
    assert cfg["training"]["total_episodes"] == 1920
    assert cfg["evaluation"]["tag"] == _NP_7D_CONFIG.stem


@pytest.mark.parametrize("agent_seed,expected_seed", [(0, 0), (None, 17)])
def test_training_agent_seed_precedence(monkeypatch, tmp_path, agent_seed, expected_seed):
    from cfa_rl import train

    cfg = load_rl_config(_NP_7D_CONFIG)
    cfg["training"]["seed"] = 17
    cfg["agent"]["nested_partition"]["seed"] = agent_seed
    cfg["evaluation"]["out_dir"] = str(tmp_path)
    monkeypatch.setattr(train, "load_rl_config", lambda path: cfg)
    monkeypatch.setattr(train, "SimulationEvaluator", Mock())
    env = Mock()
    env.step.side_effect = StopIteration  # Capture the first action without simulating.
    monkeypatch.setattr(train, "CFAEnv", Mock(return_value=env))
    with pytest.raises(StopIteration):
        train.train(_NP_7D_CONFIG, total_episodes=1)
    expected = NestedPartitionAgent(dim=7, seed=expected_seed).act(np.zeros(4))
    np.testing.assert_array_equal(env.step.call_args.args[0], expected)
