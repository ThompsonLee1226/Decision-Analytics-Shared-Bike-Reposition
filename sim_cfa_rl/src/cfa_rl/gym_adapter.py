"""Optional Gymnasium adapter for the CFA parameter bandit.

Only needed if you want to train with a library that speaks the Gym API
(Stable-Baselines3, CleanRL, ...). Requires ``pip install gymnasium`` (and, for
SB3, ``pip install stable-baselines3``). Everything else in ``cfa_rl`` works
without these dependencies.

The wrapped problem is a **1-step** MDP: the policy maps an observation to a
parameter action, and ``step`` returns the simulated reward with
``terminated=True``. If you want a multi-step / day-by-day version, look at the
"contextual bandit" notes in ``RL_GUIDE.md`` and set ``episodes_per_batch`` /
resample options accordingly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_cfa.config import load_config

from .config import load_rl_config
from .env import CFAEnv, EnvConfig
from .evaluator import SimulationEvaluator
from .param_space import ParamSpace
from .reward import RewardConfig, RewardFunction

try:  # optional dependency
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except Exception:  # pragma: no cover - optional path
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    _HAS_GYM = False


def build_env_from_config(rl_config_path: str | Path) -> tuple[CFAEnv, SimulationEvaluator]:
    """Construct a :class:`CFAEnv` (+ its evaluator) from an RL YAML config."""
    cfg = load_rl_config(rl_config_path)
    sim = cfg["sim"]
    tau_n = cfg["param_space"].get("tau_n") or load_config(sim["config"]).operations.tau_n
    param_space = ParamSpace(
        track=cfg["param_space"]["track"],
        tau_n=tau_n,
        gp_weight_mode=cfg["param_space"]["gp_weight_mode"],
        hub_weight=cfg["param_space"]["hub_weight"],
        hub_gp=cfg["param_space"]["hub_gp"],
    )
    evaluator = SimulationEvaluator(
        config_path=sim["config"],
        oof_csv=sim.get("oof_csv"),
        use_oof=bool(sim.get("use_oof", True)),
        mode=sim.get("mode", "poisson_mc"),
        workers=int(sim.get("workers", 1)),
        folds={k: tuple(v) for k, v in cfg["folds"].items()},
    )
    tcfg = cfg["training"]
    env = CFAEnv(
        evaluator=evaluator,
        param_space=param_space,
        reward_fn=RewardFunction(RewardConfig.from_mapping(cfg.get("reward"))),
        config=EnvConfig(
            train_fold=tcfg.get("train_fold", "fold2"),
            resample_each_episode=bool(tcfg.get("resample_each_episode", True)),
            episodes_per_batch=int(tcfg.get("episodes_per_batch", 1)),
            train_reps=list(tcfg.get("train_reps", [0, 1, 2, 3, 4])),
            seed=int(tcfg.get("seed", 0)),
        ),
    )
    return env, evaluator


if _HAS_GYM:

    class GymCFAEnv(gym.Env):  # type: ignore[misc]
        """Gymnasium view of :class:`CFAEnv` (1-step episode)."""

        metadata = {"render_modes": []}

        def __init__(self, cfa_env: CFAEnv) -> None:
            super().__init__()
            self.env = cfa_env
            self.action_space = spaces.Box(
                low=0.0, high=1.0, shape=(cfa_env.action_dim,), dtype=np.float32
            )
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(cfa_env.observation_dim,),
                dtype=np.float32,
            )
            self._obs: np.ndarray | None = None

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            self._obs = self.env.reset(seed=seed)
            return self._obs, {}

        def step(self, action: Any):
            obs, reward, _done, info = self.env.step(np.asarray(action, dtype=np.float64))
            # A parameter search episode is always one step.
            return obs, float(reward), True, False, info

        def render(self) -> None:
            return None

    make_env = GymCFAEnv  # convenience alias

else:  # pragma: no cover - only when gymnasium missing
    GymCFAEnv = None  # type: ignore[assignment,misc]

    def make_env(cfa_env: CFAEnv) -> None:  # type: ignore[misc]
        raise ImportError(
            "gymnasium is not installed. Run `pip install gymnasium` (and "
            "`pip install stable-baselines3` for PPO). Or use the dependency-free "
            "training loop in cfa_rl.train with a custom Agent."
        )


__all__ = ["GymCFAEnv", "make_env", "build_env_from_config", "_HAS_GYM"]
