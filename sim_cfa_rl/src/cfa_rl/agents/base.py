"""The Agent contract every RL algorithm implements.

A training episode is a single bandit step (see :class:`cfa_rl.env.CFAEnv`), so
the loop is simply::

    obs = env.reset()
    action = agent.act(obs)
    next_obs, reward, done, info = env.step(action)
    agent.observe(obs, action, reward, next_obs, done, info)

An agent decides *internally* when to update from collected samples — e.g. CEM
updates once its buffer holds ``population_size`` episodes, while a PPO agent
would update every ``rollout_len`` episodes. Implement only these three methods
plus ``state_dict`` / ``load_state_dict`` for checkpointing.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Agent(Protocol):
    name: str

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return an action in ``[0, 1]^d`` given the current observation."""
        ...

    def observe(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any],
    ) -> None:
        """Consume one transition and update internal state / parameters."""
        ...

    def state_dict(self) -> dict[str, Any]:
        """Serialisable snapshot for checkpointing."""
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore from :meth:`state_dict`."""
        ...
