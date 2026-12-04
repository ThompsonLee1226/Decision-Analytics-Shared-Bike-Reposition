"""Cross-Entropy Method — a cheap, robust, *working* reference optimiser.

CEM is a natural fit for this problem: the action is a box in ``[0,1]^d``, the
objective is noisy and expensive, and we only need a good parameter vector (not a
dense value function). It also serves as a template: replace ``_update`` with a
gradient step and you have a policy-gradient method.

Usage with the training loop: every ``population_size`` episodes the agent fits a
diagonal Gaussian to its elite samples and shrinks toward the best region.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CEMConfig:
    population_size: int = 24
    elite_frac: float = 0.25
    init_std: float = 0.30
    min_std: float = 0.02
    extra_std: float = 0.0  # additive exploration floor
    mean_init: list[float] | None = None  # e.g. warm-start action


class CEMAgent:
    name = "cem"

    def __init__(self, dim: int, cfg: CEMConfig | None = None, seed: int | None = None) -> None:
        self.dim = int(dim)
        self.cfg = cfg or CEMConfig()
        self.rng = np.random.default_rng(seed)
        self.mean = (
            np.asarray(self.cfg.mean_init, dtype=np.float64)
            if self.cfg.mean_init is not None
            else np.full(self.dim, 0.5)
        )
        self.std = np.full(self.dim, self.cfg.init_std)
        self.generation = 0
        self._buffer: list[tuple[np.ndarray, float]] = []
        self._last_action: np.ndarray | None = None

    # ------------------------------------------------------------------ act
    def act(self, obs: np.ndarray) -> np.ndarray:
        sample = self.mean + self.std * self.rng.standard_normal(self.dim)
        self._last_action = np.clip(sample, 0.0, 1.0)
        return self._last_action

    # --------------------------------------------------------------- observe
    def observe(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any],
    ) -> None:
        self._buffer.append((np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0), float(reward)))
        if len(self._buffer) >= self.cfg.population_size:
            self._update()

    # --------------------------------------------------------------- update
    def _update(self) -> None:
        actions = np.stack([a for a, _ in self._buffer], axis=0)
        rewards = np.array([r for _, r in self._buffer], dtype=np.float64)
        n_elite = max(1, int(round(self.cfg.elite_frac * len(actions))))
        elite_idx = np.argsort(-rewards)[:n_elite]
        elite = actions[elite_idx]

        self.mean = elite.mean(axis=0)
        self.std = np.maximum(elite.std(axis=0) + self.cfg.extra_std, self.cfg.min_std)
        self.generation += 1
        self._buffer = []

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "generation": self.generation,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.std = np.asarray(state["std"], dtype=np.float64)
        self.generation = int(state.get("generation", 0))
