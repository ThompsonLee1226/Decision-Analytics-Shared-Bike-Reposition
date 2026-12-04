"""Uniform random search baseline — a sanity check for the whole pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np


class RandomAgent:
    name = "random"

    def __init__(self, dim: int, seed: int | None = None) -> None:
        self.dim = int(dim)
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.random(self.dim)

    def observe(self, *args: Any, **kwargs: Any) -> None:  # no learning
        return None

    def state_dict(self) -> dict[str, Any]:
        return {"dim": self.dim}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.dim = int(state.get("dim", self.dim))
