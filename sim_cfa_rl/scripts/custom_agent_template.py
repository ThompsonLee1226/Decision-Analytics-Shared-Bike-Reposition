"""TEMPLATE: plug in your own agent with ~20 lines.

This file defines a small, *working* hill-climbing agent (Gaussian mutation
around the best-so-far action) that implements the ``cfa_rl.agents.base.Agent``
contract, then hands it to the generic ``train()`` loop. Copy this file, swap
``GaussianEliteAgent`` for your algorithm (PPO, SAC, an evolutionary strategy,
...), and run it. Nothing else changes.

    python -B sim_cfa_rl/scripts/custom_agent_template.py
"""

import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402

from cfa_rl.config import load_rl_config  # noqa: E402
from cfa_rl.evaluate import evaluate  # noqa: E402
from cfa_rl.param_space import ParamSpace  # noqa: E402
from cfa_rl.train import train  # noqa: E402

RL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rl_default.yaml"


class GaussianEliteAgent:
    """Minimal example agent: mutate the best action, decay step on misses.

    Implements only what the training loop needs:
    ``act`` and ``observe`` (+ optional ``state_dict`` / ``load_state_dict``).
    """

    name = "gaussian_elite"

    def __init__(self, dim: int, sigma0: float = 0.25, sigma_min: float = 0.02, seed: int = 0):
        self.dim = dim
        self.sigma0 = sigma0
        self.sigma_min = sigma_min
        self.sigma = sigma0
        self.rng = np.random.default_rng(seed)
        self.best_action: np.ndarray | None = None
        self.best_reward = -np.inf
        self.episodes = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.best_action is None:
            return self.rng.random(self.dim)
        noise = self.sigma * self.rng.standard_normal(self.dim)
        return np.clip(self.best_action + noise, 0.0, 1.0)

    def observe(self, obs, action, reward, next_obs, done, info) -> None:
        self.episodes += 1
        a = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
        if reward > self.best_reward:
            self.best_reward = float(reward)
            self.best_action = a
            # small boost to keep exploring around a new optimum
            self.sigma = min(self.sigma0, self.sigma * 1.05)
        else:
            self.sigma = max(self.sigma_min, self.sigma * 0.995)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "sigma": self.sigma,
            "best_action": None if self.best_action is None else self.best_action.tolist(),
            "best_reward": self.best_reward,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.sigma = float(state.get("sigma", self.sigma))
        ba = state.get("best_action")
        self.best_action = None if ba is None else np.asarray(ba, dtype=np.float64)
        self.best_reward = float(state.get("best_reward", self.best_reward))


def main() -> int:
    cfg = load_rl_config(RL_CONFIG)
    dim = ParamSpace(track=cfg["param_space"]["track"]).dim
    agent = GaussianEliteAgent(dim=dim, seed=int(cfg["training"].get("seed", 0)))

    # Hand our agent to the generic loop; everything else is unchanged.
    train(RL_CONFIG, agent_override=agent, out_tag="custom")
    # Then score it on the locked test fold exactly like the CEM agent.
    evaluate(RL_CONFIG, best_json=Path(cfg["evaluation"]["out_dir"]) / "rl_best_custom.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
