"""A tiny gym-style environment whose *actions are CFA parameters*.

Two usage modes share one class:

1. **Parameter-search bandit (default)** — one episode = evaluate one parameter
   vector on a batch of ``(date, replication)`` pairs. ``step`` returns
   ``done=True`` immediately. Works with CEM, random search, evolutionary
   strategies, PPO-on-a-1-step-MDP, nevergrad, etc.

2. **Contextual bandit (opt-in)** — the observation carries a summary of the
   day-batch forecast (total demand, GP01 share, ...). An agent may condition its
   parameter choice on that context, learning a per-regime parameter policy
   instead of one global vector. The default global agents simply ignore it.

The class intentionally does **not** depend on ``gymnasium`` so the package stays
light. ``cfa_rl.gym_adapter.GymCFAEnv`` wraps it for Stable-Baselines3 if the
optional dependency is installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .evaluator import EvalResult, SimulationEvaluator
from .param_space import ParamSpace
from .reward import RewardFunction


@dataclass
class EnvConfig:
    train_fold: str = "fold2"
    resample_each_episode: bool = True
    episodes_per_batch: int = 1
    train_reps: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    obs_dim: int = 4
    seed: int = 0


def _pad_context(vec: list[float], obs_dim: int) -> np.ndarray:
    out = np.zeros(obs_dim, dtype=np.float32)
    n = min(len(vec), obs_dim)
    if n:
        out[:n] = np.asarray(vec[:n], dtype=np.float32)
    return out


class CFAEnv:
    """Bandit/contextual environment over the CFA parameter space."""

    metadata: dict[str, Any]

    def __init__(
        self,
        evaluator: SimulationEvaluator,
        param_space: ParamSpace,
        reward_fn: RewardFunction,
        config: EnvConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.param_space = param_space
        self.reward_fn = reward_fn
        self.cfg = config or EnvConfig()

        self.train_dates = evaluator.fold_indices(self.cfg.train_fold)
        if not self.train_dates:
            raise ValueError(f"No dates found for train_fold={self.cfg.train_fold!r}")
        self._rng = np.random.default_rng(self.cfg.seed)
        self._current: tuple[list[int], list[int]] | None = None

        # Precompute forecast-based context features for the whole fold once.
        self._context_table = self._build_context_table()

        self.metadata = {
            "action_dim": param_space.dim,
            "action_low": param_space.low.tolist(),
            "action_high": param_space.high.tolist(),
            "obs_dim": self.cfg.obs_dim,
            "track": param_space.track,
            "control": "parameter_search",
        }

    # ------------------------------------------------------------- context
    def _build_context_table(self) -> dict[int, np.ndarray]:
        """Per-date normalized forecast context: [total_demand, gp01_share, ...]."""
        ds = self.evaluator.dataset
        table: dict[int, np.ndarray] = {}
        dep = ds.gp_pred_dep  # (N_DATE, N_SLOT, N_GP), OOF predictions
        for d in self.train_dates:
            day = dep[d]
            total = float(day.sum())
            gp01 = float(day[:, 0].sum()) / max(total, 1e-9)
            peak = float(day.sum(axis=1).max()) if day.size else 0.0
            table[d] = _pad_context(
                [total / 1500.0, gp01, peak / 400.0, 1.0], self.cfg.obs_dim
            )
        return table

    def _context_obs(self) -> np.ndarray:
        assert self._current is not None
        dates, reps = self._current
        if not dates:
            return np.zeros(self.cfg.obs_dim, dtype=np.float32)
        vecs = np.stack([self._context_table[d] for d in dates], axis=0)
        return vecs.mean(axis=0).astype(np.float32)

    # --------------------------------------------------------------- spaces
    @property
    def action_dim(self) -> int:
        return self.param_space.dim

    @property
    def observation_dim(self) -> int:
        return self.cfg.obs_dim

    # ---------------------------------------------------------------- cycle
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        reps_pool = list(self.cfg.train_reps) or [0]
        if self.cfg.resample_each_episode:
            k = max(1, int(self.cfg.episodes_per_batch))
            reps = [int(r) for r in self._rng.choice(reps_pool, size=k, replace=True)]
        else:
            reps = reps_pool
        self._current = (list(self.train_dates), reps)
        return self._context_obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._current is None:
            self.reset()
        assert self._current is not None
        dates, reps = self._current
        params = self.param_space.to_params(action)
        result: EvalResult = self.evaluator.evaluate(params, dates, reps)
        reward, terms = self.reward_fn(result)
        info = {
            "params": {
                k: v for k, v in params.__dict__.items()
            },
            "summary": result.summary(),
            "reward_terms": terms,
            "n_episodes": result.n_episodes,
        }
        return self._context_obs(), float(reward), True, info

    # ------------------------------------------------------- full evaluation
    def evaluate_action(
        self,
        action: np.ndarray,
        fold: str | None = None,
        reps: list[int] | None = None,
    ) -> EvalResult:
        """Evaluate an action on a full fold (used for scoring, not training)."""
        dates = self.evaluator.fold_indices(fold) if fold is not None else self.train_dates
        use_reps = list(reps) if reps is not None else list(self.cfg.train_reps) or [0]
        params = self.param_space.to_params(action)
        return self.evaluator.evaluate(params, dates, use_reps)
