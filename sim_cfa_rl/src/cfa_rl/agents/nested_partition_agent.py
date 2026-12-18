"""Nested Partition global optimisation (Shi & Ólafsson, 2000).

Reference
---------
Shi, L., & Ólafsson, S. (2000). Nested Partition Method for Global Optimization.
*Operations Research*, 48(3), 390-407.

The feasible region Σ = [0, 1]^d is searched through a nested partition:

* At iteration k the current *promising region* σ_k is partitioned into M
  subregions (M = 2^m by bisecting m dimensions at their midpoints).
* N points are divided as evenly as possible among the subregions and
  sampled uniformly within each. N-1 points are drawn from the
  *complementary region* Σ \\ σ_k; every point is scored by the simulator.
* The subregion containing the best sampled point becomes the next promising
  region (nested descent). If the best sampled point lies in the complementary
  region, the algorithm *backtracks* to the parent promising region, since the
  evidence says the optimum is probably outside σ_k.
* When the partition cannot descend any further (``max_depth`` / ``min_width``)
  the search restarts from the root box while keeping the global incumbent.

The episode interface of :class:`cfa_rl.env.CFAEnv` exposes one expensive
simulator evaluation per episode, so the agent runs a small state machine:
``act`` hands out the next point of the current sampling batch and ``observe``
records its reward. When the whole batch is evaluated the partition update runs
and the next batch is built on the following ``act`` call. One NP iteration
therefore consumes ``n_promising + n_complementary`` episodes (the paper's
N + N - 1; the first iteration at the root has no complementary region, so it
only consumes N episodes).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class NestedPartitionConfig:
    n_promising: int = 8          # N: points sampled inside the promising region
    n_complementary: int | None = None  # N-1 by default (Shi & Ólafsson)
    n_subregions: int = 2         # M = 2^m subregions per partition (power of two)
    split_rule: str = "longest"   # longest | random | cycle (which dims to bisect)
    max_depth: int | None = None  # None -> 2 * dim levels before a restart
    min_width: float = 1e-3       # do not split dimensions narrower than 2*min_width
    restart_on_max_depth: bool = True
    seed: int | None = None


@dataclass
class _Sample:
    """One queued evaluation: where it was drawn from and which subregion it hit."""

    action: np.ndarray
    source: str                   # "promising" | "complementary"
    subregion: int | None         # child index for promising samples, else None


class NestedPartitionAgent:
    name = "nested_partition"

    _MAX_REJECTION_TRIES = 10_000

    def __init__(
        self,
        dim: int,
        cfg: NestedPartitionConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.dim = int(dim)
        self.cfg = cfg or NestedPartitionConfig()
        if self.cfg.n_subregions < 2 or (self.cfg.n_subregions & (self.cfg.n_subregions - 1)):
            raise ValueError("n_subregions must be a power of two >= 2")
        if self.cfg.n_subregions > 2 ** self.dim:
            raise ValueError(f"n_subregions must be <= 2**dim for dim={self.dim}")
        if self.cfg.n_promising < self.cfg.n_subregions:
            raise ValueError("n_promising must be >= n_subregions")
        if self.cfg.split_rule not in ("longest", "random", "cycle"):
            raise ValueError(f"Unknown split_rule {self.cfg.split_rule!r}")
        self._n_bits = int(round(math.log2(self.cfg.n_subregions)))
        self._max_depth = (
            int(self.cfg.max_depth) if self.cfg.max_depth is not None else 2 * self.dim
        )
        self.rng = np.random.default_rng(
            seed if seed is not None else self.cfg.seed
        )

        # Search state: current promising region, its ancestors, incumbent
        self.region_low = np.zeros(self.dim, dtype=np.float64)
        self.region_high = np.ones(self.dim, dtype=np.float64)
        self.depth = 0
        self._stack: list[tuple[np.ndarray, np.ndarray]] = []
        self.best_action: np.ndarray | None = None
        self.best_reward = -np.inf
        self.generation = 0
        self.n_backtracks = 0
        self.n_restarts = 0
        self._cycle_ptr = 0

        # Current partition and sampling batch
        self._children: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._split_dims = np.zeros(0, dtype=np.int64)
        self._batch: list[_Sample] = []
        self._rewards: list[float] = []
        self._cursor = 0

    # -------------------------------------------------------------- helpers
    def _n_complementary(self) -> int:
        n = self.cfg.n_complementary
        if n is None:
            n = self.cfg.n_promising - 1
        return max(0, int(n))

    def _eligible_dims(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        return np.flatnonzero((high - low) > 2.0 * self.cfg.min_width)

    def _try_partition(
        self, low: np.ndarray, high: np.ndarray
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]] | None, np.ndarray]:
        """Split the box into M subregions along ``self._n_bits`` dimensions."""
        if self.depth >= self._max_depth:
            return None, np.zeros(0, dtype=np.int64)
        eligible = self._eligible_dims(low, high)
        if len(eligible) < self._n_bits:
            return None, np.zeros(0, dtype=np.int64)
        widths = high - low
        rule = self.cfg.split_rule
        if rule == "longest":
            dims = eligible[np.argsort(-widths[eligible], kind="stable")][: self._n_bits]
        elif rule == "random":
            dims = self.rng.choice(eligible, size=self._n_bits, replace=False)
        else:  # "cycle"
            start = self._cycle_ptr % len(eligible)
            order = np.concatenate([eligible[start:], eligible[:start]])
            dims = order[: self._n_bits]
            self._cycle_ptr = (self._cycle_ptr + self._n_bits) % len(eligible)
        dims = np.sort(np.asarray(dims, dtype=np.int64))
        mids = 0.5 * (low[dims] + high[dims])
        children: list[tuple[np.ndarray, np.ndarray]] = []
        for mask in range(self.cfg.n_subregions):
            c_lo = low.copy()
            c_hi = high.copy()
            for bit, d in enumerate(dims):
                if (mask >> bit) & 1:
                    c_lo[d] = mids[bit]
                else:
                    c_hi[d] = mids[bit]
            children.append((c_lo, c_hi))
        return children, dims

    def _subregion_of(self, x: np.ndarray) -> int | None:
        """Index of the child subregion containing ``x`` (in the current partition)."""
        if self._children is None:
            return None
        mask = 0
        for bit, d in enumerate(self._split_dims):
            mid = 0.5 * (self.region_low[d] + self.region_high[d])
            if x[d] >= mid:
                mask |= 1 << bit
        return int(mask)

    def _sample_box(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        x = low + self.rng.random(self.dim) * (high - low)
        return np.clip(x, 0.0, 1.0)

    def _sample_complementary(self) -> np.ndarray | None:
        """Uniform sample from Σ \\ σ_k by rejection from the root box."""
        lo, hi = self.region_low, self.region_high
        for _ in range(self._MAX_REJECTION_TRIES):
            x = self.rng.random(self.dim)
            if np.any((x < lo) | (x > hi)):
                return x
        return None

    # --------------------------------------------------------------- batches
    def _begin_iteration(self) -> None:
        self._children, self._split_dims = self._try_partition(
            self.region_low, self.region_high
        )

        samples: list[_Sample] = []
        boxes = self._children or [(self.region_low, self.region_high)]
        base, rem = divmod(self.cfg.n_promising, len(boxes))
        for j, (low, high) in enumerate(boxes):
            child = j if self._children is not None else None
            for _ in range(base + (1 if j < rem else 0)):
                samples.append(_Sample(self._sample_box(low, high), "promising", child))

        # The root has no complement; otherwise draw N-1 points outside σ_k
        n_comp = self._n_complementary()
        if n_comp > 0 and self.depth > 0:
            for _ in range(n_comp):
                x = self._sample_complementary()
                if x is not None:
                    samples.append(_Sample(x, "complementary", None))

        order = self.rng.permutation(len(samples))
        self._batch = [samples[int(i)] for i in order]
        self._rewards = []
        self._cursor = 0

    # ------------------------------------------------------------------ act
    def act(self, obs: np.ndarray) -> np.ndarray:
        if not self._batch or self._cursor >= len(self._batch):
            if self._batch and len(self._rewards) < len(self._batch):
                raise RuntimeError(
                    "act() called before observe() finished the current sampling batch"
                )
            self._begin_iteration()
        sample = self._batch[self._cursor]
        self._cursor += 1
        return sample.action.copy()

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
        if not self._batch:
            raise RuntimeError("observe() called without a matching act()")
        reward = float(reward)
        self._rewards.append(reward)
        if np.isfinite(reward) and reward > self.best_reward:
            self.best_reward = reward
            self.best_action = action.copy()
        if len(self._rewards) >= len(self._batch) and self._cursor >= len(self._batch):
            self._finish_iteration()

    # --------------------------------------------------------------- update
    def _finish_iteration(self) -> None:
        rewards = np.asarray(self._rewards, dtype=np.float64)
        finite = np.isfinite(rewards)
        if finite.any():
            safe = np.where(finite, rewards, -np.inf)
            best_i = int(np.argmax(safe))
            best_sample = self._batch[best_i]

            # Nested descent or backtracking (Shi & Ólafsson Sec. 3)
            if (
                best_sample.source == "promising"
                and best_sample.subregion is not None
                and self._children is not None
            ):
                chosen = int(best_sample.subregion)
                self._stack.append((self.region_low.copy(), self.region_high.copy()))
                self.region_low, self.region_high = (
                    box.copy() for box in self._children[chosen]
                )
                self.depth += 1
            elif best_sample.source == "complementary":
                self._backtrack()

        # Restart from the root when the partition cannot descend further
        if self.cfg.restart_on_max_depth and (
            self.depth >= self._max_depth
            or len(self._eligible_dims(self.region_low, self.region_high)) < self._n_bits
        ):
            self._restart()

        self.generation += 1
        self._batch = []
        self._rewards = []
        self._cursor = 0
        self._children = None
        self._split_dims = np.zeros(0, dtype=np.int64)

    def _backtrack(self) -> None:
        self.n_backtracks += 1
        if self._stack:
            self.region_low, self.region_high = self._stack.pop()
            self.depth = max(self.depth - 1, 0)

    def _restart(self) -> None:
        self.n_restarts += 1
        self.region_low = np.zeros(self.dim, dtype=np.float64)
        self.region_high = np.ones(self.dim, dtype=np.float64)
        self._stack = []
        self.depth = 0

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dim": self.dim,
            "config": asdict(self.cfg),
            "generation": self.generation,
            "depth": self.depth,
            "n_backtracks": self.n_backtracks,
            "n_restarts": self.n_restarts,
            "cycle_ptr": self._cycle_ptr,
            "region_low": self.region_low.tolist(),
            "region_high": self.region_high.tolist(),
            "stack": [[lo.tolist(), hi.tolist()] for lo, hi in self._stack],
            "best_action": None if self.best_action is None else self.best_action.tolist(),
            "best_reward": self.best_reward if math.isfinite(self.best_reward) else None,
            "children": (
                None
                if self._children is None
                else [[lo.tolist(), hi.tolist()] for lo, hi in self._children]
            ),
            "split_dims": self._split_dims.tolist(),
            "batch": [
                {
                    "action": s.action.tolist(),
                    "source": s.source,
                    "subregion": s.subregion,
                }
                for s in self._batch
            ],
            "rewards": list(self._rewards),
            "cursor": self._cursor,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.generation = int(state.get("generation", 0))
        self.depth = int(state.get("depth", 0))
        self.n_backtracks = int(state.get("n_backtracks", 0))
        self.n_restarts = int(state.get("n_restarts", 0))
        self._cycle_ptr = int(state.get("cycle_ptr", 0))
        self.region_low = np.asarray(state["region_low"], dtype=np.float64)
        self.region_high = np.asarray(state["region_high"], dtype=np.float64)
        self._stack = [
            (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
            for lo, hi in state.get("stack", [])
        ]
        best_action = state.get("best_action")
        self.best_action = (
            None if best_action is None else np.asarray(best_action, dtype=np.float64)
        )
        best_reward = state.get("best_reward")
        self.best_reward = -np.inf if best_reward is None else float(best_reward)
        children = state.get("children")
        self._children = (
            None
            if children is None
            else [
                (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
                for lo, hi in children
            ]
        )
        self._split_dims = np.asarray(state.get("split_dims", []), dtype=np.int64)
        self._batch = [
            _Sample(
                np.asarray(s["action"], dtype=np.float64),
                str(s["source"]),
                None if s.get("subregion") is None else int(s["subregion"]),
            )
            for s in state.get("batch", [])
        ]
        self._rewards = [float(r) for r in state.get("rewards", [])]
        self._cursor = int(state.get("cursor", 0))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state
