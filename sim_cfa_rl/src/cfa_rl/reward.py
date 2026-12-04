"""Reward shaping over an :class:`~cfa_rl.evaluator.EvalResult`.

The default objective is identical to the existing tuner: **mean demand lift over
the NRP baseline (bikes/shift)** on the training fold, with paired common random
numbers. Optional terms let you trade lift against travel time, waiting time, or
service rate without touching the training loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RewardConfig:
    lift_weight: float = 1.0
    travel_weight: float = 0.0
    wait_weight: float = 0.0
    service_rate_weight: float = 0.0
    normalize: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> "RewardConfig":
        raw = raw or {}
        return cls(
            lift_weight=float(raw.get("lift_weight", 1.0)),
            travel_weight=float(raw.get("travel_weight", 0.0)),
            wait_weight=float(raw.get("wait_weight", 0.0)),
            service_rate_weight=float(raw.get("service_rate_weight", 0.0)),
            normalize=bool(raw.get("normalize", False)),
        )


class RewardFunction:
    """Turn an evaluation summary into ``(scalar_reward, term_dict)``.

    ``reward = w_lift * lift
             + w_sr * (service_rate * 100)
             - w_travel * travel_min
             - w_wait * wait_min``

    where ``lift`` and the penalty means are averaged over the evaluated
    ``(date, replication)`` episodes. With defaults this is pure lift, matching
    the paper's objective; lower travel only breaks ties in logging.
    """

    def __init__(self, cfg: RewardConfig | None = None) -> None:
        self.cfg = cfg or RewardConfig()

    def __call__(self, result: Any) -> tuple[float, dict[str, float]]:
        c = self.cfg
        lift = float(result.mean_lift)
        if c.normalize:
            lift = lift / max(float(result.mean_demand), 1e-9)
        terms = {
            "lift": lift,
            "travel_min": float(result.mean_travel_min),
            "wait_min": float(result.mean_wait_min),
            "service_rate": float(result.mean_service_rate),
        }
        reward = (
            c.lift_weight * lift
            + c.service_rate_weight * 100.0 * terms["service_rate"]
            - c.travel_weight * terms["travel_min"]
            - c.wait_weight * terms["wait_min"]
        )
        return float(reward), terms
