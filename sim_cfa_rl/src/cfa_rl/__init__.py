"""cfa_rl — reinforcement-learning / policy-search layer over the sim_cfa simulator.

The public surface is small on purpose:

* :class:`~cfa_rl.param_space.ParamSpace` — rejection-free ``[0,1]^d -> CFAParams``.
* :class:`~cfa_rl.evaluator.SimulationEvaluator` — ``params -> EvalResult`` oracle.
* :class:`~cfa_rl.reward.RewardFunction` — reward shaping.
* :class:`~cfa_rl.env.CFAEnv` — bandit/contextual environment.
* :class:`~cfa_rl.agents.base.Agent` — the 3-method contract you implement.

Importing this package also puts ``sim_cfa/src`` on ``sys.path`` so ``sim_cfa``
imports work from anywhere (including spawned worker processes).
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

from ._paths import ensure_sim_cfa_on_path, repo_root  # noqa: E402

ensure_sim_cfa_on_path()

from .config import load_rl_config  # noqa: E402
from .env import CFAEnv, EnvConfig  # noqa: E402
from .evaluator import EvalResult, SimulationEvaluator  # noqa: E402
from .param_space import ParamSpace  # noqa: E402
from .reward import RewardConfig, RewardFunction  # noqa: E402

__all__ = [
    "CFAEnv",
    "EnvConfig",
    "EvalResult",
    "ParamSpace",
    "RewardConfig",
    "RewardFunction",
    "SimulationEvaluator",
    "ensure_sim_cfa_on_path",
    "load_rl_config",
    "repo_root",
]
