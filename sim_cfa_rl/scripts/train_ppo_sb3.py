"""TEMPLATE (optional): train with Stable-Baselines3 PPO.

Requires::

    pip install gymnasium stable-baselines3

The CFA parameter search is a **1-step** MDP, so PPO treats each environment
step as a full episode (``GymCFAEnv`` returns ``terminated=True``). Because the
objective is an expensive black-box simulation, CEM / evolutionary strategies
(see ``custom_agent_template.py``) are usually a better fit — but this file shows
the exact wiring if you want to try PPO or any other Gym-compatible learner.

    python -B sim_cfa_rl/scripts/train_ppo_sb3.py

WARNING: each environment step runs the simulator over the training fold, so keep
``n_steps`` and ``total_timesteps`` modest until you measure per-step wall time.
"""

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402

from cfa_rl.config import load_rl_config  # noqa: E402
from cfa_rl.gym_adapter import GymCFAEnv, build_env_from_config  # noqa: E402

RL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rl_default.yaml"


def main() -> int:
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print(
            "stable-baselines3 not installed.\n"
            "  pip install gymnasium stable-baselines3\n"
            "Then re-run. Or use scripts/train.py (CEM) / custom_agent_template.py."
        )
        return 1

    cfg = load_rl_config(RL_CONFIG)
    out_dir = Path(cfg["evaluation"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cfa_env, evaluator = build_env_from_config(RL_CONFIG)
    genv = GymCFAEnv(cfa_env)

    model = PPO(
        "MlpPolicy",
        genv,
        verbose=1,
        n_steps=32,          # rollouts before each PPO update
        batch_size=32,
        learning_rate=3e-4,
        seed=int(cfg["training"].get("seed", 0)),
    )
    model.learn(total_timesteps=int(cfg["training"]["total_episodes"]))

    # Extract a deterministic parameter action and score it on the training fold.
    obs, _ = genv.reset()
    action, _ = model.predict(obs, deterministic=True)
    params = cfa_env.param_space.to_params(np.asarray(action))
    result = cfa_env.evaluate_action(
        np.asarray(action),
        fold=cfg["training"].get("train_fold", "fold2"),
        reps=list(cfg["training"].get("train_reps", [0, 1, 2, 3, 4])),
    )

    payload = {
        "episode": int(cfg["training"]["total_episodes"]),
        "reward": float(result.mean_lift),
        "action": np.asarray(action, dtype=np.float64).tolist(),
        "params": params.__dict__,
        "summary": result.summary(),
        "agent": "ppo_sb3",
        "param_space": cfa_env.param_space.metadata(),
    }
    best_json = out_dir / "rl_best_ppo.json"
    best_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    model.save(str(out_dir / "ppo_cfa_model.zip"))
    evaluator.close()

    print(f"\nPPO params saved -> {best_json}")
    print(f"Score on training fold: lift={result.mean_lift:+.2f}")
    print(
        "Locked test-fold evaluation:\n"
        f"  python -B sim_cfa_rl/scripts/evaluate.py --best-json {best_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
