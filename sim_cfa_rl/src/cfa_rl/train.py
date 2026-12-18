"""Generic episodic training loop over the CFA parameter space.

The loop is algorithm-agnostic: it only talks to an :class:`~cfa_rl.agents.base.Agent`.
Swap the agent (CEM, Nested Partition, random, your PPO, ...) and everything else
stays the same.

Example::

    python -B sim_cfa_rl/scripts/train.py --config sim_cfa_rl/configs/rl_default.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sim_cfa.config import load_config

from .agents.cem_agent import CEMAgent, CEMConfig
from .agents.nested_partition_agent import NestedPartitionAgent, NestedPartitionConfig
from .agents.random_agent import RandomAgent
from .config import load_rl_config
from .env import CFAEnv, EnvConfig
from .evaluator import SimulationEvaluator
from .param_space import ParamSpace
from .reward import RewardConfig, RewardFunction

_DEFAULT_RL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "rl_default.yaml"


def build_agent(name: str, dim: int, cfg: dict[str, Any], warm_start: np.ndarray | None):
    name = str(name).lower()
    if name == "cem":
        cem_raw = cfg.get("cem", {})
        mean_init = warm_start.tolist() if warm_start is not None else cem_raw.get("mean_init")
        ccfg = CEMConfig(
            population_size=int(cem_raw.get("population_size", 24)),
            elite_frac=float(cem_raw.get("elite_frac", 0.25)),
            init_std=float(cem_raw.get("init_std", 0.30)),
            min_std=float(cem_raw.get("min_std", 0.02)),
            extra_std=float(cem_raw.get("extra_std", 0.0)),
            mean_init=mean_init,
        )
        seed = cem_raw.get("seed")
        return CEMAgent(dim, ccfg, seed=seed)
    if name == "random":
        return RandomAgent(dim, seed=cfg.get("random", {}).get("seed"))
    if name in ("nested_partition", "np"):
        np_raw = cfg.get("nested_partition", {})
        max_depth = np_raw.get("max_depth")
        n_complementary = np_raw.get("n_complementary")
        ncfg = NestedPartitionConfig(
            n_promising=int(np_raw.get("n_promising", 8)),
            n_complementary=None if n_complementary is None else int(n_complementary),
            n_subregions=int(np_raw.get("n_subregions", 2)),
            split_rule=str(np_raw.get("split_rule", "longest")),
            max_depth=None if max_depth is None else int(max_depth),
            min_width=float(np_raw.get("min_width", 1e-3)),
            restart_on_max_depth=bool(np_raw.get("restart_on_max_depth", True)),
            seed=np_raw.get("seed"),
        )
        # NP is a global optimiser over [0,1]^d, so warm_start is not used.
        return NestedPartitionAgent(dim, ncfg)
    raise ValueError(
        f"Unknown agent {name!r}; known: 'cem', 'random', 'nested_partition'"
    )


def _portable_path(target: Path, base_dir: Path) -> str:
    """Return a POSIX-style path relative to ``base_dir`` when on the same drive."""
    target_abs = target.resolve()
    base_abs = base_dir.resolve()
    try:
        return os.path.relpath(target_abs, base_abs).replace("\\", "/")
    except ValueError:
        return str(target_abs)


def export_sim_config(
    base_config_path: str | Path,
    params,
    out_yaml: str | Path,
    oof_csv: str | None = None,
    comment: str = "",
) -> Path:
    """Write a runnable ``sim_cfa`` YAML with ``cfa`` replaced by ``params``.

    Paths are written relative to ``out_yaml``'s directory so the exported YAML
    stays portable across machines and operating systems.
    """
    base_config_path = Path(base_config_path)
    out_yaml = Path(out_yaml)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    base_cfg = load_config(base_config_path)  # to resolve relative paths
    raw = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    raw["cfa"] = asdict(params)
    raw.setdefault("paths", {})
    raw["paths"]["hw8_zip"] = _portable_path(base_cfg.paths.hw8_zip, out_yaml.parent)
    raw["paths"]["group3_zip"] = _portable_path(base_cfg.paths.group3_zip, out_yaml.parent)
    if base_cfg.paths.initial_stock_override_csv is not None:
        raw["paths"]["initial_stock_override_csv"] = _portable_path(
            base_cfg.paths.initial_stock_override_csv, out_yaml.parent
        )
    if oof_csv:
        raw["paths"]["gp_pred_override_csv"] = _portable_path(Path(oof_csv), out_yaml.parent)
    header = f"# {comment}\n" if comment else ""
    out_yaml.write_text(
        header + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return out_yaml


def _load_warm_start(path: Path, param_space: ParamSpace) -> np.ndarray:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfa = raw.get("cfa", raw) if isinstance(raw, dict) else {}
    from sim_cfa.config import CFAParams

    known = {f.name for f in CFAParams.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    params = CFAParams(**{k: v for k, v in cfa.items() if k in known})
    return param_space.to_action(params)


def train(
    rl_config_path: str | Path,
    total_episodes: int | None = None,
    warm_start_yaml: str | Path | None = None,
    out_tag: str | None = None,
    agent_override: Any | None = None,
) -> dict[str, Any]:
    cfg = load_rl_config(rl_config_path)
    sim = cfg["sim"]
    base_cfg = load_config(sim["config"])
    tau_n = cfg["param_space"].get("tau_n") or base_cfg.operations.tau_n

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

    reward_fn = RewardFunction(RewardConfig.from_mapping(cfg.get("reward")))
    tcfg = cfg["training"]
    training_seed = int(tcfg.get("seed", 0))
    env = CFAEnv(
        evaluator=evaluator,
        param_space=param_space,
        reward_fn=reward_fn,
        config=EnvConfig(
            train_fold=tcfg.get("train_fold", "fold2"),
            resample_each_episode=bool(tcfg.get("resample_each_episode", True)),
            episodes_per_batch=int(tcfg.get("episodes_per_batch", 1)),
            train_reps=list(tcfg.get("train_reps", [0, 1, 2, 3, 4])),
            seed=training_seed,
        ),
    )

    warm_action = (
        _load_warm_start(Path(warm_start_yaml), param_space)
        if warm_start_yaml is not None
        else None
    )
    if agent_override is not None:
        agent = agent_override
    else:
        agent = build_agent(cfg["agent"]["name"], param_space.dim, cfg["agent"], warm_action)
        if hasattr(agent, "rng") and cfg["agent"].get(agent.name, {}).get("seed") is None:
            agent.rng = np.random.default_rng(training_seed)

    n_episodes = int(total_episodes if total_episodes is not None else tcfg["total_episodes"])
    log_every = max(1, int(tcfg.get("log_every", 20)))
    out_dir = Path(cfg["evaluation"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = out_tag or cfg["evaluation"].get("tag", "rl")

    print(
        f"[train] track={param_space.track} dim={param_space.dim} | "
        f"fold={tcfg.get('train_fold')} reps={tcfg.get('train_reps')} | "
        f"agent={agent.name} episodes={n_episodes} workers={evaluator.workers}\n"
        f"[train] dataset={evaluator.dataset_summary()}"
    )

    best_reward = -np.inf
    best_action: np.ndarray | None = None
    best_info: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        action = agent.act(obs)
        next_obs, reward, done, info = env.step(action)
        agent.observe(obs, action, reward, next_obs, done, info)

        summary = info["summary"]
        history.append(
            {
                "episode": ep,
                "reward": float(reward),
                "mean_lift": summary["mean_lift"],
                "mean_travel_min": summary["mean_travel_min"],
                "mean_wait_min": summary["mean_wait_min"],
                "mean_service_rate": summary["mean_service_rate"],
                "mean_satisfied": summary["mean_satisfied"],
                "generation": getattr(agent, "generation", 0),
                **{f"a{i}": float(v) for i, v in enumerate(action)},
            }
        )

        improved = reward > best_reward
        if improved:
            best_reward = float(reward)
            best_action = np.asarray(action, dtype=np.float64).copy()
            best_info = info
            _save_best_json(
                out_dir / f"rl_best_{tag}.json",
                param_space,
                reward_fn,
                best_reward,
                best_action,
                best_info,
                agent,
                ep,
            )

        if ep % log_every == 0 or improved:
            v = summary
            marker = " *best" if improved else ""
            print(
                f"[train] ep {ep:4d} | reward {reward:+8.3f} | lift {v['mean_lift']:+8.2f} | "
                f"sr {100*v['mean_service_rate']:5.2f}% | trv {v['mean_travel_min']:5.1f} | "
                f"gen {getattr(agent, 'generation', 0):3d}{marker}"
            )

    # persist history + final artifacts
    hist_df = pd.DataFrame(history)
    hist_path = out_dir / f"rl_history_{tag}.csv"
    hist_df.to_csv(hist_path, index=False)

    assert best_action is not None and best_info is not None
    best_params = param_space.to_params(best_action)
    yaml_path = export_sim_config(
        sim["config"],
        best_params,
        out_dir / f"tuned_rl_{tag}.yaml",
        oof_csv=sim.get("oof_csv") if sim.get("use_oof", True) else None,
        comment=(
            f"RL ({agent.name}) tuned on {tcfg.get('train_fold')} | "
            f"track={param_space.track} | best episode reward={best_reward:+.3f}"
        ),
    )
    ckpt_path = out_dir / f"rl_agent_{tag}.json"
    ckpt_path.write_text(json.dumps(agent.state_dict(), indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    result = {
        "tag": tag,
        "track": param_space.track,
        "dim": param_space.dim,
        "agent": agent.name,
        "episodes": n_episodes,
        "elapsed_sec": round(elapsed, 1),
        "best_reward": best_reward,
        "best_params": asdict(best_params),
        "best_action": best_action.tolist(),
        "best_summary": best_info["summary"],
        "reward_config": asdict(reward_fn.cfg),
        "artifacts": {
            "best_json": str(out_dir / f"rl_best_{tag}.json"),
            "history_csv": str(hist_path),
            "tuned_yaml": str(yaml_path),
            "checkpoint": str(ckpt_path),
        },
    }
    (out_dir / f"rl_train_report_{tag}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    evaluator.close()

    print(
        f"\n[train] done in {elapsed:.1f}s | best reward={best_reward:+.3f} "
        f"lift={best_info['summary']['mean_lift']:+.2f} "
        f"sr={100*best_info['summary']['mean_service_rate']:.2f}%\n"
        f"[train] tuned sim config -> {yaml_path}"
    )
    return result


def _save_best_json(
    path: Path,
    param_space: ParamSpace,
    reward_fn: RewardFunction,
    reward: float,
    action: np.ndarray,
    info: dict[str, Any],
    agent: Any,
    episode: int,
) -> None:
    payload = {
        "episode": episode,
        "reward": reward,
        "action": np.asarray(action, dtype=np.float64).tolist(),
        "params": info["params"],
        "summary": info["summary"],
        "reward_config": asdict(reward_fn.cfg),
        "param_space": param_space.metadata(),
        "agent": getattr(agent, "name", "unknown"),
        "agent_state": agent.state_dict() if hasattr(agent, "state_dict") else {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an RL agent to find CFA parameters.")
    parser.add_argument("--config", type=Path, default=_DEFAULT_RL_CONFIG)
    parser.add_argument("--episodes", type=int, default=None, help="Override total_episodes")
    parser.add_argument("--warm-start", type=Path, default=None, help="sim_cfa YAML to seed CEM mean")
    parser.add_argument("--tag", type=str, default=None, help="Output tag (default from config)")
    args = parser.parse_args(argv)
    train(args.config, args.episodes, args.warm_start, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
