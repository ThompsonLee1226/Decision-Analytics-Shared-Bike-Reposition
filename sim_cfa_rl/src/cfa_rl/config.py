"""Load the RL-side YAML config and resolve relative paths.

The RL config is intentionally small and orthogonal to the simulator YAML: it
points at a *base* ``sim_cfa`` config (for paths / operations / environment) and
adds RL-specific sections (folds, param space, training, reward, agent,
evaluation). Relative paths inside the RL config are resolved against the RL
config file's own directory.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "sim": {
        "config": "../../sim_cfa/configs/default.yaml",
        "oof_csv": "../../sim_cfa/outputs/gp_oof_predictions.csv",
        "use_oof": True,
        "mode": "poisson_mc",
        "workers": 1,  # 1 = serial (robust everywhere). >1 = ProcessPoolExecutor.
    },
    "folds": {
        # Dates are inclusive. Override if your OOF split differs.
        "fold2": ["2026-04-13", "2026-04-30"],
        "fold3": ["2026-05-06", "2026-05-22"],
    },
    "param_space": {
        "track": "core_hub_8d",  # standard_7d | core_hub_8d
        "tau_n": None,  # None -> read from base sim config operations.tau_n
        "gp_weight_mode": "uniform",  # uniform | hub_boost | demand_share (Option C)
        "hub_weight": 1.0,
        "hub_gp": "GP01",
    },
    "training": {
        "train_fold": "fold2",
        "resample_each_episode": True,
        "episodes_per_batch": 1,  # #replications drawn per episode (when resampling)
        "train_reps": [0, 1, 2, 3, 4],
        "total_episodes": 800,
        "log_every": 20,
        "seed": 0,
    },
    "reward": {
        "lift_weight": 1.0,
        "travel_weight": 0.0,
        "wait_weight": 0.0,
        "service_rate_weight": 0.0,
        "normalize": False,
    },
    "agent": {
        "name": "cem",  # cem | nested_partition | random
        "cem": {
            "population_size": 24,
            "elite_frac": 0.25,
            "init_std": 0.30,
            "min_std": 0.02,
            "extra_std": 0.0,
        },
        "nested_partition": {
            "n_promising": 8,          # N: samples inside the promising region
            "n_complementary": None,   # None -> N-1 (Shi & Olafsson use N and N-1)
            "n_subregions": 2,         # M = 2^m subregions per partition
            "split_rule": "longest",   # longest | random | cycle
            "max_depth": None,         # None -> 2 * action_dim before a restart
            "min_width": 1e-3,
            "restart_on_max_depth": True,
            "seed": None,
        },
        "random": {"seed": None},
    },
    "evaluation": {
        "test_fold": "fold3",
        "test_reps": 30,
        "audit_insample": True,
        "compare_yamls": [],  # e.g. ["../../sim_cfa/configs/tuned_hub.yaml"]
        "out_dir": "../outputs",
        "tag": "rl",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_rl_config(path: str | Path) -> dict[str, Any]:
    """Load, deep-merge with defaults, and resolve relative paths."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"RL config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = _deep_merge(DEFAULTS, raw)

    base = path.parent
    sim = cfg["sim"]
    sim["config"] = str((base / sim["config"]).resolve())
    oof = sim.get("oof_csv")
    if oof:
        sim["oof_csv"] = str((base / oof).resolve())

    eval_cfg = cfg["evaluation"]
    eval_cfg["out_dir"] = str((base / eval_cfg["out_dir"]).resolve())
    eval_cfg["compare_yamls"] = [
        str((base / p).resolve()) if not Path(p).is_absolute() else str(Path(p).resolve())
        for p in eval_cfg.get("compare_yamls", [])
    ]
    return cfg
