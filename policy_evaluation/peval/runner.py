"""Run CFA policies against the new-period dataset and collect paired KPIs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sim_cfa.config import CFAParams, SimulationConfig, load_config
from sim_cfa.data import Dataset
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy
from sim_cfa.simulator import run_episode

from .data_adapter import apply_initial_inventory, build_realization


@dataclass(frozen=True)
class PolicySpec:
    name: str
    params: CFAParams
    source: str = ""
    track: str = ""


def load_main_config(policy_yaml: str | Path) -> SimulationConfig:
    return load_config(policy_yaml)


def load_policy_spec(
    name: str,
    yaml_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> PolicySpec:
    if yaml_path is not None:
        cfg = load_config(yaml_path)
        return PolicySpec(name=name, params=cfg.cfa, source=str(yaml_path))
    if json_path is not None:
        import json

        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        raw = payload.get("params") or payload.get("best_params") or payload
        known = set(CFAParams.__dataclass_fields__.keys())  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in known}
        if not filtered:
            raise ValueError(
                f"{json_path}: no CFA parameter fields found (looked for params/best_params)"
            )
        return PolicySpec(
            name=name,
            params=CFAParams(**filtered),
            source=str(json_path),
        )
    raise ValueError("Either yaml_path or json_path must be supplied")


_W_DATASET: Dataset | None = None
_W_CFG: SimulationConfig | None = None
_W_POLICIES: list[PolicySpec] = []
_W_MODE = "historical_replay"
_W_INIT: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
_W_OBS: dict[str, bool] = {}


def _evaluate_pair(
    d: int,
    r: int,
    dataset: Dataset,
    cfg: SimulationConfig,
    policies: list[PolicySpec],
    mode: str,
    initial_overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    observed_by_date: dict[str, bool],
) -> list[dict[str, Any]]:
    """Evaluate all policies on one ``(date, rep)`` pair."""
    ds_day = apply_initial_inventory(dataset, d, initial_overrides)
    date_str = ds_day.dates[d]
    observed = bool(observed_by_date.get(date_str, True))
    realization = build_realization(ds_day, d, r, cfg, mode)

    nrp_metrics, _ = run_episode(
        ds_day,
        d,
        realization,
        NoRepositioningPolicy(cfg.operations),
        cfg,
    )
    nrp_satisfied = int(nrp_metrics.satisfied_gp_demand)

    rows: list[dict[str, Any]] = []
    for spec in policies:
        policy = RollingCFAPolicy(ds_day, cfg.operations, cfg.depot, spec.params)
        metrics, _ = run_episode(ds_day, d, realization, policy, cfg)
        rows.append(
            {
                "policy": spec.name,
                "date_idx": int(d),
                "date": date_str,
                "replication": int(r),
                "observed": observed,
                "satisfied": int(metrics.satisfied_gp_demand),
                "total_demand": int(metrics.total_gp_demand),
                "unmet": int(metrics.unmet_gp_demand),
                "service_rate": float(metrics.service_rate),
                "travel_min": float(metrics.travel_min),
                "wait_min": float(metrics.wait_min),
                "epochs": int(metrics.epochs),
                "nrp_satisfied": nrp_satisfied,
                "lift": int(metrics.satisfied_gp_demand) - nrp_satisfied,
                "conservation_residual": int(metrics.conservation_residual),
            }
        )
    return rows


def _worker_init(
    dataset: Dataset,
    cfg: SimulationConfig,
    policies: list[PolicySpec],
    mode: str,
    initial_overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    observed_by_date: dict[str, bool],
) -> None:
    global _W_DATASET, _W_CFG, _W_POLICIES, _W_MODE, _W_INIT, _W_OBS
    _W_DATASET = dataset
    _W_CFG = cfg
    _W_POLICIES = policies
    _W_MODE = mode
    _W_INIT = initial_overrides
    _W_OBS = observed_by_date


def _worker_run(task: tuple[int, int]) -> list[dict[str, Any]]:
    assert _W_DATASET is not None and _W_CFG is not None
    d, r = task
    return _evaluate_pair(
        d, r, _W_DATASET, _W_CFG, _W_POLICIES, _W_MODE, _W_INIT, _W_OBS
    )


def run_evaluation(
    dataset: Dataset,
    cfg: SimulationConfig,
    policies: list[PolicySpec],
    date_indices: list[int],
    reps: list[int],
    mode: str,
    initial_overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    observed_by_date: dict[str, bool] | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Evaluate several policies on identical CRN realisations.

    The NRP baseline is run once per ``(date, rep)`` and reused by every policy;
    all policies therefore share the same exogenous realisation and the same
    initial inventory.  ``workers > 1`` parallelises across ``(date, rep)``
    pairs using a process pool (Windows-safe when launched from the CLI).
    """
    if not policies:
        raise ValueError("At least one policy is required")
    reps = list(reps)
    observed_by_date = observed_by_date or {}
    tasks = [(d, r) for d in date_indices for r in reps]

    if workers <= 1:
        rows: list[dict[str, Any]] = []
        for d, r in tasks:
            rows.extend(
                _evaluate_pair(
                    d, r, dataset, cfg, policies, mode, initial_overrides, observed_by_date
                )
            )
        return pd.DataFrame(rows)

    with ProcessPoolExecutor(
        max_workers=int(workers),
        initializer=_worker_init,
        initargs=(dataset, cfg, policies, mode, initial_overrides, observed_by_date),
    ) as pool:
        chunksize = max(1, len(tasks) // (int(workers) * 4))
        nested = list(pool.map(_worker_run, tasks, chunksize=chunksize))
    return pd.DataFrame([row for rows in nested for row in rows])


def prepare_config_for_policy(
    cfg: SimulationConfig, params: CFAParams
) -> SimulationConfig:
    """Keep physical assumptions, swap in the policy's CFA parameters."""
    return replace(cfg, cfa=params)
