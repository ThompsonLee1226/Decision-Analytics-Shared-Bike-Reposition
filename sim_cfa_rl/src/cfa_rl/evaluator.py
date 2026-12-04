"""Simulation evaluator: turn a CFA parameter set into paired KPI numbers.

This is the one component that touches ``sim_cfa`` directly. It:

* loads the base simulator config + dataset (optionally overlaying zero-leakage
  OOF GP forecasts, exactly like ``tune_cfa.py``);
* caches the **NRP** baseline per ``(date, replication)`` so every CFA lift is
  paired under common random numbers (CRN);
* runs either serially (default, portable) or across a ``ProcessPoolExecutor``
  (``workers > 1``) that mirrors the proven pattern in ``scripts/tune_cfa.py``.

Nothing here decides *which* parameters to try — that is the agent's job. The
evaluator is a pure ``params -> metrics`` oracle.
"""

from __future__ import annotations

import os

# Avoid BLAS/OpenMP oversubscription when several worker processes run at once.
# Must be set before numpy is imported for full effect.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from sim_cfa.config import CFAParams, SimulationConfig, load_config
from sim_cfa.data import Dataset, load_dataset
from sim_cfa.environment import ExogenousRealization, generate_realization
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy
from sim_cfa.simulator import run_episode

DEFAULT_FOLDS: dict[str, tuple[str, str]] = {
    "fold2": ("2026-04-13", "2026-04-30"),
    "fold3": ("2026-05-06", "2026-05-22"),
}

_ROW_FIELDS = (
    "date_idx",
    "date",
    "replication",
    "satisfied",
    "total_demand",
    "unmet",
    "service_rate",
    "travel_min",
    "wait_min",
    "epochs",
    "nrp_satisfied",
    "lift",
)


@dataclass
class EvalResult:
    """Aggregated performance of one parameter set over an episode batch."""

    params: CFAParams | None
    rows: list[dict[str, Any]]
    mean_lift: float
    mean_travel_min: float
    mean_wait_min: float
    mean_service_rate: float
    mean_satisfied: float
    mean_demand: float
    n_episodes: int

    @classmethod
    def from_rows(cls, params: CFAParams | None, rows: list[dict[str, Any]]) -> "EvalResult":
        if not rows:
            return cls(params, [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        lifts = np.array([r["lift"] for r in rows], dtype=np.float64)
        travel = np.array([r["travel_min"] for r in rows], dtype=np.float64)
        wait = np.array([r["wait_min"] for r in rows], dtype=np.float64)
        sr = np.array([r["service_rate"] for r in rows], dtype=np.float64)
        sat = np.array([r["satisfied"] for r in rows], dtype=np.float64)
        dem = np.array([r["total_demand"] for r in rows], dtype=np.float64)
        return cls(
            params=params,
            rows=rows,
            mean_lift=float(lifts.mean()),
            mean_travel_min=float(travel.mean()),
            mean_wait_min=float(wait.mean()),
            mean_service_rate=float(sr.mean()),
            mean_satisfied=float(sat.mean()),
            mean_demand=float(dem.mean()),
            n_episodes=len(rows),
        )

    def summary(self) -> dict[str, float]:
        return {
            "mean_lift": self.mean_lift,
            "mean_travel_min": self.mean_travel_min,
            "mean_wait_min": self.mean_wait_min,
            "mean_service_rate": self.mean_service_rate,
            "mean_satisfied": self.mean_satisfied,
            "mean_demand": self.mean_demand,
            "n_episodes": self.n_episodes,
        }


# --------------------------------------------------------------------------
# Worker-side globals (populated per process by ``_worker_init``)
# --------------------------------------------------------------------------
_W_CFG: SimulationConfig | None = None
_W_DS: Dataset | None = None
_W_MODE = "poisson_mc"
_W_REAL: dict[tuple[str, int, int], ExogenousRealization] = {}


def _worker_init(config_path: str, oof_csv: str | None, use_oof: bool, mode: str) -> None:
    global _W_CFG, _W_DS, _W_MODE, _W_REAL
    _W_CFG = load_config(config_path)
    if use_oof and oof_csv:
        _W_DS = load_dataset(replace(_W_CFG.paths, gp_pred_override_csv=Path(oof_csv)))
    else:
        _W_DS = load_dataset(_W_CFG.paths)
    _W_MODE = mode
    _W_REAL = {}


def _worker_real(mode: str, date_idx: int, rep: int) -> ExogenousRealization:
    assert _W_CFG is not None and _W_DS is not None
    key = (mode, date_idx, rep)
    real = _W_REAL.get(key)
    if real is None:
        cfg_m = replace(_W_CFG, environment=replace(_W_CFG.environment, mode=mode))
        real = generate_realization(_W_DS, date_idx, rep, cfg_m)
        _W_REAL[key] = real
    return real


def _run_one(
    cfg: SimulationConfig,
    ds: Dataset,
    params_dict: dict[str, Any] | None,
    date_idx: int,
    rep: int,
    mode: str,
    real: ExogenousRealization,
) -> dict[str, Any]:
    """Run a single episode; ``params_dict is None`` means the NRP baseline."""
    env_cfg = replace(cfg.environment, mode=mode)
    if params_dict is None:
        cfg_run = replace(cfg, environment=env_cfg)
        policy = NoRepositioningPolicy(cfg_run.operations)
    else:
        cfa = CFAParams(**params_dict)
        cfg_run = replace(cfg, environment=env_cfg, cfa=cfa)
        policy = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfa)
    m, _ = run_episode(ds, date_idx, real, policy, cfg_run)
    return {
        "date_idx": date_idx,
        "date": ds.dates[date_idx],
        "replication": rep,
        "satisfied": int(m.satisfied_gp_demand),
        "total_demand": int(m.total_gp_demand),
        "unmet": int(m.unmet_gp_demand),
        "service_rate": float(m.service_rate),
        "travel_min": float(m.travel_min),
        "wait_min": float(m.wait_min),
        "epochs": int(m.epochs),
    }


def _worker_eval(
    task: tuple[dict[str, Any] | None, int, int, str],
) -> dict[str, Any]:
    """Picklable top-level task for the process pool."""
    assert _W_CFG is not None and _W_DS is not None
    params_dict, date_idx, rep, mode = task
    real = _worker_real(mode, date_idx, rep)
    return _run_one(_W_CFG, _W_DS, params_dict, date_idx, rep, mode, real)


class SimulationEvaluator:
    """Serial or parallel ``CFAParams -> EvalResult`` oracle with CRN pairing."""

    def __init__(
        self,
        config_path: str | Path,
        oof_csv: str | Path | None = None,
        use_oof: bool = True,
        mode: str = "poisson_mc",
        workers: int = 1,
        folds: dict[str, tuple[str, str] | list[str]] | None = None,
    ) -> None:
        self.config_path = str(Path(config_path).resolve())
        self.oof_csv = (
            str(Path(oof_csv).resolve()) if (use_oof and oof_csv) else None
        )
        self.use_oof = bool(use_oof)
        self.mode = str(mode)
        self.workers = max(1, int(workers))

        self.cfg = load_config(self.config_path)
        if self.oof_csv:
            self.dataset = load_dataset(
                replace(self.cfg.paths, gp_pred_override_csv=Path(self.oof_csv))
            )
        else:
            self.dataset = load_dataset(self.cfg.paths)
        self.tau_n = self.cfg.operations.tau_n

        self.folds: dict[str, tuple[str, str]] = dict(DEFAULT_FOLDS)
        if folds:
            for name, span in folds.items():
                self.folds[name] = (str(span[0]), str(span[1]))

        self._nrp: dict[tuple[int, int], dict[str, Any]] = {}
        self._real: dict[tuple[str, int, int], ExogenousRealization] = {}
        self._pool: ProcessPoolExecutor | None = None

    # ------------------------------------------------------------- lifecycle
    def _ensure_pool(self) -> ProcessPoolExecutor | None:
        if self.workers <= 1:
            return None
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_worker_init,
                initargs=(self.config_path, self.oof_csv, self.use_oof, self.mode),
            )
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self) -> "SimulationEvaluator":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    # ----------------------------------------------------------------- folds
    def fold_indices(self, fold: str | None) -> list[int]:
        if fold in (None, "all"):
            return list(range(len(self.dataset.dates)))
        if fold not in self.folds:
            raise KeyError(f"Unknown fold {fold!r}; known: {sorted(self.folds)} / 'all'")
        lo, hi = self.folds[fold]
        return [i for i, d in enumerate(self.dataset.dates) if lo <= d <= hi]

    # ---------------------------------------------------------- serial path
    def _serial_real(self, date_idx: int, rep: int) -> ExogenousRealization:
        key = (self.mode, date_idx, rep)
        real = self._real.get(key)
        if real is None:
            cfg_m = replace(self.cfg, environment=replace(self.cfg.environment, mode=self.mode))
            real = generate_realization(self.dataset, date_idx, rep, cfg_m)
            self._real[key] = real
        return real

    def _dispatch(
        self, tasks: list[tuple[dict[str, Any] | None, int, int, str]]
    ) -> list[dict[str, Any]]:
        pool = self._ensure_pool()
        if pool is None:
            return [
                _run_one(
                    self.cfg,
                    self.dataset,
                    pd,
                    d,
                    r,
                    m,
                    self._serial_real(d, r),
                )
                for (pd, d, r, m) in tasks
            ]
        chunksize = max(1, len(tasks) // (self.workers * 4))
        return list(pool.map(_worker_eval, tasks, chunksize=chunksize))

    # ------------------------------------------------------------- baseline
    def nrp_satisfied(self, pairs: Iterable[tuple[int, int]]) -> dict[tuple[int, int], dict]:
        """Ensure the NRP baseline is cached for every ``(date_idx, rep)`` pair."""
        pairs = list(pairs)
        missing = [(d, r) for (d, r) in pairs if (d, r) not in self._nrp]
        if missing:
            tasks = [(None, d, r, self.mode) for (d, r) in missing]
            for row in self._dispatch(tasks):
                self._nrp[(row["date_idx"], row["replication"])] = row
        return self._nrp

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self,
        params: CFAParams,
        date_indices: list[int],
        reps: list[int],
    ) -> EvalResult:
        """Evaluate one parameter set over ``date_indices x reps``."""
        pairs = [(d, r) for r in reps for d in date_indices]
        self.nrp_satisfied(pairs)
        params_dict = asdict(params)
        tasks = [(params_dict, d, r, self.mode) for (d, r) in pairs]
        rows = self._dispatch(tasks)
        for row in rows:
            nrp = self._nrp[(row["date_idx"], row["replication"])]
            row["nrp_satisfied"] = int(nrp["satisfied"])
            row["lift"] = int(row["satisfied"]) - int(nrp["satisfied"])
        return EvalResult.from_rows(params, rows)

    def evaluate_many(
        self,
        params_list: list[CFAParams],
        date_indices: list[int],
        reps: list[int],
    ) -> list[EvalResult]:
        """Evaluate a batch of parameter sets in one pool dispatch (faster for CEM)."""
        pairs = [(d, r) for r in reps for d in date_indices]
        self.nrp_satisfied(pairs)
        tasks: list[tuple[dict[str, Any] | None, int, int, str]] = []
        owner: list[int] = []
        for k, params in enumerate(params_list):
            pd = asdict(params)
            for (d, r) in pairs:
                tasks.append((pd, d, r, self.mode))
                owner.append(k)
        rows = self._dispatch(tasks)
        grouped: list[list[dict[str, Any]]] = [[] for _ in params_list]
        for k, row in zip(owner, rows):
            nrp = self._nrp[(row["date_idx"], row["replication"])]
            row["nrp_satisfied"] = int(nrp["satisfied"])
            row["lift"] = int(row["satisfied"]) - int(nrp["satisfied"])
            grouped[k].append(row)
        return [
            EvalResult.from_rows(params_list[k], grouped[k]) for k in range(len(params_list))
        ]

    # --------------------------------------------------------------- helper
    @staticmethod
    def rows_to_frame(rows: list[dict[str, Any]]):
        import pandas as pd

        cols = [f for f in _ROW_FIELDS if rows and f in rows[0]]
        return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=list(_ROW_FIELDS))

    def dataset_summary(self) -> dict[str, Any]:
        return {
            "n_dates": len(self.dataset.dates),
            "n_gp": self.dataset.n_gp,
            "date_range": [self.dataset.dates[0], self.dataset.dates[-1]],
            "fold_sizes": {name: len(self.fold_indices(name)) for name in self.folds},
            "use_oof": self.use_oof,
            "mode": self.mode,
            "workers": self.workers,
        }


__all__ = [
    "EvalResult",
    "SimulationEvaluator",
    "DEFAULT_FOLDS",
]
