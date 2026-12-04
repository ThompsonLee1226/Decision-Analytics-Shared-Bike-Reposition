"""Fast 57-day parallel benchmark: NRP vs HW08_Q20 baseline vs constrained CFA baseline."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sim_cfa.config import SimulationConfig, load_config
from sim_cfa.data import Dataset, load_dataset
from sim_cfa.environment import generate_realization
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy
from sim_cfa.simulator import run_episode

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "default.yaml"
OUT_DIR = ROOT_DIR / "outputs"
FOLD3_START = "2026-05-06"

_DS: Dataset | None = None
_CFG: SimulationConfig | None = None


def _init_worker(config_path: str) -> None:
    global _DS, _CFG
    _CFG = load_config(config_path)
    _DS = load_dataset(_CFG.paths)


def _eval_one(task: tuple[int, str, int]) -> list[dict]:
    date_idx, env_mode, rep = task
    assert _DS is not None and _CFG is not None
    ds = _DS
    base = replace(_CFG, environment=replace(_CFG.environment, mode=env_mode))

    # 1. Constrained baseline (from default.yaml: beta=0.95, mu=0.50, eta=0.45)
    cfg_con = base
    cfg_con.validate()

    # 2. HW08_Q20 unconstrained reference (beta=1.0, mu=0.2, eta=0.5)
    cfg_ref = replace(
        base,
        cfa=replace(
            base.cfa,
            enforce_weight_order=False,
            beta=1.0,
            mu=0.2,
            eta=0.5,
        ),
    )
    cfg_ref.validate()

    real = generate_realization(ds, date_idx, rep, base)
    policies = [
        ("NRP", NoRepositioningPolicy(base.operations), base),
        (
            "CFA_HW08_Q20_ref",
            RollingCFAPolicy(ds, cfg_ref.operations, cfg_ref.depot, cfg_ref.cfa),
            cfg_ref,
        ),
        (
            "CFA_constrained",
            RollingCFAPolicy(ds, cfg_con.operations, cfg_con.depot, cfg_con.cfa),
            cfg_con,
        ),
    ]

    rows: list[dict] = []
    for label, pol, cfg_use in policies:
        m, _ = run_episode(ds, date_idx, real, pol, cfg_use)
        row = asdict(m)
        row["policy"] = label
        row["env_mode"] = env_mode
        rows.append(row)
    return rows


def _summarize(df: pd.DataFrame, env_mode: str, subset_name: str) -> dict:
    sub = df[df["env_mode"] == env_mode]
    out: dict[str, dict] = {}
    nrp_sat = (
        sub[sub["policy"] == "NRP"]
        .sort_values(["date", "replication"])["satisfied_gp_demand"]
        .to_numpy()
    )
    for pol in ("NRP", "CFA_HW08_Q20_ref", "CFA_constrained"):
        p = sub[sub["policy"] == pol].sort_values(["date", "replication"])
        sat = p["satisfied_gp_demand"].to_numpy()
        lift = sat - nrp_sat
        out[pol] = {
            "n_episodes": int(len(p)),
            "mean_demand": round(float(p["total_gp_demand"].mean()), 2),
            "mean_satisfied": round(float(sat.mean()), 2),
            "mean_service_rate_pct": round(float(p["service_rate"].mean() * 100.0), 2),
            "mean_lift": round(float(lift.mean()), 2),
            "median_lift": round(float(np.median(lift)), 2),
            "min_lift": int(lift.min()),
            "max_lift": int(lift.max()),
            "positive_episodes": int((lift > 0).sum()),
            "negative_episodes": int((lift < 0).sum()),
            "mean_epochs": round(float(p["epochs"].mean()), 1),
            "mean_wait_count": round(float(p["wait_count"].mean()), 2),
            "mean_wait_min": round(float(p["wait_min"].mean()), 2),
            "mean_travel_min": round(float(p["travel_min"].mean()), 2),
            "mean_loaded_gp": round(float(p["total_loaded_gp"].mean()), 2),
            "mean_unloaded_gp": round(float(p["total_unloaded_gp"].mean()), 2),
            "mean_enroute_collected": round(float(p["total_collected_enroute"].mean()), 2),
            "mean_final_load": round(float(p["final_vehicle_load"].mean()), 2),
            "max_abs_conservation_residual": int(p["conservation_residual"].abs().max()),
        }
    return {"subset": subset_name, "env_mode": env_mode, "policies": out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG_PATH)
    ds = load_dataset(cfg.paths)

    tasks = [(i, "historical_replay", 0) for i in range(ds.n_dates)]
    tasks += [(i, "poisson_mc", r) for i in range(ds.n_dates) for r in range(3)]

    rows: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=8, initializer=_init_worker, initargs=(str(CONFIG_PATH),)
    ) as pool:
        for batch in pool.map(_eval_one, tasks):
            rows.extend(batch)

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "benchmark_57d_constrained.csv"
    df.to_csv(csv_path, index=False)

    df_f3 = df[df["date"] >= FOLD3_START]
    summary = {
        "constrained_params": asdict(cfg.cfa),
        "vehicle_capacity": cfg.operations.vehicle_capacity,
        "all_57d_historical_replay": _summarize(df, "historical_replay", "all_57d"),
        "all_57d_poisson_mc_3rep": _summarize(df, "poisson_mc", "all_57d"),
        "fold3_14d_historical_replay": _summarize(df_f3, "historical_replay", "fold3_14d"),
        "fold3_14d_poisson_mc_3rep": _summarize(df_f3, "poisson_mc", "fold3_14d"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    json_path = OUT_DIR / "benchmark_57d_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
