"""Summary statistics for policy evaluation.

The day-clustered bootstrap / paired t-test mirrors
``sim_cfa_rl/src/cfa_rl/evaluate.py`` so results stay comparable with the
existing Fold-2/Fold-3 protocol.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd


def day_clustered_stats(
    values: Iterable[float],
    day_ids: Iterable[int],
    n_boot: int = 10000,
    seed: int = 20261212,
) -> dict[str, float]:
    """Bootstrap CI and paired t-test over per-day means."""
    by_day: dict[int, list[float]] = {}
    for v, d in zip(values, day_ids):
        by_day.setdefault(int(d), []).append(float(v))
    day_means = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    n = len(day_means)
    if n == 0:
        return {
            "mean": 0.0,
            "day_se": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "p_value": 1.0,
            "n_days": 0,
        }

    mean_d = float(day_means.mean())
    se_d = float(day_means.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    p_val = 1.0
    if se_d > 1e-12:
        try:
            from scipy.stats import t as student_t

            p_val = float(2.0 * student_t.sf(abs(mean_d / se_d), df=n - 1))
        except Exception:
            p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0
    elif abs(mean_d) > 1e-12:
        p_val = 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = day_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(mean_d, 2),
        "day_se": round(se_d, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "p_value": round(p_val, 6),
        "n_days": n,
    }


def summarize_policy(
    df: pd.DataFrame, policy: str, seed: int = 20261212
) -> dict[str, Any]:
    sub = df[df["policy"] == policy]
    if sub.empty:
        return {"n_episodes": 0}
    return {
        "n_episodes": int(len(sub)),
        "mean_satisfied": round(float(sub["satisfied"].mean()), 2),
        "mean_demand": round(float(sub["total_demand"].mean()), 2),
        "mean_service_rate_pct": round(100.0 * float(sub["service_rate"].mean()), 2),
        "mean_lift_vs_nrp": round(float(sub["lift"].mean()), 2),
        "mean_travel_min": round(float(sub["travel_min"].mean()), 2),
        "mean_wait_min": round(float(sub["wait_min"].mean()), 2),
        "mean_epochs": round(float(sub["epochs"].mean()), 2),
        "day_clustered_lift": day_clustered_stats(
            sub["lift"], sub["date_idx"], seed=seed
        ),
        "day_clustered_service_rate_pct": day_clustered_stats(
            100.0 * sub["service_rate"], sub["date_idx"], seed=seed
        ),
    }


def pairwise_diff(
    df: pd.DataFrame,
    main_policy: str,
    other_policy: str,
    seed: int = 20261212,
) -> dict[str, float]:
    """Paired lift difference (main - other) on identical (date, rep) episodes."""
    main = df[df["policy"] == main_policy][["date_idx", "replication", "lift"]]
    other = df[df["policy"] == other_policy][["date_idx", "replication", "lift"]]
    merged = main.merge(
        other, on=["date_idx", "replication"], suffixes=("_main", "_other")
    )
    if merged.empty:
        return {"mean_diff": 0.0, "n_days": 0}
    diff = merged["lift_main"] - merged["lift_other"]
    stats = day_clustered_stats(diff, merged["date_idx"], seed=seed)
    return {"mean_diff": stats["mean"], **stats}


def per_day_table(df: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for (date_idx, date), sub in df.groupby(["date_idx", "date"], sort=True):
        row: dict[str, Any] = {"date_idx": int(date_idx), "date": str(date)}
        for policy, ps in sub.groupby("policy", sort=False):
            row[f"{policy}__lift"] = round(float(ps["lift"].mean()), 2)
            row[f"{policy}__service_rate_pct"] = round(
                100.0 * float(ps["service_rate"].mean()), 2
            )
            row[f"{policy}__travel_min"] = round(float(ps["travel_min"].mean()), 2)
        out.append(row)
    return out
