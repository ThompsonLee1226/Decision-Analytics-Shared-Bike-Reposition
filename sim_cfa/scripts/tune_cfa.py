"""Zero-leakage Fold-2 OOF 3-Stage Sobol/Powell/OCBA tuning and locked Fold-3 OOF evaluation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Prevent BLAS/OpenMP thread oversubscription across ProcessPoolExecutor workers
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc, spearmanr, t as student_t
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sim_cfa.config import (  # noqa: E402
    CFAParams,
    SimulationConfig,
    load_config,
    validate_weight_constraints,
)
from sim_cfa.data import Dataset, load_dataset  # noqa: E402
from sim_cfa.environment import ExogenousRealization, generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, Policy, RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode, run_episode_detailed  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
DEFAULT_OOF = ROOT / "outputs" / "gp_oof_predictions.csv"
DEFAULT_JSON = ROOT / "outputs" / "tuning_oof_results.json"
DEFAULT_CSV = ROOT / "outputs" / "fold3_locked_test.csv"
TUNED_7D_YAML = ROOT / "configs" / "tuned_7d.yaml"
TUNED_HUB_YAML = ROOT / "configs" / "tuned_hub.yaml"

FOLD2_START = "2026-04-13"
FOLD2_END = "2026-04-30"
FOLD3_START = "2026-05-06"
FOLD3_END = "2026-05-22"

TAU_D_GRID = (30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0)
TAU_L_GRID = (30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0, 180.0)
EPS_MARGIN = 0.02

# Per-worker cached state (initialized once per spawned process)
_W_CFG: SimulationConfig | None = None
_W_DS_OOF: Dataset | None = None
_W_DS_INS: Dataset | None = None
_W_REAL_CACHE: dict[tuple[str, int, int], ExogenousRealization] = {}


def _init_worker(config_path: str, oof_csv: str) -> None:
    global _W_CFG, _W_DS_OOF, _W_DS_INS, _W_REAL_CACHE
    _W_CFG = load_config(config_path)
    _W_DS_OOF = load_dataset(replace(_W_CFG.paths, gp_pred_override_csv=Path(oof_csv)))
    _W_DS_INS = None
    _W_REAL_CACHE = {}


def _get_dataset(use_oof: bool) -> Dataset:
    global _W_DS_INS
    assert _W_CFG is not None and _W_DS_OOF is not None
    if use_oof:
        return _W_DS_OOF
    if _W_DS_INS is None:
        _W_DS_INS = load_dataset(_W_CFG.paths)
    return _W_DS_INS


def _get_realization(mode: str, date_idx: int, rep: int) -> ExogenousRealization:
    assert _W_CFG is not None and _W_DS_OOF is not None
    key = (mode, date_idx, rep)
    real = _W_REAL_CACHE.get(key)
    if real is None:
        cfg_m = replace(_W_CFG, environment=replace(_W_CFG.environment, mode=mode))
        # Ground-truth exogenous realization uses actuals (identical across OOF and insample)
        real = generate_realization(_W_DS_OOF, date_idx, rep, cfg_m)
        _W_REAL_CACHE[key] = real
    return real


def _eval_fast_task(
    task: tuple[str, dict[str, Any] | None, str, list[int], list[int], bool],
) -> tuple[str, list[tuple[int, int, int, float, float, float]]]:
    """Evaluate one policy on (date_indices x reps), returning compact per-episode tuples."""
    assert _W_CFG is not None
    label, cfa_dict, mode, date_indices, reps, use_oof = task
    ds = _get_dataset(use_oof)
    env_cfg = replace(_W_CFG.environment, mode=mode)
    pol: Policy
    if cfa_dict is None:
        cfg_run = replace(_W_CFG, environment=env_cfg)
        pol = NoRepositioningPolicy(cfg_run.operations)
    else:
        cfa = CFAParams(**cfa_dict)
        cfg_run = replace(_W_CFG, environment=env_cfg, cfa=cfa)
        pol = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfa)

    out: list[tuple[int, int, int, float, float, float]] = []
    for rep in reps:
        for d_i in date_indices:
            real = _get_realization(mode, d_i, rep)
            m, _ = run_episode(ds, d_i, real, pol, cfg_run)
            out.append(
                (d_i, rep, m.satisfied_gp_demand, m.travel_min, m.wait_min, float(m.epochs))
            )
    return label, out


def _eval_detailed_task(
    task: tuple[str, dict[str, Any] | None, str, list[int], list[int], bool],
) -> tuple[str, list[dict[str, Any]]]:
    """Detailed locked-test evaluation recording per-GP (GP01 vs Non-GP01) metrics."""
    assert _W_CFG is not None
    label, cfa_dict, mode, date_indices, reps, use_oof = task
    ds = _get_dataset(use_oof)
    env_cfg = replace(_W_CFG.environment, mode=mode)
    pol: Policy
    if cfa_dict is None:
        cfg_run = replace(_W_CFG, environment=env_cfg)
        pol = NoRepositioningPolicy(cfg_run.operations)
    else:
        cfa = CFAParams(**cfa_dict)
        cfg_run = replace(_W_CFG, environment=env_cfg, cfa=cfa)
        pol = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfa)

    rows: list[dict[str, Any]] = []
    for rep in reps:
        for d_i in date_indices:
            real = _get_realization(mode, d_i, rep)
            m, _, tr = run_episode_detailed(ds, d_i, real, pol, cfg_run, record_trajectory=False)
            dem_gp = tr.gp_dem_bins.sum(axis=0)
            unmet_gp = tr.gp_unmet_bins.sum(axis=0)
            sr_gp = np.where(dem_gp > 0, (dem_gp - unmet_gp) / np.maximum(dem_gp, 1), 1.0)
            rows.append(
                {
                    "policy_label": label,
                    "mode": mode,
                    "forecast_source": "oof" if use_oof else "insample",
                    "date": ds.dates[d_i],
                    "replication": rep,
                    "total_demand": m.total_gp_demand,
                    "satisfied": m.satisfied_gp_demand,
                    "unmet": m.unmet_gp_demand,
                    "service_rate": m.service_rate,
                    "gp01_unmet": int(unmet_gp[0]),
                    "non_gp01_unmet": int(unmet_gp[1:].sum()),
                    "gp02_unmet": int(unmet_gp[1]),
                    "gp03_unmet": int(unmet_gp[2]),
                    "worst_gp_sr": float(sr_gp.min()),
                    "epochs": m.epochs,
                    "wait_min": m.wait_min,
                    "travel_min": m.travel_min,
                    "enroute_collected": m.total_collected_enroute,
                    "final_load": m.final_vehicle_load,
                    "conservation_residual": m.conservation_residual,
                }
            )
    return label, rows


def u_to_params(
    u: np.ndarray,
    tau_n: float,
    hub_mode: bool,
    gp_weight_mode: str = "uniform",
    hub_weight: float = 1.0,
) -> CFAParams:
    """Rejection-free mapping from [0, 1]^d into strict-interior CFAParams."""
    uc = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    td_idx = min(int(uc[0] * len(TAU_D_GRID)), len(TAU_D_GRID) - 1)
    tau_d = TAU_D_GRID[td_idx]

    if hub_mode:
        tl_choices = TAU_L_GRID
    else:
        tl_choices = tuple(t for t in TAU_L_GRID if t >= tau_d)
    tl_idx = min(int(uc[1] * len(tl_choices)), len(tl_choices) - 1)
    tau_l = tl_choices[tl_idx]

    phi = round(float(uc[2]), 3)
    lam = round(float(0.01 * (30.0 ** uc[3])), 4)
    c = lam * tau_n

    beta_lo = max(0.50, 2.0 * c + 0.05)
    beta_hi = 1.0 - c
    beta = round(float(beta_lo + uc[4] * (beta_hi - beta_lo)), 4)
    beta = min(beta, round(beta_hi - 1e-6, 6))

    mu_lo = 0.10
    mu_hi = beta - (2.0 * EPS_MARGIN if hub_mode else EPS_MARGIN)
    mu = round(float(mu_lo + uc[5] * max(mu_hi - mu_lo, 0.0)), 4)

    eta_lo = EPS_MARGIN
    eta_hi = min(mu, beta - c - EPS_MARGIN)
    eta = round(float(eta_lo + uc[6] * max(eta_hi - eta_lo, 0.0)), 4)
    eta = min(eta, round(eta_hi - 1e-6, 6))

    if hub_mode:
        gamma_lo = mu + EPS_MARGIN
        gamma_hi = beta - EPS_MARGIN
        gamma = round(float(gamma_lo + uc[7] * max(gamma_hi - gamma_lo, 0.0)), 4)
        gamma = min(max(gamma, round(gamma_lo + 1e-6, 6)), round(gamma_hi - 1e-6, 6))
        p = CFAParams(
            tau_l=tau_l,
            tau_d=tau_d,
            phi=phi,
            lam=lam,
            mu=mu,
            eta=eta,
            beta=beta,
            enforce_weight_order=True,
            loading_horizon_mode="shift_guarded",
            gamma_prepos=gamma,
            terminal_load_cutoff=True,
            gp_weight_mode=gp_weight_mode,
            hub_weight=hub_weight,
        )
    else:
        p = CFAParams(
            tau_l=tau_l,
            tau_d=tau_d,
            phi=phi,
            lam=lam,
            mu=mu,
            eta=eta,
            beta=beta,
            enforce_weight_order=True,
        )
    validate_weight_constraints(p, tau_n, strict_interior=True)
    return p


def params_to_u(p: CFAParams, tau_n: float, hub_mode: bool) -> np.ndarray:
    """Inverse mapping from CFAParams into [0, 1]^d for initializing anchors & local search."""
    td_idx = min(range(len(TAU_D_GRID)), key=lambda i: abs(TAU_D_GRID[i] - p.tau_d))
    u0 = (td_idx + 0.5) / len(TAU_D_GRID)
    tl_choices = TAU_L_GRID if hub_mode else tuple(t for t in TAU_L_GRID if t >= TAU_D_GRID[td_idx])
    tl_idx = min(range(len(tl_choices)), key=lambda i: abs(tl_choices[i] - p.tau_l))
    u1 = (tl_idx + 0.5) / len(tl_choices)
    u2 = float(np.clip(p.phi, 0.0, 1.0))
    u3 = float(np.clip(math.log(max(p.lam, 0.01) / 0.01) / math.log(30.0), 0.0, 1.0))

    c = p.lam * tau_n
    beta_lo = max(0.50, 2.0 * c + 0.05)
    beta_hi = 1.0 - c
    u4 = float(np.clip((p.beta - beta_lo) / max(beta_hi - beta_lo, 1e-6), 0.0, 1.0))
    mu_lo = 0.10
    mu_hi = p.beta - (2.0 * EPS_MARGIN if hub_mode else EPS_MARGIN)
    u5 = float(np.clip((p.mu - mu_lo) / max(mu_hi - mu_lo, 1e-6), 0.0, 1.0))
    eta_lo, eta_hi = EPS_MARGIN, min(p.mu, p.beta - c - EPS_MARGIN)
    u6 = float(np.clip((p.eta - eta_lo) / max(eta_hi - eta_lo, 1e-6), 0.0, 1.0))

    if hub_mode:
        gamma_lo = p.mu + EPS_MARGIN
        gamma_hi = p.beta - EPS_MARGIN
        u7 = float(np.clip((p.gamma_prepos - gamma_lo) / max(gamma_hi - gamma_lo, 1e-6), 0.0, 1.0))
        return np.array([u0, u1, u2, u3, u4, u5, u6, u7], dtype=np.float64)
    return np.array([u0, u1, u2, u3, u4, u5, u6], dtype=np.float64)


def _param_key(p: CFAParams) -> tuple[Any, ...]:
    return (
        round(p.tau_l, 2),
        round(p.tau_d, 2),
        round(p.phi, 3),
        round(p.lam, 4),
        round(p.beta, 4),
        round(p.mu, 4),
        round(p.eta, 4),
        p.loading_horizon_mode,
        round(p.gamma_prepos, 4),
        p.terminal_load_cutoff,
        p.gp_weight_mode,
        round(p.hub_weight, 3),
    )


def _domain_anchors(
    tau_n: float, hub_mode: bool, gp_weight_mode: str, hub_weight: float
) -> list[tuple[np.ndarray, CFAParams]]:
    """16 structured domain anchors spanning key frontier regions."""
    specs = [
        (60.0, 60.0, 0.50, 0.10, 0.950, 0.50, 0.45, 0.70),
        (60.0, 60.0, 0.50, 0.05, 0.985, 0.55, 0.50, 0.75),
        (60.0, 60.0, 0.50, 0.02, 0.990, 0.60, 0.55, 0.80),
        (60.0, 60.0, 0.50, 0.15, 0.960, 0.55, 0.50, 0.75),
        (45.0, 45.0, 0.50, 0.05, 0.980, 0.60, 0.55, 0.78),
        (90.0, 60.0, 0.50, 0.05, 0.980, 0.60, 0.55, 0.78),
        (90.0, 90.0, 0.50, 0.05, 0.980, 0.60, 0.55, 0.75),
        (120.0, 60.0, 0.50, 0.05, 0.980, 0.60, 0.55, 0.78),
        (120.0, 90.0, 0.50, 0.05, 0.980, 0.60, 0.55, 0.72),
        (150.0, 90.0, 0.50, 0.03, 0.985, 0.65, 0.60, 0.80),
        (60.0, 60.0, 0.25, 0.05, 0.980, 0.55, 0.50, 0.75),
        (60.0, 60.0, 0.75, 0.05, 0.980, 0.55, 0.50, 0.75),
        (60.0, 60.0, 1.00, 0.05, 0.980, 0.55, 0.50, 0.75),
        (60.0, 60.0, 0.00, 0.05, 0.980, 0.55, 0.50, 0.75),
        (60.0, 60.0, 0.50, 0.05, 0.980, 0.40, 0.35, 0.68),
        (60.0, 60.0, 0.50, 0.05, 0.980, 0.75, 0.70, 0.86),
    ]
    out: list[tuple[np.ndarray, CFAParams]] = []
    for tl, td, phi, lam, beta, mu, eta, gam in specs:
        p = CFAParams(
            tau_l=tl,
            tau_d=td,
            phi=phi,
            lam=lam,
            beta=min(beta, round(1.0 - lam * tau_n - 1e-4, 4)),
            mu=mu,
            eta=eta,
            enforce_weight_order=True,
            loading_horizon_mode="shift_guarded" if hub_mode else "window",
            gamma_prepos=gam if hub_mode else 0.0,
            terminal_load_cutoff=hub_mode,
            gp_weight_mode=gp_weight_mode if hub_mode else "uniform",
            hub_weight=hub_weight if hub_mode else 1.0,
        )
        validate_weight_constraints(p, tau_n, strict_interior=True)
        out.append((params_to_u(p, tau_n, hub_mode), p))
    return out


def _get_nrp_lookup(
    pool: ProcessPoolExecutor,
    date_indices: list[int],
    reps: list[int],
    cache: dict[tuple[int, int], int],
) -> None:
    missing_reps = [r for r in reps if any((d, r) not in cache for d in date_indices)]
    if not missing_reps:
        return
    tasks = [("NRP", None, "poisson_mc", date_indices, [r], True) for r in missing_reps]
    for _, rows in pool.map(_eval_fast_task, tasks):
        for d_i, r_i, sat, _, _, _ in rows:
            cache[(d_i, r_i)] = sat


def _eval_batch_lifts(
    pool: ProcessPoolExecutor,
    cands: list[tuple[str, CFAParams]],
    date_indices: list[int],
    reps: list[int],
    nrp_cache: dict[tuple[int, int], int],
) -> dict[str, dict[str, Any]]:
    _get_nrp_lookup(pool, date_indices, reps, nrp_cache)
    tasks = [
        (lbl, asdict(p), "poisson_mc", date_indices, reps, True)
        for lbl, p in cands
    ]
    out: dict[str, dict[str, Any]] = {}
    for lbl, rows in pool.map(_eval_fast_task, tasks):
        rep_lifts: dict[int, list[float]] = {r: [] for r in reps}
        rep_trvs: dict[int, list[float]] = {r: [] for r in reps}
        rep_waits: dict[int, list[float]] = {r: [] for r in reps}
        for d_i, r_i, sat, trv, wt, _ in rows:
            rep_lifts[r_i].append(float(sat - nrp_cache[(d_i, r_i)]))
            rep_trvs[r_i].append(trv)
            rep_waits[r_i].append(wt)
        per_rep_mean = {r: float(np.mean(vals)) for r, vals in rep_lifts.items()}
        per_rep_trv = {r: float(np.mean(vals)) for r, vals in rep_trvs.items()}
        per_rep_wait = {r: float(np.mean(vals)) for r, vals in rep_waits.items()}
        out[lbl] = {
            "mean_lift": float(np.mean(list(per_rep_mean.values()))),
            "rep_lifts": per_rep_mean,
            "rep_travels": per_rep_trv,
            "rep_waits": per_rep_wait,
            "mean_travel": float(np.mean(list(per_rep_trv.values()))),
            "mean_wait": float(np.mean(list(per_rep_wait.values()))),
        }
    return out


def _run_track(
    track_name: str,
    pool: ProcessPoolExecutor,
    fold2_idx: list[int],
    tau_n: float,
    hub_mode: bool,
    gp_weight_mode: str,
    hub_weight: float,
    nrp_cache: dict[tuple[int, int], int],
    seed: int,
    sobol_n: int = 128,
    stage1_reps: int = 3,
    powell_basins: int = 5,
    powell_maxfev: int = 24,
    powell_reps: int = 5,
    ocba_top_m: int = 16,
    ocba_budget: int = 400,
    ocba_max_reps: int = 40,
) -> dict[str, Any]:
    """Run Stage 1 (Sobol) -> Stage 2a (Powell) -> Stage 2b (OCBA) strictly on Fold 2 OOF."""
    t_track = time.perf_counter()
    dim = 8 if hub_mode else 7
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    sobol_u = sampler.random(sobol_n)

    anchors = _domain_anchors(tau_n, hub_mode, gp_weight_mode, hub_weight)
    seen_keys: set[tuple[Any, ...]] = set()
    stage1_pool: list[tuple[str, np.ndarray, CFAParams]] = []

    def add_cand(prefix: str, u_vec: np.ndarray, p: CFAParams) -> None:
        k = _param_key(p)
        if k not in seen_keys:
            seen_keys.add(k)
            stage1_pool.append((f"{prefix}{len(stage1_pool):03d}", u_vec, p))

    for u_a, p_a in anchors:
        add_cand("ANC", u_a, p_a)
    for u_s in sobol_u:
        p_s = u_to_params(u_s, tau_n, hub_mode, gp_weight_mode, hub_weight)
        add_cand("SOB", u_s, p_s)

    # ---- Stage 1: Global Sobol + Anchor Screening ----
    t1 = time.perf_counter()
    s1_reps = list(range(stage1_reps))
    s1_evals = _eval_batch_lifts(
        pool, [(lbl, p) for lbl, _, p in stage1_pool], fold2_idx, s1_reps, nrp_cache
    )
    s1_records = []
    for lbl, u_vec, p in stage1_pool:
        ev = s1_evals[lbl]
        s1_records.append(
            {
                "id": lbl,
                "u": u_vec,
                "params": p,
                "mean_lift": ev["mean_lift"],
                "mean_travel": ev["mean_travel"],
                "mean_wait": ev["mean_wait"],
            }
        )
    s1_records.sort(key=lambda r: (r["mean_lift"], -r["mean_travel"] * 1e-4), reverse=True)

    # Spearman global sensitivity correlations on Stage 1
    p_names = ["tau_d", "tau_l", "phi", "lam", "beta", "mu", "eta"] + (
        ["gamma_prepos"] if hub_mode else []
    )
    lifts_vec = np.array([r["mean_lift"] for r in s1_records], dtype=np.float64)
    sens = {}
    for pname in p_names:
        vals = np.array([getattr(r["params"], pname) for r in s1_records], dtype=np.float64)
        rho_s, pval_s = spearmanr(vals, lifts_vec)
        sens[pname] = {
            "spearman_r": round(float(rho_s), 4) if np.isfinite(rho_s) else 0.0,
            "p_value": round(float(pval_s), 4) if np.isfinite(pval_s) else 1.0,
        }
    print(
        f"[{track_name}] Stage 1 ({len(s1_records)} cands x {stage1_reps}r) done in "
        f"{time.perf_counter() - t1:.1f}s | Best lift={s1_records[0]['mean_lift']:+.2f}"
    )

    # ---- Stage 2a: Local Powell refinement from top distinct basins ----
    t2a = time.perf_counter()
    basins: list[dict[str, Any]] = []
    for rec in s1_records:
        if all(float(np.linalg.norm(rec["u"] - b["u"])) > 0.25 for b in basins):
            basins.append(rec)
        if len(basins) >= powell_basins:
            break

    p_reps = list(range(powell_reps))
    _get_nrp_lookup(pool, fold2_idx, p_reps, nrp_cache)
    eval_memo: dict[tuple[Any, ...], tuple[float, float, float]] = {}
    powell_discovered: list[tuple[np.ndarray, CFAParams, float, float]] = []

    def eval_single_u(u_raw: np.ndarray) -> float:
        u_clip = np.clip(u_raw, 0.0, 1.0)
        p_cand = u_to_params(u_clip, tau_n, hub_mode, gp_weight_mode, hub_weight)
        k = _param_key(p_cand)
        if k in eval_memo:
            return -eval_memo[k][0]
        # Parallelize across the 14 Fold-2 dates so each Powell eval uses all workers!
        chunks = [fold2_idx[i::min(14, len(fold2_idx))] for i in range(min(14, len(fold2_idx)))]
        tasks = [
            (f"P{i}", asdict(p_cand), "poisson_mc", ch, p_reps, True)
            for i, ch in enumerate(chunks)
        ]
        lifts_ep, trvs, waits = [], [], []
        for _, rows in pool.map(_eval_fast_task, tasks):
            for d_i, r_i, sat, trv, wt, _ in rows:
                lifts_ep.append(float(sat - nrp_cache[(d_i, r_i)]))
                trvs.append(trv)
                waits.append(wt)
        ml = float(np.mean(lifts_ep))
        mt = float(np.mean(trvs))
        mw = float(np.mean(waits))
        eval_memo[k] = (ml, mt, mw)
        powell_discovered.append((u_clip, p_cand, ml, mt))
        return -ml

    for b_idx, basin in enumerate(basins):
        minimize(
            eval_single_u,
            x0=basin["u"].copy(),
            method="Powell",
            bounds=[(0.0, 1.0)] * dim,
            options={"maxfev": powell_maxfev, "xtol": 0.04, "ftol": 0.15},
        )
    powell_discovered.sort(key=lambda x: (x[2], -x[3] * 1e-4), reverse=True)
    print(
        f"[{track_name}] Stage 2a (Powell {len(basins)} basins, {len(eval_memo)} unique evals "
        f"x {powell_reps}r) done in {time.perf_counter() - t2a:.1f}s | "
        f"Best lift={powell_discovered[0][2]:+.2f}"
    )

    # ---- Stage 2b: OCBA Ranking & Selection (Luo et al. 2022 Sec 4.4) ----
    t2b = time.perf_counter()
    finalist_map: dict[tuple[Any, ...], tuple[str, CFAParams]] = {}

    def add_finalist(tag: str, p: CFAParams) -> None:
        k = _param_key(p)
        if k not in finalist_map and len(finalist_map) < ocba_top_m:
            finalist_map[k] = (tag, p)

    # Always include baseline anchor (or hub baseline) in the OCBA race
    add_finalist("ANCHOR_BASE", anchors[0][1])
    for idx_p, (_, p_p, _, _) in enumerate(powell_discovered):
        add_finalist(f"POW{idx_p:02d}", p_p)
        if len(finalist_map) >= ocba_top_m - 4:
            break
    for rec in s1_records:
        add_finalist(rec["id"], rec["params"])
        if len(finalist_map) >= ocba_top_m:
            break

    finalists = list(finalist_map.values())
    n_fin = len(finalists)
    n0 = powell_reps
    ocba_reps_list = list(range(n0))
    init_eval = _eval_batch_lifts(pool, finalists, fold2_idx, ocba_reps_list, nrp_cache)

    # rep_obs[i] = list of replication-level 14-day mean lifts/travels/waits for finalist i
    rep_obs: list[list[float]] = [
        [init_eval[lbl]["rep_lifts"][r] for r in ocba_reps_list] for lbl, _ in finalists
    ]
    travel_obs: list[list[float]] = [
        [init_eval[lbl]["rep_travels"][r] for r in ocba_reps_list] for lbl, _ in finalists
    ]
    wait_obs: list[list[float]] = [
        [init_eval[lbl]["rep_waits"][r] for r in ocba_reps_list] for lbl, _ in finalists
    ]

    def _compute_apcs() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
        means_v = np.array([float(np.mean(obs)) for obs in rep_obs], dtype=np.float64)
        stds_v = np.array(
            [float(np.std(obs, ddof=1)) if len(obs) > 1 else 1.0 for obs in rep_obs],
            dtype=np.float64,
        )
        stds_v = np.maximum(stds_v, 1e-3)
        n_v = np.array([len(obs) for obs in rep_obs], dtype=np.int64)
        b_i = int(np.argmax(means_v))
        z_list = [
            (means_v[b_i] - means_v[i])
            / math.sqrt(stds_v[b_i] ** 2 / n_v[b_i] + stds_v[i] ** 2 / n_v[i])
            for i in range(n_fin)
            if i != b_i
        ]
        apcs_v = float(1.0 - sum(float(norm.cdf(-z)) for z in z_list))
        return means_v, stds_v, n_v, b_i, apcs_v

    total_used = n_fin * n0
    delta_budget = 40
    apcs = 0.0
    ocba_rounds = 0

    while total_used < ocba_budget:
        means, stds, n_curr, best_i, apcs = _compute_apcs()
        deltas = np.maximum(means[best_i] - means, 1e-4)
        if apcs >= 0.95 and n_curr[best_i] >= 15:
            break

        # Exact OCBA target allocation
        weights = np.zeros(n_fin, dtype=np.float64)
        for i in range(n_fin):
            if i != best_i:
                weights[i] = (stds[i] / deltas[i]) ** 2
        other = np.arange(n_fin) != best_i
        weights[best_i] = stds[best_i] * math.sqrt(
            float(np.sum((weights[other] ** 2) / (stds[other] ** 2)))
        )

        # Respect ocba_max_reps cap
        cap_mask = n_curr < ocba_max_reps
        if not cap_mask.any():
            break
        weights = np.where(cap_mask, weights, 0.0)
        if weights.sum() <= 0.0:
            break

        step_b = min(delta_budget, ocba_budget - total_used)
        target_total = total_used + step_b
        target_n = np.maximum(
            n_curr, np.round(weights / weights.sum() * target_total).astype(np.int64)
        )
        target_n = np.minimum(target_n, ocba_max_reps)
        add_n = target_n - n_curr
        if add_n.sum() == 0:
            order_m = np.argsort(-means)
            for idx_m in order_m[:2]:
                if n_curr[idx_m] < ocba_max_reps:
                    add_n[idx_m] += 2
        if add_n.sum() == 0:
            break

        while int(add_n.sum()) > step_b:
            dec_idx = int(np.argmax(add_n))
            add_n[dec_idx] -= 1

        max_new_rep = int(np.max(n_curr + add_n))
        _get_nrp_lookup(pool, fold2_idx, list(range(max_new_rep)), nrp_cache)

        tasks = []
        for i, (lbl, p) in enumerate(finalists):
            if add_n[i] > 0:
                p_dict = asdict(p)
                for r_new in range(int(n_curr[i]), int(n_curr[i] + add_n[i])):
                    tasks.append((lbl, p_dict, "poisson_mc", fold2_idx, [r_new], True))

        lbl_to_idx = {lbl: i for i, (lbl, _) in enumerate(finalists)}
        for lbl, rows in pool.map(_eval_fast_task, tasks):
            idx_f = lbl_to_idx[lbl]
            by_rep_l: dict[int, list[float]] = {}
            by_rep_t: dict[int, list[float]] = {}
            by_rep_w: dict[int, list[float]] = {}
            for d_i, r_i, sat, trv, wt, _ in rows:
                by_rep_l.setdefault(r_i, []).append(float(sat - nrp_cache[(d_i, r_i)]))
                by_rep_t.setdefault(r_i, []).append(trv)
                by_rep_w.setdefault(r_i, []).append(wt)
            for r_i in sorted(by_rep_l):
                rep_obs[idx_f].append(float(np.mean(by_rep_l[r_i])))
                travel_obs[idx_f].append(float(np.mean(by_rep_t[r_i])))
                wait_obs[idx_f].append(float(np.mean(by_rep_w[r_i])))

        total_used += int(add_n.sum())
        ocba_rounds += 1

    # Recompute APCS once after exiting loop so it reflects the full OCBA budget
    _, _, _, _, apcs = _compute_apcs()

    # Final OCBA summary using all accumulated replications
    ocba_table = []
    for i, (lbl, p) in enumerate(finalists):
        arr = np.array(rep_obs[i], dtype=np.float64)
        se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        ocba_table.append(
            {
                "id": lbl,
                "n_reps": int(len(arr)),
                "mean_lift": round(float(arr.mean()), 3),
                "rep_se": round(se, 3),
                "mean_travel": round(float(np.mean(travel_obs[i])), 1),
                "mean_wait": round(float(np.mean(wait_obs[i])), 1),
                "params": asdict(p),
            }
        )
    ocba_table.sort(key=lambda r: (r["mean_lift"], -r["mean_travel"] * 1e-4), reverse=True)
    winner = CFAParams(**ocba_table[0]["params"])
    print(
        f"[{track_name}] Stage 2b (OCBA {ocba_rounds} rounds, budget={total_used}, "
        f"APCS={apcs:.3f}) done in {time.perf_counter() - t2b:.1f}s | "
        f"Winner {ocba_table[0]['id']}: lift={ocba_table[0]['mean_lift']:+.2f} "
        f"(SE={ocba_table[0]['rep_se']:.2f}, n={ocba_table[0]['n_reps']})"
    )

    return {
        "track": track_name,
        "dim": dim,
        "elapsed_sec": round(time.perf_counter() - t_track, 2),
        "stage1_count": len(s1_records),
        "stage1_spearman": sens,
        "stage1_top5": [
            {
                "id": r["id"],
                "mean_lift": round(r["mean_lift"], 3),
                "mean_travel": round(r["mean_travel"], 1),
                "params": asdict(r["params"]),
            }
            for r in s1_records[:5]
        ],
        "stage2a_unique_evals": len(eval_memo),
        "stage2b_ocba_rounds": ocba_rounds,
        "stage2b_budget_used": total_used,
        "stage2b_apcs": round(apcs, 4),
        "ocba_ranking": ocba_table,
        "winner": asdict(winner),
    }


def _paired_day_stats(
    df_pol: pd.DataFrame, df_ref: pd.DataFrame, n_boot: int = 10000, seed: int = 20261202
) -> dict[str, float]:
    """Day-clustered paired bootstrap 95% CI and paired t-test p-value across the 14 Fold-3 days."""
    m = df_pol[["date", "replication", "satisfied"]].merge(
        df_ref[["date", "replication", "satisfied"]],
        on=["date", "replication"],
        suffixes=("_p", "_r"),
        validate="1:1",
    )
    m["diff"] = m["satisfied_p"] - m["satisfied_r"]
    day_diffs = m.groupby("date")["diff"].mean().to_numpy(dtype=np.float64)
    n_days = len(day_diffs)
    mean_d = float(day_diffs.mean())
    std_d = float(day_diffs.std(ddof=1)) if n_days > 1 else 0.0
    se_d = std_d / math.sqrt(n_days) if n_days > 1 else 0.0
    if se_d > 1e-12:
        t_stat = mean_d / se_d
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=n_days - 1))
    else:
        p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_means = day_diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": round(mean_d, 2),
        "day_se": round(se_d, 2),
        "ci95_lo": round(float(ci_lo), 2),
        "ci95_hi": round(float(ci_hi), 2),
        "p_value": round(p_val, 6),
    }


def _summarize_locked_suite(
    rows: list[dict[str, Any]], policy_order: list[str]
) -> dict[str, dict[str, Any]]:
    df_all = pd.DataFrame(rows)
    df_nrp = df_all[df_all["policy_label"] == "NRP"]
    df_def = df_all[df_all["policy_label"] == "CFA_constrained_default"]
    out: dict[str, dict[str, Any]] = {}

    for lbl in policy_order:
        df = df_all[df_all["policy_label"] == lbl]
        entry: dict[str, Any] = {
            "n_episodes": int(len(df)),
            "mean_demand": round(float(df["total_demand"].mean()), 2),
            "mean_satisfied": round(float(df["satisfied"].mean()), 2),
            "mean_unmet": round(float(df["unmet"].mean()), 2),
            "mean_service_rate_pct": round(100.0 * float(df["service_rate"].mean()), 2),
            "gp01_unmet": round(float(df["gp01_unmet"].mean()), 2),
            "non_gp01_unmet": round(float(df["non_gp01_unmet"].mean()), 2),
            "gp02_unmet": round(float(df["gp02_unmet"].mean()), 2),
            "gp03_unmet": round(float(df["gp03_unmet"].mean()), 2),
            "worst_gp_sr_pct": round(100.0 * float(df["worst_gp_sr"].mean()), 2),
            "travel_min": round(float(df["travel_min"].mean()), 1),
            "wait_min": round(float(df["wait_min"].mean()), 1),
            "epochs": round(float(df["epochs"].mean()), 1),
            "enroute_collected": round(float(df["enroute_collected"].mean()), 1),
            "final_load": round(float(df["final_load"].mean()), 2),
            "max_abs_conservation_residual": int(df["conservation_residual"].abs().max()),
        }
        if lbl != "NRP":
            entry["vs_nrp"] = _paired_day_stats(df, df_nrp)
            entry["gp01_relief"] = round(
                float(df_nrp["gp01_unmet"].mean() - df["gp01_unmet"].mean()), 2
            )
            entry["non_gp01_relief"] = round(
                float(df_nrp["non_gp01_unmet"].mean() - df["non_gp01_unmet"].mean()), 2
            )
        if lbl not in ("NRP", "CFA_constrained_default"):
            entry["vs_default"] = _paired_day_stats(df, df_def)
        out[lbl] = entry
    return out


def _write_tuned_yaml(base_yaml: Path, out_yaml: Path, cfa: CFAParams, comment: str) -> None:
    raw = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    raw["cfa"] = asdict(cfa)
    header = f"# {comment}\n"
    out_yaml.write_text(
        header + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--oof-csv", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--sobol-n", type=int, default=128)
    parser.add_argument("--ocba-budget", type=int, default=400)
    parser.add_argument("--test-mc-reps", type=int, default=30)
    parser.add_argument("--hub-weight-mode", type=str, default="uniform")
    parser.add_argument("--hub-weight", type=float, default=1.0)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    ds = load_dataset(replace(cfg.paths, gp_pred_override_csv=args.oof_csv))

    fold2_idx = [i for i, d in enumerate(ds.dates) if FOLD2_START <= d <= FOLD2_END]
    fold3_idx = [i for i, d in enumerate(ds.dates) if FOLD3_START <= d <= FOLD3_END]
    assert len(fold2_idx) == 14 and len(fold3_idx) == 14
    tau_n = cfg.operations.tau_n

    print(
        f"Zero-leakage OOF Split: Val Fold-2={len(fold2_idx)}d ({FOLD2_START}..{FOLD2_END}), "
        f"Locked Test Fold-3={len(fold3_idx)}d ({FOLD3_START}..{FOLD3_END}), "
        f"workers={args.workers}, hub_opt_c=({args.hub_weight_mode}, w={args.hub_weight})"
    )

    nrp_fold2_cache: dict[tuple[int, int], int] = {}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.config.resolve()), str(args.oof_csv.resolve())),
    ) as pool:
        track1 = _run_track(
            track_name="Track1_7D_Standard",
            pool=pool,
            fold2_idx=fold2_idx,
            tau_n=tau_n,
            hub_mode=False,
            gp_weight_mode="uniform",
            hub_weight=1.0,
            nrp_cache=nrp_fold2_cache,
            seed=20261201,
            sobol_n=args.sobol_n,
            ocba_budget=args.ocba_budget,
        )
        track2 = _run_track(
            track_name="Track2_8D_CoreHub",
            pool=pool,
            fold2_idx=fold2_idx,
            tau_n=tau_n,
            hub_mode=True,
            gp_weight_mode=args.hub_weight_mode,
            hub_weight=args.hub_weight,
            nrp_cache=nrp_fold2_cache,
            seed=20261202,
            sobol_n=args.sobol_n,
            ocba_budget=args.ocba_budget,
        )

        # ---- Stage 3: Locked Fold-3 OOF Test (Evaluated ONCE!) + Leakage Audit ----
        t3 = time.perf_counter()
        tuned_7d = CFAParams(**track1["winner"])
        tuned_hub = CFAParams(**track2["winner"])
        hw08_ref = CFAParams(
            tau_l=60.0,
            tau_d=60.0,
            phi=0.5,
            lam=0.1,
            beta=1.0,
            mu=0.2,
            eta=0.5,
            enforce_weight_order=False,
        )
        bench_list: list[tuple[str, CFAParams | None]] = [
            ("NRP", None),
            ("CFA_HW08_Q20_ref", hw08_ref),
            ("CFA_constrained_default", cfg.cfa),
            ("Tuned_7D_CFA", tuned_7d),
            ("Tuned_CoreHub_CFA", tuned_hub),
        ]
        pol_order = [lbl for lbl, _ in bench_list]

        def run_fold3_parallel(mode: str, n_reps: int, use_oof: bool) -> list[dict[str, Any]]:
            reps_list = list(range(n_reps))
            tasks = []
            for lbl, p in bench_list:
                d_arg = None if p is None else asdict(p)
                for d_i in fold3_idx:
                    tasks.append((lbl, d_arg, mode, [d_i], reps_list, use_oof))
            rows_all: list[dict[str, Any]] = []
            for _, rows in pool.map(_eval_detailed_task, tasks):
                rows_all.extend(rows)
            return rows_all

        print(
            f"\nStage 3: Locked Fold-3 Test (14d x {args.test_mc_reps} MC reps + Hist 1 rep, "
            f"OOF & insample leakage audit)..."
        )
        f3_oof_mc = run_fold3_parallel("poisson_mc", args.test_mc_reps, use_oof=True)
        f3_oof_hi = run_fold3_parallel("historical_replay", 1, use_oof=True)
        f3_ins_mc = run_fold3_parallel("poisson_mc", args.test_mc_reps, use_oof=False)
        f3_ins_hi = run_fold3_parallel("historical_replay", 1, use_oof=False)
        print(f"Stage 3 completed in {time.perf_counter() - t3:.1f}s.")

    locked_summary = {
        "fold3_oof_poisson_mc": _summarize_locked_suite(f3_oof_mc, pol_order),
        "fold3_oof_historical_replay": _summarize_locked_suite(f3_oof_hi, pol_order),
        "fold3_insample_poisson_mc": _summarize_locked_suite(f3_ins_mc, pol_order),
        "fold3_insample_historical_replay": _summarize_locked_suite(f3_ins_hi, pol_order),
    }

    for suite_name, table in locked_summary.items():
        print(f"\n=== {suite_name} ===")
        for lbl in pol_order:
            s = table[lbl]
            v_nrp = s.get("vs_nrp")
            lift_s = (
                f"lift={v_nrp['mean_diff']:+6.2f} [{v_nrp['ci95_lo']:+.1f},{v_nrp['ci95_hi']:+.1f}]"
                if v_nrp
                else "baseline"
            )
            v_def = s.get("vs_default")
            d_s = f" vsDef={v_def['mean_diff']:+5.2f}(p={v_def['p_value']:.3f})" if v_def else ""
            print(
                f"  {lbl:24s}: sat={s['mean_satisfied']:6.2f} ({s['mean_service_rate_pct']:5.2f}%) | "
                f"{lift_s:26s}{d_s} | GP01_U={s['gp01_unmet']:5.1f} Non1_U={s['non_gp01_unmet']:5.1f} | "
                f"trv={s['travel_min']:5.1f}m wt={s['wait_min']:4.1f}m fl={s['final_load']:4.1f} "
                f"res={s['max_abs_conservation_residual']}"
            )

    # Save tuned YAML configs & JSON/CSV artifacts
    _write_tuned_yaml(
        args.config,
        TUNED_7D_YAML,
        tuned_7d,
        "Track 1: Standard 7D Rolling CFA tuned strictly on Fold 2 OOF (2026-04-13..2026-04-30)",
    )
    _write_tuned_yaml(
        args.config,
        TUNED_HUB_YAML,
        tuned_hub,
        "Track 2: Core-Hub Enhanced 8D CFA tuned strictly on Fold 2 OOF (2026-04-13..2026-04-30)",
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": {
            "val_fold2": [FOLD2_START, FOLD2_END],
            "locked_test_fold3": [FOLD3_START, FOLD3_END],
            "oof_csv": str(args.oof_csv),
            "test_mc_reps": args.test_mc_reps,
        },
        "track1_7d_standard": track1,
        "track2_8d_core_hub": track2,
        "locked_fold3_benchmarks": locked_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(f3_oof_mc + f3_oof_hi + f3_ins_mc + f3_ins_hi).to_csv(args.out_csv, index=False)
    print(
        f"\nSaved artifacts ({time.perf_counter() - t0:.1f}s total):\n"
        f"  JSON: {args.out_json}\n  CSV:  {args.out_csv}\n"
        f"  YAML: {TUNED_7D_YAML}, {TUNED_HUB_YAML}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
