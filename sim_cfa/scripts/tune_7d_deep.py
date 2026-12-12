"""Run only the deep standard-7D Sobol/Powell/OCBA track on Fold 2 OOF."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import eval_7d_fold3 as base
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc, spearmanr
import tune_cfa as tune
import train_7d

TUNED = tune.TUNED_7D_YAML.with_name("tuned_7d_deep.yaml")
REPORT = tune.DEFAULT_JSON.with_name("tuning_oof_7d_deep.json")
TRACK = dict(track_name="standard_7d", hub_mode=False, gp_weight_mode="uniform", hub_weight=1.0,
             seed=20261201, sobol_n=512, stage1_reps=5, powell_basins=12, powell_maxfev=40,
             powell_reps=8, ocba_top_m=32, ocba_budget=1200, ocba_max_reps=80)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def staged_path(target):
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def write_json(path, data):
    with staged_path(path) as staged:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
        staged.replace(path)


def input_provenance(workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    effective = dict(TRACK, workers=workers, config=str(tune.DEFAULT_CONFIG),
                     oof_csv=str(tune.DEFAULT_OOF), use_oof=True, mode="poisson_mc", train_fold="fold2")
    config_bytes = json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()
    oof_hash = train_7d.sha256_file(tune.DEFAULT_OOF)
    baseline = read_json(base.archive.RL_OUT / train_7d.PROVENANCE_NAME)
    if oof_hash != baseline["oof_sha256"]:
        raise ValueError("OCBA OOF SHA-256 differs from the archived 7D baseline")
    return dict(effective_config=effective, config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                sim_config_sha256=train_7d.sha256_file(tune.DEFAULT_CONFIG), oof_sha256=oof_hash)


def check_track(track, params):
    ranking = track["ocba_ranking"]
    reps = [row["n_reps"] for row in ranking]
    if ((track["track"], track["dim"]) != (TRACK["track_name"], 7)
            or len(ranking) != TRACK["ocba_top_m"]
            or not (params == track["winner"] == ranking[0]["params"])
            or not all(TRACK["powell_reps"] <= n <= TRACK["ocba_max_reps"] for n in reps)
            or not (sum(reps) == track["stage2b_budget_used"] == TRACK["ocba_budget"])):
        raise ValueError("Deep OCBA winner, ranking or realized allocation disagrees with its configuration")


def screen_candidates(pool, dates, tau_n, nrp):
    anchors = tune._domain_anchors(tau_n, False, "uniform", 1.0)
    sobol = qmc.Sobol(d=7, scramble=True, seed=TRACK["seed"]).random(TRACK["sobol_n"])
    candidates = {}
    for prefix, points in (("ANC", anchors), ("SOB", ((u, tune.u_to_params(u, tau_n, False)) for u in sobol))):
        for u, p in points:
            train_7d.validate_standard_7d(p, tau_n)
            key = tune._param_key(p)
            if key not in candidates:
                candidates[key] = (f"{prefix}{len(candidates):03d}", u, p)
    scores = tune._eval_batch_lifts(pool, [(label, p) for label, _, p in candidates.values()],
                                    dates, list(range(TRACK["stage1_reps"])), nrp)
    ranked = sorted(candidates.values(), key=lambda r: (-scores[r[0]]["mean_lift"], scores[r[0]]["mean_travel"]))
    lifts = [scores[label]["mean_lift"] for label, _, _ in ranked]
    sensitivity = {}
    for name in ("tau_d", "tau_l", "phi", "lam", "beta", "mu", "eta"):
        rho, prob = spearmanr([getattr(p, name) for _, _, p in ranked], lifts)
        sensitivity[name] = dict(spearman_r=round(float(rho), 4) if np.isfinite(rho) else 0.0,
                                 p_value=round(float(prob), 4) if np.isfinite(prob) else 1.0)
    top5 = [dict(id=label, mean_lift=round(scores[label]["mean_lift"], 3),
                 mean_travel=round(scores[label]["mean_travel"], 1), params=asdict(p))
            for label, _, p in ranked[:5]]
    return ranked, anchors[0][1], dict(stage1_count=len(ranked), stage1_spearman=sensitivity, stage1_top5=top5)


def refine_candidates(pool, dates, tau_n, nrp, ranked):
    basins = []
    for _, u, _ in ranked:
        if all(np.linalg.norm(u - other) > 0.25 for other in basins):
            basins.append(u)
        if len(basins) == TRACK["powell_basins"]:
            break
    reps = list(range(TRACK["powell_reps"]))
    tune._get_nrp_lookup(pool, dates, reps, nrp)
    memo = {}

    def objective(u):
        p = tune.u_to_params(np.clip(u, 0.0, 1.0), tau_n, False)
        train_7d.validate_standard_7d(p, tau_n)
        key = tune._param_key(p)
        if key not in memo:
            tasks = [(f"P{i}", asdict(p), "poisson_mc", [d], reps, True) for i, d in enumerate(dates)]
            rows = [row for _, batch in pool.map(tune._eval_fast_task, tasks) for row in batch]
            lift = float(np.mean([sat - nrp[d, r] for d, r, sat, _, _, _ in rows]))
            travel = float(np.mean([row[3] for row in rows]))
            memo[key] = (p, lift, travel)
        return -memo[key][1]

    for u in basins:
        minimize(objective, u.copy(), method="Powell", bounds=[(0.0, 1.0)] * 7,
                 options=dict(maxfev=TRACK["powell_maxfev"], xtol=0.04, ftol=0.15))
    return sorted(memo.values(), key=lambda r: (-r[1], r[2]))


def select_finalists(anchor, refined, ranked):
    finalists = {tune._param_key(anchor): ("ANCHOR_BASE", anchor)}
    limit = TRACK["ocba_top_m"]
    for i, (p, _, _) in enumerate(refined):
        finalists.setdefault(tune._param_key(p), (f"POW{i:02d}", p))
        if len(finalists) >= limit - 4:
            break
    for label, _, p in ranked:
        finalists.setdefault(tune._param_key(p), (label, p))
        if len(finalists) == limit:
            break
    return list(finalists.values())


def allocate_ocba(counts, weights, batch, cap):
    """Allocate this entire batch without giving a candidate more than its remaining capacity."""
    room = cap - counts
    if (room < 0).any() or not 0 < batch <= room.sum():
        raise ValueError(f"OCBA batch {batch} exceeds available capacity {room.tolist()}")
    target_total = int(counts.sum()) + batch
    active_weights = np.where(room > 0, weights, 0.0)
    targets = active_weights / active_weights.sum() * target_total
    additions = np.clip(np.rint(targets).astype(int) - counts, 0, room)
    # Keep the original rounded allocation and trimming rule. Redistribute any remainder
    # one replication at a time among eligible candidates, using their OCBA target deficits.
    while additions.sum() > batch:
        additions[np.argmax(additions)] -= 1
    while additions.sum() < batch:
        eligible = np.flatnonzero(additions < room)
        current = counts + additions
        available_total = target_total - current[additions == room].sum()
        target = weights[eligible] / weights[eligible].sum() * available_total
        additions[eligible[np.argmax(target - current[eligible])]] += 1
    return additions


def rank_ocba(pool, dates, tau_n, nrp, finalists):
    cap, budget = TRACK["ocba_max_reps"], TRACK["ocba_budget"]
    initial = TRACK["powell_reps"]
    n = len(finalists)
    if n != TRACK["ocba_top_m"] or not n * initial <= budget <= n * cap:
        raise ValueError(f"Infeasible OCBA budget {budget} for {n} finalists with {initial}..{cap} reps")
    for _, p in finalists:
        train_7d.validate_standard_7d(p, tau_n)
    obs = {label: [] for label, _ in finalists}

    def collect(additions):
        tasks = []
        for (label, p), amount in zip(finalists, additions):
            start = len(obs[label])
            tasks.extend((label, asdict(p), "poisson_mc", dates, [rep], True)
                         for rep in range(start, start + amount))
        reps = sorted({task[4][0] for task in tasks})
        tune._get_nrp_lookup(pool, dates, reps, nrp)
        for label, rows in pool.map(tune._eval_fast_task, tasks):
            obs[label].append((np.mean([sat - nrp[d, r] for d, r, sat, _, _, _ in rows]),
                               np.mean([row[3] for row in rows]), np.mean([row[4] for row in rows])))

    collect([initial] * n)
    rounds = 0
    while True:
        lifts = [np.asarray(records)[:, 0] for records in obs.values()]
        counts = np.array([len(x) for x in lifts])
        means = np.array([x.mean() for x in lifts])
        stds = np.maximum([x.std(ddof=1) for x in lifts], 1e-3)
        best = int(means.argmax())
        other = np.arange(n) != best
        remaining = budget - int(counts.sum())
        if remaining == 0:
            break
        gaps = np.maximum(means[best] - means, 1e-4)
        weights = (stds / gaps) ** 2
        weights[best] = stds[best] * np.sqrt(np.sum((weights[other] / stds[other]) ** 2))
        collect(allocate_ocba(counts, weights, min(40, remaining), cap))
        rounds += 1

    variances = stds**2 / counts
    z = (means[best] - means[other]) / np.sqrt(variances[best] + variances[other])
    apcs = 1.0 - float(norm.cdf(-z).sum())
    ranking = []
    for label, p in finalists:
        lift, travel, wait = np.asarray(obs[label]).T
        ranking.append(dict(id=label, n_reps=len(lift), mean_lift=round(float(lift.mean()), 3),
                            rep_se=round(float(lift.std(ddof=1) / np.sqrt(len(lift))), 3),
                            mean_travel=round(float(travel.mean()), 1), mean_wait=round(float(wait.mean()), 1),
                            params=asdict(p)))
    ranking.sort(key=lambda r: (-r["mean_lift"], r["mean_travel"]))
    return dict(stage2b_ocba_rounds=rounds, stage2b_budget_used=int(counts.sum()),
                stage2b_apcs=round(apcs, 4), ocba_ranking=ranking, winner=ranking[0]["params"])


def run_track(pool, dates, tau_n):
    start = time.perf_counter()
    nrp = {}
    ranked, anchor, stats = screen_candidates(pool, dates, tau_n, nrp)
    print(f"Fold 2 Sobol + anchors: {len(ranked)} candidates", flush=True)
    refined = refine_candidates(pool, dates, tau_n, nrp, ranked)
    print(f"Powell: {len(refined)} distinct evaluations", flush=True)
    finalists = select_finalists(anchor, refined, ranked)
    ocba = rank_ocba(pool, dates, tau_n, nrp, finalists)
    train_7d.validate_standard_7d(tune.CFAParams(**ocba["winner"]), tau_n)
    return dict(track=TRACK["track_name"], dim=7, elapsed_sec=round(time.perf_counter() - start, 2),
                stage2a_unique_evals=len(refined), **stats, **ocba)


def run(workers, check_only):
    start = time.perf_counter()
    inputs = input_provenance(workers)
    cfg = tune.load_config(tune.DEFAULT_CONFIG)
    tau_n = cfg.operations.tau_n
    base.strict_params(tune.DEFAULT_CONFIG, tau_n)
    if (cfg.environment.seed != 42 or cfg.environment.gp_rate_source != "actuals"
            or cfg.paths.gp_pred_override_csv is not None):
        raise ValueError("Expected seed 42, actual demand rates and the baseline simulator config")
    ds = tune.load_dataset(replace(cfg.paths, gp_pred_override_csv=tune.DEFAULT_OOF))
    fold2 = [i for i, d in enumerate(ds.dates) if tune.FOLD2_START <= d <= tune.FOLD2_END]
    dates = [ds.dates[i] for i in fold2]
    grid = pd.read_csv(tune.DEFAULT_OOF, usecols=["fold", "date", "gp_id", "slot"])
    train_7d.check_fold_grid(grid, ds, 2, dates)
    if input_provenance(workers) != inputs:
        raise ValueError("OCBA inputs changed during preflight")
    print(f"Fold 2 OOF: {len(dates)} dates x 30 GPs x 8 slots = 3360 unique cells; "
          f"workers={workers}\noof_sha256={inputs['oof_sha256']}\nconfig_sha256={inputs['config_sha256']}")
    if check_only:
        return

    with ProcessPoolExecutor(max_workers=workers, initializer=tune._init_worker,
                             initargs=(str(tune.DEFAULT_CONFIG), str(tune.DEFAULT_OOF))) as pool:
        track = run_track(pool, fold2, tau_n)
    if input_provenance(workers) != inputs:
        raise ValueError("OCBA input hashes or configuration changed during training")
    with staged_path(TUNED) as staged:
        tune._write_tuned_yaml(tune.DEFAULT_CONFIG, staged, tune.CFAParams(**track["winner"]),
                               "Deep standard_7d OCBA tuned on Fold 2 OOF only")
        check_track(track, base.strict_params(staged, tau_n))
        provenance = dict(inputs, fold2_dates=dates, tuned_yaml_sha256=train_7d.sha256_file(staged))
        result = dict(track1_7d_standard=track, provenance=provenance,
                      elapsed_sec=round(time.perf_counter() - start, 2))
        staged.replace(TUNED)
        write_json(REPORT, result)
    print(f"{TUNED}\n{REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--check-only", action="store_true", help="Check Fold 2 inputs without tuning")
    args = parser.parse_args()
    run(args.workers, args.check_only)
