"""Compare six strict-7D/NRP policies on the archived, paired Fold 3 protocol."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import eval_7d_fold3 as base
import numpy as np
import pandas as pd
import tune_7d_deep as deep
import tune_cfa as tune
import train_7d

archive = base.archive
NRP, DEFAULT = base.NRP, base.DEFAULT
OCBA, CEM = "OCBA_7D_base", "CEM_7D_base"
OCBA_DEEP, CEM_DEEP = "OCBA_7D_deep", "CEM_7D_deep"
POLICIES = [NRP, DEFAULT, OCBA, CEM, OCBA_DEEP, CEM_DEEP]
TAG = "rl_7d_deep"
CEM_YAML = archive.RL_OUT / f"tuned_rl_{TAG}.yaml"
OUTPUT = archive.OUT / "eval_7d_deep_fold3_30rep.json"


def check_deep_cem(inputs, params):
    directory = archive.RL_OUT
    manifest = deep.read_json(directory / f"rl_provenance_{TAG}.json")
    report = deep.read_json(directory / f"rl_train_report_{TAG}.json")
    best = deep.read_json(directory / f"rl_best_{TAG}.json")
    history = pd.read_csv(directory / f"rl_history_{TAG}.csv", float_precision="round_trip")
    cfg = inputs["effective_config"]
    n = cfg["training"]["total_episodes"]
    if ((report["tag"], report["track"], report["dim"], report["agent"], report["episodes"])
            != (TAG, "standard_7d", 7, "cem", n) or n != 1920
            or report.get("train_fold", "fold2") != "fold2" or report.get("use_oof", True) is not True
            or history.episode.tolist() != list(range(1, n + 1)) or not np.isfinite(history.reward).all()):
        raise ValueError("Incomplete deep CEM training history or wrong training protocol")
    peak = history.iloc[int(history.reward.argmax())]
    if (peak.reward != best["reward"] or peak.episode != best["episode"]
            or best["reward"] != report["best_reward"] or best["action"] != report["best_action"]
            or best["action"] != [peak[f"a{i}"] for i in range(7)]
            or best["summary"]["n_episodes"] != 42
            or Path(report["artifacts"]["tuned_yaml"]) != CEM_YAML):
        raise ValueError("Deep CEM best checkpoint, history and report disagree")
    base.check_export_origin(CEM_YAML)
    base.check_provenance(manifest, dict(inputs, tuned_yaml_sha256=train_7d.sha256_file(CEM_YAML)),
                          best, report, params)


def check_deep_ocba(fold2_dates, params):
    report = deep.read_json(deep.REPORT)
    manifest = report["provenance"]
    inputs = deep.input_provenance(manifest["effective_config"]["workers"])
    expected = dict(inputs, fold2_dates=fold2_dates, tuned_yaml_sha256=train_7d.sha256_file(deep.TUNED))
    if json.dumps(expected, sort_keys=True) != json.dumps(manifest, sort_keys=True):
        raise ValueError("Deep OCBA input hashes, training dates, config or tuned YAML disagree")
    deep.check_track(report["track1_7d_standard"], params)


def policy_inputs(tau_n, track, current, deep_inputs, dry_run):
    paths = {DEFAULT: tune.DEFAULT_CONFIG, OCBA: tune.TUNED_7D_YAML, CEM: base.DEFAULT_RL,
             OCBA_DEEP: deep.TUNED, CEM_DEEP: CEM_YAML}
    stand_ins = {}
    # Before training, exercise both extra policy slots with their verified 7D baselines.
    # Partial training exports must still fail validation, including during a dry run.
    if dry_run and not (deep.TUNED.exists() or deep.REPORT.exists()):
        stand_ins[OCBA_DEEP] = OCBA
    if dry_run and not any(archive.RL_OUT.glob(f"*_{TAG}.*")):
        stand_ins[CEM_DEEP] = CEM
    for label, source in stand_ins.items():
        paths[label] = paths[source]
    params = {NRP: None, **{label: base.strict_params(path, tau_n) for label, path in paths.items()}}
    if params[OCBA] != track["winner"]:
        raise ValueError("OCBA baseline YAML differs from the archived Fold 2 winner")
    base.fold2_evidence(track, params[CEM], base.DEFAULT_RL, False, current)
    if OCBA_DEEP not in stand_ins:
        check_deep_ocba(current["train_dates"], params[OCBA_DEEP])
    if CEM_DEEP not in stand_ins:
        check_deep_cem(deep_inputs, params[CEM_DEEP])
    return paths, params, stand_ins


def simulate_task(task):
    """One policy, forecast source, mode and day. Count decisions from the same run."""
    label, params, day, reps, mode, use_oof = task
    ds = tune._get_dataset(use_oof)
    cfg = replace(tune._W_CFG, environment=replace(tune._W_CFG.environment, mode=mode))
    if params is None:
        policy = tune.NoRepositioningPolicy(cfg.operations)
    else:
        cfg = replace(cfg, cfa=tune.CFAParams(**params))
        policy = tune.RollingCFAPolicy(ds, cfg.operations, cfg.depot, cfg.cfa)
    rows = []
    for rep in reps:
        real = tune._get_realization(mode, day, rep)
        m, steps, trace = tune.run_episode_detailed(ds, day, real, policy, cfg, record_trajectory=True)
        demand = trace.gp_dem_bins.sum(axis=0)
        unmet = trace.gp_unmet_bins.sum(axis=0)
        sr = np.where(demand > 0, (demand - unmet) / np.maximum(demand, 1), 1.0)
        if (m.conservation_residual != 0 or m.total_gp_demand != m.satisfied_gp_demand + m.unmet_gp_demand
                or unmet.sum() != m.unmet_gp_demand or len(steps) != m.epochs):
            raise ValueError(f"Conservation or trajectory length mismatch: {label}, {m.date}, {mode}, {rep}")
        # The legacy total excludes the depot and includes waits at a GP.
        zero_steps = [s for s in steps if s.from_loc != "DEPOT" and s.x_l == 0 and s.x_r_planned == 0]
        zero_moves = sum(not s.is_wait for s in zero_steps)
        gp_waits = sum(s.is_wait and s.from_loc != "DEPOT" for s in steps)
        rows.append(dict(policy_label=label, forecast_source="oof" if use_oof else "insample",
                         mode=mode, date=m.date, replication=rep, total_demand=m.total_gp_demand,
                         satisfied=m.satisfied_gp_demand, unmet=m.unmet_gp_demand, service_rate=m.service_rate,
                         gp01_unmet=int(unmet[0]), non_gp01_unmet=int(unmet[1:].sum()),
                         gp02_unmet=int(unmet[1]), gp03_unmet=int(unmet[2]), worst_gp_sr=float(sr.min()),
                         epochs=m.epochs, wait_min=m.wait_min, travel_min=m.travel_min,
                         enroute_collected=m.total_collected_enroute, final_load=m.final_vehicle_load,
                         conservation_residual=m.conservation_residual, decision_steps=len(steps),
                         zero_operation_steps=len(zero_steps), zero_op_move_steps=zero_moves,
                         wait_steps=gp_waits, zero_op_move_or_wait_steps=zero_moves + gp_waits))
    tune._W_REAL_CACHE.clear()
    return rows


def simulate(params, ds, protocol, workers):
    tasks = [(label, params[label], ds.date_to_idx[date], reps, mode, use_oof)
             for date in protocol["dates"] for mode, reps in protocol["reps"].items()
             for use_oof in (True, False) for label in POLICIES]
    if workers == 1:
        return [row for task in tasks for row in simulate_task(task)]
    with ProcessPoolExecutor(max_workers=workers, initializer=tune._init_worker,
                             initargs=(str(tune.DEFAULT_CONFIG), str(tune.DEFAULT_OOF))) as pool:
        return [row for batch in pool.map(simulate_task, tasks) for row in batch]


def summarize(group, locked_nrp, published, dry_run):
    by_policy = {label: frame.set_index(archive.PAIR, verify_integrity=True).sort_index()
                 for label, frame in group.groupby("policy_label")}
    ref = locked_nrp.set_index(archive.PAIR, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(by_policy[NRP][ref.columns], ref, check_exact=True)
    stats = tune._summarize_locked_suite(group.to_dict("records"), POLICIES)
    if not dry_run and stats[NRP] != published[NRP]:
        raise ValueError("NRP summary differs from the archived 30-rep Fold 3 result")
    for index, label in enumerate(POLICIES):
        data = by_policy[label]
        pd.testing.assert_series_equal(data.total_demand, ref.total_demand, check_exact=True)
        entry = stats[label]
        for field in ("decision_steps", "zero_operation_steps", "zero_op_move_steps",
                      "wait_steps", "zero_op_move_or_wait_steps"):
            entry[field] = int(data[field].sum())
        for other in POLICIES[:index]:
            key = {NRP: "vs_nrp", DEFAULT: "vs_default"}.get(other, f"vs_{other.lower()}")
            if key not in entry:
                entry[key] = tune._paired_day_stats(data.reset_index(), by_policy[other].reset_index(),
                                                    n_boot=archive.DRAWS, seed=archive.BOOT_SEED)
            entry[key]["daily_mean_diff"] = (data.satisfied - by_policy[other].satisfied).groupby(
                level="date").mean().to_dict()
    return stats


def evaluate(workers=16, dry_run=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    current = base.check_training_config()
    deep_inputs = train_7d.input_snapshot(train_7d.DEEP_CONFIG)
    sim = deep_inputs["effective_config"]["sim"]
    if (Path(sim["config"]) != tune.DEFAULT_CONFIG or Path(sim["oof_csv"]) != tune.DEFAULT_OOF
            or deep_inputs["oof_sha256"] != current["oof_sha256"]):
        raise ValueError("Base and deep training must use the same simulator and OOF data")
    cfg = tune.load_config(tune.DEFAULT_CONFIG)
    tuning = deep.read_json(tune.DEFAULT_JSON)
    reference = deep.read_json(base.OUTPUT)
    locked, dates = archive.locked_inputs(tuning)
    protocol = base.locked_protocol(reference["protocol"], cfg, dates, CEM_YAML, dry_run)
    if cfg.environment.seed != 42:
        raise ValueError("Locked Fold 3 requires environment seed 42")
    tune._init_worker(str(tune.DEFAULT_CONFIG), str(tune.DEFAULT_OOF))
    ds = tune._get_dataset(True)
    if (ds.dates != tune._get_dataset(False).dates
            or tuple(d for d in ds.dates if tune.FOLD3_START <= d <= tune.FOLD3_END) != dates):
        raise ValueError("Forecast sources and locked dates must share the full-dataset CRN indices")
    grid = pd.read_csv(tune.DEFAULT_OOF, usecols=["fold", "date", "gp_id", "slot"])
    train_dates = base.check_oof_grid(grid, ds, dates)
    for snapshot in (current, deep_inputs):
        snapshot.update(train_dates=train_dates, test_dates=list(dates))
    paths, params, stand_ins = policy_inputs(cfg.operations.tau_n, tuning["track1_7d_standard"],
                                             current, deep_inputs, dry_run)
    protocol.pop("rl_yaml")
    protocol.update(policy_yamls={k: v.relative_to(tune.ROOT.parent).as_posix() for k, v in paths.items()},
                    dry_run=dry_run, dry_run_stand_ins=stand_ins, oof_sha256=current["oof_sha256"])
    episodes = simulate(params, ds, protocol, workers)
    frame = pd.DataFrame(episodes)
    if frame.isna().any().any():
        raise ValueError("Incomplete Fold 3 episodes")
    suites = {}
    for (source, mode), group in frame.groupby(["forecast_source", "mode"]):
        key = f"fold3_{source}_{mode}"
        ref = locked[(locked.forecast_source == source) & (locked["mode"] == mode)
                     & (locked.policy_label == NRP) & locked.date.isin(protocol["dates"])
                     & locked.replication.isin(protocol["reps"][mode])]
        suites[key] = summarize(group, ref, reference["locked_fold3_benchmarks"][key], dry_run)
    if suites.keys() != reference["locked_fold3_benchmarks"].keys():
        raise ValueError("Missing forecast source or realization mode")
    train_7d.verify_input_hashes(current, base.RL_CONFIG)
    train_7d.verify_input_hashes(deep_inputs, train_7d.DEEP_CONFIG)
    return dict(protocol=protocol, policy_params=params, locked_fold3_benchmarks=suites, episodes=episodes,
                nrp_parity="exact per episode" if dry_run else reference["nrp_parity"],
                max_abs_conservation_residual=int(frame.conservation_residual.abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print one day x one rep, all suites. Untrained slots use labeled baselines.")
    args = parser.parse_args()
    result = evaluate(args.workers, args.dry_run)
    if args.dry_run:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        deep.write_json(OUTPUT, result)
        print(OUTPUT)
