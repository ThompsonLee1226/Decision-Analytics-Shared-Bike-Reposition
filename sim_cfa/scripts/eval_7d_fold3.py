"""Evaluate the four standard-7D/NRP policies under the archived Fold 3 protocol."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import plot_p0_p1_figures as archive
import pandas as pd
import tune_cfa as tune
import yaml
from sim_cfa.config import load_config, validate_weight_constraints

sys.path.insert(0, str(archive.RL_OUT.parent / "scripts"))
import train_7d

NRP, DEFAULT, SEVEN = archive.NRP, archive.DEFAULT, archive.SEVEN
RL = "RL_CEM_7D"
POLICIES = [NRP, DEFAULT, SEVEN, RL]
DEFAULT_RL = archive.RL_OUT / "tuned_rl_rl_7d.yaml"
RL_CONFIG = train_7d.DEFAULT_CONFIG
OUTPUT = archive.OUT / "rl_vs_ocba_7d_fold3_30rep.json"


def strict_params(path, tau_n):
    p = load_config(path).cfa
    if (p.gamma_prepos != 0.0 or p.loading_horizon_mode != "window"
            or p.terminal_load_cutoff is not False or not p.enforce_weight_order
            or p.gp_weight_mode != "uniform" or p.tau_l < p.tau_d):
        raise ValueError(f"{path}: expected strict standard_7d, got {p}")
    validate_weight_constraints(p, tau_n, strict_interior=True)
    cost = p.lam * tau_n
    if not (0.0 < p.eta <= p.mu < p.beta <= 1.0 - cost and p.beta - p.eta > cost):
        raise ValueError(f"{path}: exact 7D weight order violated: "
                         f"eta={p.eta}, mu={p.mu}, beta={p.beta}, lam*tau_n={cost}")
    return asdict(p)


def check_training_config():
    inputs = train_7d.input_snapshot(RL_CONFIG)
    sim = inputs["effective_config"]["sim"]
    if Path(sim["oof_csv"]) != tune.DEFAULT_OOF or Path(sim["config"]) != tune.DEFAULT_CONFIG:
        raise ValueError(f"{RL_CONFIG}: training and evaluation input paths disagree")
    return inputs


def check_provenance(manifest, current_inputs, best, report, params):
    if not (manifest["best_params"] == best["params"] == report["best_params"] == params):
        raise ValueError("best_params disagree across provenance, best checkpoint, report and RL YAML")
    expected = dict(current_inputs, best_episode=best["episode"], best_reward=report["best_reward"],
                    episodes=report["episodes"], best_params=params, tuned_yaml=report["artifacts"]["tuned_yaml"])
    for field, value in expected.items():
        # Compare JSON types too: 1 and true are different configuration values.
        if json.dumps(manifest[field], sort_keys=True, allow_nan=False) != json.dumps(
                value, sort_keys=True, allow_nan=False):
            raise ValueError(f"7D training provenance mismatch: {field}")


def check_export_origin(path):
    text = path.read_text(encoding="utf-8-sig")
    raw = yaml.safe_load(text)
    # train.export_sim_config writes this header and records the active OOF override.
    origins = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            break
        if line.startswith("# RL ("):
            origins.append([part.strip() for part in line.split("|")[:2]]
                           == ["# RL (cem) tuned on fold2", "track=standard_7d"])
    if "metadata" in raw:
        meta = raw["metadata"]
        if not origins or "train_fold" in meta or "track" in meta:
            origins.append((meta.get("train_fold"), meta.get("track")) == ("fold2", "standard_7d"))
        if meta.get("use_oof", True) is not True:
            raise ValueError(f"{path}: metadata contradicts use_oof=true")
    if not origins or not all(origins):
        raise ValueError(f"{path}: expected Fold 2 / standard_7d RL export provenance")
    oof = raw["paths"].get("gp_pred_override_csv")
    if not oof or (path.parent / oof).resolve() != tune.DEFAULT_OOF:
        raise ValueError(f"{path}: RL export must reference {tune.DEFAULT_OOF}")


def fold2_evidence(track, params, rl_yaml, dry_run, current_inputs):
    episodes, rewards, elapsed = [], [], 0.0
    # Only the two published simulator baselines can stand in for an untrained RL in a smoke test.
    if not (dry_run and rl_yaml.resolve() in (tune.TUNED_7D_YAML, tune.DEFAULT_CONFIG)):
        check_export_origin(rl_yaml)
        directory = rl_yaml.parent
        report = json.loads((directory / "rl_train_report_rl_7d.json").read_text(encoding="utf-8"))
        best = json.loads((directory / "rl_best_rl_7d.json").read_text(encoding="utf-8"))
        history = pd.read_csv(directory / "rl_history_rl_7d.csv", float_precision="round_trip")
        episodes, rewards = history.episode.tolist(), history.reward.tolist()
        if ((report["tag"], report["track"], report["dim"], report["agent"], report["episodes"])
                != ("rl_7d", "standard_7d", 7, "cem", 600)
                or report.get("train_fold", "fold2") != "fold2" or report.get("use_oof", True) is not True
                or episodes != list(range(1, 601)) or max(rewards) != report["best_reward"]
                or not (best["params"] == report["best_params"] == params)):
            raise ValueError("7D Fold 2 history, best checkpoint, training report and selected RL YAML disagree")
        if not dry_run:
            manifest_path = archive.RL_OUT / train_7d.PROVENANCE_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if best["reward"] != report["best_reward"] or best["episode"] != episodes[rewards.index(max(rewards))]:
                raise ValueError("Best checkpoint episode or reward disagrees with training history")
            check_provenance(manifest, current_inputs, best, report, params)
        elapsed = report["elapsed_sec"]
    return {
        "episode": episodes, "reward": rewards, "cem_sec": elapsed,
        "ocba_sec": track["elapsed_sec"], "sobol_count": track["stage1_count"],
        "sobol_best": track["stage1_top5"][0]["mean_lift"], "ocba": track["ocba_ranking"][0],
        "spearman": [track["stage1_spearman"]],
    }


def summarize_suite(group, locked, published, dry_run):
    by_policy = {label: rows.set_index(archive.PAIR).sort_index()
                 for label, rows in group.groupby("policy_label")}
    nrp = by_policy[NRP]
    locked_nrp = locked[locked.policy_label == NRP].set_index(archive.PAIR).sort_index()
    pd.testing.assert_frame_equal(nrp, locked_nrp[nrp.columns], check_exact=True)
    stats = tune._summarize_locked_suite(group.to_dict("records"), POLICIES)
    if not dry_run and stats[NRP] != published[NRP]:
        raise ValueError("NRP summary differs from the archived 30-rep Fold 3 result")

    stats[RL]["vs_ocba7d"] = tune._paired_day_stats(
        by_policy[RL].reset_index(), by_policy[SEVEN].reset_index(),
        n_boot=archive.DRAWS, seed=archive.BOOT_SEED,
    )
    for label in POLICIES[1:]:
        data = by_policy[label]
        pd.testing.assert_series_equal(data.total_demand, nrp.total_demand, check_exact=True)
        for field in ("satisfied", "unmet"):
            stats[label][field] = float(data[field].mean())
        for key, baseline in (("vs_nrp", NRP), ("vs_default", DEFAULT), ("vs_ocba7d", SEVEN)):
            if key in stats[label]:
                delta = data.satisfied - by_policy[baseline].satisfied
                stats[label][key]["daily_mean_diff"] = delta.groupby(level="date").mean().to_dict()
    return stats


def spatial_diagnostics(locked, dates, dataset, cfg, ocba_params):
    # The archived figure helpers use fixed internal CoreHub labels for their second
    # policy. Supply the actual 7D policy, verify its traces against its own locked
    # episodes, and export all policy-specific fields under the corresponding 7D names.
    replay_rows = locked[locked.policy_label.isin([NRP, SEVEN])].replace(
        {"policy_label": {SEVEN: archive.HUB}})
    traces = (archive.replay_traces(dataset, dataset.date_to_idx[d], cfg, ocba_params)
              for d in dates)
    p0 = archive.summarize_p0(replay_rows, dates, traces)
    slots = p0["mean_slot_unmet"]
    slots[SEVEN] = slots.pop(archive.HUB)
    losses = p0["diagnostics"]["cumulative_unmet"]
    losses["ocba7d"] = losses.pop("corehub")
    losses["ocba7d_gp01"] = losses.pop("corehub_gp01")
    return p0


def locked_protocol(reference_protocol, cfg, all_dates, rl_yaml, dry_run):
    protocol = reference_protocol.copy()
    reps = {mode: list(range(n)) for mode, n in archive.REPS.items()}
    if (list(all_dates) != protocol["dates"] or reps != protocol["reps"]
            or cfg.environment.seed != protocol["seed"] or cfg.environment.gp_rate_source != "actuals"
            or cfg.paths.gp_pred_override_csv is not None
            or protocol["gp_pred_override_csv"] != {"oof": tune.DEFAULT_OOF.name, "insample": None}
            or (protocol["bootstrap_seed"], protocol["bootstrap_draws"])
            != (archive.BOOT_SEED, archive.DRAWS)):
        raise ValueError("Effective simulator, dates, repetitions or bootstrap differ from the archive")
    path = rl_yaml.resolve()
    root = tune.ROOT.parent
    protocol["rl_yaml"] = str(path.relative_to(root) if path.is_relative_to(root) else path)
    if dry_run:
        protocol.update(dates=[archive.DAY], reps={mode: [0] for mode in reps})
    return protocol


def check_oof_grid(oof, ds, fold3_dates):
    fold2_dates = [d for d in ds.dates if tune.FOLD2_START <= d <= tune.FOLD2_END]
    for fold, dates in ((2, fold2_dates), (3, fold3_dates)):
        train_7d.check_fold_grid(oof, ds, fold, dates)
    return fold2_dates


def simulate(params, ds, protocol):
    rows = []
    for date in protocol["dates"]:
        for mode, rep_ids in protocol["reps"].items():
            for oof in (True, False):
                for label, cfa in params.items():
                    _, batch = tune._eval_detailed_task(
                        (label, cfa, mode, [ds.date_to_idx[date]], rep_ids, oof))
                    rows.extend(batch)
        tune._W_REAL_CACHE.clear()  # Only the current day's paired realizations are needed.
    frame = pd.DataFrame(rows)
    residuals = frame[["conservation_residual"]].assign(
        demand=frame.total_demand - frame.satisfied - frame.unmet,
        gp_unmet=frame.unmet - frame.gp01_unmet - frame.non_gp01_unmet,
    )
    if frame.isna().any().any() or (residuals != 0).any().any():
        raise ValueError(f"Incomplete episode or conservation failure: {residuals.abs().max().to_dict()}")
    return frame, int(residuals.abs().max().max())


def evaluate(rl_yaml, dry_run=False):
    current_inputs = check_training_config()
    reference = json.loads(archive.CACHE.read_text(encoding="utf-8"))
    tuning = json.loads(tune.DEFAULT_JSON.read_text(encoding="utf-8"))
    cfg = load_config(tune.DEFAULT_CONFIG)
    params = {NRP: None, DEFAULT: strict_params(tune.DEFAULT_CONFIG, cfg.operations.tau_n),
              SEVEN: strict_params(tune.TUNED_7D_YAML, cfg.operations.tau_n),
              RL: strict_params(rl_yaml, cfg.operations.tau_n)}
    track = tuning["track1_7d_standard"]
    if params[SEVEN] != track["winner"]:
        raise ValueError("tuned_7d.yaml differs from the published Fold 2 OCBA winner")
    locked, all_dates = archive.locked_inputs(tuning)
    protocol = locked_protocol(reference["protocol"], cfg, all_dates, rl_yaml, dry_run)
    tune._init_worker(str(tune.DEFAULT_CONFIG), str(tune.DEFAULT_OOF))
    ds = tune._get_dataset(True)
    if (ds.dates != tune._get_dataset(False).dates
            or tuple(d for d in ds.dates if tune.FOLD3_START <= d <= tune.FOLD3_END) != all_dates):
        raise ValueError("Forecast sources and archived dates must share full-dataset CRN indices")
    oof_grid = pd.read_csv(tune.DEFAULT_OOF, usecols=["fold", "date", "gp_id", "slot"])
    current_inputs["train_dates"] = check_oof_grid(oof_grid, ds, all_dates)
    current_inputs["test_dates"] = list(all_dates)
    train_7d.verify_input_hashes(current_inputs, RL_CONFIG)
    fold2 = fold2_evidence(track, params[RL], rl_yaml, dry_run, current_inputs)
    dates = protocol["dates"]
    locked = locked[locked.date.isin(dates)]
    frame, max_residual = simulate(params, ds, protocol)
    suites = {}
    for (source, mode), group in frame.groupby(["forecast_source", "mode"]):
        key = f"fold3_{source}_{mode}"
        baseline = locked[(locked.forecast_source == source) & (locked["mode"] == mode)
                          & locked.replication.isin(protocol["reps"][mode])]
        suites[key] = summarize_suite(group, baseline, reference["locked_fold3_benchmarks"][key], dry_run)
    if suites.keys() != reference["locked_fold3_benchmarks"].keys():
        raise ValueError("Missing Fold 3 forecast source or realization mode")
    return {
        "protocol": protocol, "locked_fold3_benchmarks": suites,
        "nrp_parity": ("exact per episode against locked CSV for the dry-run subset" if dry_run
                       else reference["nrp_parity"]),
        "max_abs_conservation_residual": max_residual, "rl_params": params[RL],
        "rl_episodes": frame[frame.policy_label == RL].to_dict("records"),
        "p0": spatial_diagnostics(locked, dates, ds, cfg, params[SEVEN]), "fold2": fold2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-yaml", type=Path, default=DEFAULT_RL,
                        help="RL simulator YAML (default: sim_cfa_rl/outputs/tuned_rl_rl_7d.yaml)")
    parser.add_argument("--dry-run", action="store_true",
                        help="One locked date, rep 0, all four suites in memory. Before training, "
                             "pass --rl-yaml sim_cfa/configs/tuned_7d.yaml as a smoke-test input.")
    args = parser.parse_args()
    result = evaluate(args.rl_yaml, args.dry_run)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.dry_run:
        print(f"Dry run: {result['protocol']['dates']}, rep 0, {len(result['rl_episodes'])} RL rows, "
              f"max residual {result['max_abs_conservation_residual']}; input {args.rl_yaml}; no file written.")
    else:
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as temp:
            staged = Path(temp.name)
        try:
            staged.write_text(payload + "\n", encoding="utf-8")
            staged.replace(OUTPUT)
        finally:
            staged.unlink(missing_ok=True)
        print(OUTPUT)


if __name__ == "__main__":
    main()
