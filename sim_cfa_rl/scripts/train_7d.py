"""Train strict 7D CFA on verified Fold 2 OOF inputs, or check the inputs only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

RL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = RL_ROOT / "configs" / "rl_7d.yaml"
DEEP_CONFIG = DEFAULT_CONFIG.with_name("rl_7d_deep.yaml")
DEEP_INIT07_CONFIG = DEFAULT_CONFIG.with_name("rl_7d_deep_init07.yaml")
NP_DEEP_INIT07_CONFIG = DEFAULT_CONFIG.with_name("rl_np_7d_deep_init07.yaml")
DEEP_CONFIGS = (DEEP_CONFIG, DEEP_INIT07_CONFIG, NP_DEEP_INIT07_CONFIG)
DEEP_TAGS = tuple(path.stem for path in DEEP_CONFIGS)
PROVENANCE_NAME = "rl_provenance_rl_7d.json"
sys.path.insert(0, str(RL_ROOT / "src"))

from cfa_rl.config import load_rl_config
from cfa_rl.evaluator import DEFAULT_FOLDS, SimulationEvaluator
from cfa_rl.train import train
import pandas as pd
from sim_cfa.config import CFAParams, load_config, validate_weight_constraints


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_standard_7d(p, tau_n):
    """Apply the locked evaluator's exact inequalities to in-memory parameters."""
    if (p.gamma_prepos != 0.0 or p.loading_horizon_mode != "window"
            or p.terminal_load_cutoff is not False or p.enforce_weight_order is not True
            or p.gp_weight_mode != "uniform" or p.tau_l < p.tau_d):
        raise ValueError(f"Expected strict standard_7d parameters, got {p}")
    validate_weight_constraints(p, tau_n, strict_interior=True)
    cost = p.lam * tau_n
    if not (0.0 < p.eta <= p.mu < p.beta <= 1.0 - cost and p.beta - p.eta > cost):
        raise ValueError(f"Exact 7D weight order violated: eta={p.eta}, mu={p.mu}, "
                         f"beta={p.beta}, lam*tau_n={cost}")


def input_snapshot(config_path):
    config_hash = sha256_file(config_path)
    cfg = load_rl_config(config_path)  # Same merged defaults and resolved paths as train().
    sim = cfg["sim"]
    sim_cfg = load_config(sim["config"])
    tau_n = sim_cfg.operations.tau_n
    override = cfg["param_space"]["tau_n"]
    if override is not None and (type(override) not in (int, float) or override != tau_n):
        raise ValueError(f"{config_path}: param_space.tau_n={override!r} must be null "
                         f"or equal simulator operations.tau_n={tau_n!r}")
    train_fold, test_fold = cfg["training"]["train_fold"], cfg["evaluation"]["test_fold"]
    track = cfg["param_space"]["track"]
    tag = cfg["evaluation"]["tag"]
    if (train_fold != "fold2" or test_fold != "fold3" or sim["use_oof"] is not True
            or track != "standard_7d" or tag not in ("rl_7d", *DEEP_TAGS)):
        raise ValueError(f"{config_path}: expected train_fold=fold2, test_fold=fold3, "
                         "use_oof=true, track=standard_7d and a supported 7D tag")
    resolved = Path(config_path).resolve()
    if resolved in DEEP_CONFIGS and tag != resolved.stem:
        raise ValueError(f"{config_path}: deep training must use its own artifact tag")
    for fold in (train_fold, test_fold):
        if tuple(cfg["folds"][fold]) != DEFAULT_FOLDS[fold]:
            raise ValueError(f"{config_path}: {fold} must span {DEFAULT_FOLDS[fold]}")
    snapshot = {
        "train_fold": train_fold, "test_fold": test_fold, "use_oof": sim["use_oof"], "track": track,
        "oof_csv": sim["oof_csv"], "oof_sha256": sha256_file(sim["oof_csv"]),
        "rl_config_sha256": config_hash, "effective_config": cfg,
    }
    stock_csv = sim_cfg.paths.initial_stock_override_csv
    if stock_csv is not None:
        snapshot["initial_stock_override_csv"] = str(stock_csv)
        snapshot["initial_stock_sha256"] = sha256_file(stock_csv)
    if tag in DEEP_TAGS:
        baseline = json.loads((RL_ROOT / "outputs" / PROVENANCE_NAME).read_text(encoding="utf-8"))
        if snapshot["oof_sha256"] != baseline["oof_sha256"]:
            raise ValueError("Deep training OOF SHA-256 differs from the archived 7D baseline")
        snapshot["sim_config_sha256"] = sha256_file(sim["config"])
    return snapshot


def verify_input_hashes(snapshot, config_path):
    if ("sim_config_sha256" in snapshot and
            sha256_file(snapshot["effective_config"]["sim"]["config"]) != snapshot["sim_config_sha256"]):
        raise ValueError("Simulator config SHA-256 changed since preflight")
    checks = [("oof_sha256", snapshot["oof_csv"]), ("rl_config_sha256", config_path)]
    if "initial_stock_sha256" in snapshot:
        checks.append(("initial_stock_sha256", snapshot["initial_stock_override_csv"]))
    for key, path in checks:
        if sha256_file(path) != snapshot[key]:
            raise ValueError(f"{key} changed since preflight: {path}")


def check_fold_grid(oof, ds, fold, dates):
    if len(dates) != 14 or (ds.n_gp, ds.n_slots) != (30, 8):
        raise ValueError(f"Fold {fold}: expected 14 dates x 30 GPs x 8 slots, "
                         f"got {len(dates)} x {ds.n_gp} x {ds.n_slots}")
    keys = ["date", "gp_id", "slot"]
    rows = oof[oof.date.isin(dates) | oof.fold.eq(fold)]
    expected = pd.MultiIndex.from_product([dates, ds.gp_ids, range(ds.n_slots)], names=keys)
    actual = pd.MultiIndex.from_frame(rows[keys])
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra) or not actual.is_unique or not rows.fold.eq(fold).all():
        raise ValueError(f"Fold {fold}: incomplete or mislabeled OOF grid; "
                         f"missing={len(missing)} {missing[:1].tolist()}, "
                         f"extra={len(extra)} {extra[:1].tolist()}, duplicates={actual.duplicated().sum()}")


def preflight(config_path):
    snapshot = input_snapshot(config_path)
    cfg = snapshot["effective_config"]
    sim = cfg["sim"]
    with SimulationEvaluator(sim["config"], sim["oof_csv"], use_oof=True, mode=sim["mode"],
                             folds=cfg["folds"]) as evaluator:
        ds = evaluator.dataset
        if "initial_stock_override_csv" in snapshot:
            snapshot["initial_gp_bikes"] = int(ds.gp_initial.sum())
            snapshot["initial_path_bikes"] = int(ds.path_initial.sum())
        for role in ("train", "test"):
            indices = evaluator.fold_indices(snapshot[f"{role}_fold"])
            snapshot[f"{role}_dates"] = [ds.dates[i] for i in indices]
        if len(snapshot["test_dates"]) != 14:
            raise ValueError(f"Fold 3: expected 14 locked dates, got {snapshot['test_dates']}")
        grid = pd.read_csv(sim["oof_csv"], usecols=["fold", "date", "gp_id", "slot"])
        check_fold_grid(grid, ds, 2, snapshot["train_dates"])
    verify_input_hashes(snapshot, config_path)
    return snapshot


def run(config_path, check_only):
    snapshot = preflight(config_path)
    print(f"Fold 2 OOF: 14 dates x 30 GPs x 8 slots = 3360 unique cells; "
          f"Fold 3: {len(snapshot['test_dates'])} dates\n"
          f"oof_sha256={snapshot['oof_sha256']}\nrl_config_sha256={snapshot['rl_config_sha256']}")
    if "initial_stock_override_csv" in snapshot:
        print(f"06:30 initial stock: GP={snapshot['initial_gp_bikes']}, "
              f"Path={snapshot['initial_path_bikes']}\n"
              f"initial_stock_sha256={snapshot['initial_stock_sha256']}")
    if check_only:
        return

    evaluation = snapshot["effective_config"]["evaluation"]
    output = Path(evaluation["out_dir"]) / f"rl_provenance_{evaluation['tag']}.json"
    # train() replaces its artifacts in place. A failed rerun must not retain an old manifest.
    output.unlink(missing_ok=True)
    report = train(config_path)
    verify_input_hashes(snapshot, config_path)
    best = json.loads(Path(report["artifacts"]["best_json"]).read_text(encoding="utf-8"))
    if best["params"] != report["best_params"] or best["reward"] != report["best_reward"]:
        raise ValueError("Best checkpoint and completed training report disagree")
    sim_config = snapshot["effective_config"]["sim"]["config"]
    validate_standard_7d(CFAParams(**report["best_params"]), load_config(sim_config).operations.tau_n)
    snapshot.update(best_episode=best["episode"], best_reward=report["best_reward"],
                    best_params=report["best_params"], episodes=report["episodes"],
                    tuned_yaml=report["artifacts"]["tuned_yaml"])
    if evaluation["tag"] in DEEP_TAGS:
        snapshot["tuned_yaml_sha256"] = sha256_file(snapshot["tuned_yaml"])
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        staged.write_text(payload + "\n", encoding="utf-8")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs and exit before training")
    args = parser.parse_args()
    run(args.config, args.check_only)
