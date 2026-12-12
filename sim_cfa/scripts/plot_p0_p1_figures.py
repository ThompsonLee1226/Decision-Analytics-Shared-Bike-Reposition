"""Evaluate locked Fold 3 with common random numbers and render figures P0 and P1."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import warnings

sys.dont_write_bytecode = True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6,
                        help="simulation worker processes (default: 6)")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-json", action="store_true",
                      help="redraw figures 09a, 09b and 10 from the saved JSON")
    mode.add_argument("--refresh-p0", action="store_true",
                      help="refresh only P0 from 14 historical replays and redraw 09a and 09b")
    mode.add_argument("--refresh-p0-7d-deep", action="store_true",
                      help="replay the locked deep 7D policy and export only 09a, 09b and its P0 summary")
    mode.add_argument("--check-only", action="store_true",
                      help="recompute P0 and check both layouts without saving results")
    args = parser.parse_args()
    if args.lang == "en" and (args.refresh_p0 or args.reuse_json):
        parser.error("English P0 export uses the saved deep 7D summary")
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


# Let --help exit before loading numerical libraries, datasets or plotting backends.
if __name__ == "__main__":
    arguments = parse_args()

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tune_cfa as tune  # noqa: E402
from sim_cfa.config import CFAParams, load_config  # noqa: E402
from sim_cfa.data import load_dataset  # noqa: E402
from sim_cfa.environment import generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

OUT = tune.DEFAULT_JSON.parent
RL_OUT = tune.ROOT.parent / "sim_cfa_rl" / "outputs"
RL_YAML = RL_OUT / "tuned_rl_rl.yaml"
CACHE = OUT / "rl_vs_ocba_fold3_30rep.json"
DEEP = "CEM_7D_deep"
DEEP_SUMMARY = OUT / "p0_7d_deep_summary.json"
NRP, DEFAULT, SEVEN, HUB, RL = (
    "NRP", "CFA_constrained_default", "Tuned_7D_CFA", "Tuned_CoreHub_CFA", "RL_CEM_8D",
)
BASELINES = (NRP, DEFAULT, SEVEN, HUB)
DISPLAY = {DEFAULT: "Default", SEVEN: "Tuned_7D", RL: RL, HUB: "Tuned_CoreHub_OCBA"}
MC, HIST = "poisson_mc", "historical_replay"
REPS = {MC: 30, HIST: 1}
DAY = "2026-05-12"
BOOT_SEED, DRAWS = 20261202, 10_000
PAIR = ["date", "replication"]
BLUE, ORANGE, INK = "#2563a4", "#c55a11", "#1e293b"


def day_snapshot(ds, d_i, hub, nrp, curve_key="corehub"):
    # At each slot opening the entire current forecast slot is still ahead.
    inv = hub.gp_inv_bins[:-1:hub.bins_per_slot].T
    forecast_net = ds.gp_pred_arr[d_i] - ds.gp_pred_dep[d_i]
    remaining = np.cumsum(forecast_net[::-1], axis=0)[::-1].T
    loss = hub.gp_unmet_bins
    counts = {"nrp": nrp.gp_unmet_bins.sum(axis=1), curve_key: loss.sum(axis=1),
              f"{curve_key}_gp01": loss[:, ds.gp_to_idx["GP01"]]}
    snapshot = {
        "date": ds.dates[d_i], "slot_start_min": (np.arange(hub.n_slots) * hub.bins_per_slot
                                                  * hub.tau_u).tolist(),
        "inv": inv, "delta": inv + remaining,
        "times_min": (np.arange(hub.n_bins + 1) * hub.tau_u).tolist(),
        "cumulative_unmet": {k: np.r_[0, v.cumsum()].tolist() for k, v in counts.items()},
    }
    if curve_key == DEEP:
        snapshot["inv_5min_all_gps"] = hub.gp_inv_bins.tolist()
    return snapshot


def replay_traces(ds, d_i, cfg, hub_params, policy_label=HUB, locked_days=None):
    """Reconstruct the two spatial traces absent from the locked episode CSV."""
    cfg_m = replace(cfg, cfa=CFAParams(**hub_params),
                    environment=replace(cfg.environment, mode=HIST))
    real = generate_realization(ds, d_i, 0, cfg_m)
    policies = (NoRepositioningPolicy(cfg_m.operations),
                RollingCFAPolicy(ds, cfg_m.operations, cfg_m.depot, cfg_m.cfa))
    traces = []
    for label, policy in zip((NRP, policy_label), policies):
        metrics, _, trace = run_episode_detailed(ds, d_i, real, policy, cfg_m, False)
        if metrics.conservation_residual != 0:
            raise AssertionError(f"{metrics.date} {metrics.policy}: bike conservation failed")
        if locked_days is not None:
            row = locked_days.loc[(metrics.date, label)]
            demand = trace.gp_dem_bins.sum(axis=0)
            unmet = trace.gp_unmet_bins.sum(axis=0)
            service = np.divide(demand - unmet, demand, out=np.ones_like(demand, dtype=float),
                                where=demand > 0)
            actual = dict(total_demand=metrics.total_gp_demand, satisfied=metrics.satisfied_gp_demand,
                          unmet=metrics.unmet_gp_demand, service_rate=metrics.service_rate,
                          worst_gp_sr=service.min(), epochs=metrics.epochs, wait_min=metrics.wait_min,
                          travel_min=metrics.travel_min, enroute_collected=metrics.total_collected_enroute,
                          final_load=metrics.final_vehicle_load, conservation_residual=metrics.conservation_residual)
            np.testing.assert_array_equal(list(actual.values()), row[list(actual)].to_numpy(),
                                          err_msg=f"{metrics.date} {label}: locked replay metrics")
        traces.append(trace)
    nrp, hub = traces
    slots = {k: t.slot_unmet().T for k, t in zip((NRP, policy_label), traces)}
    state = None
    if ds.dates[d_i] == DAY:
        state = day_snapshot(ds, d_i, hub, nrp, "corehub" if policy_label == HUB else policy_label)
    net_returns = (ds.gp_act_arr[d_i] - ds.gp_act_dep[d_i]).sum(axis=0)
    return ds.gp_ids, slots, net_returns, state


def evaluate_day(task):
    date, dates, rl_params, hub_params = task
    ds = tune._get_dataset(True)
    if tuple(d for d in ds.dates if tune.FOLD3_START <= d <= tune.FOLD3_END) != dates:
        raise ValueError("Locked CSV dates disagree with the Fold 3 dataset")
    d_i = ds.date_to_idx[date]  # Full-dataset index is part of the CRN seed.
    rows = []
    for mode, n in REPS.items():
        for use_oof in (True, False):
            if tune._get_dataset(use_oof).dates != ds.dates:
                raise ValueError("Forecast sources disagree on CRN date indices")
            for label, params in ((RL, rl_params), (NRP, None)):
                # The tuner generates actuals once per (mode, full date index, rep) and
                # calls run_episode_detailed with the selected policy forecast dataset.
                _, episodes = tune._eval_detailed_task(
                    (label, params, mode, [d_i], list(range(n)), use_oof)
                )
                rows.extend(episodes)
    return rows, replay_traces(ds, d_i, load_config(tune.DEFAULT_CONFIG), hub_params)


def locked_inputs(tuning):
    frame = pd.read_csv(tune.DEFAULT_CSV, float_precision="round_trip")
    frame = frame[frame.policy_label.isin(BASELINES)].copy()
    dates = tuple(sorted(frame.date.unique()))
    split = tuning["split"]
    if (len(dates) != 14 or DAY not in dates
            or [dates[0], dates[-1]] != [tune.FOLD3_START, tune.FOLD3_END]
            or split["locked_test_fold3"] != [dates[0], dates[-1]]
            or split["test_mc_reps"] != REPS[MC]):
        raise ValueError("Expected the locked 14-day Fold 3 and 30 MC replications")
    keys = ["forecast_source", "mode", "policy_label", *PAIR]
    expected = pd.MultiIndex.from_tuples(
        [(src, mode, p, d, r) for src in ("oof", "insample") for mode, n in REPS.items()
         for p in BASELINES for d in dates for r in range(n)], names=keys,
    )
    pd.testing.assert_index_equal(frame.set_index(keys, verify_integrity=True).index.sort_values(),
                                  expected.sort_values())
    if frame.isna().any().any():
        raise ValueError(f"Missing locked episode data in {tune.DEFAULT_CSV}")
    return frame, dates


def summarize(locked, fresh, tuning):
    keys = ["forecast_source", "mode", *PAIR]
    old = locked[locked.policy_label == NRP].set_index(keys).sort_index()
    new = fresh[fresh.policy_label == NRP].set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(new[old.columns], old, check_exact=True)
    full = pd.concat([locked, fresh[fresh.policy_label == RL]], ignore_index=True)
    if full.isna().any().any() or full.conservation_residual.abs().max() != 0:
        raise AssertionError("Incomplete episodes or nonzero conservation residual")
    suites = {}
    for (src, mode), group in full.groupby(["forecast_source", "mode"]):
        key = f"fold3_{src}_{mode}"
        by_policy = {p: g.set_index(PAIR, verify_integrity=True).sort_index()
                     for p, g in group.groupby("policy_label")}
        reference = by_policy[NRP]
        suite = tune._summarize_locked_suite(group.to_dict("records"), [*BASELINES, RL])
        published = tuning["locked_fold3_benchmarks"][key]
        if suite[NRP] != published[NRP]:
            raise AssertionError(f"{key}: regenerated NRP disagrees with tuning JSON")
        if suite[HUB]["vs_nrp"] != published[HUB]["vs_nrp"]:
            raise AssertionError(f"{key}: CoreHub vs NRP disagrees with tuning JSON")
        suite[RL]["vs_corehub"] = tune._paired_day_stats(
            by_policy[RL].reset_index(), by_policy[HUB].reset_index(),
            n_boot=DRAWS, seed=BOOT_SEED,
        )
        for p in DISPLAY:
            data = by_policy[p]
            pd.testing.assert_series_equal(data.total_demand, reference.total_demand,
                                           check_exact=True)
            stats = suite[p]
            for field in ("satisfied", "unmet"):
                stats[field] = float(data[field].mean())
            for comparison, baseline in (("vs_nrp", NRP), ("vs_default", DEFAULT),
                                         ("vs_corehub", HUB)):
                if comparison in stats:
                    diff = data.satisfied - by_policy[baseline].satisfied
                    daily = diff.groupby(level="date").mean()
                    stats[comparison]["daily_mean_diff"] = daily.to_dict()
        suites[key] = suite
    return suites


def fold2_evidence(tuning, rl_params):
    t1, t2 = tuning["track1_7d_standard"], tuning["track2_8d_core_hub"]
    hist = pd.read_csv(RL_OUT / "rl_history_rl.csv").sort_values("episode")
    report = json.loads((RL_OUT / "rl_train_report_rl.json").read_text(encoding="utf-8"))
    episodes = hist.episode.tolist()
    if (episodes != list(range(1, report["episodes"] + 1))
            or not np.isclose(hist.reward.max(), report["best_reward"])
            or report["best_params"] != rl_params):
        raise ValueError("CEM history, training report and tuned YAML disagree")
    return {"episode": episodes, "reward": hist.reward.tolist(), "cem_sec": report["elapsed_sec"],
            "ocba_sec": t2["elapsed_sec"], "sobol_count": t2["stage1_count"],
            "sobol_best": t2["stage1_top5"][0]["mean_lift"], "ocba": t2["ocba_ranking"][0],
            "spearman": [t1["stage1_spearman"], t2["stage1_spearman"]]}


def summarize_p0(locked, dates, trace_days, policy_label=HUB):
    replay = locked[(locked.forecast_source == "oof") & (locked["mode"] == HIST)]
    replay = replay.set_index(["date", "policy_label"])
    day_slots = []
    for d, (gps, slots, net, state) in zip(dates, trace_days, strict=True):
        for p, matrix in slots.items():
            row = replay.loc[(d, p)]
            expect = [row.unmet, row.gp01_unmet, row.gp02_unmet, row.gp03_unmet]
            actual = [matrix.sum(), *(matrix[gps.index(f"GP{i:02}")].sum() for i in (1, 2, 3))]
            np.testing.assert_array_equal(actual, expect, err_msg=f"{d} {p} replay mismatch")
        day_slots.append(slots)
        if d == DAY:
            snapshot = state
            shortage = slots[NRP].sum(axis=1)
            daily_net = net
    means = {p: np.mean([s[p] for s in day_slots], axis=0) for p in (NRP, policy_label)}
    top_loss = np.argsort(-shortage, kind="stable")[:4]
    ranked_returns = np.argsort(-daily_net, kind="stable")
    top_returns = ranked_returns[~np.isin(ranked_returns, top_loss)][:4]
    indices = np.concatenate((top_loss, top_returns))
    snapshot["gps"] = [gps[i] for i in indices]
    for key in ("inv", "delta"):
        snapshot[key] = snapshot[key][indices].tolist()
    return {
        "fold3_dates": list(dates), "gps": list(gps), "mean_slot_unmet": {p: v.tolist() for p, v in means.items()},
        "selection": {
            "date": snapshot["date"],
            "rule": "Rank daily NRP unmet first, then daily actual arrivals minus departures "
                    "among remaining GPs. Both descending; ties keep dataset GP order.",
            "nrp_unmet_total": dict(zip(gps, shortage.tolist())),
            "actual_arrivals_minus_departures_total": dict(zip(gps, daily_net.tolist())),
            "top_nrp_unmet": [gps[i] for i in top_loss],
            "top_net_returns": [gps[i] for i in top_returns],
        },
        "diagnostics": snapshot,
    }


def refresh_p0():
    cfg = load_config(tune.DEFAULT_CONFIG)
    ds = load_dataset(replace(cfg.paths, gp_pred_override_csv=tune.DEFAULT_OOF))
    tuning = json.loads(tune.DEFAULT_JSON.read_text(encoding="utf-8"))
    locked, dates = locked_inputs(tuning)
    if tuple(d for d in ds.dates if tune.FOLD3_START <= d <= tune.FOLD3_END) != dates:
        raise ValueError("Locked CSV dates disagree with the Fold 3 dataset")
    hub = tuning["track2_8d_core_hub"]["winner"]
    return summarize_p0(locked, dates, (replay_traces(ds, ds.date_to_idx[d], cfg, hub)
                                        for d in dates))


def check_deep_hub_weight(params, source):
    if not abs(float(params.hub_weight) - 1.0) <= 1e-12:
        raise ValueError(f"{source}: {DEEP} requires hub_weight=1.0 (tolerance 1e-12), "
                         f"got {params.hub_weight!r}")


def check_deep_inventory(p0):
    state = p0["diagnostics"]
    gps = p0["gps"]  # Full matrix columns; diagnostics.gps selects the eight plotted rows.
    inventory = np.asarray(state["inv_5min_all_gps"])
    np.testing.assert_array_equal(state["times_min"], np.arange(0, 241, 5))
    np.testing.assert_array_equal(inventory.shape, (49, 30))
    np.testing.assert_array_equal(state["slot_start_min"], state["times_min"][:-1:6])
    columns = [gps.index(gp) for gp in state["gps"]]
    np.testing.assert_array_equal(state["inv"], inventory[:-1:6, columns].T,
                                  err_msg="09b slot-opening inventory")


def refresh_p0_7d_deep():
    sys.path.insert(0, str(RL_OUT.parent / "scripts"))
    from train_7d import check_fold_grid, sha256_file, validate_standard_7d

    config_path = RL_OUT / "tuned_rl_rl_7d_deep.yaml"
    eval_path = OUT / "eval_7d_deep_fold3_30rep.json"
    oof_path = OUT / "gp_oof_predictions.csv"
    cfg = load_config(config_path)
    check_deep_hub_weight(cfg.cfa, config_path.name)
    validate_standard_7d(cfg.cfa, cfg.operations.tau_n)
    params = asdict(cfg.cfa)
    archive = json.loads(eval_path.read_text(encoding="utf-8"))
    check_deep_hub_weight(CFAParams(**archive["policy_params"][DEEP]), eval_path.name)
    protocol = archive["protocol"]
    oof_hash = sha256_file(oof_path)
    if (protocol["dry_run"] or protocol["oof_sha256"] != oof_hash
            or protocol["seed"] != cfg.environment.seed or protocol["reps"][HIST] != [0]
            or archive["policy_params"][DEEP] != params):
        raise ValueError(f"{eval_path.name}: deep policy or locked replay protocol mismatch")

    ds = load_dataset(replace(cfg.paths, gp_pred_override_csv=oof_path))
    dates = [d for d in ds.dates if tune.FOLD3_START <= d <= tune.FOLD3_END]
    if dates != protocol["dates"] or DAY not in dates:
        raise ValueError("Dataset dates differ from locked Fold 3 dates")
    grid = pd.read_csv(oof_path, usecols=["fold", "date", "gp_id", "slot"])
    check_fold_grid(grid, ds, 3, dates)
    locked = pd.DataFrame(archive["episodes"])
    locked = locked[(locked.forecast_source == "oof") & (locked["mode"] == HIST)
                    & locked.policy_label.isin([NRP, DEEP])]
    locked_days = locked.set_index(["date", "policy_label"])
    expected = pd.MultiIndex.from_product([dates, [NRP, DEEP]], names=["date", "policy_label"])
    pd.testing.assert_index_equal(locked_days.index.sort_values(), expected.sort_values())
    if not locked.replication.eq(0).all():
        raise ValueError("Expected replication zero for every historical replay")
    traces = [replay_traces(ds, ds.date_to_idx[d], cfg, params, DEEP, locked_days) for d in dates]
    p0 = summarize_p0(locked, dates, traces, DEEP)
    check_deep_inventory(p0)
    p0["policy_label"] = DEEP
    daily = {p: {d: int(trace[1][p].sum()) for d, trace in zip(dates, traces)}
             for p in (NRP, DEEP)}
    means = {p: sum(values.values()) / len(dates) for p, values in daily.items()}
    gp01 = ds.gp_to_idx["GP01"]
    gp01_means = {p: float(np.mean([trace[1][p][gp01].sum() for trace in traces])) for p in means}
    curves = p0["diagnostics"]["cumulative_unmet"]
    for p, mean in means.items():
        published = archive["locked_fold3_benchmarks"][f"fold3_oof_{HIST}"][p]
        np.testing.assert_array_equal(
            [round(mean, 2), round(gp01_means[p], 2)], [published["mean_unmet"], published["gp01_unmet"]],
            err_msg=f"{p}: 14-day replay mean")
        row = locked_days.loc[(DAY, p)]
        curve = curves["nrp" if p == NRP else p]
        np.testing.assert_array_equal(curve[-1], row.total_demand - row.satisfied)
    np.testing.assert_array_equal(curves[f"{DEEP}_gp01"][-1], locked_days.loc[(DAY, DEEP), "gp01_unmet"])
    p0.update(params=params, daily_unmet=daily, mean_unmet=means, mean_gp01_unmet=gp01_means,
              max_abs_conservation_residual=int(locked.conservation_residual.abs().max()),
              replay_protocol=dict(seed=cfg.environment.seed, replication=0, mode=HIST,
                                   forecast_source="oof", oof_cells=len(dates)*ds.n_gp*ds.n_slots),
              source_sha256={config_path.name: sha256_file(config_path), oof_path.name: oof_hash,
                             eval_path.name: sha256_file(eval_path)})
    return p0


def evaluate(workers):
    tuning = json.loads(tune.DEFAULT_JSON.read_text(encoding="utf-8"))
    locked, dates = locked_inputs(tuning)
    cfg = load_config(tune.DEFAULT_CONFIG)
    if (cfg.environment.seed != 42 or cfg.environment.gp_rate_source != "actuals"
            or cfg.paths.gp_pred_override_csv is not None):
        raise ValueError("Locked protocol requires seed 42, actuals and no in-sample override")
    rl_params = asdict(load_config(RL_YAML).cfa)
    hub_params = tuning["track2_8d_core_hub"]["winner"]
    fold2 = fold2_evidence(tuning, rl_params)
    tasks = [(d, dates, rl_params, hub_params) for d in dates]
    rows, trace_days = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=tune._init_worker,
                             initargs=(str(tune.DEFAULT_CONFIG), str(tune.DEFAULT_OOF))) as pool:
        for new, traces in pool.map(evaluate_day, tasks):
            rows.extend(new)
            trace_days.append(traces)
    p0 = summarize_p0(locked, dates, trace_days)
    fresh = pd.DataFrame(rows)
    return {
        "protocol": {"dates": dates, "seed": 42,
                     "reps": {k: list(range(n)) for k, n in REPS.items()},
                     "gp_pred_override_csv": {"oof": tune.DEFAULT_OOF.name, "insample": None},
                     "bootstrap_unit": "paired date mean of satisfied-demand differences",
                     "bootstrap_seed": BOOT_SEED, "bootstrap_draws": DRAWS,
                     "locked_csv": tune.DEFAULT_CSV.name, "tuning_json": tune.DEFAULT_JSON.name,
                     "rl_yaml": str(RL_YAML.relative_to(tune.ROOT.parent))},
        "locked_fold3_benchmarks": summarize(locked, fresh, tuning),
        "nrp_parity": "exact per episode against locked CSV and all published NRP summary fields",
        "max_abs_conservation_residual": 0, "rl_params": rl_params,
        "rl_episodes": fresh[fresh.policy_label == RL].to_dict("records"), "p0": p0, "fold2": fold2,
    }

def clock(minute):
    hours, minutes = divmod(390 + int(minute), 60)
    return f"{hours:02}:{minutes:02}"


def panel_title(fig, axis, label, title, subtitle=""):
    x = axis.get_position().x0
    fig.text(x, .94 if subtitle else .915, f"{label}   {title}", fontsize=15, weight="bold", color=INK)
    if subtitle:
        fig.text(x, .89, subtitle, fontsize=10, color="#475569")


def figure_09a(plt, p0, *, lang="zh"):
    en = lang == "en"
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    fig = plt.figure(figsize=(12, 6.75), dpi=300)
    dates = p0["fold3_dates"]
    policy = p0.get("policy_label", HUB)
    deep = policy == DEEP
    baseline = "无调度" if deep else "NRP"
    fold = "第 3 折" if deep else "Fold 3"
    title = (f"{fold}（{dates[0][5:]} 至 {dates[-1][5:]}，{len(dates)} 日均值）"
             "各集散点分时段未满足需求分布")
    if en:
        from datetime import date
        start, end = (date.fromisoformat(dates[i]) for i in (0, -1))
        last = end.strftime("%d" if start.month == end.month else "%b %d")
        title = (f"Test Fold ({start:%b %d}–{last}, {len(dates)}-Day Mean): "
                 "Unmet Demand by GP and Time Slot")
    fig.suptitle(title, y=.972, fontsize=16, weight="bold")
    slots = p0["mean_slot_unmet"]
    nrp, hub = (np.asarray(slots[p]) for p in (NRP, policy))
    order = np.argsort(-nrp.sum(axis=1), kind="stable")
    unit = "集散点" if deep else "GP"
    labels = [p0["gps"][i] for i in order[:12]] + [f"其余{len(order) - 12}个{unit}合计"]
    if en:
        labels[-1] = f"Other {len(order) - 12} GPs (sum)"
    nrp, hub = [np.vstack((a[order[:12]], a[order[12:]].sum(axis=0))) for a in (nrp, hub)]
    split = fig.add_gridspec(1, 2, left=.188 if en else .152, right=.967, top=.855, bottom=.243,
                             width_ratios=(4, 1.66 if en else 1.43), wspace=.055)
    ax = fig.add_subplot(split[0])
    colors = colormaps["YlOrRd"](np.linspace(0, 1, 32))
    colors[0] = (1, .995, .97, 1)
    cmap = LinearSegmentedColormap.from_list("YlOrRd_paper", colors)
    image = ax.imshow(hub, cmap=cmap, vmin=0, aspect="auto", interpolation="nearest",
                      extent=(0, 240, len(labels), 0))
    nrows = len(labels)
    centers = np.arange(nrows) + .5
    ax.set_yticks(centers, labels)
    ticks = np.arange(0, 241, 30)
    ax.set_xticks(ticks, [clock(t) for t in ticks], fontsize=9)
    ax.set_xlabel("30-Minute Time Slot" if en else "半小时时段")
    ranking = "无调度" if deep else " NRP "
    ax.set_ylabel(f"Gathering Point (sorted by {len(dates)}-day NRP unmet)" if en else
                  f"集散点（按 {len(dates)} 日{ranking}未满足降序）")
    ax.tick_params(axis="y", length=0, pad=7)
    for j, y in enumerate(centers):
        for k, value in enumerate(hub[j]):
            if value >= .5:
                r, g, b, _ = image.to_rgba(value)
                color = "white" if .299 * r + .587 * g + .114 * b < .53 else INK
                ax.text(15 + 30 * k, y, f"{value:.1f}", ha="center", va="center",
                        fontsize=9, color=color)
    ax.axhline(12, color="#64748b", lw=1)
    bar = fig.colorbar(image, cax=fig.add_axes([.203, .104, .487, .023]),
                       orientation="horizontal")
    bar.set_label("Residual Unmet Demand under Tuned CFA (bikes / day / slot)" if en else
                  "CFA 调度剩余未满足需求（辆 / 日 / 时段）")
    table = fig.add_subplot(split[1], sharey=ax)
    table.set_xlim(0, 1)
    table.set_axis_off()
    headers = ("Residual / NRP", "Reduction (%)") if en else (f"剩余/{baseline}(辆)", "减缺率(%)")
    for x, header in zip((.30, .81), headers):
        table.text(x, 1.015, header, transform=table.transAxes, ha="center",
                   fontsize=9, weight="bold")
    for y, h, n in zip(centers, hub.sum(axis=1), nrp.sum(axis=1)):
        rate = f"{100 * (1 - h / n):.1f}" if n else "—"
        table.text(.30, y, f"{h:.1f} / {n:.1f}", ha="center", va="center", fontsize=9)
        table.text(.81, y, rate, ha="center", va="center", fontsize=9)
    table.axhline(12, color="#64748b", lw=1)
    return fig


def figure_09b(plt, p0, *, lang="zh"):
    en = lang == "en"
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    state = p0["diagnostics"]
    deep = p0.get("policy_label") == DEEP
    fig = plt.figure(figsize=(12, 6.75), dpi=300)
    title = f"{state['date']} 典型日集散点库存与累计未满足需求"
    if en:
        title = (f"{pd.Timestamp(state['date']):%B %d, %Y} Typical Day: "
                 "GP Inventory Balance and Cumulative Unmet Demand")
    fig.suptitle(title,
                 y=.972, fontsize=16, weight="bold")
    ax = fig.add_axes([.104, .463, .704, .431])
    lower = fig.add_axes([.104, .082, .784, .196])
    delta, inv = np.array(state["delta"]), np.array(state["inv"])
    cmap = LinearSegmentedColormap.from_list("balance", ["#a83121", "#fffdf8", "#16717d"])
    limit = max(1., np.abs(delta).max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    image = ax.imshow(delta, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(delta.shape[1] + 1) - .5,
                  [clock(t) for t in (*state["slot_start_min"], state["times_min"][-1])], fontsize=9)
    ax.set_yticks(range(len(state["gps"])), state["gps"])
    ax.tick_params(axis="x", length=3, pad=4, color="#94a3b8")
    ax.tick_params(axis="y", length=0, pad=4)
    for x in np.arange(1, delta.shape[1]) - .5:
        ax.axvline(x, color="#94a3b8", lw=.6, alpha=.45)
    ax.set_xlabel("30-Minute Time Slot" if en else "半小时时段")
    ax.set_ylabel("Gathering Point" if en else "集散点编号")
    for (i, j), value in np.ndenumerate(delta):
        r, g, b, _ = image.to_rgba(value)
        dark = .2126*r + .7152*g + .0722*b < .52
        rounded = int(round(value))
        ax.text(j, i-.215, f"{rounded:+d}" if rounded else "0", ha="center", va="center",
                fontsize=10, weight="bold", color="white" if dark else INK)
        ax.text(j, i+.24, f"n={inv[i, j]}" if en else f"库存{inv[i, j]}", ha="center", va="center", fontsize=8,
                color="#edf2f5" if dark else "#485766")
    ax.axhline(3.5, color="#64748b", lw=1.1)
    if deep:
        groups = ("Top 4 Unmet GPs", "Top 4 Surplus GPs") if en else ("当日未满足前 4 名", "当日富余前 4 名")
        x, align = 1.135, "center"
    else:
        groups = ("当日未满足前 4 名\nNRP", "当日净还车前 4 名\n还 − 借")
        x, align = 1.015, "left"
    for y, group in zip((1.5, 5.5), groups):
        ax.text(x, y, group, transform=ax.get_yaxis_transform(), ha=align,
                va="center", fontsize=9, linespacing=1.4)
    formula = ("Δ = Current Inventory + Remaining Forecast Arrivals\n− Remaining Forecast Departures (bikes)"
               if en else "Δ = 当前库存 + 剩余预计还车 − 剩余预计借车（辆）")
    fig.text(.72 if en else .474, .352 if en else .346, formula, ha="center" if en else "left",
             va="center", fontsize=9, color=INK)
    bar = fig.colorbar(image, cax=fig.add_axes([.131, .343, .235, .014] if en else [.128, .339, .278, .016]),
                       orientation="horizontal", ticks=[-limit, 0, limit])
    bar_labels = (["Negative: Projected Shortage", "0", "Positive: Projected Surplus"] if en
                  else ["负值：后续预计缺车", "0", "正值：后续预计富余"])
    bar.ax.set_xticklabels(bar_labels, fontsize=8)
    bar.ax.tick_params(length=0, pad=2)

    times = state["times_min"]
    key_cfa = DEEP if deep else "corehub"
    for key, label, color, style, width in (
        ("nrp", "No Repositioning" if en else ("无调度" if deep else "NRP 无调度"), "#737b83", "--", 1.6),
        (key_cfa, "Tuned CFA" if en else "CFA 调度", "#204e7a", "-", 2.1),
        (f"{key_cfa}_gp01", "GP01 Subset" if en else "其中 GP01", "#bf533e", "-", 1.4),
    ):
        values = state["cumulative_unmet"][key]
        lower.step(times, values, where="post", color=color, ls=style, lw=width, label=label)
        lower.annotate(str(values[-1]), (times[-1], values[-1]), xytext=(5, 0),
                       textcoords="offset points", va="center", color=color, fontsize=10)
    lower.set_xlim(0, times[-1])
    lower.set_ylim(bottom=0)
    ticks = np.arange(0, times[-1]+1, 30)
    lower.set_xticks(ticks, [clock(t) for t in ticks], fontsize=9)
    lower.set_xlabel("Time of Day" if en else "时间")
    lower.set_ylabel("Cumulative Unmet\nDemand (bikes)" if en else "累计未满足需求（辆）")
    lower.grid(axis="y", color="#e2e8f0", lw=.7)
    placement = dict(loc="lower right", bbox_to_anchor=(1, 1.015), borderaxespad=0) if deep else dict(loc="upper left")
    lower.legend(**placement, frameon=False, fontsize=9, ncols=3, columnspacing=.9)

    return fig


def convergence(fig, spec, evidence):
    ax = fig.add_subplot(spec)
    episode, reward = evidence["episode"], np.array(evidence["reward"])
    winner = evidence["ocba"]
    mean, se = winner["mean_lift"], winner["rep_se"]
    sobol = evidence["sobol_best"]
    # The ranking is stored to three decimals (192.405); use decimal half-up for print.
    sobol_label = Decimal(str(sobol)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    ax.scatter(episode, reward, s=7, color="#94a3b8", alpha=.65, linewidths=0,
               label="CEM 单次随机重复")
    ax.step(episode, np.maximum.accumulate(reward), where="post", color=BLUE, lw=1.8,
            label="CEM 历史最佳")
    ax.axhline(sobol, color="#475569", ls=":", lw=1.6,
               label=f"Sobol+锚点 ({evidence['sobol_count']}×3r)   +{sobol_label}")
    ax.axhspan(mean-se, mean+se, color=ORANGE, alpha=.18)
    ax.axhline(mean, color=ORANGE, ls="--", lw=1.5,
               label=f"OCBA ({winner['n_reps']}r)   +{mean:.2f} ± {se:.2f} SE")
    peak = int(reward.argmax())
    ax.plot(episode[peak], reward[peak], "o", color=BLUE, ms=4)
    ax.annotate(f"峰值 {reward[peak]:+.2f} 含单次抽样噪声",
                xy=(episode[peak], reward[peak]), xycoords="data",
                xytext=(.04, .94), textcoords="axes fraction", va="top", fontsize=9,
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1})
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + .20 * (top-bottom))
    ax.set_xlim(0, episode[-1] + 5)
    ax.set_xlabel("CEM 训练回合")
    ax.set_ylabel("相对 NRP 日均新增满足量（辆）")
    ax.grid(axis="y", lw=.6, color="#e2e8f0")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), frameon=False,
              borderaxespad=0, fontsize=9, handlelength=2)
    panel_title(fig, ax, "A", "调参收敛与计算预算", "Fold 2 · True OOF · 每回合覆盖 14 天")
    fig.text(ax.get_position().x0, .06,
             f"OCBA 8D  {evidence['ocba_sec']/60:.1f} min     "
             f"CEM {len(episode)} ep  {evidence['cem_sec']/60:.1f} min（串行）", fontsize=9)


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def sensitivity(fig, spec, evidence):
    ax = fig.add_subplot(spec)
    names = {"tau_d": "τD", "tau_l": "τL", "lam": "λ", "beta": "β", "mu": "μ",
             "phi": "φ", "eta": "η", "gamma_prepos": "γprepos"}
    tracks = evidence["spearman"]
    params = sorted(names, key=lambda k: max(abs(t[k]["spearman_r"]) for t in tracks if k in t),
                    reverse=True)
    for i, (track, color, label) in enumerate(zip(tracks, (BLUE, ORANGE),
                                                   ("7D · window", "8D · shift_guarded"))):
        for j, k in enumerate(params):
            if k not in track:
                continue  # γ_prepos only exists in 8D.
            v, p = track[k]["spearman_r"], track[k]["p_value"]
            y = j + (i-.5)*.34
            ax.barh(y, v, height=.28, color=color, label=label if j == 0 else None)
            ax.text(v + (.012 if v >= 0 else -.012), y, stars(p),
                    ha="left" if v >= 0 else "right", va="center", fontsize=10)
    ax.set_yticks(np.arange(len(params)), [names[k] for k in params])
    ax.invert_yaxis()
    ax.set_xlim(-.34, .73)
    ax.axvline(0, lw=.9, color="#475569")
    ax.set_xlabel("Spearman 秩相关系数")
    ax.grid(axis="x", color="#e2e8f0", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), frameon=False,
              fontsize=9, borderaxespad=0)
    left, right = (t["tau_l"] for t in tracks)
    values = [f"{v['spearman_r']:+.3f}{stars(v['p_value'])}" for v in (left, right)]
    ax.axhspan(params.index("tau_l")-.46, params.index("tau_l")+.46, color="#f1f5f9", zorder=0)
    panel_title(fig, ax, "B", "参数敏感性", f"τL 方向翻转    {values[0]}  →  {values[1]}")
    fig.text(ax.get_position().x0, .06, "* p<0.05    ** p<0.01    *** p<0.001", fontsize=9)


def forest(fig, spec, suites):
    grid = spec.subgridspec(1, 2, width_ratios=(1, 1.04), wspace=.05)
    ax = fig.add_subplot(grid[0])
    table = fig.add_subplot(grid[1], sharey=ax)
    positions = (0, 1, 2, 3)
    ax.set_yticks(positions, [DISPLAY[p] for p in DISPLAY], fontsize=9)
    ax.set_ylim(3.6, -.64)
    ax.set_xlabel("较 NRP 新增满足量（辆 / 日）", fontsize=9)
    ax.grid(axis="x", color="#e2e8f0", lw=.7)
    ax.set_axisbelow(True)
    table.set_xlim(0, 1)
    table.set_axis_off()
    cols = (.12, .51, .87)
    for x, label in zip(cols, ("增量 (辆)", "GP01 / 非GP01", "行驶 (分)")):
        table.text(x, 1.01, label, transform=table.transAxes, ha="center", fontsize=9)
    for j, policy in enumerate(DISPLAY):
        for mode, dy, fmt, color, label in (
            (MC, -.16, "o", BLUE, "MC · 30 次"), (HIST, .16, "D", ORANGE, "历史回放"),
        ):
            row = suites[f"fold3_oof_{mode}"][policy]
            lift = row["vs_nrp"]
            x, y = lift["mean_diff"], j + dy
            ax.errorbar(x, y, xerr=[[x-lift["ci95_lo"]], [lift["ci95_hi"]-x]],
                        fmt=fmt, ms=5.5, capsize=3.5, lw=1.6, color=color,
                        label=label if j == 0 else None)
            values = (f"{x:+.2f}", f"{row['gp01_unmet']:.1f} / {row['non_gp01_unmet']:.1f}",
                      f"{row['travel_min']:.1f}")
            for col, text in zip(cols, values):
                table.text(col, y, text, ha="center", va="center", color=color, fontsize=9)
        if j < 3:
            for axis in (ax, table):
                axis.axhline(j+.5, color="#e2e8f0", lw=.6)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), frameon=False, ncol=2,
              borderaxespad=0, fontsize=9, columnspacing=1)
    panel_title(fig, ax, "C", "锁定 Fold 3 的策略比较", "True OOF · 14 天配对 Bootstrap 95% CI")
    p_mc, p_hi = (suites[f"fold3_oof_{m}"][RL]["vs_corehub"]["p_value"] for m in (MC, HIST))
    x = ax.get_position().x0
    fig.text(x, .105, "GP01 / 非GP01 为每班次未满足量（辆）", fontsize=9)
    fig.text(x, .06, f"CEM 与 OCBA 双侧配对检验    MC p={p_mc:.3g}    回放 p={p_hi:.3g}",
             fontsize=9)


def figure_p1(plt, summary):
    fig = plt.figure(figsize=(21, 7))
    grid = fig.add_gridspec(1, 3, left=.045, right=.987, top=.80, bottom=.32,
                            width_ratios=(1.17, .91, 1.64), wspace=.36)
    convergence(fig, grid[0], summary["fold2"])
    sensitivity(fig, grid[1], summary["fold2"])
    forest(fig, grid[2], summary["locked_fold3_benchmarks"])
    return fig


def audit_p0_text(fig):
    """Measure the artists actually drawn by Agg, including ticks, legend and colorbar text."""
    from matplotlib.text import Text
    from unittest.mock import patch

    boxes = []
    draw = Text.draw

    def measure(artist, renderer):
        draw(artist, renderer)
        if artist.get_visible() and artist.get_text().strip():
            boxes.append((artist.get_text(), artist.get_window_extent(renderer).frozen()))

    with patch.object(Text, "draw", measure):
        fig.canvas.draw()
    for i, (label, box) in enumerate(boxes):
        if "CoreHub" in label:
            raise ValueError(f"Unexpected figure text: {label}")
        if not all(fig.bbox.contains(*point) for point in box.get_points()):
            raise ValueError(f"Text outside figure: {label}")
        for other, region in boxes[:i]:
            if box.fully_overlaps(region):
                raise ValueError(f"Overlapping text: {label!r} / {other!r}")
    return len(boxes)


P0_FIGURES = (
    (figure_09a, "09a_fold3_14d_gp_slot_unmet.png"),
    (figure_09b, "09b_20260512_gp_stock_and_cum_unmet.png"),
)


def render(summary, *, only_p0=False, check_only=False, staged=None, lang="zh"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_phase4_figures import _set_style

    en = lang == "en"
    out = OUT / ("figures_en" if en else "figures")
    english_pngs = {}
    if not check_only:
        out.mkdir(exist_ok=True)
    with plt.rc_context():
        _set_style()
        if en:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        for make, filename in P0_FIGURES:
            if en:
                filename = filename.replace(".png", "_en.png")
            fig = make(plt, summary["p0"], lang=lang)
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="Glyph .* missing from .*")
                    if summary["p0"].get("policy_label") == DEEP:
                        from matplotlib.text import Text
                        from plot_training_slides import audit_selected
                        for artist in fig.findobj(Text):
                            if not en and re.search(r"OOF|NRP|Fold", artist.get_text(), re.I):
                                raise ValueError(f"{filename}: forbidden label {artist.get_text()}")
                        audit = audit_selected(fig, filename, lang=lang)
                        summary["p0"].setdefault("layout_checks", {})[filename] = audit
                        count = audit["text_count"]
                    else:
                        count = audit_p0_text(fig)
                    if not check_only:
                        dest = out / filename
                        if en:
                            buf = BytesIO()
                            fig.savefig(buf, format="png", dpi=300, facecolor="white")
                            english_pngs[dest] = buf.getvalue()
                        else:
                            fig.savefig(staged[dest] if staged else dest, dpi=300, facecolor="white")
                print(f"{filename}: {count} text labels, 0 overlaps, 0 out of bounds, "
                      "0 missing glyph warnings" + (", 0 CJK characters" if en else ""))
            finally:
                plt.close(fig)
        if english_pngs:
            from plot_training_slides import write_outputs
            write_outputs(english_pngs)
        if not only_p0:
            fig = figure_p1(plt, summary)
            try:
                fig.savefig(out / "10_tuning_ocba_vs_cem_and_sensitivity.png",
                            dpi=300, facecolor="white")
            finally:
                plt.close(fig)


def replace_cached_p0(raw, p0):
    """Splice the top-level value, retaining every byte on either side (including CRLF)."""
    source = raw.decode("utf-8")
    member = re.compile(r'\s*(?:\{|,)\s*("(?:\\.|[^"\\])*")\s*:\s*')
    decoder = json.JSONDecoder()
    end = 0
    while match := member.match(source, end):
        _, end = decoder.raw_decode(source, match.end())
        if json.loads(match[1]) == "p0":
            newline = "\r\n" if "\r\n" in source else "\n"
            value = json.dumps(p0, ensure_ascii=False, indent=2, allow_nan=False)
            value = value.replace("\n", newline + "  ")
            return (source[:match.end()] + value + source[end:]).encode("utf-8")
    raise ValueError(f"Missing top-level p0 in {CACHE.name}")


def main(args):
    if args.lang == "en":
        p0 = json.loads(DEEP_SUMMARY.read_text(encoding="utf-8"))
        if p0["policy_label"] != DEEP:
            raise ValueError(f"{DEEP_SUMMARY}: expected {DEEP} replay")
        render({"p0": p0}, only_p0=True, check_only=args.check_only, lang="en")
        return
    if args.check_only or args.refresh_p0 or args.refresh_p0_7d_deep:
        deep = args.refresh_p0_7d_deep
        p0 = refresh_p0_7d_deep() if deep else refresh_p0()
        if args.check_only:
            render({"p0": p0}, only_p0=True, check_only=True)
            return
        # Sibling files inherit their destination directory's Windows permissions.
        figures = OUT / "figures"
        figures.mkdir(exist_ok=True)
        with ExitStack() as cleanup:
            staged = {}
            summary_path = DEEP_SUMMARY if deep else CACHE
            for dest in [*(figures / name for _, name in P0_FIGURES), summary_path]:
                with NamedTemporaryFile(dir=dest.parent, suffix=dest.suffix, delete=False) as tmp:
                    staged[dest] = Path(tmp.name)
                cleanup.callback(staged[dest].unlink, missing_ok=True)
            render({"p0": p0}, only_p0=True, staged=staged)
            if deep:
                staged[summary_path].write_text(json.dumps(p0, ensure_ascii=False, indent=2,
                                                           allow_nan=False) + "\n", encoding="utf-8")
            else:
                staged[CACHE].write_bytes(replace_cached_p0(CACHE.read_bytes(), p0))
            for dest, tmp_path in staged.items():
                if not dest.is_file() or tmp_path.read_bytes() != dest.read_bytes():
                    tmp_path.replace(dest)
        return
    if args.reuse_json:
        summary = json.loads(CACHE.read_text(encoding="utf-8"))
        if summary["protocol"]["bootstrap_seed"] != BOOT_SEED:
            raise ValueError(f"{CACHE.name} uses a different bootstrap seed; regenerate the JSON")
    else:
        summary = evaluate(args.workers)
        CACHE.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    render(summary)


if __name__ == "__main__":
    main(arguments)
