"""Evaluate a trained CFA policy on the 2026-05-25..2026-06-29 operating data.

Example
-------
python policy_evaluation/evaluate_policy_real.py --check
python policy_evaluation/evaluate_policy_real.py --reps 3 --start-date 2026-05-25 --end-date 2026-05-29
python policy_evaluation/evaluate_policy_real.py --reps 30

The simulator itself is imported from ``sim_cfa`` unchanged; this script only
builds a new-period ``Dataset`` and a CRN realisation generator around it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Make ``peval`` importable when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from peval.data_adapter import (  # noqa: E402
    GPForecast,
    RealReplayDataset,
    build_eval_dataset,
    dataset_summary,
    load_arc_forecast,
    load_gp_forecast,
    load_initial_inventory_csv,
)
from peval.metrics import (  # noqa: E402
    day_clustered_stats,
    pairwise_diff,
    per_day_table,
    summarize_policy,
)
from peval.paths import (  # noqa: E402
    DEFAULT_ARC_FORECAST_CSV,
    DEFAULT_BASE_CONFIG,
    DEFAULT_COMPARE_YAMLS,
    DEFAULT_GP_FORECAST_CSV,
    DEFAULT_OUT_DIR,
    DEFAULT_POLICY_YAML,
    DEFAULT_TRIPS_CSV,
)
from peval.runner import (  # noqa: E402
    PolicySpec,
    load_main_config,
    load_policy_spec,
    prepare_config_for_policy,
    run_evaluation,
)

GP_5MIN_CSV = Path(__file__).with_name("gp_actuals_5min.csv")


def load_gp_actuals_5min(gp: GPForecast) -> dict[str, np.ndarray]:
    """Validate the selected observed dates against all half-hour GP totals.

    Each row counts test trip starts and ends independently by GP and local
    event time in [time, time + 5 min). Zero-count rows are required.
    """
    dates = [d for d, ok in zip(gp.dates, gp.observed) if ok]
    if not dates:
        return {}
    keys = ["date", "time", "gp_id"]
    times = pd.date_range("2000-01-01 06:30", periods=48, freq="5min").strftime("%H:%M")
    expected = pd.MultiIndex.from_product([dates, times, gp.gp_ids], names=keys)
    df = pd.read_csv(GP_5MIN_CSV)
    df = df.loc[df["date"].isin(dates)].set_index(keys, verify_integrity=True)
    if len(df) != len(expected) or not expected.isin(df.index).all():
        raise ValueError(f"{GP_5MIN_CSV.name}: expected 48 bins per GP per observed day")
    values = df.loc[expected, ["departures", "arrivals"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
        raise ValueError(f"{GP_5MIN_CSV.name}: counts must be non-negative integers")
    bins = values.astype(np.int64).reshape(len(dates), 48, len(gp.gp_ids), 2)
    totals = bins.reshape(len(dates), 8, 6, len(gp.gp_ids), 2).sum(axis=2)
    reference = np.stack((gp.act_dep[gp.observed], gp.act_arr[gp.observed]), axis=-1)
    if not np.array_equal(totals, reference):
        d, slot, g, _ = np.argwhere(totals != reference)[0]
        raise ValueError(f"GP actuals mismatch: {dates[d]}, slot {slot}, {gp.gp_ids[g]}")
    print(f"[data] {GP_5MIN_CSV.name}: {len(df)} rows, all half-hour totals verified")
    return dict(zip(dates, bins))


ASSUMPTIONS = [
    "Historical replay uses gp_actuals_5min.csv on observed days. Forecast-only days "
    "and poisson_mc retain the original sampling rules.",
    "The policy decision side uses the rolling OOF pred_departures/pred_arrivals in the same file.",
    "2026-06-29 has no observed trips and is excluded unless --include-unobserved is set.",
    "There is no observed Path/Patch panel for the new period; path-layer gross flow is a "
    "training-period template scaled to each day's GP departures, then split so that "
    "supply - demand equals the model's predicted arc net arrivals.",
    "Unless --initial-inventory-csv is supplied, every day reuses the static 06:30 snapshot "
    "from sim_cfa/configs/default.yaml (459 GP bikes + 396 Path bikes).",
    "This is a model-based what-if evaluation under fixed exogenous demand, not a causal "
    "estimate of the effect of deploying the policy in the field.",
]


def _select_dates(
    all_dates: list[str],
    start: str | None,
    end: str | None,
    max_dates: int | None,
) -> list[str]:
    dates = list(all_dates)
    if start is not None:
        dates = [d for d in dates if d >= start]
    if end is not None:
        dates = [d for d in dates if d <= end]
    if max_dates is not None:
        dates = dates[: int(max_dates)]
    if not dates:
        raise ValueError("No dates selected; check --start-date/--end-date")
    return dates


def _load_comparisons(
    paths: list[str],
    main_name: str,
) -> list[PolicySpec]:
    specs: list[PolicySpec] = []
    seen = {main_name}
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            print(f"[warn] comparison YAML not found, skip: {p}")
            continue
        name = p.stem
        while name in seen:
            name += "_cmp"
        spec = load_policy_spec(name=name, yaml_path=p)
        specs.append(spec)
        seen.add(name)
    return specs


def _nrp_summary(df: pd.DataFrame) -> dict[str, Any]:
    nrp = df.drop_duplicates(["date_idx", "replication"])[
        ["date_idx", "replication", "nrp_satisfied", "total_demand"]
    ].copy()
    nrp["service_rate"] = np.where(
        nrp["total_demand"] > 0, nrp["nrp_satisfied"] / nrp["total_demand"], 1.0
    )
    return {
        "n_episodes": int(len(nrp)),
        "mean_satisfied": round(float(nrp["nrp_satisfied"].mean()), 2),
        "mean_demand": round(float(nrp["total_demand"].mean()), 2),
        "mean_service_rate_pct": round(100.0 * float(nrp["service_rate"].mean()), 2),
        "mean_lift_vs_nrp": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CFA policy on the new operating period."
    )
    parser.add_argument("--policy-yaml", type=Path, default=DEFAULT_POLICY_YAML)
    parser.add_argument("--policy-json", type=Path, default=None,
                        help="Use params from rl_best_*.json or rl_train_report_*.json "
                             "(params/best_params) instead of a YAML")
    parser.add_argument("--policy-name", type=str, default=None)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG,
                        help="Topology/capacity source (training-period dataset)")
    parser.add_argument("--forecast-csv", type=Path, default=DEFAULT_GP_FORECAST_CSV)
    parser.add_argument("--arc-forecast-csv", type=Path, default=DEFAULT_ARC_FORECAST_CSV)
    parser.add_argument("--trips-csv", type=Path, default=DEFAULT_TRIPS_CSV,
                        help="Validation trips (metadata/coverage only)")
    parser.add_argument("--path-source", choices=("forecast", "zero"), default="forecast")
    parser.add_argument("--mode", choices=("historical_replay", "poisson_mc"),
                        default="historical_replay")
    parser.add_argument("--reps", type=int, default=30,
                        help="CRN replications per date (30 = paper protocol)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel processes across (date, rep); 1 = serial")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--max-dates", type=int, default=None,
                        help="Debug: use at most N dates")
    parser.add_argument("--include-unobserved", action="store_true",
                        help="Include dates without actuals, using predictions as ground truth")
    parser.add_argument("--initial-inventory-csv", type=Path, default=None,
                        help="Optional date,unit_id,inventory CSV")
    parser.add_argument("--compare-yaml", type=Path, action="append", default=None,
                        help="Repeatable comparison policy YAML")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Bootstrap seed (not the simulator CRN seed)")
    parser.add_argument("--check", action="store_true",
                        help="Build the dataset and print diagnostics without simulating")
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------ data
    base_cfg = load_main_config(args.base_config)
    from sim_cfa.data import load_dataset

    base_ds = load_dataset(base_cfg.paths)

    gp_all = load_gp_forecast(
        args.forecast_csv, include_unobserved=args.include_unobserved
    )
    observed_by_date = {
        d: bool(ok) for d, ok in zip(gp_all.dates, gp_all.observed)
    }
    if args.include_unobserved:
        candidate_dates = list(gp_all.dates)
    else:
        candidate_dates = [d for d in gp_all.dates if observed_by_date[d]]
    dates = _select_dates(candidate_dates, args.start_date, args.end_date, args.max_dates)
    gp = gp_all.select(dates)
    arc_net = load_arc_forecast(args.arc_forecast_csv, dates, base_ds.path_ids)
    ds = build_eval_dataset(base_ds, gp, arc_net, path_source=args.path_source)

    if args.mode == "historical_replay":
        if base_cfg.operations.tau_u != 5 or base_cfg.operations.slot_duration_min != 30:
            raise ValueError("Real GP replay requires 5-minute bins and 30-minute slots")
        ds = RealReplayDataset(**vars(ds), gp_actuals_5min=load_gp_actuals_5min(gp))

    # --------------------------------------------------------------- policies
    if args.policy_json is not None:
        main_cfg = base_cfg
        main_spec = load_policy_spec(
            name=args.policy_name or args.policy_json.stem,
            json_path=args.policy_json,
        )
    else:
        main_cfg = load_main_config(args.policy_yaml)
        main_spec = load_policy_spec(
            name=args.policy_name or args.policy_yaml.stem,
            yaml_path=args.policy_yaml,
        )
        # Physical assumptions must be compatible with the base dataset.
        for key in ("shift_duration_min", "slot_duration_min", "tau_u", "tau_n"):
            a = getattr(main_cfg.operations, key)
            b = getattr(base_cfg.operations, key)
            if a != b:
                raise ValueError(
                    f"policy config operations.{key}={a} differs from base {b}"
                )

    policies: list[PolicySpec] = [main_spec]
    if not args.no_compare:
        cmp_paths = (
            [str(p) for p in args.compare_yaml]
            if args.compare_yaml
            else [str(p) for p in DEFAULT_COMPARE_YAMLS if Path(p).exists()]
        )
        policies.extend(_load_comparisons(cmp_paths, main_spec.name))

    initial_overrides = None
    if args.initial_inventory_csv is not None:
        initial_overrides = load_initial_inventory_csv(
            args.initial_inventory_csv, dates, base_ds.gp_ids, base_ds.path_ids
        )

    # --------------------------------------------------------------- summary
    data_meta = dataset_summary(ds, gp)
    if isinstance(ds, RealReplayDataset):
        data_meta["gp_actuals_5min_csv"] = str(GP_5MIN_CSV)
        data_meta["gp_actuals_5min_dates"] = list(ds.gp_actuals_5min)
    data_meta.update(
        {
            "forecast_csv": str(args.forecast_csv),
            "arc_forecast_csv": str(args.arc_forecast_csv),
            "trips_csv": str(args.trips_csv),
            "path_source": args.path_source,
            "base_config": str(args.base_config),
            "initial_inventory_overrides": (
                str(args.initial_inventory_csv)
                if args.initial_inventory_csv is not None
                else "static training-period 06:30 snapshot"
            ),
            "excluded_unobserved_dates": [
                d for d in gp_all.dates if d not in set(dates)
            ],
        }
    )

    print(
        f"[data] forecast dates={len(gp_all.dates)} | selected={len(dates)} "
        f"({dates[0]}..{dates[-1]}) | observed={sum(observed_by_date.get(d, True) for d in dates)}"
    )
    unobserved = [d for d in dates if not observed_by_date.get(d, True)]
    if unobserved:
        print(f"[data] unobserved dates included: {', '.join(unobserved)}")
    excluded = [d for d in gp_all.dates if d not in set(dates) and not observed_by_date.get(d, True)]
    if excluded:
        print(f"[data] excluded (no actuals): {', '.join(excluded)}")
    print(
        f"[data] dates={data_meta['n_dates']} GP={data_meta['n_gp']} "
        f"Path={data_meta['n_path']} slots={data_meta['n_slots']} | "
        f"initial GP={data_meta['initial_gp_bikes']} Path={data_meta['initial_path_bikes']} | "
        f"demand={data_meta['gp_demand_total']} supply={data_meta['gp_supply_total']}"
    )

    if args.check:
        print("\n[check] dataset built successfully; no simulation run.")
        print(json.dumps(data_meta, ensure_ascii=False, indent=2))
        return 0

    # ------------------------------------------------------------------ run
    cfg = prepare_config_for_policy(main_cfg, main_spec.params)
    print(
        f"[run] mode={args.mode} path_source={args.path_source} reps={args.reps} "
        f"workers={args.workers} | policies={[p.name for p in policies]}"
    )
    df = run_evaluation(
        ds,
        cfg,
        policies=policies,
        date_indices=list(range(len(dates))),
        reps=list(range(args.reps)),
        mode=args.mode,
        initial_overrides=initial_overrides,
        observed_by_date=observed_by_date,
        workers=args.workers,
    )

    # -------------------------------------------------------------- reports
    boot_seed = int(args.seed) if args.seed is not None else 20261212
    policy_reports: dict[str, Any] = {}
    for spec in policies:
        summary = summarize_policy(df, spec.name, seed=boot_seed)
        policy_reports[spec.name] = {
            "source": spec.source,
            "params": asdict(spec.params),
            "summary": summary,
        }
        ci = summary.get("day_clustered_lift", {})
        print(
            f"[result] {spec.name}: lift={summary['mean_lift_vs_nrp']:+.2f} "
            f"[{ci.get('ci95_lo', 0):+.1f},{ci.get('ci95_hi', 0):+.1f}] "
            f"p={ci.get('p_value', 1):.4f} | "
            f"service={summary['mean_service_rate_pct']:.2f}% | "
            f"travel={summary['mean_travel_min']:.1f}m "
            f"wait={summary['mean_wait_min']:.1f}m"
        )

    nrp = _nrp_summary(df)
    print(
        f"[result] NRP: sat={nrp['mean_satisfied']:.2f}/{nrp['mean_demand']:.2f} "
        f"({nrp['mean_service_rate_pct']:.2f}%)"
    )

    pairwise: dict[str, Any] = {}
    for spec in policies[1:]:
        diff = pairwise_diff(df, main_spec.name, spec.name, seed=boot_seed)
        pairwise[spec.name] = diff
        print(
            f"[result] {main_spec.name} - {spec.name}: "
            f"{diff.get('mean_diff', 0):+.2f} "
            f"[{diff.get('ci95_lo', 0):+.1f},{diff.get('ci95_hi', 0):+.1f}] "
            f"p={diff.get('p_value', 1):.4f}"
        )

    residual = int(df["conservation_residual"].abs().max()) if len(df) else 0
    if residual != 0:
        print(f"[warn] non-zero conservation residual: max |residual|={residual}")
    else:
        print("[result] conservation residual: 0")

    tag = args.tag or f"{main_spec.name}_real"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{tag}_{args.mode}"
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"
    df.to_csv(csv_path, index=False)

    report = {
        "metadata": {
            "tag": tag,
            "mode": args.mode,
            "reps": int(args.reps),
            "workers": int(args.workers),
            "seed": boot_seed,
            "main_policy": main_spec.name,
            "policy_config": str(args.policy_yaml if args.policy_json is None else args.policy_json),
            "comparisons": [p.name for p in policies[1:]],
            "assumptions": ASSUMPTIONS,
            **data_meta,
        },
        "nrp": nrp,
        "policies": policy_reports,
        "pairwise_vs_main": pairwise,
        "per_day": per_day_table(df),
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[out] {json_path}\n[out] {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
