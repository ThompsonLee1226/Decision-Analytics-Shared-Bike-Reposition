"""Command-line interface for validating inputs and running CFA vs NRP simulations."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import load_config
from .data import load_dataset
from .simulator import run_comparison

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ds = load_dataset(cfg.paths)

    dep_diff = float(np.abs(ds.path_act_dep.sum(axis=2) - ds.patch_act_dep.sum(axis=2)).max())
    arr_diff = float(np.abs(ds.path_act_arr.sum(axis=2) - ds.patch_act_arr.sum(axis=2)).max())

    print(f"Config OK: {Path(args.config).resolve()}")
    print(f"Network: {ds.n_gp} GPs (init={int(ds.gp_initial.sum())} bikes), "
          f"{ds.n_path} base Paths (init={int(ds.path_initial.sum())} bikes), "
          f"870 directed Arcs, {len(ds.patch_ids)} Patches")
    print(f"Calendar: {ds.n_dates} dates ({ds.dates[0]} to {ds.dates[-1]}), "
          f"{ds.n_slots} slots/day ({cfg.operations.shift_duration_min:.0f} min)")
    print(f"Patch->Path allocation max conservation diff: dep={dep_diff:.2e}, arr={arr_diff:.2e}")
    print(f"Mode={cfg.environment.mode}, depot={cfg.depot.mode}, theta={cfg.cfa}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    env_cfg = cfg.environment
    if args.mode is not None:
        env_cfg = replace(env_cfg, mode=args.mode)
    if args.seed is not None:
        env_cfg = replace(env_cfg, seed=args.seed)
    if args.reps is not None:
        env_cfg = replace(env_cfg, n_replications=args.reps)

    cfa_updates: dict[str, float | bool] = {}
    for arg_name, field_name in (
        ("beta", "beta"),
        ("lam", "lam"),
        ("mu", "mu"),
        ("eta", "eta"),
        ("tau_l", "tau_l"),
        ("tau_d", "tau_d"),
        ("phi", "phi"),
    ):
        val = getattr(args, arg_name)
        if val is not None:
            cfa_updates[field_name] = val
    if args.no_enforce_weight_order:
        cfa_updates["enforce_weight_order"] = False
    params = replace(cfg.cfa, **cfa_updates) if cfa_updates else cfg.cfa

    cfg = replace(cfg, environment=env_cfg, cfa=params)
    cfg.validate()

    ds = load_dataset(cfg.paths)
    if args.dates is not None:
        dates = [d.strip() for d in args.dates.split(",") if d.strip()]
        if not dates:
            raise ValueError("--dates must specify at least one YYYY-MM-DD date")
    elif args.n_days is not None:
        if args.n_days < 1:
            raise ValueError(f"--n-days must be >= 1, got {args.n_days}")
        dates = list(ds.dates[: args.n_days])
    else:
        dates = list(ds.dates)

    df = run_comparison(ds, cfg, dates=dates, n_replications=cfg.environment.n_replications)

    nrp = df[df["policy"] == "NRP"].reset_index(drop=True)
    cfa = df[df["policy"] == "CFA"].reset_index(drop=True)
    lift = cfa["satisfied_gp_demand"] - nrp["satisfied_gp_demand"]
    sr_lift = (cfa["service_rate"] - nrp["service_rate"]) * 100.0

    print(
        f"=== CFA vs NRP ({cfg.environment.mode}, depot={cfg.depot.mode}, "
        f"beta={cfg.cfa.beta:g}, dates={len(dates)}, reps={cfg.environment.n_replications}) ==="
    )
    print(f"NRP mean satisfied GP demand: {nrp['satisfied_gp_demand'].mean():.2f} / "
          f"{nrp['total_gp_demand'].mean():.2f} "
          f"(service rate {nrp['service_rate'].mean() * 100:.2f}%)")
    print(f"CFA mean satisfied GP demand: {cfa['satisfied_gp_demand'].mean():.2f} / "
          f"{cfa['total_gp_demand'].mean():.2f} "
          f"(service rate {cfa['service_rate'].mean() * 100:.2f}%)")
    print(f"Mean lift (CFA - NRP):        {lift.mean():+.2f} bikes/shift "
          f"({sr_lift.mean():+.2f} pp, min={lift.min():+.0f}, max={lift.max():+.0f})")
    print(f"CFA ops means: epochs={cfa['epochs'].mean():.1f}, "
          f"waits={cfa['wait_count'].mean():.1f} ({cfa['wait_min'].mean():.1f} min), "
          f"travel={cfa['travel_min'].mean():.1f} min, "
          f"loaded={cfa['total_loaded_gp'].mean():.1f}, "
          f"unloaded={cfa['total_unloaded_gp'].mean():.1f}, "
          f"enroute={cfa['total_collected_enroute'].mean():.1f}/"
          f"{cfa['total_planned_enroute'].mean():.1f}")
    print(f"Max abs conservation residual: {int(df['conservation_residual'].abs().max())}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df["beta"] = np.where(df["policy"] == "CFA", cfg.cfa.beta, np.nan)
        df.to_csv(out_path, index=False)
        print(f"Saved detailed results to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim-cfa",
        description="Rolling CFA shared-bike dynamic repositioning simulator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Validate YAML config and zip archive integrity")
    p_check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_check.set_defaults(func=_cmd_check)

    p_run = sub.add_parser("run", help="Run CFA vs NRP CRN simulation")
    p_run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_run.add_argument("--mode", choices=["poisson_mc", "historical_replay"], default=None)
    p_run.add_argument("--dates", type=str, default=None, help="Comma-separated YYYY-MM-DD dates")
    p_run.add_argument("--n-days", type=int, default=None, help="First N dates from dataset")
    p_run.add_argument("--reps", type=int, default=None, help="Replications per date")
    p_run.add_argument("--seed", type=int, default=None, help="Base CRN RNG seed")
    p_run.add_argument("--beta", type=float, default=None, help="Override destination weight beta")
    p_run.add_argument("--lam", type=float, default=None, help="Override time cost weight lambda")
    p_run.add_argument("--mu", type=float, default=None, help="Override retained-bike weight mu")
    p_run.add_argument("--eta", type=float, default=None, help="Override surplus pickup weight eta")
    p_run.add_argument("--tau-l", type=float, default=None, help="Override loading lookahead tau_L")
    p_run.add_argument("--tau-d", type=float, default=None, help="Override unload lookahead tau_D")
    p_run.add_argument("--phi", type=float, default=None, help="Override en-route time ratio phi")
    p_run.add_argument(
        "--no-enforce-weight-order",
        action="store_true",
        help="Disable 0 <= eta <= mu <= beta <= 1 - lam*tau_n check for exploratory baselines",
    )
    p_run.add_argument(
        "--output", type=Path, default=None, help="Optional CSV path for episode rows"
    )
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
