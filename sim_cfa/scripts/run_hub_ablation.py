"""Controlled GP01 Core-Hub ablation strictly on Fold 2 OOF (14 days, 2026-04-13..2026-04-30)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sim_cfa.config import CFAParams, SimulationConfig, load_config  # noqa: E402
from sim_cfa.data import Dataset, load_dataset  # noqa: E402
from sim_cfa.environment import generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, Policy, RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
DEFAULT_OOF = ROOT / "outputs" / "gp_oof_predictions.csv"
DEFAULT_JSON = ROOT / "outputs" / "hub_ablation_fold2.json"
DEFAULT_CSV = ROOT / "outputs" / "hub_ablation_fold2.csv"

FOLD2_START = "2026-04-13"
FOLD2_END = "2026-04-30"


def _build_variants(base: CFAParams) -> list[tuple[str, CFAParams | None]]:
    return [
        ("NRP", None),
        ("CFA_default", base),
        ("CFA_A_shift_guard", replace(base, loading_horizon_mode="shift_guarded")),
        (
            "CFA_AB_g060_cut",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.60,
                terminal_load_cutoff=True,
            ),
        ),
        (
            "CFA_AB_g070_cut",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.70,
                terminal_load_cutoff=True,
            ),
        ),
        (
            "CFA_AB_g080_cut",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.80,
                terminal_load_cutoff=True,
            ),
        ),
        (
            "CFA_ABC_hub125",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.70,
                terminal_load_cutoff=True,
                gp_weight_mode="hub_boost",
                hub_weight=1.25,
            ),
        ),
        (
            "CFA_ABC_hub150",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.70,
                terminal_load_cutoff=True,
                gp_weight_mode="hub_boost",
                hub_weight=1.50,
            ),
        ),
        (
            "CFA_ABC_hub200",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.70,
                terminal_load_cutoff=True,
                gp_weight_mode="hub_boost",
                hub_weight=2.00,
            ),
        ),
        (
            "CFA_ABC_dem_share",
            replace(
                base,
                loading_horizon_mode="shift_guarded",
                gamma_prepos=0.70,
                terminal_load_cutoff=True,
                gp_weight_mode="demand_share",
            ),
        ),
    ]


def _run_suite(
    ds: Dataset,
    cfg: SimulationConfig,
    variants: list[tuple[str, CFAParams | None]],
    date_indices: list[int],
    mode: str,
    n_reps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg_m = replace(cfg, environment=replace(cfg.environment, mode=mode))
    reals = [
        (d_i, rep, generate_realization(ds, d_i, rep, cfg_m))
        for d_i in date_indices
        for rep in range(n_reps)
    ]

    episode_rows: list[dict[str, Any]] = []
    per_variant: dict[str, list[dict[str, Any]]] = {}

    for name, cfa_p in variants:
        pol: Policy
        if cfa_p is None:
            pol = NoRepositioningPolicy(cfg_m.operations)
            cfg_run = cfg_m
        else:
            cfg_run = replace(cfg_m, cfa=cfa_p)
            cfg_run.validate()
            pol = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfa_p)

        v_rows: list[dict[str, Any]] = []
        for d_i, rep, real in reals:
            m, _, tr = run_episode_detailed(ds, d_i, real, pol, cfg_run, record_trajectory=False)
            dem_gp = tr.gp_dem_bins.sum(axis=0)
            unmet_gp = tr.gp_unmet_bins.sum(axis=0)
            sr_gp = np.where(dem_gp > 0, (dem_gp - unmet_gp) / np.maximum(dem_gp, 1), 1.0)
            row = {
                "variant": name,
                "mode": mode,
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
            v_rows.append(row)
            episode_rows.append(row)
        per_variant[name] = v_rows

    nrp_by_key = {(r["date"], r["replication"]): r for r in per_variant["NRP"]}
    summary_rows: list[dict[str, Any]] = []
    for name, _ in variants:
        df = pd.DataFrame(per_variant[name])
        lifts = np.array(
            [
                r["satisfied"] - nrp_by_key[(r["date"], r["replication"])]["satisfied"]
                for r in per_variant[name]
            ],
            dtype=np.float64,
        )
        gp01_rel = np.array(
            [
                nrp_by_key[(r["date"], r["replication"])]["gp01_unmet"] - r["gp01_unmet"]
                for r in per_variant[name]
            ],
            dtype=np.float64,
        )
        non_rel = np.array(
            [
                nrp_by_key[(r["date"], r["replication"])]["non_gp01_unmet"] - r["non_gp01_unmet"]
                for r in per_variant[name]
            ],
            dtype=np.float64,
        )
        day_lifts = (
            pd.DataFrame({"date": df["date"], "lift": lifts}).groupby("date")["lift"].mean()
        )
        day_se = (
            float(day_lifts.std(ddof=1) / math.sqrt(len(day_lifts))) if len(day_lifts) > 1 else 0.0
        )
        summary_rows.append(
            {
                "variant": name,
                "mode": mode,
                "n_episodes": int(len(df)),
                "mean_demand": round(float(df["total_demand"].mean()), 2),
                "mean_satisfied": round(float(df["satisfied"].mean()), 2),
                "mean_unmet": round(float(df["unmet"].mean()), 2),
                "mean_service_rate_pct": round(100.0 * float(df["service_rate"].mean()), 2),
                "mean_lift": round(float(lifts.mean()), 2),
                "day_se_lift": round(day_se, 2),
                "gp01_unmet": round(float(df["gp01_unmet"].mean()), 2),
                "gp01_relief": round(float(gp01_rel.mean()), 2),
                "non_gp01_unmet": round(float(df["non_gp01_unmet"].mean()), 2),
                "non_gp01_relief": round(float(non_rel.mean()), 2),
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
        )
    return summary_rows, episode_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--oof-csv", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--mc-reps", type=int, default=10)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    paths = replace(cfg.paths, gp_pred_override_csv=args.oof_csv)
    ds = load_dataset(paths)

    fold2_idx = [i for i, d in enumerate(ds.dates) if FOLD2_START <= d <= FOLD2_END]
    assert len(fold2_idx) == 14, f"Expected 14 Fold-2 dates, got {len(fold2_idx)}"

    variants = _build_variants(cfg.cfa)
    sum_mc, ep_mc = _run_suite(ds, cfg, variants, fold2_idx, "poisson_mc", args.mc_reps)
    sum_hi, ep_hi = _run_suite(ds, cfg, variants, fold2_idx, "historical_replay", 1)

    for label, rows in [("Fold-2 OOF Poisson MC (14d x 10r)", sum_mc), ("Fold-2 OOF Hist Replay (14d)", sum_hi)]:
        print(f"\n=== {label} ===")
        hdr = (
            f"{'Variant':20s} | {'Sat':>6s} | {'SR%':>6s} | {'Lift(SE)':>12s} | "
            f"{'GP01_U(Rel)':>13s} | {'Non1_U(Rel)':>13s} | {'WstSR':>5s} | "
            f"{'Trv':>5s} | {'Wait':>5s} | {'FLoad':>5s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(
                f"{r['variant']:20s} | {r['mean_satisfied']:6.2f} | "
                f"{r['mean_service_rate_pct']:5.2f}% | "
                f"{r['mean_lift']:+6.2f}({r['day_se_lift']:4.2f}) | "
                f"{r['gp01_unmet']:5.1f}({r['gp01_relief']:+6.1f}) | "
                f"{r['non_gp01_unmet']:5.1f}({r['non_gp01_relief']:+6.1f}) | "
                f"{r['worst_gp_sr_pct']:5.1f} | {r['travel_min']:5.1f} | "
                f"{r['wait_min']:5.1f} | {r['final_load']:5.2f}"
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": f"fold2_oof_14d ({FOLD2_START}..{FOLD2_END})",
        "oof_csv": str(args.oof_csv),
        "mc_reps": args.mc_reps,
        "base_cfa": asdict(cfg.cfa),
        "poisson_mc_summary": sum_mc,
        "historical_replay_summary": sum_hi,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(ep_mc + ep_hi).to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_json} & {args.out_csv} ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
