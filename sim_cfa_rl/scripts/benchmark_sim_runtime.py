"""Benchmark the minimal simulation unit (one episode = one date x one replication).

The atomic unit is ``sim_cfa.simulator.run_episode``; ``cfa_rl.evaluator._run_one``
wraps it and ``SimulationEvaluator.evaluate(params, [date_idx], [rep])`` exposes it
to the RL side. This script times, on the real data:

  1. dataset load (evaluator construction, per process);
  2. ExogenousRealization generation (cached after first use);
  3. one CFA episode and one NRP episode, over a date x replication grid;
  4. the default RL training episode (fold2 dates x train_reps), serial;
  5. the same episode with a 4-process pool, for scaling.

Usage (from the repo root):

    python sim_cfa_rl/scripts/benchmark_sim_runtime.py
    python sim_cfa_rl/scripts/benchmark_sim_runtime.py --fold fold3 --reps 3
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

SCRIPTS = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPTS.parents[1] / "src"))  # sim_cfa_rl/src
sys.path.insert(0, str(SCRIPTS.parents[2] / "sim_cfa" / "src"))

import numpy as np  # noqa: E402

from cfa_rl.evaluator import SimulationEvaluator, _run_one  # noqa: E402
from cfa_rl.param_space import ParamSpace  # noqa: E402

ROOT = SCRIPTS.parents[2]
CFG = ROOT / "sim_cfa" / "configs" / "default.yaml"
OOF = ROOT / "sim_cfa" / "outputs" / "gp_oof_predictions.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="fold2")
    ap.add_argument("--reps", type=int, default=3, help="replications per date")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t = time.perf_counter()
    ev = SimulationEvaluator(str(CFG), oof_csv=str(OOF), use_oof=True,
                             mode="poisson_mc", workers=1)
    print(f"dataset load + config: {time.perf_counter() - t:.2f}s")
    print("dataset:", ev.dataset_summary())

    cfg = ev.cfg
    ps = ParamSpace(track="core_hub_8d", tau_n=cfg.operations.tau_n,
                    gp_weight_mode="uniform", hub_weight=1.0, hub_gp="GP01")
    params = ps.to_params(np.full(ps.dim, 0.5))
    dates = ev.fold_indices(args.fold)
    reps = list(range(args.reps))

    cfa_t, nrp_t, epochs = [], [], []
    for rep in reps:
        for d in dates:
            real = ev._serial_real(d, rep)
            t = time.perf_counter()
            row = _run_one(cfg, ev.dataset, asdict(params), d, rep, "poisson_mc", real)
            cfa_t.append(time.perf_counter() - t)
            epochs.append(row["epochs"])
            t = time.perf_counter()
            _run_one(cfg, ev.dataset, None, d, rep, "poisson_mc", real)
            nrp_t.append(time.perf_counter() - t)

    cfa = np.array(cfa_t) * 1000
    nrp = np.array(nrp_t) * 1000
    print(f"\nCFA episodes n={len(cfa)}: mean={cfa.mean():.1f} ms  median={np.median(cfa):.1f}"
          f"  p90={np.percentile(cfa, 90):.1f}  max={cfa.max():.1f}"
          f"  (epochs mean={np.mean(epochs):.1f})")
    print(f"NRP episodes n={len(nrp)}: mean={nrp.mean():.1f} ms  median={np.median(nrp):.1f}")

    t = time.perf_counter()
    r = ev.evaluate(params, dates, reps)
    print(f"\nRL training episode ({args.fold}: {len(dates)} dates x {args.reps} reps = "
          f"{len(dates) * args.reps} CFA sims), serial: {time.perf_counter() - t:.2f}s"
          f"  mean_lift={r.mean_lift:.2f}")
    ev.close()

    if args.workers > 1:
        ev_par = SimulationEvaluator(str(CFG), oof_csv=str(OOF), use_oof=True,
                                     mode="poisson_mc", workers=args.workers)
        t = time.perf_counter()
        r = ev_par.evaluate(params, dates, reps)
        dt = time.perf_counter() - t
        print(f"same episode, workers={args.workers}: {dt:.2f}s"
              f"  ({dt / (len(dates) * args.reps) * 1000:.1f} ms/sim)  mean_lift={r.mean_lift:.2f}")
        ev_par.close()


if __name__ == "__main__":
    main()
