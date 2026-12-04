"""Locked test-fold evaluation of a trained policy (RL-discovered parameters).

Discipline mirrors ``scripts/tune_cfa.py``: parameters are selected on the
training fold (Fold 2) and then evaluated **once** on the untouched test fold
(Fold 3), using paired CRN, a day-clustered bootstrap 95% CI, and an optional
in-sample-vs-OOF leakage audit.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sim_cfa.config import CFAParams, load_config

from .config import load_rl_config
from .evaluator import EvalResult, SimulationEvaluator
from .param_space import ParamSpace

_DEFAULT_RL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "rl_default.yaml"


def _params_from_best_json(path: Path) -> CFAParams:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    params = payload["params"] if "params" in payload else payload
    known = set(CFAParams.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    return CFAParams(**{k: v for k, v in params.items() if k in known})


def _params_from_yaml(path: Path) -> CFAParams:
    cfg = load_config(path)
    return cfg.cfa


def day_clustered_stats(
    rows: list[dict[str, Any]], n_boot: int = 10000, seed: int = 20261204
) -> dict[str, float]:
    """Bootstrap CI and paired t-test over per-day mean lifts."""
    from scipy.stats import t as student_t

    by_day: dict[int, list[float]] = {}
    for r in rows:
        by_day.setdefault(int(r["date_idx"]), []).append(float(r["lift"]))
    day_means = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    n = len(day_means)
    if n == 0:
        return {"mean_diff": 0.0, "day_se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0}
    mean_d = float(day_means.mean())
    se_d = float(day_means.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if se_d > 1e-12:
        t_stat = mean_d / se_d
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
    else:
        p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = day_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": round(mean_d, 2),
        "day_se": round(se_d, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "p_value": round(p_val, 6),
    }


def _summarize(result: EvalResult) -> dict[str, Any]:
    return {
        "mean_satisfied": round(result.mean_satisfied, 2),
        "mean_demand": round(result.mean_demand, 2),
        "mean_service_rate_pct": round(100.0 * result.mean_service_rate, 2),
        "mean_lift_vs_nrp": round(result.mean_lift, 2),
        "mean_travel_min": round(result.mean_travel_min, 1),
        "mean_wait_min": round(result.mean_wait_min, 1),
        "n_episodes": result.n_episodes,
        "day_clustered_lift": day_clustered_stats(result.rows),
    }


def evaluate(
    rl_config_path: str | Path,
    best_json: str | Path | None = None,
    params_yaml: str | Path | None = None,
    test_reps: int | None = None,
    quick: bool = False,
    compare: bool = True,
    audit_insample: bool | None = None,
) -> dict[str, Any]:
    """Score trained parameters on the test fold.

    ``quick=True`` is the post-training preview: 3 replications, no comparison
    policies, no in-sample audit. It writes ``rl_eval_<tag>_quick.*`` so the
    full locked-test artefacts are never overwritten.
    """
    cfg = load_rl_config(rl_config_path)
    sim = cfg["sim"]
    ev_cfg = cfg["evaluation"]
    out_dir = Path(ev_cfg["out_dir"])
    tag = ev_cfg.get("tag", "rl")
    best_json = Path(best_json) if best_json else out_dir / f"rl_best_{tag}.json"

    if quick:
        if test_reps is None:
            test_reps = 3
        compare = False
        if audit_insample is None:
            audit_insample = False
    if audit_insample is None:
        audit_insample = bool(ev_cfg.get("audit_insample", False))

    if params_yaml is not None:
        params = _params_from_yaml(Path(params_yaml))
        source = str(Path(params_yaml).resolve())
    else:
        params = _params_from_best_json(best_json)
        source = str(best_json)

    folds = {k: tuple(v) for k, v in cfg["folds"].items()}
    test_fold = ev_cfg.get("test_fold", "fold3")
    reps = list(range(int(test_reps if test_reps is not None else ev_cfg.get("test_reps", 30))))

    evaluator = SimulationEvaluator(
        config_path=sim["config"],
        oof_csv=sim.get("oof_csv"),
        use_oof=bool(sim.get("use_oof", True)),
        mode=sim.get("mode", "poisson_mc"),
        workers=int(sim.get("workers", 1)),
        folds=folds,
    )
    test_dates = evaluator.fold_indices(test_fold)
    mode_note = " QUICK PREVIEW" if quick else ""
    print(f"[eval]{mode_note} params from {source}\n[eval] test_fold={test_fold} "
          f"({len(test_dates)}d) reps={len(reps)}"
          f" compare={compare} insample_audit={audit_insample}")
    print(f"[eval] dataset={evaluator.dataset_summary()}")

    rl_result = evaluator.evaluate(params, test_dates, reps)
    report: dict[str, Any] = {
        "policy": "RL_best",
        "params": asdict(params),
        "params_source": source,
        "test_fold": test_fold,
        "test_reps": len(reps),
        "use_oof": bool(sim.get("use_oof", True)),
        "result": _summarize(rl_result),
    }

    # Optional comparison policies (e.g. tuned_hub.yaml, tuned_7d.yaml)
    comparisons: dict[str, Any] = {}
    rl_rows = {(r["date_idx"], r["replication"]): r for r in rl_result.rows}
    for cmp_path in (ev_cfg.get("compare_yamls", []) if compare else []):
        try:
            cmp_params = _params_from_yaml(Path(cmp_path))
        except Exception as exc:  # missing/invalid file shouldn't kill the run
            print(f"[eval] skip compare {cmp_path}: {exc}")
            continue
        res = evaluator.evaluate(cmp_params, test_dates, reps)
        cmp_rows = {(r["date_idx"], r["replication"]): r for r in res.rows}
        # RL-minus-compare paired lift difference
        diffs: dict[int, list[float]] = {}
        for key, rr in rl_rows.items():
            if key in cmp_rows:
                diffs.setdefault(int(rr["date_idx"]), []).append(
                    float(rr["lift"] - cmp_rows[key]["lift"])
                )
        diff_rows = [{"date_idx": d, "lift": float(np.mean(v))} for d, v in diffs.items()]
        comparisons[Path(cmp_path).name] = {
            "result": _summarize(res),
            "rl_minus_this": day_clustered_stats(diff_rows),
        }

    if comparisons:
        report["comparisons"] = comparisons

    # Leakage audit: same params, in-sample forecasts instead of OOF
    if audit_insample:
        try:
            ev_in = SimulationEvaluator(
                config_path=sim["config"],
                oof_csv=None,
                use_oof=False,
                mode=sim.get("mode", "poisson_mc"),
                workers=int(sim.get("workers", 1)),
                folds=folds,
            )
            res_in = ev_in.evaluate(params, ev_in.fold_indices(test_fold), reps)
            report["insample_audit"] = {
                "oof_mean_lift": round(rl_result.mean_lift, 2),
                "insample_mean_lift": round(res_in.mean_lift, 2),
                "optimism_bias": round(res_in.mean_lift - rl_result.mean_lift, 2),
            }
            ev_in.close()
        except Exception as exc:
            print(f"[eval] insample audit skipped: {exc}")

    # Persist (quick previews get their own suffix so the locked-test files survive)
    suffix = "_quick" if quick else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"rl_eval_{tag}{suffix}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = out_dir / f"rl_eval_{tag}{suffix}.csv"
    evaluator.rows_to_frame(rl_result.rows).to_csv(csv_path, index=False)

    # Console summary
    res = report["result"]
    ci = res["day_clustered_lift"]
    print(
        f"\n[eval] RL_best: sat={res['mean_satisfied']:.2f}/{res['mean_demand']:.2f} "
        f"({res['mean_service_rate_pct']:.2f}%) | lift={res['mean_lift_vs_nrp']:+.2f} "
        f"[{ci['ci95_lo']:+.1f},{ci['ci95_hi']:+.1f}] p={ci['p_value']:.4f} | "
        f"trv={res['mean_travel_min']:.1f}m wt={res['mean_wait_min']:.1f}m"
    )
    for name, block in report.get("comparisons", {}).items():
        c = block["result"]
        d = block["rl_minus_this"]
        print(
            f"[eval] vs {name}: lift={c['mean_lift_vs_nrp']:+.2f} | "
            f"RL-minus-it {d['mean_diff']:+.2f} [{d['ci95_lo']:+.1f},{d['ci95_hi']:+.1f}]"
        )
    if "insample_audit" in report:
        a = report["insample_audit"]
        print(
            f"[eval] leakage audit: OOF lift={a['oof_mean_lift']:+.2f} vs "
            f"insample={a['insample_mean_lift']:+.2f} (optimism {a['optimism_bias']:+.2f})"
        )
    print(f"\n[eval] saved -> {json_path}\n[eval] csv   -> {csv_path}")
    evaluator.close()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Locked test-fold evaluation of RL CFA params.")
    parser.add_argument("--config", type=Path, default=_DEFAULT_RL_CONFIG)
    parser.add_argument("--best-json", type=Path, default=None)
    parser.add_argument("--params-yaml", type=Path, default=None, help="Evaluate a sim_cfa YAML instead")
    parser.add_argument("--test-reps", type=int, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="3 reps, no comparisons, no leakage audit (saves *_quick.*)")
    parser.add_argument("--no-compare", action="store_true", help="Skip compare_yamls")
    parser.add_argument("--no-insample", action="store_true", help="Skip the leakage audit")
    args = parser.parse_args(argv)
    evaluate(
        args.config,
        args.best_json,
        args.params_yaml,
        args.test_reps,
        quick=args.quick,
        compare=not args.no_compare,
        audit_insample=False if args.no_insample else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
