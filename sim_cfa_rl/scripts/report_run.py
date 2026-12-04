"""Summarise a finished training run instantly -- no simulation, no evaluation.

Reads the artefacts ``train.py`` already wrote (``rl_train_report_<tag>.json``
and ``rl_history_<tag>.csv``) and prints the best episode, parameters, and the
best-so-far learning curve. Use it right after training ends; run
``evaluate.py --quick`` only when you want test-fold numbers.

    python -B sim_cfa_rl/scripts/report_run.py
    python -B sim_cfa_rl/scripts/report_run.py --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_RL_CONFIG = ROOT / "sim_cfa_rl" / "configs" / "rl_default.yaml"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Instant summary of a training run.")
    p.add_argument("--config", type=Path, default=_DEFAULT_RL_CONFIG)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--plot", action="store_true", help="Also write a learning-curve PNG (matplotlib)")
    args = p.parse_args(argv)

    import sys

    sys.path.insert(0, str(ROOT / "sim_cfa_rl" / "src"))
    from cfa_rl.config import load_rl_config

    cfg = load_rl_config(args.config)
    tag = args.tag or cfg["evaluation"].get("tag", "rl")
    out_dir = Path(cfg["evaluation"]["out_dir"])
    report_path = out_dir / f"rl_train_report_{tag}.json"
    hist_path = out_dir / f"rl_history_{tag}.csv"

    if not report_path.exists():
        print(f"[report] missing {report_path}; run train.py first")
        return 1
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    best = rep.get("best_params") or rep.get("params") or {}
    n_ep = rep.get("episodes")
    elapsed = rep.get("elapsed_sec")
    best_episode = None
    best_json = out_dir / f"rl_best_{tag}.json"
    if best_json.exists():
        best_episode = json.loads(best_json.read_text(encoding="utf-8")).get("episode")
    print(f"run tag        : {rep.get('tag', tag)}  (agent={rep.get('agent')}, "
          f"track={rep.get('track')} {rep.get('dim')}D)")
    print(f"episodes       : {n_ep}   wall time: {elapsed:.1f}s "
          f"({elapsed / max(n_ep or 1, 1):.2f}s/episode)" if elapsed else f"episodes       : {n_ep}")
    if best_episode is not None:
        print(f"best episode   : #{best_episode}   reward = {rep.get('best_reward'):+.2f}")
    else:
        print(f"best reward    : {rep.get('best_reward'):+.2f}")
    if rep.get("best_summary"):
        s = rep["best_summary"]
        print(f"  training-fold means: lift={s.get('mean_lift', 0):+.2f}  "
              f"service_rate={100 * s.get('mean_service_rate', 0):.2f}%  "
              f"travel={s.get('mean_travel_min', 0):.1f} min  "
              f"wait={s.get('mean_wait_min', 0):.1f} min")
    print("best params    :")
    for k, v in best.items():
        if isinstance(v, float):
            print(f"  {k:20s} {v:.4f}")
        elif k in ("tau_l", "tau_d"):
            print(f"  {k:20s} {v:.0f}")
        else:
            print(f"  {k:20s} {v}")
    print(f"artefacts      : {out_dir / f'rl_best_{tag}.json'}  |  "
          f"{out_dir / f'tuned_rl_{tag}.yaml'}")

    if not hist_path.exists():
        return 0
    import pandas as pd

    hist = pd.read_csv(hist_path)
    top = hist.nlargest(5, "reward")[["episode", "reward", "mean_lift", "generation"]]
    print("\ntop-5 episodes :")
    for _, r in top.iterrows():
        print(f"  ep {int(r['episode']):4d}  gen {int(r['generation']):3d}  "
              f"reward {r['reward']:+8.2f}  lift {r['mean_lift']:+8.2f}")
    # Best-so-far at the end of each generation
    per_gen = hist.assign(best=hist["reward"].cummax()).groupby("generation")["best"].last()
    print("\nbest-so-far by generation (last 10):")
    for gen, val in list(per_gen.items())[-10:]:
        print(f"  gen {gen:3d}: {val:+8.2f}")

    if args.plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
            ax.plot(hist["episode"], hist["reward"], color="#94a3b8", lw=0.8, label="per-episode reward")
            ax.plot(hist["episode"], hist["reward"].cummax(), color="#2563eb", lw=1.8,
                    label="best so far")
            ax.set_xlabel("episode")
            ax.set_ylabel("reward = mean lift vs NRP (bikes/shift)")
            ax.set_title(f"RL training — tag={tag}")
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right")
            png = out_dir / f"learning_curve_{tag}.png"
            fig.tight_layout()
            fig.savefig(png)
            print(f"\n[report] plot -> {png}")
        except Exception as exc:  # matplotlib is optional
            print(f"\n[report] plot skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
