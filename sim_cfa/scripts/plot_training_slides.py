"""从存档重建调度训练图。--check-only 只读数据并向标准输出打印核验摘要。"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from dataclasses import asdict
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "sim_cfa"
RL = ROOT / "sim_cfa_rl"
OUT = SIM / "outputs"
sys.path[:0] = [str(SIM / "src"), str(RL / "src")]
from cfa_rl.param_space import ParamSpace
from sim_cfa.config import load_config

CONFIGS = {
    "Default": SIM / "configs/default.yaml",
    "Tuned_7D": SIM / "configs/tuned_7d.yaml",
    "OCBA_8D": SIM / "configs/tuned_hub.yaml",
    "CEM_8D": RL / "outputs/tuned_rl_rl.yaml",
}
SOURCES = {
    **CONFIGS,
    "rl_config": RL / "configs/rl_default.yaml",
    "history": RL / "outputs/rl_history_rl.csv",
    "best": RL / "outputs/rl_best_rl.json",
    "report": RL / "outputs/rl_train_report_rl.json",
    "tuning": OUT / "tuning_oof_results.json",
    "locked": OUT / "rl_vs_ocba_fold3_30rep.json",
    "oof": OUT / "gp_oof_predictions.csv",
    "calendar": OUT / "benchmark_57d_constrained.csv",
}
POLICIES = {"NRP": "NRP", "Default": "CFA_constrained_default",
            "Tuned_7D": "Tuned_7D_CFA", "OCBA_8D": "Tuned_CoreHub_CFA",
            "CEM_8D": "RL_CEM_8D"}
COLORS = dict(zip(POLICIES, ["#94A3B8", "#64748B", "#2563EB", "#D97706", "#059669"]))
MARKS = dict(zip(CONFIGS, ["o", "s", "D", "^"]))
INK, MUTED, LINE = "#182D40", "#47596B", "#D8E2E9"
BLUE, ORANGE, GREEN = (COLORS[p] for p in ("Tuned_7D", "OCBA_8D", "CEM_8D"))
PARAMS = ("tau_d", "tau_l", "phi", "lam", "beta", "mu", "eta", "gamma_prepos")
SYMBOLS = (r"$\tau_D$", r"$\tau_L$", r"$\varphi$", r"$\lambda$",
           r"$\beta$", r"$\mu$", r"$\eta$", r"$\gamma$")
WEIGHT_CONSTRAINTS = (r"$0 < \eta \leq \mu < \gamma_{\rm prepos} < \beta \leq 1-\lambda\tau_n$",
                      r"$\beta-\eta > \lambda\tau_n$")
MC, REPLAY, INSAMPLE = ("fold3_oof_poisson_mc", "fold3_oof_historical_replay",
                        "fold3_insample_poisson_mc")


def read_json(key):
    return json.loads(SOURCES[key].read_text(encoding="utf-8"))


def calendar_split(locked, tuning, rl):
    oof = pd.read_csv(SOURCES["oof"], usecols=["date", "fold", "gp_id", "slot"])
    all_dates = sorted(pd.read_csv(SOURCES["calendar"], usecols=["date"]).date.unique())
    folds = [sorted(g.date.unique()) for _, g in oof.groupby("fold", sort=True)]
    initial = [d for d in all_dates if d < folds[0][0]]
    windows = [initial, *folds]
    assert set(oof.fold) == {1, 2, 3}
    assert [len(w) for w in windows] == [15, 14, 14, 14] and sum(windows, []) == all_dates
    for i, key in [(2, "val_fold2"), (3, "locked_test_fold3")]:
        ends = [windows[i][0], windows[i][-1]]
        assert ends == tuning["split"][key] == rl["folds"][f"fold{i}"]
    assert folds[-1] == locked["protocol"]["dates"]
    return windows, int(oof.gp_id.nunique()), int(oof.slot.nunique())


def reconstruct_cem(rl, report, best):
    log = pd.read_csv(SOURCES["history"], float_precision="round_trip").sort_values("episode")
    cfg, training = rl["agent"]["cem"], rl["training"]
    pop, dim = cfg["population_size"], report["dim"]
    n_elite = max(1, int(round(cfg["elite_frac"] * pop)))
    total = len(log)
    assert (total, pop, n_elite) == (600, 24, 6)
    assert training["total_episodes"] == report["episodes"] == total
    episodes = log.episode.to_numpy()
    np.testing.assert_array_equal(episodes, np.arange(1, total + 1))
    np.testing.assert_array_equal(log.reward, log.mean_lift)
    assert rl["reward"] == best["reward_config"] == report["reward_config"]
    assert rl["reward"] == dict(lift_weight=1, travel_weight=0, wait_weight=0,
                                service_rate_weight=0, normalize=False)
    # generation in the CSV is the state AFTER observe(), including boundary episodes.
    gen_idx = (episodes - 1) // pop
    np.testing.assert_array_equal(log.generation, episodes // pop)
    log["unmet_pct"] = (1 - log.mean_service_rate) * 100
    action_cols = [f"a{i}" for i in range(dim)]
    assert log.mean_service_rate.between(0, 1).all()
    assert log[action_cols].ge(0).all().all() and log[action_cols].le(1).all().all()
    records = []
    historical_best = -np.inf
    for idx, group in log.groupby(gen_idx):
        assert len(group) == pop
        rewards = group.reward.to_numpy()
        elite_idx = np.argsort(-rewards)[:n_elite]
        elite = group[action_cols].to_numpy()[elite_idx]
        historical_best = max(historical_best, rewards.max())
        records.append(dict(
            generation=int(idx + 1), episodes=len(group), end_episode=int(group.episode.iloc[-1]),
            reward_mean=float(rewards.mean()), loss_mean=float((-rewards).mean()),
            reward_sd=float(rewards.std(ddof=0)), elite_reward_mean=float(rewards[elite_idx].mean()),
            running_best=float(historical_best), unmet_pct=float(group.unmet_pct.mean()),
            travel_min=float(group.mean_travel_min.mean()), mean=elite.mean(axis=0).tolist(),
            std=np.maximum(elite.std(axis=0) + cfg["extra_std"], cfg["min_std"]).tolist(),
        ))
    state = best["agent_state"]
    assert len(records) == 25 and state["generation"] == 20
    saved = records[state["generation"] - 1]
    assert saved["end_episode"] == 480
    mean_err = float(np.max(np.abs(np.subtract(saved["mean"], state["mean"]))))
    std_err = float(np.max(np.abs(np.subtract(saved["std"], state["std"]))))
    mean_equal = np.array_equal(saved["mean"], state["mean"])
    std_equal = np.array_equal(saved["std"], state["std"])
    assert mean_equal and std_equal, (mean_err, std_err)
    peak = log.loc[log.episode.eq(best["episode"])].iloc[0]
    assert historical_best == best["reward"] == report["best_reward"] == peak.reward
    np.testing.assert_array_equal(peak[action_cols].to_numpy(dtype=float), best["action"])
    return dict(generations=records, episodes=total, population_size=pop, elites=n_elite,
                elite_frac=cfg["elite_frac"], init_std=cfg["init_std"], min_std=cfg["min_std"],
                dim=dim, elapsed_sec=report["elapsed_sec"], training=training,
                serial=rl["sim"]["workers"] == 1, peak_episode=best["episode"],
                peak_reward=best["reward"], all_episode_mean=float(log.mean_lift.mean()),
                checkpoint=dict(generation=state["generation"], end_episode=saved["end_episode"],
                                mean_array_equal=mean_equal, std_array_equal=std_equal,
                                mean_max_abs_error=mean_err, std_max_abs_error=std_err))


def parameter_table(configs, best):
    assert [d["name"] for d in best["param_space"]["dims"]] == list(PARAMS)
    policies = {}
    for name, cfg in configs.items():
        track = "core_hub_8d" if name.endswith("8D") else "standard_7d"
        space = ParamSpace(track=track, tau_n=cfg.operations.tau_n)
        p, cost = cfg.cfa, cfg.cfa.lam * cfg.operations.tau_n
        assert 0 < p.eta <= p.mu < p.beta <= 1 - cost and p.beta - p.eta > cost
        if space.hub_mode:
            assert p.mu < p.gamma_prepos < p.beta
        else:
            assert p.gamma_prepos == 0 and p.tau_l >= p.tau_d
        policies[name] = dict(track=track, values={k: getattr(p, k) for k in PARAMS},
                              action=space.to_action(p).tolist())
    space = ParamSpace(track=best["param_space"]["track"], tau_n=best["param_space"]["tau_n"])
    # Search limits come from the same decoder used by the training code.
    lo, hi = space.to_params(space.low), space.to_params(space.high)
    ranges = [f"离散 {min(g):g}–{max(g):g} min" for g in (space.tau_d_grid, space.tau_l_grid)]
    ranges += [f"{lo.phi:g}–{hi.phi:g}", f"对数 {lo.lam:.2f}–{hi.lam:.2f}",
               f"{lo.beta:.2f} 至 1 − c", f"{lo.mu:.2f} 至 β − 2ε（8D）",
               "ε 至 min(μ, β − c − ε)", "μ + ε 至 β − ε"]
    return policies, ranges, space.eps


def locked_results(locked, dates):
    benchmarks = locked["locked_fold3_benchmarks"]
    metrics = ("mean_unmet", "gp01_unmet", "non_gp01_unmet", "mean_service_rate_pct",
               "worst_gp_sr_pct", "travel_min", "wait_min")
    scenes = {}
    for scene in (MC, REPLAY, INSAMPLE):
        rows = {}
        for name, key in POLICIES.items():
            row = benchmarks[scene][key]
            rows[name] = {k: row[k] for k in metrics}
            if name != "NRP":
                paired = row["vs_nrp"]
                assert set(paired["daily_mean_diff"]) == set(dates)
                lift = float(np.mean([paired["daily_mean_diff"][d] for d in dates]))
                assert abs(lift - paired["mean_diff"]) < 0.0051
                rows[name].update(lift=lift, ci95=[paired["ci95_lo"], paired["ci95_hi"]])
        scenes[scene] = rows
    paired = {}
    for scene in (MC, REPLAY):
        comparison = benchmarks[scene][POLICIES["CEM_8D"]]["vs_corehub"]
        daily = [comparison["daily_mean_diff"][day] for day in dates]
        paired[scene] = dict(comparison, mean_from_days=float(np.mean(daily)),
                             wins=sum(v > 0 for v in daily), losses=sum(v < 0 for v in daily),
                             ties=sum(v == 0 for v in daily))
    diff = [paired[MC]["daily_mean_diff"][day] for day in dates]
    demand = {r["date"]: r["total_demand"] for r in locked["rl_episodes"]
              if r["forecast_source"] == "oof" and r["mode"] == "historical_replay"}
    assert set(dates) == set(demand)
    mc = scenes[MC]
    return dict(scenarios=scenes, paired=paired, mc_daily_diff=diff, historical_demand=demand,
                wins=paired[MC]["wins"], losses=paired[MC]["losses"],
                ties=paired[MC]["ties"], protocol=locked["protocol"],
                optimism={p: scenes[INSAMPLE][p]["lift"] - mc[p]["lift"] for p in CONFIGS},
                gp01_reduction=round(mc["OCBA_8D"]["gp01_unmet"] - mc["CEM_8D"]["gp01_unmet"], 2),
                other_increase=round(mc["CEM_8D"]["non_gp01_unmet"] - mc["OCBA_8D"]["non_gp01_unmet"], 2))


def load_data():
    configs = {p: load_config(path) for p, path in CONFIGS.items()}
    rl = yaml.safe_load(SOURCES["rl_config"].read_text(encoding="utf-8"))
    best, report, tuning, locked = map(read_json, ("best", "report", "tuning", "locked"))
    windows, gp, slots = calendar_split(locked, tuning, rl)
    params, ranges, eps = parameter_table(configs, best)
    assert best["params"] == report["best_params"] == locked["rl_params"] == asdict(configs["CEM_8D"].cfa)
    ocba = tuning["track2_8d_core_hub"]
    rank = sorted(ocba["ocba_ranking"], key=lambda r: -r["mean_lift"])
    assert rank[0]["params"] == ocba["winner"] == asdict(configs["OCBA_8D"].cfa)
    assert sum(r["n_reps"] for r in rank) == ocba["stage2b_budget_used"]
    ops = asdict(configs["Default"].operations)
    assert slots * ops["slot_duration_min"] == ops["shift_duration_min"]
    # The clock times are documented on the shift_duration_min line of default.yaml.
    clock_line = next(s for s in CONFIGS["Default"].read_text(encoding="utf-8").splitlines()
                      if s.lstrip().startswith("shift_duration_min:"))
    start, end = re.findall(r"\b\d\d:\d\d\b", clock_line)
    assert rl["training"]["train_fold"] == "fold2" and rl["evaluation"]["test_fold"] == "fold3"
    assert rl["sim"]["use_oof"] and configs["Default"].environment.gp_rate_source == "actuals"
    mc_reps = len(locked["protocol"]["reps"]["poisson_mc"])
    assert mc_reps == rl["evaluation"]["test_reps"] == tuning["split"]["test_mc_reps"]
    return dict(sources={k: p.relative_to(ROOT).as_posix() for k, p in SOURCES.items()},
                calendar=windows, gp_count=gp, directed_pairs=gp * (gp - 1), slots=slots,
                clock=f"{start}–{end}", operations=ops, depot=configs["Default"].depot.mode,
                mc_reps=mc_reps, seed=locked["protocol"]["seed"], policies=params, ranges=ranges, eps=eps,
                cem=reconstruct_cem(rl, report, best), locked=locked_results(locked, windows[-1]),
                ocba=dict(sobol_count=ocba["stage1_count"], sobol_top=len(ocba["stage1_top5"]),
                          powell_evals=ocba["stage2a_unique_evals"], rounds=ocba["stage2b_ocba_rounds"],
                          budget=ocba["stage2b_budget_used"], elapsed_sec=ocba["elapsed_sec"],
                          ranking=[{k: v for k, v in r.items() if k != "params"} for r in rank]),
                tuned_7d_sec=tuning["track1_7d_standard"]["elapsed_sec"],
                definitions=dict(reward="mean_lift vs paired NRP (bikes/day)", loss="-mean_lift",
                                 unmet_pct="episode (1 - mean_service_rate) * 100, then generation mean",
                                 fold2_cem_reference="unweighted mean over all sampled training episodes",
                                 optimism="mean of daily in-sample MC lift minus mean of daily OOF MC lift",
                                 early_ocba="Stage 1/2a replication counts and Powell starts absent in audited JSON."))


def slide(title, subtitle):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 6.75), dpi=300, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.045, .94, title, size=18, weight="bold", va="center", color=INK)
    fig.text(.046, .867, subtitle, size=11, va="center", color=MUTED)
    return fig


def footnote(fig, text):
    fig.text(.046, .042, text, fontsize=10, color=MUTED, va="center")


def chart(fig, rect=(.105, .19, .81, .59), grid="y"):
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LINE)
    ax.tick_params(length=3, color=LINE, labelcolor=MUTED)
    if grid:
        ax.grid(axis=grid, color=LINE, lw=.65)
    ax.set_axisbelow(True)
    return ax


def page_axes(fig):
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def label(ax, x, y, s, size=10, color=INK, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, va="center", **kw)


def box(ax, x, y, w, h, face, edge=LINE):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008",
                                linewidth=1, edgecolor=edge, facecolor=face))


def connector(ax, vertices, color=MUTED):
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MplPath

    ax.add_patch(FancyArrowPatch(path=MplPath(vertices), arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.2, color=color))


def architecture(d):
    from matplotlib.patches import FancyArrowPatch, Rectangle
    from matplotlib.path import Path as MplPath

    c, o, ops = d["cem"], d["ocba"], d["operations"]
    train = int(c["training"]["train_fold"].removeprefix("fold"))
    test = d["calendar"].index(d["locked"]["protocol"]["dates"])
    fig = slide("CFA 策略参数优化与测试流程",
                f"第 {train} 折样本外调参  →  分别冻结参数  →  第 {test} 折测试")
    ax = page_axes(fig)
    # Coordinates are typographic points measured from the top left of the page.
    width, height = fig.get_size_inches() * 72
    ax.set(xlim=(0, width), ylim=(height, 0))

    def rect(x, y, w, h, face, edge="none", lw=.7, style="-"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                               linewidth=lw, linestyle=style))

    def text_box(x, y, w, h, text, size=10):
        rect(x, y, w, h, "white", LINE)
        label(ax, x + w / 2, y + h / 2, text, size, ha="center")

    def arrow(start, end, color=MUTED, *, lw=.95, style="-"):
        ax.add_patch(FancyArrowPatch(path=MplPath([start, end]), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=lw, linestyle=style,
                                     color=color, zorder=2))

    label(ax, 18, 103, "输入", 12, weight="bold")
    rect(18, 120, 144, 40, "white", LINE)
    label(ax, 90, 132, "路网与车辆", 11, ha="center", weight="bold")
    label(ax, 90, 149, rf"{d['gp_count']} 个集散点 · {d['directed_pairs']} 条有向弧 · $Q={ops['vehicle_capacity']}$",
          8.1, MUTED, ha="center")
    text_box(18, 167, 144, 22, "样本外到达/出发预测")
    text_box(18, 194, 144, 22, "历史到达/出发计数")

    rect(174, 87, 474, 360, "white", MUTED, .85, (0, (4, 3)))
    label(ax, 187, 104, f"第 {train} 折参数优化", 13, weight="bold")
    label(ax, 635, 104, f"{len(d['calendar'][train])} 天", 10, MUTED, ha="right")

    rect(186, 218, 185, 74, "white", LINE)
    label(ax, 206, 231, "参数解码", 12, weight="bold")
    label(ax, 206, 248, rf"$a\in[0,1]^{{{c['dim']}}}\rightarrow\theta$", 11)
    rect(201, 257, 164, 31, "white", LINE)
    for y, constraint in zip((264, 280), WEIGHT_CONSTRAINTS):
        label(ax, 283, y, constraint, 9.2, ha="center")

    rect(403, 128, 171, 158, "white", LINE)
    label(ax, 414, 141, "滚动 CFA 仿真", 12, weight="bold")
    for y, text, color in ((178, "CFA 策略", BLUE), (205, "离散事件环境", INK)):
        rect(412, y - 10, 152, 20, "white", LINE)
        label(ax, 424, y, text, 10.5, color, weight="bold")
    label(ax, 414, 231, rf"{d['clock']} · $\Delta t={ops['delta_t']:g}$ min · 同种子对照",
          8.8, MUTED)
    arrow((162, 141), (402, 141))
    arrow((162, 178), (411, 178), BLUE, style=(0, (4, 3)))
    arrow((162, 205), (411, 205), INK)
    arrow((371, 229), (402, 229), INK)
    label(ax, 387, 220, r"$\theta$", 10.5, ha="center")

    # The same evaluated action feeds the population update and the historical-best record.
    text_box(476, 257, 55, 22, r"$(a,R)$")
    arrow((518, 279), (518, 318), GREEN)
    arrow((531, 268), (580, 268), GREEN)
    text_box(581, 258, 60, 20, r"历史最高 $R$", 9.1)
    label(ax, 202, 307, "CEM 参数搜索", 11.5, GREEN, weight="bold")
    text_box(202, 319, 118, 34,
             r"采样 $z\sim\mathcal{N}(\mu_g,\sigma_g^2)$" + "\n"
             + rf"$a=\mathrm{{clip}}_{{[0,1]^{{{c['dim']}}}}}(z)$", 9.2)
    text_box(340, 319, 103, 34, rf"更新 $(\mu_g,\sigma_g)$ · {len(c['generations'])} 代", 9.6)
    text_box(459, 319, 98, 34,
             rf"按 $R$ 选前 {c['elite_frac']:.0%} ({c['elites']}/{c['population_size']})", 9.6)
    arrow((459, 336), (444, 336), GREEN)
    arrow((340, 336), (321, 336), GREEN)
    arrow((309, 319), (309, 293), GREEN)
    label(ax, 317, 304, r"候选 $a$", 9, GREEN)

    # Candidate and reward ports belong to the full three-stage search.
    rect(185, 370, 440, 62, "white", LINE)
    label(ax, 207, 383, "OCBA 参数搜索", 11.5, ORANGE, weight="bold")
    text_box(207, 398, 101, 25, f"Sobol + 锚点 ({o['sobol_count']})", 9.7)
    text_box(326, 398, 96, 25, f"Powell 去重 ({o['powell_evals']})", 9.7)
    text_box(440, 398, 177, 25,
             f"OCBA ({len(o['ranking'])} 候选 · {o['rounds']} 轮 · {o['budget']} 次)", 9.7)
    arrow((308, 410.5), (325, 410.5), ORANGE)
    arrow((422, 410.5), (439, 410.5), ORANGE)
    arrow((570, 286), (570, 369), ORANGE)
    label(ax, 577, 312, r"$R$", 10, ORANGE)
    arrow((194, 370), (194, 293), ORANGE)
    label(ax, 201, 362, r"候选 $a$", 9, ORANGE)

    rect(698, 236, 146, 196, "white", INK, 1.25)
    label(ax, 708, 252, f"第 {test} 折测试", 11.8, weight="bold")
    label(ax, 836, 252, f"{len(d['calendar'][test])} 天", 9, MUTED, ha="right")
    text_box(702, 279, 138, 26, f"样本外预测 · 泊松仿真（{d['mc_reps']} 次/日）", 8.1)
    text_box(705, 316, 132, 26, "样本外预测 · 历史回放", 9.6)
    ax.plot([707, 835], [361, 361], color=LINE, lw=.7, ls=(0, (3, 3)))
    text_box(705, 377, 132, 24, "样本内预测对照", 9.3)
    for y, start, method, color in ((268, 641, "CEM", GREEN), (410.5, 617, "OCBA", ORANGE)):
        arrow((start, y), (697, y), color, lw=1.45)
        label(ax, 672, y - 11, rf"冻结 $\theta^*_{{\mathrm{{{method}}}}}$", 9.3, color, ha="center")

    label(ax, 39, 468, r"$R$：同日同重复相对无调度基线的日均新增满足量（辆/日）"
          f"　　 冻结参数取 OCBA 排名首位与 CEM 历史最高奖励回合（#{c['peak_episode']}）", 9.2, MUTED)
    return fig


def time_split(d):
    from matplotlib.dates import DateFormatter, date2num

    windows = d["calendar"]
    total = sum(map(len, windows))
    year = windows[0][0][:4]
    fig = slide(f"{total} 日扩展窗口无泄漏时间切分协议",
                "横向距离按自然日计算，短线标出入选工作日。各折预测仅使用该折开始前的数据。")
    ax = chart(fig, (.228, .22, .724, .53), grid="x")
    names = ["初始预测训练窗\n拟合需求预测器", "Fold 1 · 前期验证\n验证需求预测",
             "Fold 2 · 策略训练\n两种方法共用", "Fold 3 · 锁定测试\n最终统一评估"]
    ticks = []
    for i, (days, tone) in enumerate(zip(windows, (MUTED, BLUE, ORANGE, GREEN))):
        dates = date2num([date.fromisoformat(s) for s in days])
        start, end = dates[0], dates[-1]
        ax.barh(i, end-start+1, left=start-.5, height=.34, color=tone, alpha=.18)
        ax.vlines(dates, i-.14, i+.14, color=tone, lw=1.35)
        ax.text((start+end)/2, i-.265, f"{days[0][5:]} 至 {days[-1][5:]} · {len(days)} 天",
                ha="center", va="bottom", fontsize=10, color=tone)
        ticks.append(start)
    ticks.append(end)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
    ax.set_yticks(range(len(windows)), names)
    ax.set(ylim=(len(windows)-.47, -.65), xlim=(ticks[0]-3, ticks[-1]+3),
           xlabel=f"日期（{year} 年，按自然日分布）", ylabel="时间切分阶段与用途")
    footnote(fig, "Fold 1 不参与策略调参。Fold 3 在整个参数搜索期间隔离。")
    return fig


def config_slide(d):
    ops, o, c = d["operations"], d["ocba"], d["cem"]
    fig = slide("仿真环境固定参数与 OCBA / CEM 优化配置对照",
                "两种方法使用相同的早高峰环境和 Fold 2 训练集，目标均为最大化相对 NRP 的日均新增满足量。")
    ax = page_axes(fig)
    box(ax, .045, .11, .339, .66, "#F7F9FB")
    box(ax, .404, .11, .551, .66, "#FFFFFF")
    label(ax, .060, .729, "仿真环境固定参数", 13, weight="bold")
    label(ax, .419, .729, "OCBA 与 CEM 优化配置", 13, weight="bold")
    fixed = [
        ("早高峰班次", f"{ops['shift_duration_min']:g} min（{d['clock']}）"),
        ("预测时段", f"{ops['slot_duration_min']:g} min × {d['slots']}"),
        ("离散步长", rf"$\Delta t$ = {ops['delta_t']:g}，$\tau_u$ = {ops['tau_u']:g} min"),
        ("车辆容量 Q", f"{ops['vehicle_capacity']} 辆，初载 {ops['vehicle_capacity']-ops['initial_empty_slots']} 辆"),
        ("装卸一辆", rf"$\tau_n$ = {ops['tau_n']:.2f} min"),
        ("沿途收一辆", rf"$\tau_a$ = {ops['tau_a']:.2f} min"),
        ("等待时间", rf"$\tau_w$ = {ops['tau_w']:.1f} min"),
        ("车辆起点", d["depot"]),
        ("随机数配对", f"CRN，测试种子 {d['seed']}"),
    ]
    for i, (name, value) in enumerate(fixed):
        y = .654-i*.062
        ax.hlines(y+.030, .059, .371, color=LINE, lw=.65)
        label(ax, .060, y, name, color=MUTED)
        label(ax, .181, y, value)
    label(ax, .558, .656, "OCBA_8D", 11, ORANGE, weight="bold")
    label(ax, .765, .656, "CEM_8D", 11, GREEN, weight="bold")
    rank = o["ranking"]
    rows = [
        ("搜索空间", f"单调映射 · {c['dim']} 维", f"对角高斯 · {c['dim']} 维"),
        ("训练集", f"Fold 2 OOF · {len(d['calendar'][2])} 天", f"Fold 2 OOF · {len(d['calendar'][2])} 天"),
        ("优化目标", "最大化 R = mean_lift", "最小化 L = −R"),
        ("每次评估", "同种子配对，分配重复", f"{len(c['training']['train_reps'])} 个种子中抽 {c['training']['episodes_per_batch']} 个"),
        ("搜索预算", f"Sobol {o['sobol_count']} / Powell {o['powell_evals']}", f"{len(c['generations'])} 代 × {c['population_size']} = {c['episodes']} 回合"),
        ("筛选与更新", f"{len(rank)} 个候选 / {o['rounds']} 轮 / {o['budget']} 次", f"取前 {c['elite_frac']:.0%}（每代 {c['elites']} 组）"),
        ("重复次数 / 标准差", f"每组 {min(r['n_reps'] for r in rank)}–{max(r['n_reps'] for r in rank)} 次",
         f"σ 初值 {c['init_std']:.2f} / 下限 {c['min_std']:.2f}"),
        ("实际耗时", f"{o['elapsed_sec']/60:.1f} min", f"{c['elapsed_sec']/60:.1f} min" + ("（串行）" if c["serial"] else "")),
    ]
    for i, row in enumerate(rows):
        y = .59-i*.062
        ax.hlines(y+.031, .419, .942, color=LINE, lw=.65)
        for x, value in zip((.419, .558, .765), row):
            label(ax, x, y, value)
    return fig


def policy_params(d):
    fig = slide("8 维 CFA 策略参数空间与寻优结果",
                "8D 硬约束　" + "，".join(WEIGHT_CONSTRAINTS) + rf"（$\tau_n={d['operations']['tau_n']:g}$）。")
    ax = chart(fig, (.352, .239, .245, .475), grid=None)
    names = ["卸车预测窗", "装车预测窗", "沿途收车时间占比", "时间成本（辆/min）",
             "目的集散点缺车权重", "车上留车权重", "预留空位权重", "提前布车权重"]
    ax.set(xlim=(-.04, 1.04), ylim=(7.5, -.5), xlabel="归一化动作值（[0, 1]）",
           ylabel="CFA 策略参数（8 维）")
    ax.set_yticks(range(len(PARAMS)), [f"{s}  {name}" for s, name in zip(SYMBOLS, names)])
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.yaxis.set_label_coords(-1.28, .5)
    ax.spines["left"].set_visible(False)
    # The labels occupy their own column to leave space for the physical search ranges.
    ax.tick_params(axis="y", pad=119, length=0)
    ax.hlines(range(len(PARAMS)), 0, 1, color=LINE, lw=2)
    for j, name in enumerate(CONFIGS):
        a = d["policies"][name]["action"]
        ax.scatter(a, np.arange(len(a))+(j-1.5)*.10, s=38, color=COLORS[name],
                   marker=MARKS[name], edgecolor="white", linewidth=.5, zorder=3, label=name)
    # Text columns use the same row centres as the quantitative action axis.
    table = page_axes(fig)
    table.patch.set_visible(False)
    label(table, .212, .756, "符号与含义", 10, MUTED, ha="right")
    label(table, .238, .756, "条件搜索范围", 10, MUTED)
    xs = (.654, .740, .828, .924)
    for x, name in zip(xs, CONFIGS):
        label(table, x, .756, name, 10.5, COLORS[name], ha="center", weight="bold")
    for i, key in enumerate(PARAMS):
        y = .239 + .475*(1-(i+.5)/len(PARAMS))
        label(table, .238, y, d["ranges"][i], 9.5)
        for x, name in zip(xs, CONFIGS):
            label(table, x, y, f"{d['policies'][name]['values'][key]:g}", 10.5, COLORS[name], ha="center")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.77, .149),
               ncol=4, handletextpad=.15, columnspacing=.75, frameon=False)
    footnote(fig, rf"$c=\lambda\tau_n$，ε = {d['eps']:g}。7D 的 μ 上界为 β − ε，要求 $\tau_L\geq\tau_D$，提前布车权重固定为零。")
    return fig


def reward_curve(d):
    c, winner = d["cem"], d["ocba"]["ranking"][0]
    gen = c["generations"]
    fig = slide("CEM 目标奖励与等价损失收敛曲线",
                f"{len(gen)} 代 × {c['population_size']} 回合。单次采样最高奖励 {c['peak_reward']:+.2f}，"
                f"OCBA 的 {winner['n_reps']} 次均值为 {winner['mean_lift']:+.2f} ± {winner['rep_se']:.2f} SE。")
    ax = chart(fig, (.105, .238, .785, .55))
    g = np.arange(1, len(gen)+1)
    mean = np.array([r["reward_mean"] for r in gen])
    sd = np.array([r["reward_sd"] for r in gen])
    ax.fill_between(g, mean-sd, mean+sd, color=BLUE, alpha=.14, lw=0)
    ax.plot(g, mean, c=BLUE, lw=2, label="种群均值 ± 1 SD")
    ax.plot(g, [r["elite_reward_mean"] for r in gen], c=GREEN, lw=2, label=f"前 {c['elites']} 名均值")
    ax.step(g, [r["running_best"] for r in gen], where="post", c=INK, ls="-.", label="历史最佳")
    ax.axhline(winner["mean_lift"], color=ORANGE, ls="--", label="OCBA 均值")
    ax.margins(x=.015, y=.10)
    ticks = np.unique(np.r_[1, np.arange(5, len(gen)+1, 5)])
    ax.set_xticks(ticks, [f"{t}\n{t*c['population_size']}" for t in ticks])
    ax.set(xlabel="迭代代次（上行） / 累计训练回合（下行）", ylabel="奖励 R：相对 NRP 日均新增满足量（辆/日）")
    mirror = ax.secondary_yaxis("right", functions=(np.negative, np.negative))
    mirror.set(xlabel=ax.get_xlabel(), ylabel="等价损失 L = −R（辆/日）")
    mirror.xaxis.set_visible(False)  # Both vertical scales share the bottom generation axis.
    mirror.spines["right"].set_color(LINE)
    mirror.tick_params(length=3, color=LINE)
    ax.legend(loc="lower right", ncol=2, frameon=False)
    footnote(fig, "奖励 R = mean_lift，损失 L = −R。阴影为同代样本的 ±1 个标准差，SE 为重复试验均值的标准误。")
    return fig


def budget_allocation(d):
    o = d["ocba"]
    rank = o["ranking"]
    fig = slide("OCBA 候选排序与仿真重复预算分配",
                f"Fold 2 · {len(rank)} 个候选，{o['rounds']} 轮共分配 {o['budget']} 次重复。左图横线表示均值 ±1.96 个标准误。")
    score = chart(fig, (.175, .162, .384, .633), "x")
    budget = chart(fig, (.72, .162, .222, .633), "x")
    names = [r["id"] for r in rank]
    ylabel = "Fold 2 候选策略编号（按得分降序）"
    for ax in (score, budget):
        ax.set_ylim(len(rank)-.45, -.65)
        ax.set_yticks(range(len(rank)), names)
        ax.set_ylabel(ylabel)
    # Identical y limits and tick positions keep the two candidate lists aligned.
    for y, row in enumerate(rank):
        special = y == 0 or row["id"] == "ANCHOR_BASE"
        tone = ORANGE if y == 0 else (INK if special else MUTED)
        score.errorbar(row["mean_lift"], y, xerr=1.96*row["rep_se"], fmt="o", ms=4.5,
                       capsize=2.2, color=tone, lw=1.2)
        if special:
            sign = -1 if y == 0 else 1
            edge = row["mean_lift"] + sign*1.96*row["rep_se"]
            score.annotate(f"{row['mean_lift']:+.2f}", (edge, y), xytext=(sign*4, 0),
                           textcoords="offset points", ha="right" if sign < 0 else "left",
                           va="center", size=10, color=tone)
        budget.barh(y, row["n_reps"], height=.60, color=ORANGE if y == 0 else "#A8BDCB")
        budget.text(row["n_reps"]+.7, y, str(row["n_reps"]), va="center", size=10)
    budget.set_xlim(0, max(r["n_reps"] for r in rank)*1.15)
    score.set_xlabel("相对 NRP 日均新增满足量（辆/日，±1.96 SE）")
    budget.set_xlabel("OCBA 分配的仿真重复次数（次）")
    return fig


def parameter_convergence(d):
    c = d["cem"]
    fig = slide("CEM 8 维参数均值与标准差收敛曲线",
                f"每代取前 {c['elites']} 组样本更新参数分布。两图同色同线型，代次 0 表示首次采样前的标准差。")
    left = chart(fig, (.094, .221, .375, .56))
    right = chart(fig, (.59, .221, .355, .56))
    gen = c["generations"]
    means = np.array([r["mean"] for r in gen])
    stds = np.vstack([np.full(c["dim"], c["init_std"]), [r["std"] for r in gen]])
    g = np.arange(1, len(gen)+1)
    tones = [BLUE, "#6C7582", "#93438E", ORANGE, "#A33D53", "#07818A", GREEN, "#584FAD"]
    lines = ["-", "--", "-.", "-", "--", "-.", "-", "--"]
    for i, (tone, ls, sym) in enumerate(zip(tones, lines, SYMBOLS)):
        left.plot(g, means[:, i], c=tone, ls=ls, lw=1.65, label=sym)
        right.plot(np.r_[0, g], stds[:, i], c=tone, ls=ls, lw=1.65)
    xlabel = "迭代代次（代）"
    left.set(xlim=(1, g[-1]), ylim=(-.025, 1.025), xlabel=xlabel,
             ylabel=r"归一化参数均值 $\mu_g$（[0, 1]）")
    left.set_xticks(np.r_[1, np.arange(5, g[-1]+1, 5)])
    right.set(xlim=(0, g[-1]), ylim=(0, stds.max()*1.16), xlabel=xlabel,
              ylabel=r"归一化参数标准差 $\sigma_g$（无量纲）")
    for value, ls, name, pad in ((c["init_std"], "--", "初始值", 4),
                                 (c["min_std"], (0, (2, 2)), "下限", 38)):
        right.axhline(value, c=MUTED, ls=ls, lw=1.2)
        right.annotate(f"{name} {value:.2f}", (g[-1], value), xytext=(-4, pad),
                       textcoords="offset points", ha="right", va="bottom", color=MUTED, size=9.5)
    fig.legend(*left.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, .055),
               ncol=len(SYMBOLS), frameon=False, handlelength=2.4, columnspacing=1.8)
    return fig


def unmet_and_travel(d):
    c, winner = d["cem"], d["ocba"]["ranking"][0]
    gen = c["generations"]
    u = [r["unmet_pct"] for r in gen]
    travel = [r["travel_min"] for r in gen]
    fig = slide("CEM 训练期平均未满足率与行驶时长演变",
                f"首代 → 末代　平均未满足率 {u[0]:.2f}% → {u[-1]:.2f}%，日均行驶时间 {travel[0]:.1f} → {travel[-1]:.1f} min。")
    ax = chart(fig)
    g = np.arange(1, len(gen)+1)
    a, = ax.plot(g, u, c=GREEN, lw=2, label="平均未满足率")
    ax.set(xlabel="迭代代次（代）", ylabel="平均未满足率 1 − 服务率（%）", xlim=(1, g[-1]))
    ax.set_xticks(np.r_[1, np.arange(5, g[-1]+1, 5)])
    right = ax.twinx()
    b, = right.plot(g, travel, c=BLUE, lw=1.8, ls="--", marker=".", ms=4, label="日均行驶时间")
    ref = right.axhline(winner["mean_travel"], color=ORANGE, ls=":", lw=1.6,
                        label=f"OCBA {winner['mean_travel']:.1f} min")
    right.set(xlabel=ax.get_xlabel(), ylabel="日均行驶时间（min）")
    ax.yaxis.label.set_color(GREEN)
    right.yaxis.label.set_color(BLUE)
    right.spines[["top", "left", "bottom"]].set_visible(False)
    right.spines["right"].set_color(LINE)
    right.tick_params(axis="y", colors=BLUE)
    ax.legend(handles=[a, b, ref], loc="upper right", frameon=False)
    footnote(fig, "未满足率逐回合按 (1 − mean_service_rate) × 100% 计算，再按代取均值。")
    return fig


def generalization(d):
    test, rank, c = d["locked"], d["ocba"]["ranking"], d["cem"]
    fig = slide("锁定测试集（Fold 3）泛化评估与样本内乐观偏差",
                "误差棒为按日期配对的 95% Bootstrap CI。样本内乐观偏差 = 样本内 MC 增益 − OOF MC 增益。")
    ax = chart(fig, (.105, .205, .837, .592))
    x = np.arange(len(CONFIGS))
    width = .235
    for offset, scene, title, face, hatch in [
        (-1, MC, f"OOF · MC {d['mc_reps']} 次", "#4679AD", ""),
        (0, REPLAY, "OOF · 历史回放", "#B4D1E8", ""),
        (1, INSAMPLE, f"样本内 · MC {d['mc_reps']} 次", "#F5E1B9", "//"),
    ]:
        rows = [test["scenarios"][scene][p] for p in CONFIGS]
        y = np.array([r["lift"] for r in rows])
        lo, hi = np.array([r["ci95"] for r in rows]).T
        ax.bar(x+offset*width, y, width, yerr=[y-lo, hi-y], capsize=3, color=face,
               edgecolor=MUTED, linewidth=.55, hatch=hatch, label=title,
               error_kw={"elinewidth": 1, "ecolor": MUTED})
    marks = [rank[0]["mean_lift"], c["all_episode_mean"]]
    for ix, p, mark in zip(x[-2:], ("OCBA_8D", "CEM_8D"), marks):
        ax.scatter(ix-.5*width, mark, c=COLORS[p], marker="D", s=55, edgecolor="white", zorder=4)
        ax.text(ix, 1.13*max(marks), f"偏差 {test['optimism'][p]:+.2f}", ha="center", va="center",
                size=10.5, color=COLORS[p], weight="bold")
    ax.set_xticks(x, list(CONFIGS))
    ax.set(ylim=(0, max(marks)*1.37), xlabel="调度策略方案", ylabel="相对 NRP 日均新增满足量（辆/日）")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    footnote(fig, f"◆ Fold 2 参考　OCBA 胜者 {rank[0]['n_reps']} 次均值 {marks[0]:.2f}，"
             f"CEM 全 {c['episodes']} 回合均值 {marks[1]:.2f}（含前期采样）。")
    return fig


def daily_paired(d):
    t = d["locked"]
    mc, replay = (t["paired"][s] for s in (MC, REPLAY))
    days, diff = d["calendar"][-1], np.array(t["mc_daily_diff"])
    fig = slide(f"Fold 3 逐日配对增益（CEM − OCBA，OOF MC {d['mc_reps']}r：{mc['wins']} 胜 {mc['losses']} 负）",
                f"MC 均值 {mc['mean_from_days']:+.2f} 辆/日，p={mc['p_value']:.3f}　"
                f"历史回放：{replay['wins']} 胜 {replay['losses']} 负 {replay['ties']} 平，"
                f"均值 {replay['mean_from_days']:+.2f} 辆/日，p={replay['p_value']:.3f}")
    ax = chart(fig, (.106, .214, .84, .568))
    x = np.arange(len(days))
    ax.bar(x, diff, color=[GREEN if v >= 0 else ORANGE for v in diff], width=.69)
    ax.axhline(0, color=MUTED, lw=.9)
    for ix, val in enumerate(diff):
        positive = val >= 0
        ax.annotate(f"{val:+.2f}", (ix, val), xytext=(0, 4 if positive else -4),
                    textcoords="offset points", va="bottom" if positive else "top", ha="center", size=10)
    ax.set_xticks(x, [s[5:] for s in days])
    ax.set(xlabel=f"Fold 3 测试日期（{days[0][:4]} 年，共 {len(days)} 个工作日）",
           ylabel="逐日配对增益 CEM − OCBA（辆/日）", xlim=(-.65, len(x)-.35))
    ax.margins(y=.17)
    demand = t["historical_demand"]
    low_day = min(days, key=demand.__getitem__)
    ix = int(np.argmin(diff))
    footnote(fig, f"{days[ix][5:]} 的 MC 差值最低（{diff[ix]:+.2f} 辆）。"
             f"{low_day[5:]} 的历史需求最低（{demand[low_day]} 辆）。")
    return fig


def unmet_breakdown(d):
    t = d["locked"]
    fig = slide("GP01 与其他集散点未满足需求拆解",
                f"Fold 3 OOF MC {d['mc_reps']} 次。CEM 相对 OCBA：GP01 少缺 {t['gp01_reduction']:.2f} 辆/日，"
                f"其他集散点合计多缺 {t['other_increase']:.2f} 辆/日。")
    ax = chart(fig, (.11, .18, .825, .595))
    for i, (name, row) in enumerate(t["scenarios"][MC].items()):
        a, b = row["gp01_unmet"], row["non_gp01_unmet"]
        ax.bar(i, a, width=.59, color="#385B76", label="GP01 未满足" if i == 0 else None)
        ax.bar(i, b, bottom=a, width=.59, color="#AEC8DB", label="其他集散点未满足" if i == 0 else None)
        for y, val, tone in ((a/2, a, "white"), (a+b/2, b, INK)):
            ax.text(i, y, f"{val:.2f}", ha="center", va="center", color=tone, size=10)
        ax.annotate(f"{row['mean_unmet']:.2f}", (i, a+b), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=INK, size=10.5, weight="bold")
    ax.set(xlabel="调度策略方案", ylabel="日均未满足需求量（辆/日）",
           ylim=(0, max(r["mean_unmet"] for r in t["scenarios"][MC].values())*1.15))
    ax.set_xticks(np.arange(len(POLICIES)), list(POLICIES))
    ax.legend(ncol=2, loc="upper right", frameon=False)
    return fig


def tradeoff(d):
    fig = slide("需求满足增益与行驶成本权衡",
                f"Fold 3 OOF 预测，Poisson MC {d['mc_reps']} 次。右表列出日均服务率、最差 GP 服务率、等待时间及训练耗时。")
    ax = chart(fig, (.097, .214, .398, .554))
    table = page_axes(fig)
    mc = d["locked"]["scenarios"][MC]
    runtime = {"Default": None, "Tuned_7D": d["tuned_7d_sec"],
               "OCBA_8D": d["ocba"]["elapsed_sec"], "CEM_8D": d["cem"]["elapsed_sec"]}
    columns = (.552, .720, .802, .880, .955)
    for j, (x, name) in enumerate(zip(columns, ["策略", "服务率\n(%)", "最差 GP\n(%)", "等待\n(min)", "训练\n(min)"])):
        label(table, x, .728, name, 10, MUTED, ha="left" if j == 0 else "right")
    for i, p in enumerate(CONFIGS):
        row = mc[p]
        ax.scatter(row["travel_min"], row["lift"], s=90, color=COLORS[p], marker=MARKS[p],
                   edgecolor="white", linewidth=.8, label=p, zorder=3)
        side = -1 if p == "CEM_8D" else 1
        ax.annotate(p, (row["travel_min"], row["lift"]), xytext=(side*7, 5),
                    textcoords="offset points", ha="right" if side < 0 else "left",
                    va="bottom", size=10, color=COLORS[p])
        y = .599-i*.098
        table.hlines(y+.052, .54, .955, color=LINE, lw=.7)
        table.scatter(.544, y, marker=MARKS[p], s=32, color=COLORS[p])
        label(table, .554, y, p, 10, COLORS[p], weight="bold")
        fields = [f"{row['mean_service_rate_pct']:.2f}", f"{row['worst_gp_sr_pct']:.2f}",
                  f"{row['wait_min']:.1f}", "免训练" if runtime[p] is None else f"{runtime[p]/60:.1f}"]
        for x, s in zip(columns[1:], fields):
            label(table, x, y, s, 10, ha="right")
    ax.set(xlabel="日均行驶时间（min）", ylabel="相对 NRP 日均新增满足量（辆/日）")
    ax.margins(x=.18, y=.20)
    delta = mc["CEM_8D"]["travel_min"] - mc["OCBA_8D"]["travel_min"]
    footnote(fig, f"优先减少未满足需求可选 CEM。优先缩短行驶时间可选 OCBA，每天少开 {delta:.1f} min。")
    return fig


FIGURES = (
    ("12_training_architecture.png", architecture),
    ("13_time_split_protocol.png", time_split),
    ("14_sim_and_optimizer_config.png", config_slide),
    ("15_policy_param_space.png", policy_params),
    ("16_cem_reward_and_loss.png", reward_curve),
    ("17_ocba_budget_allocation.png", budget_allocation),
    ("18_cem_param_convergence.png", parameter_convergence),
    ("19_cem_unmet_and_travel.png", unmet_and_travel),
    ("20_fold3_generalization_and_bias.png", generalization),
    ("21_fold3_daily_paired_diff.png", daily_paired),
    ("22_fold3_gp01_unmet_breakdown.png", unmet_breakdown),
    ("23_fold3_lift_vs_travel_tradeoff.png", tradeoff),
)
FILENAMES = tuple(name for name, _ in FIGURES)


def render_pngs(data):
    from matplotlib import rc_context
    from PIL import Image

    settings = {"font.family": "sans-serif", "font.size": 10,
                "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                "axes.unicode_minus": False, "axes.labelcolor": INK, "axes.labelsize": 11.5,
                "axes.labelpad": 7, "xtick.labelsize": 10, "ytick.labelsize": 10,
                "legend.fontsize": 10, "savefig.bbox": None, "figure.autolayout": False}
    with rc_context(settings):
        for name, draw in FIGURES:
            fig = draw(data)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=300, facecolor="white")
            buf.seek(0)
            with Image.open(buf) as img:
                assert img.size == (3600, 2025), (name, img.size)
            yield name, buf.getvalue()
            fig.clear()


def check_metrics(d):
    c, o, t = d["cem"], d["ocba"], d["locked"]
    return dict(
        calendar=[dict(first=w[0], last=w[-1], days=len(w)) for w in d["calendar"]],
        cem=dict(episodes=c["episodes"], generations=len(c["generations"]), population=c["population_size"],
                 elites=c["elites"], checkpoint=c["checkpoint"], best_episode=c["peak_episode"],
                 best_reward=c["peak_reward"], all_episode_mean=c["all_episode_mean"],
                 first_last={k: [c["generations"][i][k] for i in (0, -1)]
                             for k in ("reward_mean", "loss_mean", "unmet_pct", "travel_min")}),
        ocba=dict(winner=o["ranking"][0], candidates=len(o["ranking"]), repetitions=o["budget"]),
        training_minutes=dict(OCBA_8D=o["elapsed_sec"]/60, CEM_8D=c["elapsed_sec"]/60),
        fold3_oof_mc_lift={p: t["scenarios"][MC][p]["lift"] for p in CONFIGS},
        paired={scene: {k: v for k, v in t["paired"][scene].items() if k != "daily_mean_diff"}
                for scene in (MC, REPLAY)},
        daily_outcomes=dict(scenario=MC, wins=t["wins"], losses=t["losses"], ties=t["ties"]),
        optimism=t["optimism"], gp01_reduction=t["gp01_reduction"], other_increase=t["other_increase"],
    )


def export(data):
    directory = OUT / "figures"
    outputs = {directory / name: png for name, png in render_pngs(data)}
    summary = OUT / "training_slides_summary.json"
    outputs[summary] = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    pending = {}
    for path, content in outputs.items():
        if not path.exists():
            pending[path] = content
        elif path.read_bytes() != content:
            raise FileExistsError(f"已有输出与本次结果不同：{path}")

    directory.mkdir(exist_ok=True)
    created = []
    try:
        for path, content in pending.items():
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in created:
            path.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="重建并核对数据，仅向终端打印摘要")
    args = parser.parse_args()
    data = load_data()
    if not args.check_only:
        export(data)
    print(json.dumps(check_metrics(data), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
