"""从存档重建调度训练图。--check-only 只读数据并向标准输出打印核验摘要。"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from dataclasses import asdict
from datetime import date
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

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
INK, MUTED, LINE = "#182D40", "#47596B", "#D8E2E9"
BLUE, ORANGE, GREEN = (COLORS[p] for p in ("Tuned_7D", "OCBA_8D", "CEM_8D"))
PARAMS = ("tau_d", "tau_l", "phi", "lam", "beta", "mu", "eta", "gamma_prepos")
POLICY_LABELS = {"NRP": "NRP", "Default": "默认参数", "Tuned_7D": "标准 OCBA",
                 "OCBA_8D": "枢纽 OCBA", "CEM_8D": "枢纽 CEM"}
SYMBOLS = (r"$\tau^D$", r"$\tau^L$", r"$\phi$", r"$\lambda$",
           r"$\beta$", r"$\mu$", r"$\eta$", r"$\gamma$")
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
        assert ends == rl["folds"][f"fold{i}"]
        if "split" in tuning:
            assert ends == tuning["split"][key]
    if "provenance" in tuning:
        assert windows[2] == tuning["provenance"]["fold2_dates"]
    assert folds[-1] == locked["protocol"]["dates"]
    return windows, int(oof.gp_id.nunique()), int(oof.slot.nunique())


def reconstruct_cem(rl, report, best, history_path=SOURCES["history"]):
    log = pd.read_csv(history_path, float_precision="round_trip").sort_values("episode")
    cfg, training = rl["agent"]["cem"], rl["training"]
    pop, dim = cfg["population_size"], report["dim"]
    n_elite = max(1, int(round(cfg["elite_frac"] * pop)))
    total = len(log)
    assert 1 <= n_elite <= pop and total % pop == 0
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
    seven = rl["param_space"]["track"] == "standard_7d"
    if seven:
        running_min_unmet = log.unmet_pct.cummin()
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
        gen_max_reward = float(rewards.max())
        historical_best = max(historical_best, gen_max_reward)
        records.append(dict(
            generation=int(idx + 1), episodes=len(group), end_episode=int(group.episode.iloc[-1]),
            reward_mean=float(rewards.mean()),
            loss_mean=float(group.unmet_pct.mean() if seven else (-rewards).mean()),
            reward_sd=float(rewards.std(ddof=0)), elite_reward_mean=float(rewards[elite_idx].mean()),
            running_best=float(historical_best), unmet_pct=float(group.unmet_pct.mean()),
            travel_min=float(group.mean_travel_min.mean()), mean=elite.mean(axis=0).tolist(),
            std=np.maximum(elite.std(axis=0) + cfg["extra_std"], cfg["min_std"]).tolist(),
        ))
        if seven:
            records[-1].update(
                gen_max_reward=gen_max_reward, reward_sample_sd=float(rewards.std(ddof=1)),
                unmet_pct_sample_sd=float(group.unmet_pct.std(ddof=1)),
                elite_unmet_pct_mean=float(group.unmet_pct.iloc[elite_idx].mean()),
                gen_min_unmet_pct=float(group.unmet_pct.min()),
                running_min_unmet_pct=float(running_min_unmet.loc[group.index[-1]]),
            )
    state = best["agent_state"]
    assert len(records) * pop == total and state["generation"] == best["episode"] // pop
    saved = records[state["generation"] - 1]
    assert saved["end_episode"] == state["generation"] * pop
    mean_err = float(np.max(np.abs(np.subtract(saved["mean"], state["mean"]))))
    std_err = float(np.max(np.abs(np.subtract(saved["std"], state["std"]))))
    mean_equal = np.array_equal(saved["mean"], state["mean"])
    std_equal = np.array_equal(saved["std"], state["std"])
    assert mean_equal and std_equal, (mean_err, std_err)
    peak = log.loc[log.episode.eq(best["episode"])].iloc[0]
    assert historical_best == best["reward"] == report["best_reward"] == peak.reward
    np.testing.assert_array_equal(peak[action_cols].to_numpy(dtype=float), best["action"])
    loss_summary = {}
    if seven:
        np.testing.assert_array_equal(
            [r["running_min_unmet_pct"] for r in records],
            np.minimum.accumulate([r["gen_min_unmet_pct"] for r in records]))
        minimum = log.loc[log.unmet_pct.idxmin()]
        loss_summary = dict(loss_definition="(1 - mean_service_rate) * 100",
                            min_unmet_pct=float(minimum.unmet_pct), min_unmet_episode=int(minimum.episode),
                            peak_episode_unmet_pct=float(peak.unmet_pct))
    return dict(**loss_summary, generations=records, episodes=total, population_size=pop, elites=n_elite,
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


def slide(title, subtitle=""):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 6.75), dpi=300, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.045, .94, title, size=18, weight="bold", va="center", color=INK)
    return fig


def chart(fig, rect=(.105, .14, .81, .68), grid="y"):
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


def time_split(d, *, stages_only=False):
    from matplotlib.dates import DateFormatter, date2num

    windows = d["calendar"]
    total = sum(map(len, windows))
    year = windows[0][0][:4]
    if stages_only:
        fig = slide(f"{total} 个工作日扩展窗口数据切分")
        names = ["初始窗", *(f"第 {i} 折" for i in range(1, len(windows)))]
        ax = chart(fig, (.14, .15, .81, .68), grid=None)
    else:
        fig = slide(f"{total} 日扩展窗口无泄漏时间切分协议")
        names = ["初始预测训练窗\n拟合需求预测器", "Fold 1 · 前期验证\n验证需求预测",
                 "Fold 2 · 策略训练\n两种方法共用", "Fold 3 · 锁定测试\n最终统一评估"]
        ax = chart(fig, (.228, .15, .724, .68), grid=None)
    ticks = []
    for i, (days, tone) in enumerate(zip(windows, (MUTED, BLUE, ORANGE, GREEN))):
        dates = date2num([date.fromisoformat(s) for s in days])
        start, end = dates[0], dates[-1]
        ax.barh(i, end-start+1, left=start-.5, height=.34, color=tone, alpha=1 if stages_only else .18)
        if not stages_only:
            ax.vlines(dates, i-.14, i+.14, color=tone, lw=1.35)
        ax.text((start+end)/2, i-.265, f"{days[0][5:]} 至 {days[-1][5:]}（{len(days)} 天）",
                ha="center", va="bottom", fontsize=10, color=tone)
        ticks.append(start)
    ticks.append(end)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
    ax.set_yticks(range(len(windows)), names)
    ax.set(ylim=(len(windows)-.47, -.65), xlim=(ticks[0]-3, ticks[-1]+3),
           xlabel=f"日期（{year} 年，共 {total} 个工作日）",
           ylabel="数据切分阶段" if stages_only else "时间切分阶段与用途")
    return fig


def config_slide(d):
    ops, o, c = d["operations"], d["ocba"], d["cem"]
    fig = slide("仿真环境固定参数与 OCBA / CEM 优化配置对照")
    ax = page_axes(fig)
    box(ax, .045, .09, .339, .75, "#F7F9FB")
    box(ax, .404, .09, .551, .75, "#FFFFFF")
    label(ax, .060, .795, "仿真环境固定参数", 13, weight="bold")
    label(ax, .419, .795, "OCBA 与 CEM 优化配置", 13, weight="bold")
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
        y = .711-i*.07
        ax.hlines(y+.030, .059, .371, color=LINE, lw=.65)
        label(ax, .060, y, name, color=MUTED)
        label(ax, .181, y, value)
    label(ax, .558, .722, "OCBA", 11, ORANGE, weight="bold")
    label(ax, .765, .722, "CEM", 11, GREEN, weight="bold")
    rank = o["ranking"]
    rows = [
        ("搜索方式", "单调映射", "对角高斯采样"),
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
        y = .649-i*.07
        ax.hlines(y+.031, .419, .942, color=LINE, lw=.65)
        for x, value in zip((.419, .558, .765), row):
            label(ax, x, y, value)
    return fig


def cem_reward_curve_7d(d, *, lang="zh"):
    en = lang == "en"
    gen = d["cem"]["generations"]
    g = np.array([r["generation"] for r in gen])
    mean = np.array([r["reward_mean"] for r in gen])
    sd = np.array([r["reward_sample_sd"] for r in gen])
    fig = slide("CEM Policy Training Convergence" if en else "CEM 策略训练收敛过程")
    fig.texts[0].set(x=.5, ha="center")
    ax = chart(fig, (.103, .17, .84, .61))
    ax.fill_between(g, mean-sd, mean+sd, color=BLUE, alpha=.14, lw=0)
    ax.plot(g, mean, color=BLUE, lw=2, label="CEM Gen Mean ± 1 SD" if en else "CEM 每代均值 ± 1 SD")
    ax.plot(g, [r["gen_max_reward"] for r in gen], color=ORANGE, lw=1.25, marker="o",
            ms=3.2, alpha=.85, label="CEM Gen Best" if en else "CEM 每代最高")
    ax.step(g, [r["running_best"] for r in gen], where="post", color="#202124",
            ls="-.", lw=1.5, label="CEM Best So Far" if en else "CEM 历史最高")
    ax.margins(x=.015, y=.07)
    stride = max(1, len(gen) // 4) if d.get("process_timings") else 5
    ticks = [r for r in gen if r["generation"] in (1, len(gen)) or r["generation"] % stride == 0]
    ax.set_xticks([r["generation"] for r in ticks], [f"{r['generation']}\n{r['end_episode']}" for r in ticks])
    ax.set(xlabel="Generation (top) / Cumulative Episodes (bottom)" if en else "迭代代次（上行） / 累计回合（下行）",
           ylabel="Daily Satisfied Demand Gain vs. No Repositioning (bikes/day)" if en else "相对无调度日均新增满足量（辆/日）")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .85), ncol=3, frameon=False)
    return fig


def budget_allocation(d):
    o = d["ocba"]
    rank = o["ranking"]
    fig = slide("OCBA 候选排序与仿真重复预算分配")
    score = chart(fig, (.175, .14, .384, .71), "x")
    budget = chart(fig, (.72, .14, .222, .71), "x")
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
    fig = slide("CEM 参数均值与标准差收敛曲线")
    left = chart(fig, (.094, .16, .375, .60))
    right = chart(fig, (.59, .16, .355, .60))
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
    fig.legend(*left.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, .845),
               ncol=len(SYMBOLS), frameon=False, handlelength=2.4, columnspacing=1.8)
    return fig


def unmet_and_travel(d):
    c, winner = d["cem"], d["ocba"]["ranking"][0]
    gen = c["generations"]
    u = [r["unmet_pct"] for r in gen]
    travel = [r["travel_min"] for r in gen]
    fig = slide("CEM 训练期平均未满足率与行驶时长演变")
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
    fig.legend(handles=[a, b, ref], loc="center", bbox_to_anchor=(.52, .86), ncol=3, frameon=False)
    return fig


def generalization(d):
    test, rank, c = d["locked"], d["ocba"]["ranking"], d["cem"]
    fig = slide("锁定测试集（Fold 3）泛化评估与样本内乐观偏差")
    ax = chart(fig, (.105, .14, .837, .65))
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
        ax.scatter(ix-.5*width, mark, c=COLORS[p], marker="D", s=55, edgecolor="white", zorder=4,
                   label="Fold 2 训练均值" if p == "OCBA_8D" else None)
        ax.text(ix, 1.13*max(marks), f"偏差 {test['optimism'][p]:+.2f}", ha="center", va="center",
                size=10.5, color=COLORS[p], weight="bold")
    ax.set_xticks(x, [POLICY_LABELS[p] for p in CONFIGS])
    ax.set(ylim=(0, max(marks)*1.37), xlabel="调度策略方案", ylabel="相对 NRP 日均新增满足量（辆/日）")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.52, .85), ncol=4, frameon=False)
    return fig


def daily_paired(d):
    t = d["locked"]
    mc = t["paired"][MC]
    days, diff = d["calendar"][-1], np.array(t["mc_daily_diff"])
    fig = slide(f"Fold 3 逐日配对增益（CEM − OCBA，OOF MC {d['mc_reps']}r：{mc['wins']} 胜 {mc['losses']} 负）")
    ax = chart(fig, (.106, .145, .84, .70))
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
    return fig


def unmet_breakdown(d):
    t = d["locked"]
    fig = slide("GP01 与其他集散点未满足需求拆解")
    ax = chart(fig, (.11, .14, .825, .65))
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
    ax.set_xticks(np.arange(len(POLICIES)), [POLICY_LABELS[p] for p in POLICIES])
    fig.legend(*ax.get_legend_handles_labels(), ncol=2, loc="center", bbox_to_anchor=(.52, .85), frameon=False)
    return fig


FIGURES = (
    ("13_time_split_protocol.png", time_split),
    ("14_sim_and_optimizer_config.png", config_slide),
    ("17_ocba_budget_allocation.png", budget_allocation),
    ("18_cem_param_convergence.png", parameter_convergence),
    ("19_cem_unmet_and_travel.png", unmet_and_travel),
    ("20_fold3_generalization_and_bias.png", generalization),
    ("21_fold3_daily_paired_diff.png", daily_paired),
    ("22_fold3_gp01_unmet_breakdown.png", unmet_breakdown),
)

CONFIGS_7D = {"Default": CONFIGS["Default"], "CEM_7D": RL / "outputs/tuned_rl_rl_7d.yaml"}
SOURCES_7D = {**CONFIGS_7D, "rl_config": RL / "configs/rl_7d.yaml",
              "history": RL / "outputs/rl_history_rl_7d.csv", "best": RL / "outputs/rl_best_rl_7d.json",
              "report": RL / "outputs/rl_train_report_rl_7d.json",
              "locked": OUT / "rl_vs_ocba_7d_fold3_30rep.json"}
STYLE_7D = {"Default": (COLORS["Default"], "o"), "CEM_7D": (GREEN, "^")}
LABELS_7D = {"Default": "默认参数", "CEM_7D": "CEM"}
SOURCES_7D_DEEP = {
    "Default": CONFIGS["Default"],
    "CEM_7D": RL / "outputs/tuned_rl_rl_7d_deep.yaml", "rl_config": RL / "configs/rl_7d_deep.yaml",
    "history": RL / "outputs/rl_history_rl_7d_deep.csv", "best": RL / "outputs/rl_best_rl_7d_deep.json",
    "report": RL / "outputs/rl_train_report_rl_7d_deep.json",
    "provenance": RL / "outputs/rl_provenance_rl_7d_deep.json",
    "locked": OUT / "eval_7d_deep_fold3_30rep.json",
    "tuning": SOURCES["tuning"],
}
DEEP_SUMMARY = OUT / "training_slides_7d_deep_summary.json"


def fold3_summary_rows(locked, tuning, labels):
    protocol = locked["protocol"]
    fields = ("mean_satisfied", "mean_service_rate_pct", "worst_gp_sr_pct",
              "gp01_unmet", "travel_min", "wait_min")
    summary = {}
    for scene, mode in ((MC, "poisson_mc"), (REPLAY, "historical_replay")):
        benchmark = locked["locked_fold3_benchmarks"][scene]
        archive = tuning["locked_fold3_benchmarks"][scene]
        episodes = len(protocol["dates"]) * len(protocol["reps"][mode])
        for key in (POLICIES["NRP"], labels["Default"]):
            for field in ("n_episodes", "mean_demand", "mean_unmet", *fields):
                if archive[key][field] != benchmark[key][field]:
                    raise ValueError(f"{scene}/{key}/{field}: tuning and deep evaluations differ")
        default = labels["Default"]
        if archive[default]["vs_nrp"]["mean_diff"] != benchmark[default]["vs_nrp"]["mean_diff"]:
            raise ValueError(f"{scene}/{default}/vs_nrp/mean_diff: tuning and deep evaluations differ")

        rows = {}
        for name, key in {"NRP": POLICIES["NRP"], "Ref_CFA": "CFA_HW08_Q20_ref", **labels}.items():
            result = archive[key] if name == "Ref_CFA" else benchmark[key]
            if result["n_episodes"] != episodes:
                raise ValueError(f"{scene}/{key}: expected {episodes} evaluation episodes")
            rows[name] = {field: result[field] for field in fields}
            # The archive stores paired gains before rounding its displayed means.
            rows[name]["lift"] = 0.0 if name == "NRP" else result["vs_nrp"]["mean_diff"]
        summary[scene] = rows
    return summary


def load_selected_7d(*, deep=False, process_timings=None):
    sources = {**(SOURCES_7D_DEEP if deep else SOURCES_7D),
               "oof": SOURCES["oof"], "calendar": SOURCES["calendar"]}
    rl = yaml.safe_load(sources["rl_config"].read_text(encoding="utf-8"))
    best, report, locked = (json.loads(sources[k].read_text(encoding="utf-8"))
                            for k in ("best", "report", "locked"))
    tuning = json.loads(sources["tuning"].read_text(encoding="utf-8")) if deep else {}
    windows, gp, _ = calendar_split(locked, tuning, rl)
    configs = {name: load_config(sources[name]) for name in STYLE_7D}
    track = rl["param_space"]["track"]
    assert track == report["track"] == best["param_space"]["track"] == "standard_7d"
    space = ParamSpace(track=track, tau_n=configs["Default"].operations.tau_n)
    names = [v.name for v in space.describe()]
    assert names == [v["name"] for v in best["param_space"]["dims"]] and len(names) == report["dim"] == 7
    low, high = space.to_params(space.low), space.to_params(space.high)
    policies = {}
    for name, cfg in configs.items():
        p = cfg.cfa
        assert p.gamma_prepos == 0 and p.loading_horizon_mode == "window" and p.terminal_load_cutoff is False
        # Locate physical values on the displayed ranges. Only lambda has a log scale.
        cost = p.lam * space.tau_n
        limits = ((min(space.tau_d_grid), max(space.tau_d_grid)), (p.tau_d, max(space.tau_l_grid)),
                  (low.phi, high.phi), (np.log(low.lam), np.log(high.lam)),
                  (low.beta, 1 - cost), (low.mu, p.beta - space.eps),
                  (space.eps, min(p.mu, p.beta - cost - space.eps)))
        values = {k: getattr(p, k) for k in names}
        positions = [float(((np.log(v) if k == "lam" else v) - lo) / (hi - lo))
                     for (k, v), (lo, hi) in zip(values.items(), limits, strict=True)]
        assert all(0 <= x <= 1 for x in positions), f"{name}: parameter outside its search range"
        policies[name] = dict(values=values, positions=positions)
    assert space.to_params(best["action"]) == configs["CEM_7D"].cfa
    cem_key = "CEM_7D_deep" if deep else "RL_CEM_7D"
    locked_cem = locked["policy_params"][cem_key] if deep else locked["rl_params"]
    assert best["params"] == report["best_params"] == locked_cem == asdict(configs["CEM_7D"].cfa)
    ranges = [f"离散 {min(space.tau_d_grid):g}–{max(space.tau_d_grid):g} min",
              rf"离散 $\tau^D$ 至 {max(space.tau_l_grid):g} min", f"{low.phi:g}–{high.phi:g}",
              f"对数 {low.lam:.2f}–{high.lam:.2f}", rf"{low.beta:.2f} 至 $1 - \lambda\tau^N$",
              rf"{low.mu:.2f} 至 $\beta - {space.eps:.2f}$",
              rf"{space.eps:.2f} 至 $\min(\mu,\,\beta - \lambda\tau^N - {space.eps:.2f})$"]
    cem = reconstruct_cem(rl, report, best, sources["history"])
    protocol = locked["protocol"]
    suite = locked["locked_fold3_benchmarks"][MC]
    labels = dict(Default=POLICIES["Default"], CEM_7D=cem_key)
    mc_reps = len(protocol["reps"]["poisson_mc"])
    assert mc_reps == rl["evaluation"]["test_reps"]
    assert [protocol["dates"][0], protocol["dates"][-1]] == rl["folds"]["fold3"]
    rows = {}
    for name, key in labels.items():
        row = suite[key]
        assert row["n_episodes"] == mc_reps * len(protocol["dates"])
        rows[name] = {k: row[k] for k in ("travel_min", "wait_min", "mean_service_rate_pct", "worst_gp_sr_pct")}
        rows[name]["lift"] = row["vs_nrp"]["mean_diff"]
    ops = asdict(configs["Default"].operations)
    extra = {}
    if deep:
        if mc_reps != tuning["split"]["test_mc_reps"]:
            raise ValueError("Fold 3: tuning and deep Poisson replication counts differ")
        provenance = json.loads(sources["provenance"].read_text(encoding="utf-8"))
        assert protocol["dry_run"] is False and not protocol["dry_run_stand_ins"]
        assert protocol["oof_sha256"] == provenance["oof_sha256"]
        assert locked["policy_params"][labels["Default"]] == asdict(configs["Default"].cfa)
        assert provenance["train_dates"] == windows[2] and provenance["test_dates"] == windows[3]
        hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in sources.items()}
        assert hashes["oof"] == protocol["oof_sha256"]
        assert hashes["CEM_7D"] == provenance["tuned_yaml_sha256"]
        assert hashes["rl_config"] == provenance["rl_config_sha256"]
        if process_timings is None:
            process_timings = json.loads(DEEP_SUMMARY.read_text(encoding="utf-8"))["process_timings"]
        record = process_timings["CEM_7D"]
        if (record["report_sha256"] != hashes["report"] or not np.isfinite(record["seconds"])
                or record["seconds"] < report["elapsed_sec"]):
            raise ValueError("CEM: process stopwatch record does not match the training report")
        table = [
            dict(strategy=LABELS_7D[name], **metrics,
                 training_min=None if name == "Default" else process_timings[name]["seconds"] / 60)
            for name, metrics in rows.items()
        ]
        extra = dict(process_timings={"CEM_7D": record}, source_sha256=hashes, fold3_tradeoff_table=table,
                     fold3_summary_rows=fold3_summary_rows(locked, tuning, labels))
    else:
        gp = len(locked["p0"]["gps"])
    # The simulation network covers every ordered pair of distinct GPs.
    pairs = gp * (gp - 1)
    line = next(s for s in sources["Default"].read_text(encoding="utf-8").splitlines()
                if s.lstrip().startswith("shift_duration_min:"))
    start, end = re.findall(r"\b\d\d:\d\d\b", line)
    return dict(**extra, track=track, sources={k: v.relative_to(ROOT).as_posix() for k, v in sources.items()},
                calendar=windows, cem=cem, workers=rl["sim"]["workers"], test_fold=rl["evaluation"]["test_fold"],
                train_days=report["best_summary"]["n_episodes"] // rl["training"]["episodes_per_batch"],
                operations=ops, gp_count=gp, directed_pairs=pairs, clock=f"{start}–{end}",
                param_names=names, policies=policies, ranges=ranges, eps=space.eps, mc_reps=mc_reps,
                locked=dict(protocol={k: protocol[k] for k in ("dates", "seed", "reps", "gp_pred_override_csv")},
                            mc=rows, vs_default=suite[cem_key]["vs_default"]))


def params_7d(d, *, lang="zh"):
    from matplotlib.transforms import blended_transform_factory

    en = lang == "en"
    fig = slide("CFA Policy Parameter Space and Tuning Results" if en else "CFA 策略参数搜索空间与寻优结果")
    fig.texts[0].set(x=.5, ha="center")
    ax = chart(fig, (.636 if en else .552, .165, .16 if en else .179, .565), grid=None)
    n = len(d["param_names"])
    ax.set(xlim=(-.06, 1.06), ylim=(n-.5, -.5), xlabel="Relative Position in Search Range (0–1)" if en else "参数搜索区间相对位置（0–1）")
    ax.set_xticks([0, .5, 1])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.hlines(range(n), 0, 1, color=LINE, lw=1)
    coord = blended_transform_factory(fig.transFigure, ax.transData)
    meanings = ("卸车前瞻窗口长度", "装车前瞻窗口长度", "沿途收车时间比例上限", "时间成本权重（辆/分钟）",
                "目的节点缺车缓解权重", "车载净留存单车的边际价值权重", "可装载盈余单车的潜在补给价值权重")
    ranges = d["ranges"]
    labels = LABELS_7D
    headers = ("符号", "中文含义", "条件搜索范围")
    columns = (.045, .096, .322)
    value_columns = (.808, .925)
    if en:
        meanings = ("Unloading lookahead window", "Loading lookahead window",
                    "Max en-route collection time share", "Time cost weight (bikes/min)",
                    "Destination shortage relief weight", "Retained bike marginal value weight",
                    "Collection opportunity value weight")
        ranges = [value.replace("离散", "Discrete").replace("对数", "Log").replace("至", "to")
                  for value in ranges]
        labels = {"Default": "Default", "CEM_7D": "CEM"}
        headers = ("Symbol", "Description", "Conditional Search Range")
        columns = (.024, .108, .385)
        value_columns = (.855, .95)
    for x, title in zip(columns, headers):
        fig.text(x, .768, title, size=10, color=MUTED, va="center")
    for i, (symbol, meaning, limits) in enumerate(zip(SYMBOLS[:n], meanings, ranges, strict=True)):
        for x, value in zip(columns, (symbol, meaning, limits)):
            label(ax, x, i, value, 9 if en else 9.5, transform=coord)
    for j, ((name, policy), x) in enumerate(zip(d["policies"].items(), value_columns, strict=True)):
        color, marker = STYLE_7D[name]
        fig.text(x, .768, labels[name], size=10.5, color=color, weight="bold", ha="center", va="center")
        ax.scatter(policy["positions"], np.arange(n)+(j-.5)*.24, s=32, color=color, marker=marker,
                   edgecolor="white", linewidth=.5, zorder=3, label=labels[name])
        for i, k in enumerate(d["param_names"]):
            label(ax, x, i, f"{policy['values'][k]:g}", 10.5, color, transform=coord, ha="center")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .852),
               ncol=2, frameon=False, handletextpad=.35, columnspacing=1.8, handlelength=1)
    return fig


def training_windows(d, *, lang="zh"):
    from matplotlib.dates import DateFormatter, DayLocator, date2num
    from matplotlib.patches import Patch

    en = lang == "en"
    initial, fold1, train, test = d["calendar"]
    stages = (initial + fold1, train, test)
    starts = date2num([date.fromisoformat(days[0]) for days in stages])
    ends = [*starts[1:], date2num(date.fromisoformat(test[-1])) + 1]
    purple, pale, border = "#6A2C7E", "#EFE5F3", "#C6A8D4"
    ink = "#42424A"
    title_text = (f"Three-Stage Expanding-Window Split ({sum(map(len, stages))} Workdays)"
                  if en else f"三阶段扩展窗口数据切分（共 {sum(map(len, stages))} 个工作日）")
    fig = slide(title_text)
    title = fig.texts[0]
    title.set(x=.5, ha="center", color=purple)
    fig.legend(handles=[Patch(facecolor=pale, edgecolor=border, label="Historical Training Window" if en else "历史训练窗"),
                        Patch(facecolor=purple, edgecolor=purple, label="Current Window" if en else "当前窗口")],
               loc="center", bbox_to_anchor=(.5, .852), ncols=2, frameon=False,
               handlelength=1.25, handletextpad=.6, columnspacing=2.2, labelcolor=ink)

    ax = chart(fig, (.155, .155, .82, .61), grid=None)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#B8BCC6")
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_yticks(range(3), ["Training", "Fold 1", "Fold 2"] if en else ["训练集", "fold 1", "fold 2"],
                  color=purple, weight="bold", fontsize=12)
    first, last = pd.Timestamp(stages[0][0]), pd.Timestamp(test[-1])
    ax.set_xlim(first.replace(day=1) - pd.Timedelta(days=2),
                last + pd.offsets.MonthBegin() + pd.Timedelta(days=8))
    ax.set_ylim(len(stages) - .5, -.5)
    ax.xaxis.set_major_locator(DayLocator(bymonthday=(1, 15)))
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
    ax.set_xlabel(f"{first.year}" if en else f"{first.year} 年")
    ticks = ax.get_xticks()
    grid = dict(colors="#E5E5EA", lw=.65, zorder=0)
    height = .44
    preceding = 0
    for row, (days, start, end) in enumerate(zip(stages, starts, ends)):
        if preceding:
            ax.barh(row, start - starts[0], left=starts[0], height=height,
                    color=pale, edgecolor=border, linewidth=.8)
            ax.text((starts[0] + start) / 2, row, f"{preceding} days" if en else f"{preceding} 天",
                    ha="center", va="center", color=ink, fontsize=11)
        ax.barh(row, end - start, left=start, height=height, color=purple)
        ax.text((start + end) / 2, row, f"{len(days)} days" if en else f"{len(days)} 天", ha="center", va="center",
                color="white", weight="bold", fontsize=11)
        span_text = f"{days[0][5:]} – {days[-1][5:]}" if en else f"{days[0][5:]} 至 {days[-1][5:]}"
        span = ax.annotate(span_text, (end, row),
                           xytext=(6, 0), textcoords="offset points", va="center",
                           color=ink, fontsize=10.5)
        preceding += len(days)

        # Leave the bars and their date labels clear, keeping the grid in the open space.
        label_box = span.get_window_extent(fig.canvas.get_renderer()).padded(4)
        right = ax.transData.inverted().transform(label_box.get_points())[1, 0]
        clear = ticks[(ticks < starts[0]) | (ticks > right)]
        ax.vlines(clear, row - height / 2, row + height / 2, **grid)
        ax.vlines(ticks, row - .5, row - height / 2, **grid)
        ax.vlines(ticks, row + height / 2, row + .5, **grid)

    for boundary in starts[1:]:
        ax.axvline(boundary, color="#7B3294", ls="--", lw=1.15, alpha=.85)
    return fig


def fold3_summary_table(d):
    dates = d["locked"]["protocol"]["dates"]
    fig = slide(f"测试集（{dates[0][5:]} 至 {dates[-1][5:]}）策略评估结果汇总")
    fig.texts[0].set(x=.5, ha="center")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    labels = {"NRP": "无调度", "Ref_CFA": "Reference CFA", **LABELS_7D}
    training = {"NRP": "—", "Ref_CFA": "免训练", "Default": "免训练",
                "CEM_7D": f"{d['process_timings']['CEM_7D']['seconds'] / 60:.1f}"}

    headers = ("日均满足\n（辆）", "较无调度增益\n（辆/日）", "服务率\n（%）",
               "最差站点\n（%）", "GP01 未满足\n（辆）", "日均行驶\n（min）",
               "日均等待\n（min）", "训练耗时\n（min）")
    widths = np.array([1.42, 1.03, 1.47, .89, 1.02, 1.24, 1.05, 1.05, 1.05])
    left, right = .045, .955
    header_height, row_height = .090, .070
    sections = ((MC, .855, f"泊松仿真\n{d['mc_reps']} 次重复 / 日"),
                (REPLAY, .435, f"历史回放\n{len(dates)} 天"))
    ends = left + (right - left) * np.cumsum(widths) / widths.sum()
    anchors = [left + .008, *(ends[1:] - .008)]
    align = ["left"] + ["right"] * len(headers)
    for scene, top, section in sections:
        for x, heading, ha in zip(anchors, (section, *headers), align, strict=True):
            ax.text(x, top - header_height / 2, heading, ha=ha, va="center", linespacing=1.12,
                    fontsize=10.5, weight="bold", color=INK)
        body_top = top - header_height
        rows = d["fold3_summary_rows"][scene]
        for i, (name, row) in enumerate(rows.items()):
            y = body_top - (i + .5) * row_height
            if i % 2:
                ax.axhspan(y - row_height / 2, y + row_height / 2, xmin=left, xmax=right,
                           facecolor="#F5F2F7", edgecolor="none", zorder=0)
            gain = row["lift"]
            cells = [labels[name], f"{row['mean_satisfied']:.2f}",
                     f"{gain:.2f}" if name == "NRP" else f"{gain:+.2f}",
                     f"{row['mean_service_rate_pct']:.2f}", f"{row['worst_gp_sr_pct']:.2f}",
                     f"{row['gp01_unmet']:.2f}", f"{row['travel_min']:.1f}", f"{row['wait_min']:.1f}",
                     training[name]]
            for x, value, ha in zip(anchors, cells, align, strict=True):
                ax.text(x, y, value, ha=ha, va="center", fontsize=11.2, color=INK)
        ax.hlines([top, body_top, body_top - len(rows) * row_height], left, right,
                  colors=["#59465F", "#AA9EAF", "#59465F"], linewidths=[1.5, .7, 1.5])
    return fig


SELECTED_7D = (("12_training_architecture.png", training_windows),
               ("15_policy_param_space.png", params_7d),
               ("16_cem_reward_and_loss.png", cem_reward_curve_7d))
SELECTED_7D_DEEP = (*SELECTED_7D, ("23_fold3_summary_table.png", fold3_summary_table))

FORBIDDEN_TERMS = r"七参数|7\s*参数|7\s*参|7\s*维|7D|8\s*参数|8\s*参|8\s*维|8D|归一化动作"


# English exports use ASCII plus these mathematical and typographic symbols.
NON_ENGLISH = re.compile(r"[^\x20-\x7e\n±–—−·Δ→×]")


def drawn_text_boxes(fig):
    from matplotlib.text import Text
    from unittest.mock import patch

    texts = []
    draw = Text.draw

    def measure(artist, renderer):
        draw(artist, renderer)
        if artist.get_visible() and artist.get_text().strip():
            texts.append((artist.get_text(), artist.get_window_extent(renderer).frozen()))

    with patch.object(Text, "draw", measure):
        fig.canvas.draw()
    return texts


def audit_selected(fig, name, *, lang="zh"):
    """Measure the text actually drawn by Agg, in the final 300 DPI coordinate system."""
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path as DrawPath
    from matplotlib.transforms import Affine2D, Bbox

    texts = drawn_text_boxes(fig)
    edges, points = [], []

    def add_edges(path, artist, linewidth):
        # CLOSEPOLY's dummy vertex is not drawn. Count the actual subpath segments.
        clip = artist.get_clip_box() if artist.get_clip_on() else None
        for xy, code in path.iter_segments(curves=False, simplify=False):
            if code == DrawPath.MOVETO:
                first = last = xy
            elif code in (DrawPath.LINETO, DrawPath.CLOSEPOLY):
                end = first if code == DrawPath.CLOSEPOLY else xy
                segment = DrawPath([last, end])
                edges.append((segment, segment.get_extents(), clip, linewidth*fig.dpi/144))
                last = end

    for ax in fig.axes:
        for artist in [*ax.lines, *ax.patches, *ax.spines.values(), *ax.get_xgridlines(), *ax.get_ygridlines()]:
            if artist.get_visible() and (ax.axison or artist in ax.patches or artist in ax.lines):
                add_edges(artist.get_transform().transform_path(artist.get_path()), artist, artist.get_linewidth())
        for line in ax.lines:
            if line.get_visible() and line.get_marker() not in (None, "", " ", "None"):
                style = MarkerStyle(line.get_marker())
                shape = style.get_path().transformed(style.get_transform())
                scale = line.get_markersize() * fig.dpi / 72
                for x, y in line.get_transform().transform(line.get_xydata()):
                    marker = shape.transformed(Affine2D().scale(scale).translate(x, y))
                    points.append(marker.get_extents())
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                for path in collection.get_paths():
                    add_edges(collection.get_transform().transform_path(path), collection, collection.get_linewidth()[0])
            elif isinstance(collection, PathCollection):
                transforms = collection.get_transforms()
                for i, (x, y) in enumerate(collection.get_offset_transform().transform(collection.get_offsets())):
                    marker = collection.get_paths()[i % len(collection.get_paths())]
                    tr = Affine2D(transforms[i % len(transforms)]).translate(x, y)
                    points.append(tr.transform_path(marker).get_extents())
    forbidden = FORBIDDEN_TERMS + r"|gamma|γ|prepos|OCBA"
    if name.startswith("12_"):
        forbidden += r"|OOF|CRN|NRP|MC|GP|闭环|审计"
    if name.startswith("16_"):
        forbidden += r"|OOF|NRP|等价|种群|前\s*\d+\s*名均值|初筛|终选"
    for i, (s, bbox) in enumerate(texts):
        if lang == "en" and NON_ENGLISH.search(s):
            raise ValueError(f"{name}: unexpected character in English label {s!r}")
        if re.search(forbidden, s, re.I):
            raise ValueError(f"{name}: forbidden label {s}")
        if not all(fig.bbox.contains(*p) for p in bbox.get_points()):
            raise ValueError(f"{name}: text out of bounds: {s}")
        for other, region in texts[:i]:
            if bbox.fully_overlaps(region):
                raise ValueError(f"{name}: text overlap: {s!r}, {other!r}")
        for path, bounds, clip, radius in edges:
            area = bbox if clip is None else Bbox.intersection(bbox, clip)
            if area is not None:
                area = area.padded(radius)
                if bounds.overlaps(area) and path.intersects_bbox(area, filled=False):
                    raise ValueError(f"{name}: line or border touches text: {s!r}")
        if any(bbox.fully_overlaps(p) for p in points):
            raise ValueError(f"{name}: marker touches text: {s!r}")
    return dict(text_count=len(texts), line_segments=len(edges), markers=len(points),
                text_overlaps=0, out_of_bounds=0, missing_glyphs=0, line_text_overlaps=0,
                marker_text_overlaps=0, forbidden_terms=0, **({"cjk_characters": 0} if lang == "en" else {}))


def render_pngs(data, figures=FIGURES, *, audit=False, lang="zh"):
    from matplotlib import rc_context
    from matplotlib.text import Text
    from PIL import Image
    import warnings

    settings = {"font.family": "sans-serif", "font.size": 10,
                "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                "axes.unicode_minus": False, "axes.labelcolor": INK, "axes.labelsize": 11.5,
                "axes.labelpad": 7, "xtick.labelsize": 10, "ytick.labelsize": 10,
                "legend.fontsize": 10, "savefig.bbox": None, "figure.autolayout": False}
    if lang == "en":
        settings["font.sans-serif"] = ["DejaVu Sans"]
    with rc_context(settings), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing from .*")
        for name, draw in figures:
            fig = draw(data, lang=lang) if lang == "en" else draw(data)
            if audit:
                data["layout_checks"][name] = audit_selected(fig, name, lang=lang)
            else:
                for artist in fig.findobj(Text):
                    if artist.get_visible() and re.search(FORBIDDEN_TERMS, artist.get_text(), re.I):
                        raise ValueError(f"{name}: forbidden label {artist.get_text()}")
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


def write_outputs(outputs):
    for path, content in outputs.items():
        if path.is_file() and path.read_bytes() == content:
            continue
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_bytes(content)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def export(data, *, overwrite=False):
    directory = OUT / "figures"
    outputs = {directory / name: png for name, png in render_pngs(data)}
    directory.mkdir(exist_ok=True)
    if overwrite:
        write_outputs(outputs)
        return
    summary = OUT / "training_slides_summary.json"
    outputs[summary] = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    pending = {}
    for path, content in outputs.items():
        if not path.exists():
            pending[path] = content
        elif path.read_bytes() != content:
            raise FileExistsError(f"已有输出与本次结果不同：{path}")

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
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--mode", choices=("legacy", "7d-selected", "7d-deep-selected"), default="legacy")
    parser.add_argument("--overwrite", action="store_true", help="覆盖 legacy 模式的图 13、14、17–22")
    parser.add_argument("--timings-stdin", action="store_true",
                        help="首次深度导出从标准输入读取正式命令外层秒表 JSON，随后由独立汇总保留")
    args = parser.parse_args()
    if args.timings_stdin and args.mode != "7d-deep-selected":
        parser.error("--timings-stdin requires --mode 7d-deep-selected")
    if args.overwrite and args.mode != "legacy":
        parser.error("--overwrite requires --mode legacy")
    if args.lang == "en":
        if args.mode != "7d-deep-selected" or args.timings_stdin:
            parser.error("English export uses --mode 7d-deep-selected and its saved summary")
        data = json.loads(DEEP_SUMMARY.read_text(encoding="utf-8"))
        data["layout_checks"] = {}
        selected = [(name.replace(".png", "_en.png"), draw) for name, draw in SELECTED_7D]
        out = OUT / "figures_en"
        files = {out / name: image for name, image in render_pngs(data, selected, audit=True, lang="en")}
        if not args.check_only:
            out.mkdir(exist_ok=True)
            write_outputs(files)
        print(json.dumps(data["layout_checks"], indent=2))
        return
    if args.mode != "legacy":
        deep = args.mode == "7d-deep-selected"
        data = load_selected_7d(deep=deep, process_timings=json.load(sys.stdin) if args.timings_stdin else None)
        data["layout_checks"] = {}
        selected = SELECTED_7D_DEEP if deep else SELECTED_7D
        files = {OUT / "figures" / name: image for name, image in render_pngs(data, selected, audit=True)}
        if deep:
            data["png_sha256"] = {path.name: hashlib.sha256(content).hexdigest() for path, content in files.items()}
            architecture = OUT / "figures" / "12_training_architecture.png"
            if files.pop(architecture) != architecture.read_bytes():
                raise ValueError(f"{architecture.name}: audited render differs from the protected PNG")
        summary = DEEP_SUMMARY if deep else OUT / "training_slides_7d_summary.json"
        files[summary] = (json.dumps(
            data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if not args.check_only:
            write_outputs(files)
        print(json.dumps(data["layout_checks"], ensure_ascii=False, indent=2))
        return
    data = load_data()
    if not args.check_only:
        export(data, overwrite=args.overwrite)
    print(json.dumps(check_metrics(data), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
