"""Generate diagnostic visualizations and summary stats for the rolling CFA simulator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
import pickle
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim_cfa.config import SimulationConfig, load_config
from sim_cfa.data import DEPOT_IDX, Dataset, load_dataset
from sim_cfa.environment import Environment, ExogenousRealization, generate_realization
from sim_cfa.policy import NoRepositioningPolicy, Policy, RollingCFAPolicy
from sim_cfa.rates import DailyDemandRates
from sim_cfa.simulator import StepRecord, run_episode

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "default.yaml"
OUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
CACHE_SCHEMA_VERSION = "v2_loaded_empty_routes"


def _compute_cache_fingerprint() -> str:
    """Hash config and core simulator sources so cached outputs invalidate on any change."""
    h = hashlib.sha256()
    h.update(CACHE_SCHEMA_VERSION.encode("utf-8"))
    h.update(CONFIG_PATH.read_bytes())
    src_dir = ROOT_DIR / "src" / "sim_cfa"
    for py_file in sorted(src_dir.glob("*.py")):
        h.update(py_file.name.encode("utf-8"))
        h.update(py_file.read_bytes())
    return h.hexdigest()

# Temporal fold boundaries from HW8 validation/pipeline_checks.json
FOLD_SPANS = [
    ("初始训练期", "2026-03-02", "2026-03-20", "#f1f5f9"),
    ("Fold 1 验证期", "2026-03-23", "2026-04-10", "#e0f2fe"),
    ("Fold 2 验证期", "2026-04-13", "2026-04-30", "#fef3c7"),
    ("Fold 3 验证期", "2026-05-06", "2026-05-22", "#dcfce7"),
]

_WORKER_DATASET: Dataset | None = None
_WORKER_CONFIG: SimulationConfig | None = None


def _init_worker(config_path: str) -> None:
    global _WORKER_DATASET, _WORKER_CONFIG
    _WORKER_CONFIG = load_config(config_path)
    _WORKER_DATASET = load_dataset(_WORKER_CONFIG.paths)


# Okabe-Ito colorblind-safe palette (from scientific-visualization skill)
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "slate": "#475569",
    "muted": "#94A3B8",
    "ink": "#0F172A",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "text.color": PALETTE["ink"],
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "legend.fontsize": 9.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def _add_panel_tag(ax: plt.Axes, tag: str, x: float = -0.06, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        va="bottom",
        ha="left",
    )


def _trace_episode_bins(
    dataset: Dataset,
    date_idx: int,
    realization: ExogenousRealization,
    policy: Policy,
    config: SimulationConfig,
) -> dict:
    """Run one episode while recording per-bin GP/Path/Vehicle series and per-GP unmet demand."""
    ops = config.operations
    rates = DailyDemandRates(
        gp_dep_counts=dataset.gp_pred_dep[date_idx],
        gp_arr_counts=dataset.gp_pred_arr[date_idx],
        slot_duration_min=ops.slot_duration_min,
    )
    env = Environment(dataset=dataset, realization=realization, config=config)
    state = env.initial_state()
    n_bins = realization.n_bins
    n_gp = dataset.n_gp

    gp_inv_hist = np.zeros((n_bins + 1, n_gp), dtype=np.int64)
    path_total_hist = np.zeros(n_bins + 1, dtype=np.int64)
    veh_load_hist = np.zeros(n_bins + 1, dtype=np.int64)
    gp_unmet_bin = np.zeros((n_bins, n_gp), dtype=np.int64)
    gp_sat_bin = np.zeros((n_bins, n_gp), dtype=np.int64)
    gp_dem_bin = np.zeros((n_bins, n_gp), dtype=np.int64)

    gp_inv_hist[0] = env.gp_inv
    path_total_hist[0] = int(env.path_inv.sum())
    veh_load_hist[0] = ops.vehicle_capacity - state.empty_slots
    init_total_bikes = int(gp_inv_hist[0].sum()) + path_total_hist[0] + int(veh_load_hist[0])

    # Wrap env._advance_to to capture exact bin-by-bin snapshots (zero en-route lag)
    orig_advance = env._advance_to

    def tracked_advance(target_time: float) -> None:
        clipped = min(target_time, ops.shift_duration_min)
        tau_u = realization.tau_u
        while env.next_bin < n_bins and (env.next_bin + 1) * tau_u <= clipped + 1e-12:
            m = env.next_bin
            d_minus = realization.gp_demand[m]
            d_plus = realization.gp_supply[m]
            unmet = np.maximum(0, d_minus - d_plus - env.gp_inv)
            sat = d_minus - unmet
            gp_unmet_bin[m] = unmet
            gp_sat_bin[m] = sat
            gp_dem_bin[m] = d_minus
            # Advance exactly one bin via original method
            orig_advance((m + 1) * tau_u)
            gp_inv_hist[m + 1] = env.gp_inv
            path_total_hist[m + 1] = int(env.path_inv.sum())
            expected_total = (
                init_total_bikes
                + (env.total_gp_supply - env.gp_overflow)
                - env.satisfied_gp_demand
                + (env.total_path_supply - env.path_overflow)
                - env.satisfied_path_demand
            )
            veh_load_hist[m + 1] = expected_total - int(env.gp_inv.sum()) - path_total_hist[m + 1]

    env._advance_to = tracked_advance  # type: ignore[method-assign]

    trajectory: list[StepRecord] = []
    while state.time_min < ops.shift_duration_min - 1e-12:
        action = policy.select_action(state, rates)
        next_state, b_hat, travel_min = env.step(state, action)
        trajectory.append(
            StepRecord(
                epoch=state.epoch,
                t_start=state.time_min,
                t_end=next_state.time_min,
                from_loc="DEPOT" if state.location == DEPOT_IDX else dataset.gp_ids[state.location],
                to_loc=(
                    "DEPOT" if next_state.location == DEPOT_IDX else dataset.gp_ids[next_state.location]
                ),
                is_wait=action.is_wait,
                x_l=action.x_l,
                x_r_planned=action.x_r,
                b_hat_collected=b_hat,
                travel_min=travel_min,
                empty_slots_before=state.empty_slots,
                empty_slots_after=next_state.empty_slots,
                cfa_cost=action.cost,
            )
        )
        state = next_state

    return {
        "gp_inv_hist": gp_inv_hist,
        "path_total_hist": path_total_hist,
        "veh_load_hist": veh_load_hist,
        "gp_unmet_bin": gp_unmet_bin,
        "gp_sat_bin": gp_sat_bin,
        "gp_dem_bin": gp_dem_bin,
        "trajectory": trajectory,
        "total_gp_demand": env.total_gp_demand,
        "satisfied_gp_demand": env.satisfied_gp_demand,
        "unmet_gp_demand": env.unmet_gp_demand,
    }


def _eval_date_worker(task: tuple[int, str, int]) -> dict:
    """Worker: run NRP and CFA for one (date_idx, env_mode, rep) with per-GP & route stats."""
    date_idx, env_mode, rep = task
    assert _WORKER_DATASET is not None and _WORKER_CONFIG is not None
    ds = _WORKER_DATASET
    cfg = replace(_WORKER_CONFIG, environment=replace(_WORKER_CONFIG.environment, mode=env_mode))
    real = generate_realization(ds, date_idx, rep, cfg)

    nrp_pol = NoRepositioningPolicy(cfg.operations)
    cfa_pol = RollingCFAPolicy(ds, cfg.operations, cfg.depot, cfg.cfa)

    nrp_m, _ = run_episode(ds, date_idx, real, nrp_pol, cfg, record_trajectory=False)
    cfa_m, cfa_traj = run_episode(ds, date_idx, real, cfa_pol, cfg, record_trajectory=True)

    # For historical_replay rep=0, also compute per-GP unmet demand and loaded/empty route counts
    gp_unmet_nrp = None
    gp_unmet_cfa = None
    gp_dem = None
    loaded_route_counts: dict[tuple[str, str], int] = {}
    empty_route_counts: dict[tuple[str, str], int] = {}
    gp_load_net = np.zeros(ds.n_gp, dtype=np.int64)
    empty_travel_min = 0.0
    loaded_travel_min = 0.0

    if env_mode == "historical_replay" and rep == 0:
        nrp_trace = _trace_episode_bins(ds, date_idx, real, nrp_pol, cfg)
        cfa_trace = _trace_episode_bins(ds, date_idx, real, cfa_pol, cfg)
        gp_unmet_nrp = nrp_trace["gp_unmet_bin"].sum(axis=0).tolist()
        gp_unmet_cfa = cfa_trace["gp_unmet_bin"].sum(axis=0).tolist()
        gp_dem = nrp_trace["gp_dem_bin"].sum(axis=0).tolist()
        Q = cfg.operations.vehicle_capacity
        for step in cfa_traj:
            if not step.is_wait and step.from_loc != "DEPOT":
                gp_load_net[ds.gp_to_idx[step.from_loc]] += step.x_l
                key = (step.from_loc, step.to_loc)
                load_depart = Q - step.empty_slots_before + step.x_l
                if load_depart > 0 or step.b_hat_collected > 0:
                    loaded_route_counts[key] = loaded_route_counts.get(key, 0) + 1
                    loaded_travel_min += step.travel_min
                else:
                    empty_route_counts[key] = empty_route_counts.get(key, 0) + 1
                    empty_travel_min += step.travel_min

    return {
        "env_mode": env_mode,
        "date": ds.dates[date_idx],
        "rep": rep,
        "nrp": asdict(nrp_m),
        "cfa": asdict(cfa_m),
        "gp_unmet_nrp": gp_unmet_nrp,
        "gp_unmet_cfa": gp_unmet_cfa,
        "gp_dem": gp_dem,
        "loaded_route_counts": loaded_route_counts,
        "empty_route_counts": empty_route_counts,
        "loaded_travel_min": loaded_travel_min,
        "empty_travel_min": empty_travel_min,
        "gp_load_net": gp_load_net.tolist() if env_mode == "historical_replay" and rep == 0 else None,
    }


def _eval_theta_worker(task: tuple[float, float, float, list[int]]) -> dict:
    """Worker: evaluate one (mu, eta, lam) combo across selected date indices (CRN)."""
    mu, eta, lam, date_indices = task
    assert _WORKER_DATASET is not None and _WORKER_CONFIG is not None
    ds = _WORKER_DATASET
    base_cfg = _WORKER_CONFIG
    cfa_cfg = replace(base_cfg.cfa, mu=mu, eta=eta, lam=lam)
    cfg = replace(base_cfg, cfa=cfa_cfg)

    nrp_pol = NoRepositioningPolicy(cfg.operations)
    cfa_pol = RollingCFAPolicy(ds, cfg.operations, cfg.depot, cfg.cfa)

    lifts: list[float] = []
    loads: list[float] = []
    unloads: list[float] = []
    enroutes: list[float] = []
    travels: list[float] = []
    waits: list[float] = []
    rates_cfa: list[float] = []
    rates_nrp: list[float] = []

    for d_idx in date_indices:
        real = generate_realization(ds, d_idx, 0, cfg)
        nrp_m, _ = run_episode(ds, d_idx, real, nrp_pol, cfg)
        cfa_m, _ = run_episode(ds, d_idx, real, cfa_pol, cfg)
        lifts.append(float(cfa_m.satisfied_gp_demand - nrp_m.satisfied_gp_demand))
        loads.append(float(cfa_m.total_loaded_gp))
        unloads.append(float(cfa_m.total_unloaded_gp))
        enroutes.append(float(cfa_m.total_collected_enroute))
        travels.append(float(cfa_m.travel_min))
        waits.append(float(cfa_m.wait_min))
        rates_cfa.append(float(cfa_m.service_rate))
        rates_nrp.append(float(nrp_m.service_rate))

    return {
        "mu": mu,
        "eta": eta,
        "lam": lam,
        "mean_lift": float(np.mean(lifts)),
        "mean_load": float(np.mean(loads)),
        "mean_unload": float(np.mean(unloads)),
        "mean_enroute": float(np.mean(enroutes)),
        "mean_travel": float(np.mean(travels)),
        "mean_wait": float(np.mean(waits)),
        "mean_rate_cfa": float(np.mean(rates_cfa)),
        "mean_rate_nrp": float(np.mean(rates_nrp)),
    }


def _load_gp_coordinates(hw8_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(hw8_zip) as zf:
        for info in zf.infolist():
            name = (
                info.filename
                if info.flag_bits & 0x800
                else info.filename.encode("cp437").decode("gbk", errors="replace")
            )
            if name.endswith("GP主表_含坐标.csv"):
                return pd.read_csv(io.BytesIO(zf.read(info)))
    raise FileNotFoundError("GP主表_含坐标.csv not found in HW8 zip")


def _break_holiday_gaps(
    dates_dt: pd.Series, values: np.ndarray, max_gap_days: int = 3
) -> tuple[list, list[float]]:
    """Insert NaN across multi-day holiday gaps so lines do not bridge missing intervals."""
    xs: list = []
    ys: list[float] = []
    for i in range(len(dates_dt)):
        if i > 0 and (dates_dt.iloc[i] - dates_dt.iloc[i - 1]).days > max_gap_days:
            xs.append(dates_dt.iloc[i - 1] + pd.Timedelta(days=1))
            ys.append(np.nan)
        xs.append(dates_dt.iloc[i])
        ys.append(float(values[i]))
    return xs, ys


def _plot_fig1_57day(
    df_hist: pd.DataFrame, df_mc: pd.DataFrame, total_episodes: int, out_path: Path
) -> dict:
    """Figure 1: Full 57-day CFA vs NRP service rate & daily lift across 3-fold timeline."""
    dates_dt = pd.to_datetime(df_hist["date"])
    mc_agg = df_mc.groupby("date", as_index=False).mean(numeric_only=True)
    mc_agg = df_hist[["date"]].merge(mc_agg, on="date", how="left")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13.6, 7.8),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.14},
    )

    fold_short = [
        ("训练期", "2026-03-02", "2026-03-20", "#F1F5F9"),
        ("Fold 1", "2026-03-23", "2026-04-10", "#E0F2FE"),
        ("Fold 2", "2026-04-13", "2026-04-30", "#FEF3C7"),
        ("Fold 3", "2026-05-06", "2026-05-22", "#DCFCE7"),
    ]
    for label, start, end, color in fold_short:
        s_dt = pd.to_datetime(start) - pd.Timedelta(hours=12)
        e_dt = pd.to_datetime(end) + pd.Timedelta(hours=12)
        ax1.axvspan(s_dt, e_dt, color=color, alpha=0.55, zorder=0)
        ax2.axvspan(s_dt, e_dt, color=color, alpha=0.55, zorder=0)
        mid_dt = s_dt + (e_dt - s_dt) / 2
        ax1.text(
            mid_dt,
            101.2,
            label,
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color="#475569",
            zorder=5,
        )

    # Panel A: Daily service rate (matched baselines for both replay and Poisson MC)
    x_nh, y_nh = _break_holiday_gaps(dates_dt, df_hist["nrp_rate"].to_numpy() * 100)
    x_ch, y_ch = _break_holiday_gaps(dates_dt, df_hist["cfa_rate"].to_numpy() * 100)
    x_nm, y_nm = _break_holiday_gaps(dates_dt, mc_agg["nrp_rate"].to_numpy() * 100)
    x_cm, y_cm = _break_holiday_gaps(dates_dt, mc_agg["cfa_rate"].to_numpy() * 100)

    ax1.plot(
        x_nh,
        y_nh,
        color=PALETTE["slate"],
        linestyle="--",
        marker="o",
        markersize=3.1,
        linewidth=1.4,
        label="NRP（历史回放）",
        zorder=3,
    )
    ax1.plot(
        x_nm,
        y_nm,
        color=PALETTE["muted"],
        linestyle=":",
        marker="s",
        markersize=2.6,
        linewidth=1.3,
        alpha=0.9,
        label="NRP（泊松 MC）",
        zorder=2,
    )
    ax1.plot(
        x_ch,
        y_ch,
        color=PALETTE["blue"],
        marker="o",
        markersize=3.5,
        linewidth=1.9,
        label="CFA（历史回放）",
        zorder=4,
    )
    ax1.plot(
        x_cm,
        y_cm,
        color=PALETTE["sky"],
        linestyle=":",
        marker="^",
        markersize=3.0,
        linewidth=1.6,
        alpha=0.95,
        label="CFA（泊松 MC）",
        zorder=3,
    )
    ax1.fill_between(
        x_ch,
        y_nh,
        y_ch,
        color=PALETTE["sky"],
        alpha=0.16,
        zorder=1,
    )

    storm_idx = int(df_hist["total_demand"].idxmin())
    storm_dt = dates_dt.iloc[storm_idx]
    storm_date = df_hist["date"].iloc[storm_idx]
    storm_dem = int(df_hist["total_demand"].iloc[storm_idx])
    ax1.annotate(
        f"{storm_date}（低需求日）",
        xy=(storm_dt, df_hist["cfa_rate"].iloc[storm_idx] * 100),
        xytext=(storm_dt - pd.Timedelta(days=10.5), 94.5),
        fontsize=8.4,
        color="#991B1B",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-|>", "color": "#DC2626", "lw": 1.0, "connectionstyle": "arc3,rad=-0.10"},
        zorder=6,
    )

    ax1.set_ylim(61, 102.5)
    ax1.set_yticks([65, 70, 75, 80, 85, 90, 95, 100])
    ax1.set_ylabel("需求满足率（%）")
    ax1.set_title("需求满足率", loc="left", pad=8)
    ax1.grid(True, axis="y", alpha=0.5)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=4, frameon=False, fontsize=8.6)
    _add_panel_tag(ax1, "A", x=-0.045, y=1.02)

    # Panel B: Daily satisfied-demand lift (allow negative y-axis if ever present)
    bar_colors = [PALETTE["blue"] if v >= 0 else PALETTE["vermillion"] for v in df_hist["lift"]]
    ax2.bar(
        dates_dt,
        df_hist["lift"],
        width=0.70,
        color=bar_colors,
        alpha=0.82,
        label="历史回放",
        zorder=2,
    )
    x_ml, y_ml = _break_holiday_gaps(dates_dt, mc_agg["lift"].to_numpy())
    ax2.plot(
        x_ml,
        y_ml,
        color=PALETTE["sky"],
        linewidth=1.7,
        marker="s",
        markersize=2.8,
        markeredgecolor=PALETTE["blue"],
        markeredgewidth=0.5,
        label="泊松 MC（3 次均值）",
        zorder=4,
    )
    mean_lift = float(df_hist["lift"].mean())
    med_lift = float(df_hist["lift"].median())
    ax2.axhline(
        mean_lift,
        color=PALETTE["ink"],
        linestyle="--",
        linewidth=1.2,
        label=f"历史回放均值（+{mean_lift:.1f}）",
        zorder=3,
    )

    fold_stats: dict[str, dict] = {}
    for label, start, end, _ in FOLD_SPANS:
        sub = df_hist[(df_hist["date"] >= start) & (df_hist["date"] <= end)]
        fl = float(sub["lift"].mean())
        fp = float((sub["cfa_rate"] - sub["nrp_rate"]).mean() * 100)
        fold_stats[label] = {
            "n_days": int(len(sub)),
            "mean_lift": round(fl, 2),
            "mean_rate_lift_pp": round(fp, 2),
            "nrp_rate_pct": round(float(sub["nrp_rate"].mean() * 100), 2),
            "cfa_rate_pct": round(float(sub["cfa_rate"].mean() * 100), 2),
        }
    pos_days = int((df_hist["lift"] > 0).sum())

    max_y = max(float(df_hist["lift"].max()), float(mc_agg["lift"].max()))
    min_y = min(0.0, float(df_hist["lift"].min()), float(mc_agg["lift"].min()))
    ax2.set_ylim(min_y * 1.15 if min_y < 0 else 0.0, max_y * 1.18)
    if min_y < 0:
        ax2.axhline(0.0, color=PALETTE["slate"], linewidth=0.8)

    # White-box pipeline verification note (exact conservation across all simulated episodes)
    ax2.text(
        0.99,
        0.95,
        f"守恒校验：{total_episodes}/{total_episodes} 回合残差 = 0",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.26", "fc": "white", "ec": "#CBD5E1", "alpha": 0.92},
        zorder=6,
    )

    ax2.set_ylabel("新增满足需求（辆/班次）")
    ax2.set_xlabel("日期")
    ax2.set_title("相对 NRP 的每日提升", loc="left", pad=8)
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, frameon=False, fontsize=8.8)
    _add_panel_tag(ax2, "B", x=-0.045, y=1.02)
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    plt.setp(ax2.get_xticklabels(), rotation=25, ha="right")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return {
        "historical_replay_57d": {
            "nrp_mean_sat": round(float(df_hist["nrp_sat"].mean()), 2),
            "cfa_mean_sat": round(float(df_hist["cfa_sat"].mean()), 2),
            "nrp_mean_rate_pct": round(float(df_hist["nrp_rate"].mean() * 100), 2),
            "cfa_mean_rate_pct": round(float(df_hist["cfa_rate"].mean() * 100), 2),
            "mean_lift": round(mean_lift, 2),
            "median_lift": round(med_lift, 2),
            "min_lift": int(df_hist["lift"].min()),
            "max_lift": int(df_hist["lift"].max()),
            "positive_days": pos_days,
            "negative_days": int((df_hist["lift"] < 0).sum()),
            "storm_day": storm_date,
            "storm_demand": storm_dem,
        },
        "poisson_mc_57d_3rep": {
            "nrp_mean_sat": round(float(mc_agg["nrp_sat"].mean()), 2),
            "cfa_mean_sat": round(float(mc_agg["cfa_sat"].mean()), 2),
            "nrp_mean_rate_pct": round(float(mc_agg["nrp_rate"].mean() * 100), 2),
            "cfa_mean_rate_pct": round(float(mc_agg["cfa_rate"].mean() * 100), 2),
            "mean_lift": round(float(mc_agg["lift"].mean()), 2),
            "median_lift": round(float(mc_agg["lift"].median()), 2),
        },
        "folds_historical_replay": fold_stats,
    }


def _plot_fig2_trajectory(
    date_str: str,
    nrp_trace: dict,
    cfa_trace: dict,
    config: SimulationConfig,
    out_path: Path,
) -> dict:
    """Figure 2: Micro single-day rolling CFA trajectory, [0, T] time budget, and slot relief."""
    ops = config.operations
    traj: list[StepRecord] = cfa_trace["trajectory"]
    Q = ops.vehicle_capacity
    T = ops.shift_duration_min

    # Build discrete step timeline for vehicle load and exact [0, T] clipped time budget
    t_pts = [0.0]
    load_pts = [Q - traj[0].empty_slots_before]
    load_events: list[tuple[float, int, str]] = []
    enroute_events: list[tuple[float, int]] = []

    t_load_min = 0.0
    t_unload_min = 0.0
    t_loaded_travel_min = 0.0
    t_empty_travel_min = 0.0
    t_enroute_min = 0.0
    t_wait_min = 0.0
    empty_pingpong_end = 0.0
    seen_nonzero_load = False

    def _clip_interval(start: float, dur: float) -> float:
        if start >= T or dur <= 0:
            return 0.0
        return max(0.0, min(start + dur, T) - start)

    for s in traj:
        t0 = s.t_start
        t1 = min(s.t_end, T)
        if s.is_wait:
            t_wait_min += _clip_interval(t0, s.t_end - s.t_start)
            t_pts.extend([t0, t1])
            load_pts.extend([Q - s.empty_slots_before, Q - s.empty_slots_after])
            continue

        load_before = Q - s.empty_slots_before
        load_mid = load_before + s.x_l
        load_after = Q - s.empty_slots_after

        if not seen_nonzero_load:
            if load_mid == 0 and load_after == 0:
                empty_pingpong_end = max(empty_pingpong_end, t1)
            else:
                seen_nonzero_load = True

        dur_l = ops.tau_n * abs(s.x_l)
        clipped_l = _clip_interval(t0, dur_l)
        if s.x_l > 0:
            t_load_min += clipped_l
            load_events.append((t0, s.x_l, s.from_loc))
        elif s.x_l < 0:
            t_unload_min += clipped_l
            load_events.append((t0, s.x_l, s.from_loc))

        t_after_l_raw = t0 + dur_l
        clipped_trav = _clip_interval(t_after_l_raw, s.travel_min)
        if load_mid > 0 or s.b_hat_collected > 0:
            t_loaded_travel_min += clipped_trav
        else:
            t_empty_travel_min += clipped_trav

        dur_r = ops.tau_a * s.b_hat_collected
        t_after_trav_raw = t_after_l_raw + s.travel_min
        t_enroute_min += _clip_interval(t_after_trav_raw, dur_r)
        if s.b_hat_collected > 0:
            t_mid_en = min(t_after_l_raw + 0.5 * (s.travel_min + dur_r), T)
            enroute_events.append((t_mid_en, s.b_hat_collected))

        # Step curve: jump at node loading/unloading, hold flat during travel, step at collection
        t_after_l = min(t_after_l_raw, T)
        t_pts.extend([t0, t0, t_after_l])
        load_pts.extend([load_before, load_mid, load_mid])
        if load_after != load_mid:
            t_collect = min(t_after_l_raw + 0.5 * (s.travel_min + dur_r), t1)
            t_pts.extend([t_collect, t_collect, t1])
            load_pts.extend([load_mid, load_after, load_after])
        else:
            t_pts.append(t1)
            load_pts.append(load_after)

    overtime_min = max(0.0, traj[-1].t_end - T) if traj else 0.0

    fig = plt.figure(figsize=(14.2, 9.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.92, 1.05, 1.15])
    ax_load = fig.add_subplot(gs[0, :])
    ax_act = fig.add_subplot(gs[1, :], sharex=ax_load)
    ax_bl = fig.add_subplot(gs[2, 0])
    ax_br = fig.add_subplot(gs[2, 1])

    xticks = list(range(0, int(round(T)) + 1, int(round(ops.slot_duration_min))))
    xlabels = [f"{6 + (30 + m) // 60:02d}:{(30 + m) % 60:02d}" for m in xticks]

    # Panel A: Onboard vehicle load (step curve + empty ping-pong period highlight)
    if empty_pingpong_end > 5.0:
        ax_load.axvspan(
            0.0,
            empty_pingpong_end,
            color="#FEF3C7",
            alpha=0.55,
            zorder=0,
            label="空车往返时段",
        )
        ax_load.text(
            empty_pingpong_end * 0.5,
            13.5,
            "空车往返\n（0 装卸）",
            ha="center",
            va="center",
            fontsize=8.4,
            color="#92400E",
        )
    ax_load.plot(
        t_pts,
        load_pts,
        color=PALETTE["ink"],
        linewidth=2.0,
        label=r"车载单车数 $Q - Q_k$",
        zorder=4,
    )
    ax_load.fill_between(t_pts, 0, load_pts, color=PALETTE["sky"], alpha=0.20, zorder=1)
    ax_load.axhline(Q, color=PALETTE["slate"], linestyle=":", linewidth=1.1, label=r"载车上限 $Q$")
    ax_load.set_xlim(-2, T + 4)
    ax_load.set_ylim(-1.0, Q + 4.5)
    ax_load.set_ylabel("车载单车数（辆）")
    ax_load.grid(True, axis="both", alpha=0.45)
    ax_load.tick_params(labelbottom=False)
    ax_load.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, frameon=False, fontsize=8.8)
    _add_panel_tag(ax_load, "A", x=-0.04, y=1.03)
    ax_load.set_title("调度车实时载车量", loc="left", pad=8)

    # Panel B: Node loading/unloading & en-route collection
    pos_t = [t for t, x, _ in load_events if x > 0]
    pos_v = [x for _, x, _ in load_events if x > 0]
    neg_t = [t for t, x, _ in load_events if x < 0]
    neg_v = [x for _, x, _ in load_events if x < 0]
    ax_act.axhline(0, color=PALETTE["slate"], linewidth=0.9, zorder=1)
    if pos_t:
        ax_act.bar(
            pos_t,
            pos_v,
            width=2.3,
            color=PALETTE["green"],
            alpha=0.85,
            label=r"节点装车 ($x_k^L > 0$)",
            zorder=3,
        )
    if neg_t:
        ax_act.bar(
            neg_t,
            neg_v,
            width=2.3,
            color=PALETTE["vermillion"],
            alpha=0.85,
            label=r"节点卸车 ($x_k^L < 0$)",
            zorder=3,
        )
    if enroute_events:
        en_t = [t for t, _ in enroute_events]
        en_v = [v for _, v in enroute_events]
        ax_act.scatter(
            en_t,
            en_v,
            marker="^",
            s=60,
            color=PALETTE["orange"],
            edgecolor=PALETTE["ink"],
            linewidth=0.8,
            zorder=5,
            label=r"沿途收车 ($\hat{b}_{k+1} > 0$)",
        )
        for et, ev in enroute_events:
            ax_act.text(
                et,
                ev + 2.6,
                f"+{ev}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#92400E",
            )

    last_label_t_pos = -999.0
    last_label_t_neg = -999.0
    for t, x, gp in load_events:
        if x >= 5 and (t - last_label_t_pos) >= 14.0:
            near_right = t >= T - 10.0
            ax_act.text(
                min(t, T),
                x + (2.0 if not near_right else 2.2),
                f"{gp}\n+{x}" if near_right else f"{gp} +{x}",
                ha="right" if near_right else "center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color="#047857",
            )
            last_label_t_pos = t
        elif x <= -5 and (t - last_label_t_neg) >= 14.0:
            x_txt = min(t, T - 3.5)
            ax_act.text(
                x_txt,
                x - 2.2,
                f"{gp} {x}",
                ha="center",
                va="top",
                fontsize=7.9,
                fontweight="bold",
                color="#B91C1C",
            )
            last_label_t_neg = t

    ax_act.set_ylim(-Q - 11.5, Q + 11.5)
    ax_act.set_xticks(xticks)
    ax_act.set_xticklabels(xlabels)
    ax_act.set_xlabel("时刻")
    ax_act.set_ylabel("单次操作量（辆）")
    ax_act.grid(True, axis="both", alpha=0.45)
    ax_act.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, frameon=False, fontsize=8.8)
    _add_panel_tag(ax_act, "B", x=-0.04, y=1.03)
    ax_act.set_title("节点装卸与沿途收车序列", loc="left", pad=8)

    # Panel C: Shift time budget strictly clipped to [0, T], splitting loaded vs empty travel
    cats = ["载车行驶", "空车行驶", "节点装车", "节点卸车", "沿途收车", "原地等待"]
    vals = [
        t_loaded_travel_min,
        t_empty_travel_min,
        t_load_min,
        t_unload_min,
        t_enroute_min,
        t_wait_min,
    ]
    cols = [
        PALETTE["blue"],
        PALETTE["orange"],
        PALETTE["green"],
        PALETTE["vermillion"],
        PALETTE["sky"],
        PALETTE["muted"],
    ]
    tot_t = sum(vals)
    y_pos = np.arange(len(cats))
    bars = ax_bl.barh(y_pos, vals, color=cols, alpha=0.90, height=0.58)
    ax_bl.set_yticks(y_pos)
    ax_bl.set_yticklabels(cats)
    ax_bl.invert_yaxis()
    ax_bl.set_xlabel(f"班次内耗时（min，合计 {tot_t:.1f} min）")
    ax_bl.set_xlim(0, max(vals) * 1.44)
    ax_bl.set_title("班次工时构成", loc="left", pad=8)
    ax_bl.grid(True, axis="x", alpha=0.5)
    _add_panel_tag(ax_bl, "C", x=-0.09, y=1.03)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / tot_t if tot_t > 0 else 0.0
        ax_bl.text(
            v + max(vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f} min ({pct:.1f}%)",
            va="center",
            fontsize=8.4,
        )

    # Panel D: Half-hourly unmet demand (using dynamic ops.n_slots)
    n_slots = ops.n_slots
    bins_per_slot = int(round(ops.slot_duration_min / ops.tau_u))
    nrp_unmet_slot = nrp_trace["gp_unmet_bin"].sum(axis=1).reshape(n_slots, bins_per_slot).sum(axis=1)
    cfa_unmet_slot = cfa_trace["gp_unmet_bin"].sum(axis=1).reshape(n_slots, bins_per_slot).sum(axis=1)
    dem_slot = nrp_trace["gp_dem_bin"].sum(axis=1).reshape(n_slots, bins_per_slot).sum(axis=1)
    slot_step = int(round(ops.slot_duration_min))
    slot_labels = [
        f"{6 + (30 + i * slot_step) // 60:02d}:{(30 + i * slot_step) % 60:02d}\n"
        f"–{6 + (30 + (i + 1) * slot_step) // 60:02d}:{(30 + (i + 1) * slot_step) % 60:02d}"
        for i in range(n_slots)
    ]
    x = np.arange(n_slots)
    w = 0.36
    ax_br.bar(x - w / 2, nrp_unmet_slot, width=w, color=PALETTE["muted"], label="NRP", zorder=2)
    ax_br.bar(x + w / 2, cfa_unmet_slot, width=w, color=PALETTE["blue"], label="CFA", zorder=2)
    for idx in range(n_slots):
        red = int(nrp_unmet_slot[idx] - cfa_unmet_slot[idx])
        if red > 0:
            ax_br.text(
                x[idx],
                max(nrp_unmet_slot[idx], cfa_unmet_slot[idx]) + max(nrp_unmet_slot) * 0.035,
                f"−{red}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["blue"],
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
                zorder=5,
            )
    ax_br2 = ax_br.twinx()
    ax_br2.spines["top"].set_visible(False)
    ax_br2.spines["right"].set_visible(True)
    ax_br2.spines["right"].set_color(PALETTE["slate"])
    ax_br2.plot(
        x,
        dem_slot,
        color=PALETTE["slate"],
        linestyle="--",
        marker="o",
        markersize=4.0,
        linewidth=1.4,
        label="总借车需求",
        zorder=4,
    )
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(slot_labels, fontsize=8.3)
    ax_br.set_xlabel("时段")
    ax_br.set_ylabel("未满足需求（辆）")
    ax_br2.set_ylabel("总借车需求（辆）", color=PALETTE["slate"])
    ax_br.set_ylim(0, max(nrp_unmet_slot) * 1.26)
    ax_br2.set_ylim(0, max(dem_slot) * 1.24)
    ax_br.set_title("分时段未满足需求", loc="left", pad=8)
    ax_br.grid(True, axis="y", alpha=0.5)
    _add_panel_tag(ax_br, "D", x=-0.10, y=1.03)
    hb1, lb1 = ax_br.get_legend_handles_labels()
    hb2, lb2 = ax_br2.get_legend_handles_labels()
    ax_br.legend(
        hb1 + hb2,
        lb1 + lb2,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )

    lift_day = cfa_trace["satisfied_gp_demand"] - nrp_trace["satisfied_gp_demand"]
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return {
        "date": date_str,
        "epochs": len(traj),
        "total_demand": int(nrp_trace["total_gp_demand"]),
        "nrp_satisfied": int(nrp_trace["satisfied_gp_demand"]),
        "cfa_satisfied": int(cfa_trace["satisfied_gp_demand"]),
        "lift": int(lift_day),
        "time_budget_min_clipped": {
            "loaded_travel": round(t_loaded_travel_min, 2),
            "empty_travel": round(t_empty_travel_min, 2),
            "load": round(t_load_min, 2),
            "unload": round(t_unload_min, 2),
            "enroute": round(t_enroute_min, 2),
            "wait": round(t_wait_min, 2),
            "total_within_T": round(tot_t, 2),
            "overtime_past_T": round(overtime_min, 2),
        },
        "slot_unmet_nrp": nrp_unmet_slot.tolist(),
        "slot_unmet_cfa": cfa_unmet_slot.tolist(),
    }


def _plot_fig3_spatial(
    dataset: Dataset,
    gp_coords: pd.DataFrame,
    mean_unmet_nrp: np.ndarray,
    mean_unmet_cfa: np.ndarray,
    mean_dem: np.ndarray,
    mean_load_net: np.ndarray,
    loaded_route_totals: dict[tuple[str, str], int],
    empty_route_totals: dict[tuple[str, str], int],
    out_path: Path,
) -> dict:
    """Figure 3: Full 30-GP spatial overview, zoomed west core corridor, and Top-12 relief."""
    coords = gp_coords.set_index("gp_id").loc[list(dataset.gp_ids)]
    x_km = coords["root_x_m"].to_numpy(dtype=np.float64) / 1000.0
    y_km = coords["root_y_m"].to_numpy(dtype=np.float64) / 1000.0

    # Western high-density core corridor bounding box
    zoom_x0, zoom_x1 = -1.36, -0.56
    zoom_y0, zoom_y1 = -0.10, 1.12
    core_gps = {
        gp_id
        for i, gp_id in enumerate(dataset.gp_ids)
        if zoom_x0 <= x_km[i] <= zoom_x1 and zoom_y0 <= y_km[i] <= zoom_y1
    }

    fig = plt.figure(figsize=(17.2, 7.8), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.02])
    ax_full = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[0, 2])

    top_loaded = sorted(loaded_route_totals.items(), key=lambda kv: kv[1], reverse=True)[:12]
    top_empty = sorted(empty_route_totals.items(), key=lambda kv: kv[1], reverse=True)[:6]
    max_loaded = top_loaded[0][1] if top_loaded else 1
    max_empty = top_empty[0][1] if top_empty else 1

    vmax = max(abs(float(mean_load_net.min())), abs(float(mean_load_net.max())), 1.0)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = matplotlib.colormaps["RdBu"]
    dem_scale = max(float(mean_dem.max()), 1.0)
    sizes_full = 45 + 235 * (mean_dem / dem_scale)
    sizes_zoom = 72 + 295 * (mean_dem / dem_scale)

    def _draw_network(ax: plt.Axes, sizes: np.ndarray, head_scale: float) -> object:
        for u in range(dataset.n_gp):
            for v in range(dataset.n_gp):
                if u != v and len(dataset.arc_base_paths[u][v]) == 1:
                    ax.plot(
                        [x_km[u], x_km[v]],
                        [y_km[u], y_km[v]],
                        color="#E2E8F0",
                        linewidth=0.6,
                        zorder=1,
                    )
        # Draw top empty ping-pong flows first (dashed orange) to expose empty-cycling
        for (u_id, v_id), cnt in reversed(top_empty):
            u = dataset.gp_to_idx[u_id]
            v = dataset.gp_to_idx[v_id]
            lw = 0.8 + 1.8 * (cnt / max_empty)
            arrow = FancyArrowPatch(
                (x_km[u], y_km[u]),
                (x_km[v], y_km[v]),
                connectionstyle="arc3,rad=-0.18",
                arrowstyle=f"-|>,head_length={4.2 * head_scale:.1f},head_width={2.4 * head_scale:.1f}",
                color=PALETTE["orange"],
                linestyle="--",
                linewidth=lw,
                alpha=0.68,
                shrinkA=5,
                shrinkB=6,
                zorder=2,
            )
            ax.add_patch(arrow)
        # Draw top loaded repositioning flows (solid blue) on top
        for (u_id, v_id), cnt in reversed(top_loaded):
            u = dataset.gp_to_idx[u_id]
            v = dataset.gp_to_idx[v_id]
            lw = 1.0 + 2.8 * (cnt / max_loaded)
            alpha = 0.42 + 0.50 * (cnt / max_loaded)
            arrow = FancyArrowPatch(
                (x_km[u], y_km[u]),
                (x_km[v], y_km[v]),
                connectionstyle="arc3,rad=0.14",
                arrowstyle=f"-|>,head_length={5.0 * head_scale:.1f},head_width={2.9 * head_scale:.1f}",
                color=PALETTE["blue"],
                linewidth=lw,
                alpha=alpha,
                shrinkA=5,
                shrinkB=6,
                zorder=3,
            )
            ax.add_patch(arrow)
        return ax.scatter(
            x_km,
            y_km,
            s=sizes,
            c=mean_load_net,
            cmap=cmap,
            norm=norm,
            edgecolor=PALETTE["ink"],
            linewidth=0.85,
            zorder=4,
        )

    # Panel A: Full 30-GP network overview (label only non-core GPs; box marks Panel B zoom)
    sc_full = _draw_network(ax_full, sizes_full, head_scale=0.95)
    ax_full.add_patch(
        Rectangle(
            (zoom_x0, zoom_y0),
            zoom_x1 - zoom_x0,
            zoom_y1 - zoom_y0,
            fill=False,
            edgecolor=PALETTE["vermillion"],
            linestyle="--",
            linewidth=1.4,
            zorder=5,
        )
    )
    ax_full.text(
        zoom_x0 + 0.03,
        zoom_y0 - 0.05,
        "西区核心区（见图 B）",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["vermillion"],
        va="top",
        ha="left",
    )

    outer_offsets = {
        "GP02": (0.05, -0.02, "left", "center"),
        "GP06": (0.05, 0.02, "left", "bottom"),
        "GP23": (0.0, 0.07, "center", "bottom"),
        "GP24": (0.0, 0.07, "center", "bottom"),
        "GP25": (0.0, 0.07, "center", "bottom"),
        "GP03": (0.0, 0.07, "center", "bottom"),
        "GP07": (0.06, -0.05, "left", "top"),
        "GP29": (0.0, -0.08, "center", "top"),
        "GP10": (-0.05, -0.07, "right", "top"),
        "GP21": (0.05, 0.05, "left", "bottom"),
        "GP11": (0.06, 0.04, "left", "bottom"),
        "GP14": (-0.06, -0.05, "right", "top"),
        "GP27": (0.06, -0.05, "left", "top"),
    }
    for i, gp_id in enumerate(dataset.gp_ids):
        if gp_id in core_gps:
            continue
        dx, dy, ha, va = outer_offsets.get(gp_id, (0.0, 0.06, "center", "bottom"))
        important = gp_id in {"GP02", "GP03", "GP10", "GP14", "GP06"}
        ax_full.text(
            x_km[i] + dx,
            y_km[i] + dy,
            gp_id if important else gp_id.replace("GP", ""),
            fontsize=8.2 if important else 7.4,
            fontweight="bold" if important else "normal",
            ha=ha,
            va=va,
            color=PALETTE["ink"] if important else PALETTE["slate"],
            zorder=6,
        )

    ax_full.set_xlim(-1.46, 1.18)
    ax_full.set_ylim(-1.22, 1.24)
    ax_full.set_xlabel("东西向相对坐标（km）")
    ax_full.set_ylabel("南北向相对坐标（km）")
    ax_full.set_aspect("equal", adjustable="box")
    ax_full.grid(True, alpha=0.45)
    ax_full.spines["top"].set_visible(True)
    ax_full.spines["right"].set_visible(True)
    ax_full.set_title("全区聚集点网络", loc="left", pad=22)
    flow_handles = [
        Line2D([0], [0], color=PALETTE["blue"], lw=2.2, label="载车调运流"),
        Line2D([0], [0], color=PALETTE["orange"], lw=1.7, ls="--", label="空车往返流"),
    ]
    ax_full.legend(
        handles=flow_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8.4,
    )
    _add_panel_tag(ax_full, "A", x=-0.06, y=1.04)

    # Panel B: Zoomed western core corridor with leader-line callouts (zero collision)
    _draw_network(ax_zoom, sizes_zoom, head_scale=1.08)
    zoom_labels: dict[str, tuple[float, float, str, str, bool]] = {
        "GP12": (-1.14, 1.05, "right", "bottom", True),
        "GP16": (-0.72, 1.06, "left", "bottom", False),
        "GP18": (-0.82, 0.92, "left", "center", True),
        "GP26": (-1.34, 0.87, "right", "bottom", True),
        "GP05": (-1.33, 0.67, "right", "top", True),
        "GP09": (-1.03, 0.86, "right", "bottom", True),
        "GP30": (-0.69, 0.80, "left", "center", False),
        "GP17": (-0.84, 0.69, "left", "center", False),
        "GP20": (-0.59, 0.64, "left", "center", False),
        "GP19": (-1.06, 0.54, "right", "center", False),
        "GP22": (-0.90, 0.45, "right", "center", False),
        "GP13": (-0.62, 0.42, "left", "center", False),
        "GP08": (-0.70, 0.29, "left", "top", False),
        "GP01": (-1.14, 0.27, "center", "bottom", True),
        "GP04": (-1.33, 0.05, "right", "center", True),
        "GP15": (-0.91, 0.06, "left", "center", False),
        "GP28": (-1.05, -0.07, "center", "top", False),
    }
    for gp_id, (tx, ty, ha, va, bold) in zoom_labels.items():
        if gp_id not in dataset.gp_to_idx:
            continue
        idx = dataset.gp_to_idx[gp_id]
        dist = float(np.hypot(tx - x_km[idx], ty - y_km[idx]))
        arrowprops = (
            {"arrowstyle": "-", "color": "#64748B", "lw": 0.75, "shrinkA": 1, "shrinkB": 4}
            if dist > 0.075
            else None
        )
        ax_zoom.annotate(
            gp_id if bold else gp_id.replace("GP", ""),
            xy=(x_km[idx], y_km[idx]),
            xytext=(tx, ty),
            ha=ha,
            va=va,
            fontsize=8.3 if bold else 7.5,
            fontweight="bold" if bold else "normal",
            color=PALETTE["ink"] if bold else PALETTE["slate"],
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
            arrowprops=arrowprops,
            zorder=6,
        )

    ax_zoom.set_xlim(-1.46, -0.50)
    ax_zoom.set_ylim(-0.14, 1.15)
    ax_zoom.set_xlabel("东西向相对坐标（km）")
    ax_zoom.set_ylabel("南北向相对坐标（km）")
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.grid(True, alpha=0.45)
    ax_zoom.spines["top"].set_visible(True)
    ax_zoom.spines["right"].set_visible(True)
    ax_zoom.set_title("西区核心区放大", loc="left", pad=22)
    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#E2E8F0",
            markeredgecolor=PALETTE["ink"],
            markersize=np.sqrt(45 + 235 * (d / dem_scale)) * 0.52,
            label=f"{d} 辆/日",
        )
        for d in (50, 200)
    ]
    ax_zoom.legend(
        handles=size_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        title="节点面积（日均借车）",
        title_fontsize=8.0,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    _add_panel_tag(ax_zoom, "B", x=-0.06, y=1.04)

    cbar = fig.colorbar(
        sc_full,
        ax=[ax_full, ax_zoom],
        orientation="horizontal",
        fraction=0.055,
        pad=0.06,
        aspect=38,
    )
    cbar.set_label("日均净装卸量（辆/班次；正 = 净装车供给，负 = 净卸车补给）")

    # Panel C: Top 12 shortage GPs under NRP vs CFA
    order = np.argsort(-mean_unmet_nrp)[:12]
    labels = [dataset.gp_ids[i] for i in order]
    nrp_vals = mean_unmet_nrp[order]
    cfa_vals = mean_unmet_cfa[order]
    y = np.arange(len(order))
    h = 0.36

    ax_bar.barh(y - h / 2, nrp_vals, height=h, color=PALETTE["muted"], label="NRP", zorder=2)
    ax_bar.barh(y + h / 2, cfa_vals, height=h, color=PALETTE["blue"], label="CFA", zorder=2)
    for idx, (nv, cv) in enumerate(zip(nrp_vals, cfa_vals)):
        red = nv - cv
        pct = 100.0 * red / nv if nv > 0 else 0.0
        if abs(red) < 0.05:
            txt = "0.0"
            col = PALETTE["slate"]
        elif red > 0:
            txt = f"−{red:.1f} (−{pct:.0f}%)"
            col = PALETTE["blue"]
        else:
            txt = f"+{-red:.1f}"
            col = PALETTE["vermillion"]
        ax_bar.text(
            max(nv, cv) + float(nrp_vals.max()) * 0.025,
            y[idx],
            txt,
            va="center",
            fontsize=8.3,
            fontweight="bold" if abs(red) >= 0.5 else "normal",
            color=col,
        )

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, float(nrp_vals.max()) * 1.42)
    ax_bar.set_xlabel("日均未满足需求（辆/班次）")
    ax_bar.set_title("重点缺车聚集点对比", loc="left", pad=8)
    ax_bar.grid(True, axis="x", alpha=0.5)
    ax_bar.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )
    _add_panel_tag(ax_bar, "C", x=-0.10, y=1.02)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    top_sources = [
        (dataset.gp_ids[i], round(float(mean_load_net[i]), 2))
        for i in np.argsort(-mean_load_net)[:5]
    ]
    top_sinks = [
        (dataset.gp_ids[i], round(float(mean_load_net[i]), 2))
        for i in np.argsort(mean_load_net)[:5]
    ]
    top_relief = [
        {
            "gp_id": dataset.gp_ids[i],
            "nrp_unmet": round(float(mean_unmet_nrp[i]), 2),
            "cfa_unmet": round(float(mean_unmet_cfa[i]), 2),
            "reduction": round(float(mean_unmet_nrp[i] - mean_unmet_cfa[i]), 2),
        }
        for i in order[:6]
    ]
    return {
        "top_sources_daily_net_load": top_sources,
        "top_sinks_daily_net_unload": top_sinks,
        "top_loaded_routes_57d": [(f"{u}->{v}", int(c)) for (u, v), c in top_loaded[:8]],
        "top_empty_routes_57d": [(f"{u}->{v}", int(c)) for (u, v), c in top_empty[:6]],
        "top_shortage_relief": top_relief,
    }


def _plot_fig4_inventory(
    dataset: Dataset,
    date_str: str,
    nrp_trace: dict,
    cfa_trace: dict,
    config: SimulationConfig,
    out_path: Path,
) -> dict:
    """Figure 4: Bin-by-bin GP inventory evolution (2 sources + 2 shortage GPs) & fleet split."""
    ops = config.operations
    tau_u = ops.tau_u
    t_bins = np.arange(nrp_trace["gp_inv_hist"].shape[0]) * tau_u

    # Pick top 2 source GPs (most loaded on this day) and top 2 relieved shortage GPs
    day_load = np.zeros(dataset.n_gp, dtype=np.int64)
    for s in cfa_trace["trajectory"]:
        if not s.is_wait and s.from_loc != "DEPOT":
            day_load[dataset.gp_to_idx[s.from_loc]] += s.x_l
    relief_day = nrp_trace["gp_unmet_bin"].sum(axis=0) - cfa_trace["gp_unmet_bin"].sum(axis=0)

    src_idxs = [int(i) for i in np.argsort(-day_load)[:2]]
    sink_idxs = [int(i) for i in np.argsort(-relief_day) if int(i) not in src_idxs][:2]
    chosen = [
        (src_idxs[0], "供给点"),
        (src_idxs[1], "供给点"),
        (sink_idxs[0], "缺车点" if relief_day[sink_idxs[0]] > 0 else "未覆盖缺车点"),
        (sink_idxs[1], "缺车点" if relief_day[sink_idxs[1]] > 0 else "未覆盖缺车点"),
    ]

    fig = plt.figure(figsize=(15.0, 10.4), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.92])
    axes_gp = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    ax_sys = fig.add_subplot(gs[2, :])

    xticks = list(range(0, 241, 30))
    xlabels = [f"{6 + (30 + m) // 60:02d}:{(30 + m) % 60:02d}" for m in xticks]
    panel_tags = ["A", "B", "C", "D"]
    legend_locs = ["upper left", "upper left", "lower left", "lower left"]

    for ax, tag, leg_loc, (g_idx, role) in zip(axes_gp, panel_tags, legend_locs, chosen):
        gp_id = dataset.gp_ids[g_idx]
        nrp_inv = nrp_trace["gp_inv_hist"][:, g_idx]
        cfa_inv = cfa_trace["gp_inv_hist"][:, g_idx]
        nrp_u = int(nrp_trace["gp_unmet_bin"][:, g_idx].sum())
        cfa_u = int(cfa_trace["gp_unmet_bin"][:, g_idx].sum())

        ax.plot(
            t_bins,
            nrp_inv,
            color=PALETTE["slate"],
            linestyle="--",
            linewidth=1.6,
            label=f"NRP（缺车 {nrp_u}）",
            zorder=3,
        )
        ax.plot(
            t_bins,
            cfa_inv,
            color=PALETTE["blue"],
            linewidth=2.0,
            label=f"CFA（缺车 {cfa_u}）",
            zorder=4,
        )

        # Merge contiguous NRP unmet bins into single clean shaded spans (zero vertical seam artifacts)
        unmet_mask = nrp_trace["gp_unmet_bin"][:, g_idx] > 0
        shaded_added = False
        m_idx = 0
        while m_idx < len(unmet_mask):
            if unmet_mask[m_idx]:
                start_m = m_idx
                while m_idx < len(unmet_mask) and unmet_mask[m_idx]:
                    m_idx += 1
                ax.axvspan(
                    start_m * tau_u,
                    m_idx * tau_u,
                    facecolor="#FECACA",
                    alpha=0.38,
                    edgecolor="none",
                    zorder=0,
                    label="NRP 缺车时段" if not shaded_added else None,
                )
                shaded_added = True
            else:
                m_idx += 1

        # Mark CFA loading/unloading interventions at this GP (include in legend once)
        load_line_added = False
        unload_line_added = False
        for s in cfa_trace["trajectory"]:
            if not s.is_wait and s.from_loc == gp_id and s.x_l != 0:
                if s.x_l > 0:
                    ax.axvline(
                        s.t_start,
                        color=PALETTE["green"],
                        linestyle=":",
                        linewidth=1.15,
                        alpha=0.85,
                        zorder=2,
                        label="装车时刻" if not load_line_added else None,
                    )
                    load_line_added = True
                else:
                    ax.axvline(
                        s.t_start,
                        color=PALETTE["vermillion"],
                        linestyle=":",
                        linewidth=1.15,
                        alpha=0.85,
                        zorder=2,
                        label="卸车时刻" if not unload_line_added else None,
                    )
                    unload_line_added = True

        y_max = max(float(nrp_inv.max()), float(cfa_inv.max()), 1.0)
        ax.set_ylim(-y_max * 0.04, y_max * 1.12)
        ax.set_title(f"{gp_id}（{role}）", loc="left", fontsize=10.8, pad=6)
        ax.set_xlim(0, 240)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=8.8)
        ax.set_ylabel("库存（辆）")
        ax.grid(True, alpha=0.45)
        ax.legend(loc=leg_loc, fontsize=8.4, framealpha=0.92, edgecolor="#CBD5E1")
        _add_panel_tag(ax, tag, x=-0.075, y=1.03)

    # Panel E: Total system bike split (GP / Path / Vehicle) under CFA vs NRP GP total
    cfa_gp_tot = cfa_trace["gp_inv_hist"].sum(axis=1)
    cfa_path_tot = cfa_trace["path_total_hist"]
    cfa_veh_tot = cfa_trace["veh_load_hist"]
    nrp_gp_tot = nrp_trace["gp_inv_hist"].sum(axis=1)

    ax_sys.stackplot(
        t_bins,
        cfa_gp_tot,
        cfa_path_tot,
        cfa_veh_tot,
        labels=["聚集点（CFA）", "道路散落（CFA）", "调度车（CFA）"],
        colors=[PALETTE["sky"], PALETTE["orange"], PALETTE["ink"]],
        alpha=0.72,
    )
    ax_sys.plot(
        t_bins,
        nrp_gp_tot,
        color=PALETTE["ink"],
        linestyle="--",
        linewidth=1.8,
        label="聚集点（NRP）",
    )
    ax_sys.set_xlim(0, 240)
    ax_sys.set_ylim(0, float((cfa_gp_tot + cfa_path_tot + cfa_veh_tot).max()) * 1.12)
    ax_sys.set_xticks(xticks)
    ax_sys.set_xticklabels(xlabels)
    ax_sys.set_xlabel("时刻")
    ax_sys.set_ylabel("单车总数（辆）")
    ax_sys.set_title("全网车辆库存构成", loc="left", pad=8)
    ax_sys.grid(True, axis="y", alpha=0.45)
    ax_sys.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    _add_panel_tag(ax_sys, "E", x=-0.036, y=1.03)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return {
        "chosen_gps": [
            {"gp_id": dataset.gp_ids[g], "role": r, "net_load": int(day_load[g])}
            for g, r in chosen
        ],
        "final_cfa_gp_bikes": int(cfa_gp_tot[-1]),
        "final_nrp_gp_bikes": int(nrp_gp_tot[-1]),
        "final_cfa_path_bikes": int(cfa_path_tot[-1]),
    }


def _plot_fig5_phase_diagram(
    grid_df: pd.DataFrame,
    lam_df: pd.DataFrame,
    tau_n: float,
    lam_base: float,
    out_path: Path,
) -> dict:
    """Figure 5: Eq. (10) (mu, eta) phase diagram, mu slice, and dedicated lambda panel."""
    piv = grid_df.pivot(index="eta", columns="mu", values="mean_lift").sort_index(ascending=False)
    mus = list(piv.columns)
    etas = list(piv.index)
    Z = piv.to_numpy()

    fig = plt.figure(figsize=(15.6, 8.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.0], height_ratios=[1.35, 1.0])
    ax_hm = fig.add_subplot(gs[:, 0])
    ax_slice = fig.add_subplot(gs[0, 1])
    ax_lam = fig.add_subplot(gs[1, 1])

    # Colorblind-safe diverging BrBG centered strictly at 0 via TwoSlopeNorm
    z_min = min(float(Z.min()), -25.0)
    z_max = max(float(Z.max()), 1.0)
    norm = mcolors.TwoSlopeNorm(vmin=z_min * 1.15, vcenter=0.0, vmax=z_max)
    im = ax_hm.imshow(
        Z,
        cmap="BrBG",
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        extent=[
            min(mus) - 0.05,
            max(mus) + 0.05,
            min(etas) - 0.05,
            max(etas) + 0.05,
        ],
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.025)
    cbar.set_label("相对 NRP 平均提升（辆/班次）")

    # Annotate all cell values cleanly
    for e_val in etas:
        for m_val in mus:
            val = float(piv.loc[e_val, m_val])
            is_dark = val <= z_min * 0.65 or val >= z_max * 0.68
            ax_hm.text(
                m_val,
                e_val,
                f"{val:+.0f}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold" if (np.isclose(m_val, 0.2) and np.isclose(e_val, 0.5)) else "normal",
                color="white" if is_dark else PALETTE["ink"],
                zorder=4,
            )

    # Theoretical phase boundaries
    mu_line = np.linspace(min(mus) - 0.05, max(mus) + 0.05, 100)
    eta_lower = mu_line + lam_base * tau_n
    eta_upper = np.full_like(mu_line, 1.0 - lam_base * tau_n)
    ax_hm.plot(
        mu_line,
        eta_lower,
        color=PALETTE["ink"],
        linestyle="--",
        linewidth=1.9,
        label=r"$\eta = \mu + \lambda\tau^N$",
        zorder=5,
    )
    ax_hm.plot(
        mu_line,
        eta_upper,
        color=PALETTE["blue"],
        linestyle="-.",
        linewidth=1.8,
        label=r"$\eta = 1 - \lambda\tau^N$",
        zorder=5,
    )

    ax_hm.add_patch(
        Rectangle(
            (0.15, 0.45),
            0.10,
            0.10,
            fill=False,
            edgecolor=PALETTE["ink"],
            linewidth=2.5,
            label="基准参数",
            zorder=6,
        )
    )
    ax_hm.add_patch(
        Rectangle(
            (0.45, 0.45),
            0.10,
            0.10,
            fill=False,
            edgecolor=PALETTE["vermillion"],
            linewidth=2.5,
            linestyle="-",
            label="退化点",
            zorder=6,
        )
    )

    ax_hm.set_xlim(min(mus) - 0.05, max(mus) + 0.05)
    ax_hm.set_ylim(min(etas) - 0.05, max(etas) + 0.05)
    ax_hm.set_xticks(mus)
    ax_hm.set_yticks(etas)
    ytick_labels = [
        "1.0\n(不装车)" if np.isclose(e, 1.0) else ("0.0\n(不出车)" if np.isclose(e, 0.0) else f"{e:.1f}")
        for e in etas
    ]
    ax_hm.set_yticklabels(ytick_labels)
    ax_hm.spines["top"].set_visible(True)
    ax_hm.spines["right"].set_visible(True)
    ax_hm.set_xlabel(r"车载留存权重 $\mu$")
    ax_hm.set_ylabel(r"补给价值权重 $\eta$")
    ax_hm.set_title(r"$\mu$–$\eta$ 结构验证相图（5 日泊松单次）", loc="left", pad=30)
    ax_hm.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.3,
        handlelength=1.8,
        columnspacing=1.0,
    )
    _add_panel_tag(ax_hm, "A", x=-0.08, y=1.06)

    # Panel B (top-right): Slice at eta = 0.5
    sl = grid_df[np.isclose(grid_df["eta"], 0.5)].sort_values("mu")
    ax_slice.plot(
        sl["mu"],
        sl["mean_lift"],
        color=PALETTE["blue"],
        marker="o",
        linewidth=2.2,
        label="需求满足提升",
        zorder=4,
    )
    thresh_mu = 0.5 - lam_base * tau_n
    ax_slice.axvline(thresh_mu, color=PALETTE["ink"], linestyle="--", linewidth=1.3, zorder=2)
    ax_slice.axhline(0.0, color=PALETTE["slate"], linewidth=0.9, zorder=1)
    ax_slice.annotate(
        r"$\mu = \eta - \lambda\tau^N$",
        xy=(thresh_mu, 95.0),
        xytext=(0.34, 108.0),
        ha="center",
        va="center",
        fontsize=8.6,
        color=PALETTE["ink"],
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["ink"], "lw": 1.0},
        zorder=6,
    )

    ax_ops = ax_slice.twinx()
    ax_ops.spines["top"].set_visible(False)
    ax_ops.spines["right"].set_visible(True)
    ax_ops.spines["right"].set_color(PALETTE["slate"])
    ax_ops.plot(
        sl["mu"],
        sl["mean_load"],
        color=PALETTE["green"],
        linestyle="--",
        marker="^",
        linewidth=1.5,
        label="日均装车量",
        zorder=3,
    )
    ax_ops.plot(
        sl["mu"],
        sl["mean_unload"],
        color=PALETTE["vermillion"],
        linestyle="--",
        marker="v",
        linewidth=1.5,
        label="日均卸车量",
        zorder=3,
    )
    ax_ops.plot(
        sl["mu"],
        sl["mean_enroute"],
        color=PALETTE["orange"],
        linestyle=":",
        marker="s",
        linewidth=1.5,
        label="日均沿途收车",
        zorder=3,
    )

    ax_slice.set_ylim(-28, 128)
    ax_ops.set_ylim(0, 128)
    ax_slice.set_xlabel(r"车载留存权重 $\mu$")
    ax_slice.set_ylabel("相对 NRP 提升（辆/班次）", color=PALETTE["blue"])
    ax_ops.set_ylabel("日均操作量（辆/班次）", color=PALETTE["slate"])
    ax_slice.set_title(r"$\mu$ 敏感性分析（$\eta = 0.5$）", loc="left", pad=30)
    ax_slice.grid(True, alpha=0.5)
    h1, l1 = ax_slice.get_legend_handles_labels()
    h2, l2 = ax_ops.get_legend_handles_labels()
    ax_slice.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.2,
        handlelength=1.8,
        columnspacing=0.9,
    )
    _add_panel_tag(ax_slice, "B", x=-0.10, y=1.10)

    # Panel C (bottom-right): Lambda mechanism check (evenly spaced ticks, no tuning claim)
    lam_sorted = lam_df.sort_values("lam").reset_index(drop=True)
    lam_pos = np.arange(len(lam_sorted))
    ax_lam.plot(
        lam_pos,
        lam_sorted["mean_lift"],
        color=PALETTE["blue"],
        marker="o",
        markersize=5.2,
        linewidth=2.0,
        zorder=4,
    )
    for pos_i, val_i in zip(lam_pos, lam_sorted["mean_lift"]):
        ax_lam.text(
            pos_i,
            float(val_i) + 4.5,
            f"{val_i:+.0f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#334155",
        )
    ax_lam.set_xticks(lam_pos)
    ax_lam.set_xticklabels([f"{v:g}" for v in lam_sorted["lam"]])
    ax_lam.set_xlim(-0.4, len(lam_sorted) - 0.6)
    ax_lam.set_ylim(0, float(lam_sorted["mean_lift"].max()) * 1.24)
    ax_lam.set_xlabel(r"时间成本权重 $\lambda$（辆/min，等距展示）")
    ax_lam.set_ylabel("相对 NRP 提升（辆/班次）")
    ax_lam.set_title(r"$\lambda$ 趋势检验（5 日泊松单次）", loc="left", pad=8)
    ax_lam.grid(True, axis="y", alpha=0.5)
    _add_panel_tag(ax_lam, "C", x=-0.10, y=1.04)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    best_row = grid_df.loc[grid_df["mean_lift"].idxmax()]
    return {
        "best_grid_point": {
            "mu": float(best_row["mu"]),
            "eta": float(best_row["eta"]),
            "mean_lift": round(float(best_row["mean_lift"]), 2),
        },
        "degenerate_05_05_lift": round(
            float(
                grid_df[(np.isclose(grid_df["mu"], 0.5)) & (np.isclose(grid_df["eta"], 0.5))][
                    "mean_lift"
                ].iloc[0]
            ),
            2,
        ),
        "default_02_05_lift": round(
            float(
                grid_df[(np.isclose(grid_df["mu"], 0.2)) & (np.isclose(grid_df["eta"], 0.5))][
                    "mean_lift"
                ].iloc[0]
            ),
            2,
        ),
        "lambda_sensitivity": [
            {"lam": float(r["lam"]), "mean_lift": round(float(r["mean_lift"]), 2)}
            for _, r in lam_df.sort_values("lam").iterrows()
        ],
    }


def main() -> None:
    t0 = time.perf_counter()
    _configure_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config(CONFIG_PATH)
    ds = load_dataset(cfg.paths)
    gp_coords = _load_gp_coordinates(cfg.paths.hw8_zip)

    # 1. Parallel 57-day run: historical_replay (rep=0) + poisson_mc (reps=0,1,2)
    date_tasks = [(i, "historical_replay", 0) for i in range(ds.n_dates)]
    date_tasks += [(i, "poisson_mc", r) for i in range(ds.n_dates) for r in range(3)]

    # 2. Phase diagram tasks: 5 evenly spaced normal workdays across the 57-day horizon
    sample_dates = ["2026-03-10", "2026-03-25", "2026-04-14", "2026-04-27", "2026-05-12"]
    sample_idxs = [ds.date_to_idx[d] for d in sample_dates]
    mus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    etas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    grid_tasks = [(m, e, cfg.cfa.lam, sample_idxs) for m in mus for e in etas]
    lams = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
    lam_tasks = [(0.2, 0.5, lv, sample_idxs) for lv in lams]

    cache_path = OUT_DIR / "diagnostics_cache.pkl"
    fingerprint = _compute_cache_fingerprint()
    loaded_cache = None
    if cache_path.exists():
        candidate = pickle.loads(cache_path.read_bytes())
        if isinstance(candidate, dict) and candidate.get("fingerprint") == fingerprint:
            loaded_cache = candidate

    if loaded_cache is not None:
        print(f"Loading validated cache from {cache_path}...")
        date_results = loaded_cache["date_results"]
        grid_results = loaded_cache["grid_results"]
        lam_results = loaded_cache["lam_results"]
    else:
        print(f"Running {len(date_tasks)} 57-day tasks + {len(grid_tasks) + len(lam_tasks)} sweep tasks...")
        with ProcessPoolExecutor(
            max_workers=6, initializer=_init_worker, initargs=(str(CONFIG_PATH),)
        ) as pool:
            date_results = list(pool.map(_eval_date_worker, date_tasks))
            grid_results = list(pool.map(_eval_theta_worker, grid_tasks))
            lam_results = list(pool.map(_eval_theta_worker, lam_tasks))
        cache_path.write_bytes(
            pickle.dumps(
                {
                    "fingerprint": fingerprint,
                    "date_results": date_results,
                    "grid_results": grid_results,
                    "lam_results": lam_results,
                }
            )
        )
        print(f"Simulation finished and cached in {time.perf_counter() - t0:.1f}s")

    hist_rows: list[dict] = []
    mc_rows: list[dict] = []
    unmet_nrp_sum = np.zeros(ds.n_gp, dtype=np.float64)
    unmet_cfa_sum = np.zeros(ds.n_gp, dtype=np.float64)
    dem_sum = np.zeros(ds.n_gp, dtype=np.float64)
    load_net_sum = np.zeros(ds.n_gp, dtype=np.float64)
    loaded_route_totals: dict[tuple[str, str], int] = {}
    empty_route_totals: dict[tuple[str, str], int] = {}
    loaded_travel_sum = 0.0
    empty_travel_sum = 0.0

    for res in date_results:
        row = {
            "date": res["date"],
            "rep": res["rep"],
            "total_demand": res["nrp"]["total_gp_demand"],
            "nrp_sat": res["nrp"]["satisfied_gp_demand"],
            "cfa_sat": res["cfa"]["satisfied_gp_demand"],
            "nrp_rate": res["nrp"]["service_rate"],
            "cfa_rate": res["cfa"]["service_rate"],
            "lift": res["cfa"]["satisfied_gp_demand"] - res["nrp"]["satisfied_gp_demand"],
            "loaded": res["cfa"]["total_loaded_gp"],
            "unloaded": res["cfa"]["total_unloaded_gp"],
            "enroute": res["cfa"]["total_collected_enroute"],
            "residual": max(
                abs(res["nrp"]["conservation_residual"]), abs(res["cfa"]["conservation_residual"])
            ),
        }
        if res["env_mode"] == "historical_replay":
            hist_rows.append(row)
            unmet_nrp_sum += np.array(res["gp_unmet_nrp"], dtype=np.float64)
            unmet_cfa_sum += np.array(res["gp_unmet_cfa"], dtype=np.float64)
            dem_sum += np.array(res["gp_dem"], dtype=np.float64)
            load_net_sum += np.array(res["gp_load_net"], dtype=np.float64)
            loaded_travel_sum += float(res["loaded_travel_min"])
            empty_travel_sum += float(res["empty_travel_min"])
            for k, v in res["loaded_route_counts"].items():
                loaded_route_totals[k] = loaded_route_totals.get(k, 0) + v
            for k, v in res["empty_route_counts"].items():
                empty_route_totals[k] = empty_route_totals.get(k, 0) + v
        else:
            mc_rows.append(row)

    df_hist = pd.DataFrame(hist_rows).sort_values("date").reset_index(drop=True)
    df_mc = pd.DataFrame(mc_rows)
    assert int(df_hist["residual"].max()) == 0 and int(df_mc["residual"].max()) == 0
    total_episodes = len(df_hist) + len(df_mc)

    # Pick a clean representative workday from Fold 3 validation (2026-05-12) for Fig 2 & Fig 4
    rep_date = "2026-05-12"
    rep_idx = ds.date_to_idx[rep_date]
    cfg_hist = replace(cfg, environment=replace(cfg.environment, mode="historical_replay"))
    rep_real = generate_realization(ds, rep_idx, 0, cfg_hist)
    nrp_trace = _trace_episode_bins(
        ds, rep_idx, rep_real, NoRepositioningPolicy(cfg_hist.operations), cfg_hist
    )
    cfa_trace = _trace_episode_bins(
        ds,
        rep_idx,
        rep_real,
        RollingCFAPolicy(ds, cfg_hist.operations, cfg_hist.depot, cfg_hist.cfa),
        cfg_hist,
    )

    fig3_summary = _plot_fig3_spatial(
        ds,
        gp_coords,
        unmet_nrp_sum / ds.n_dates,
        unmet_cfa_sum / ds.n_dates,
        dem_sum / ds.n_dates,
        load_net_sum / ds.n_dates,
        loaded_route_totals,
        empty_route_totals,
        FIG_DIR / "03_gp_spatial_map_and_relief.png",
    )
    fig3_summary["daily_travel_split_57d_min"] = {
        "loaded_travel_mean": round(loaded_travel_sum / ds.n_dates, 2),
        "empty_travel_mean": round(empty_travel_sum / ds.n_dates, 2),
        "empty_share_pct": round(
            100.0 * empty_travel_sum / max(loaded_travel_sum + empty_travel_sum, 1e-9), 1
        ),
    }

    summary = {
        "fig1": _plot_fig1_57day(df_hist, df_mc, total_episodes, FIG_DIR / "01_57day_cfa_vs_nrp.png"),
        "fig2": _plot_fig2_trajectory(
            rep_date, nrp_trace, cfa_trace, cfg_hist, FIG_DIR / "02_single_day_trajectory_and_time_budget.png"
        ),
        "fig3": fig3_summary,
        "fig4": _plot_fig4_inventory(
            ds, rep_date, nrp_trace, cfa_trace, cfg_hist, FIG_DIR / "04_key_gp_inventory_evolution.png"
        ),
        "fig5": _plot_fig5_phase_diagram(
            pd.DataFrame(grid_results),
            pd.DataFrame(lam_results),
            cfg.operations.tau_n,
            cfg.cfa.lam,
            FIG_DIR / "05_eq10_mu_eta_phase_diagram.png",
        ),
    }

    summary_path = OUT_DIR / "diagnostics_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"All 5 figures & summary saved to {OUT_DIR} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
