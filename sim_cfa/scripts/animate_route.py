"""Render a representative-day rolling CFA route animation (MP4 video + interactive HTML5 player).

Uses real Zhongguancun road polylines from 06_Path道路顶点有序表.csv so the dispatch truck glides
smoothly along actual streets between GPs while displaying live GP inventory, 5-state operational
regimes, statistical state indicators (fill ratio, TTS, imbalance, shortage U), vehicle load,
cumulative CFA vs NRP lift, and step-by-step decision telemetry.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sim_cfa.config import SimulationConfig, load_config  # noqa: E402
from sim_cfa.data import DEPOT_IDX, Dataset, decode_zip_name, load_dataset  # noqa: E402
from sim_cfa.diagnostics import (  # noqa: E402
    REGIME_CRITICAL,
    REGIME_LABELS_ZH,
    REGIME_STOCKOUT,
    REGIME_SURPLUS,
    REGIME_WATCH_HUB,
    compute_gp_state_panel,
)
from sim_cfa.environment import Environment, generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy  # noqa: E402
from sim_cfa.rates import DailyDemandRates  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

CONFIG_PATH = ROOT_DIR / "configs" / "default.yaml"
OUT_DIR = ROOT_DIR / "outputs"
DEFAULT_DATE = "2026-04-21"

REGIME_HEX = ("#38bdf8", "#22c55e", "#a855f7", "#f97316", "#ef4444")


def _load_geometry(
    hw8_zip: Path, dataset: Dataset
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Return GP (lon, lat) array (N_GP, 2) and per-base-path (coords, cum_dist) polylines."""
    with zipfile.ZipFile(hw8_zip, "r") as zf:
        gp_bytes = None
        vtx_bytes = None
        for info in zf.infolist():
            name = decode_zip_name(info)
            if name.endswith("GP主表_含坐标.csv"):
                gp_bytes = zf.read(info)
            elif name.endswith("06_Path道路顶点有序表.csv"):
                vtx_bytes = zf.read(info)
    if gp_bytes is None or vtx_bytes is None:
        raise FileNotFoundError("Missing GP主表_含坐标.csv or 06_Path道路顶点有序表.csv in HW8 zip")

    gp_df = pd.read_csv(io.BytesIO(gp_bytes)).set_index("gp_id").loc[list(dataset.gp_ids)]
    gp_lonlat = gp_df[["root_lon_gcj02", "root_lat_gcj02"]].to_numpy(dtype=np.float64)

    vtx_df = pd.read_csv(io.BytesIO(vtx_bytes)).sort_values(["arc_id", "vertex_seq"])
    path_polylines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for arc_id, grp in vtx_df.groupby("arc_id", sort=False):
        if arc_id not in dataset.path_to_idx:
            continue
        p_idx = dataset.path_to_idx[arc_id]
        pts = grp[["longitude_gcj02", "latitude_gcj02"]].to_numpy(dtype=np.float64)
        dists = grp["distance_from_start_m"].to_numpy(dtype=np.float64)
        path_polylines[p_idx] = (pts, dists)
    return gp_lonlat, path_polylines


def _lonlat_to_km(lonlat: np.ndarray, lon0: float, lat0: float) -> np.ndarray:
    cos_lat = math.cos(math.radians(lat0))
    x_km = (lonlat[:, 0] - lon0) * 111.320 * cos_lat
    y_km = (lonlat[:, 1] - lat0) * 110.574
    return np.column_stack([x_km, y_km])


def _interp_polyline(pts: np.ndarray, dists: np.ndarray, frac: float) -> tuple[float, float]:
    if len(pts) == 1 or dists[-1] <= 1e-9:
        return float(pts[0, 0]), float(pts[0, 1])
    target_d = min(max(frac, 0.0), 1.0) * dists[-1]
    idx = int(np.searchsorted(dists, target_d, side="right")) - 1
    idx = min(max(idx, 0), len(pts) - 2)
    seg_len = dists[idx + 1] - dists[idx]
    alpha = (target_d - dists[idx]) / seg_len if seg_len > 1e-9 else 0.0
    xy = pts[idx] + alpha * (pts[idx + 1] - pts[idx])
    return float(xy[0]), float(xy[1])


def _round_nullable(arr: np.ndarray, decimals: int) -> list[list[float | None]]:
    return [
        [None if not np.isfinite(v) else round(float(v), decimals) for v in row]
        for row in arr
    ]


def _simulate_detailed_day(
    dataset: Dataset,
    date_str: str,
    config: SimulationConfig,
) -> dict:
    """Run CFA & NRP on one day with first-class bin traces, GP state panel, and motion segments."""
    cfg_h = replace(config, environment=replace(config.environment, mode="historical_replay"))
    cfg_h.validate()
    ops = cfg_h.operations
    if date_str not in dataset.date_to_idx:
        raise ValueError(
            f"Date {date_str!r} not in dataset ({dataset.dates[0]}..{dataset.dates[-1]})"
        )
    d_idx = dataset.date_to_idx[date_str]
    real = generate_realization(dataset, d_idx, 0, cfg_h)
    rates = DailyDemandRates(
        gp_dep_counts=dataset.gp_pred_dep[d_idx],
        gp_arr_counts=dataset.gp_pred_arr[d_idx],
        slot_duration_min=ops.slot_duration_min,
    )

    # NRP via first-class run_episode_detailed (zero monkey-patching)
    nrp_metrics, _, nrp_trace = run_episode_detailed(
        dataset, d_idx, real, NoRepositioningPolicy(ops), cfg_h, record_trajectory=False
    )

    # CFA via first-class Environment(..., record_bins=True) plus smooth motion sub-segments
    cfa_pol = RollingCFAPolicy(dataset, ops, cfg_h.depot, cfg_h.cfa)
    env = Environment(dataset=dataset, realization=real, config=cfg_h, record_bins=True)
    state = env.initial_state()
    segments: list[dict] = []
    steps_log: list[dict] = []
    q_cap = ops.vehicle_capacity

    while state.time_min < ops.shift_duration_min - 1e-12:
        action = cfa_pol.select_action(state, rates)
        t0 = state.time_min
        load0 = q_cap - state.empty_slots
        from_gp = "DEPOT" if state.location == DEPOT_IDX else dataset.gp_ids[state.location]
        to_gp = "DEPOT" if action.x_d == DEPOT_IDX else dataset.gp_ids[action.x_d]

        path_before = env.path_inv.copy()
        next_state, b_hat, travel_min = env.step(state, action)
        load1 = q_cap - next_state.empty_slots

        if action.is_wait:
            segments.append(
                {
                    "epoch": state.epoch,
                    "kind": "wait",
                    "t0": t0,
                    "t1": next_state.time_min,
                    "gp_idx": state.location,
                    "path_idx": -1,
                    "load0": load0,
                    "load1": load0,
                    "label": f"原地待命 @ {from_gp} ({ops.tau_w:.0f}m)",
                }
            )
        elif state.location == DEPOT_IDX:
            segments.append(
                {
                    "epoch": state.epoch,
                    "kind": "dispatch",
                    "t0": t0,
                    "t1": next_state.time_min,
                    "gp_idx": action.x_d,
                    "path_idx": -1,
                    "load0": load0,
                    "load1": load1,
                    "label": f"车场出车 → {to_gp}",
                }
            )
        else:
            cur_t = t0
            cur_load = load0
            if action.x_l != 0:
                dur_l = ops.tau_n * abs(action.x_l)
                kind = "load" if action.x_l > 0 else "unload"
                verb = f"装车 +{action.x_l}" if action.x_l > 0 else f"卸车 {action.x_l}"
                segments.append(
                    {
                        "epoch": state.epoch,
                        "kind": kind,
                        "t0": cur_t,
                        "t1": cur_t + dur_l,
                        "gp_idx": state.location,
                        "path_idx": -1,
                        "load0": cur_load,
                        "load1": cur_load + action.x_l,
                        "label": f"{verb} @ {from_gp}",
                    }
                )
                cur_t += dur_l
                cur_load += action.x_l

            base_paths = dataset.arc_base_paths[state.location][action.x_d]
            rem_b = b_hat
            for a_idx in base_paths:
                seg_t = float(dataset.path_travel_time[a_idx])
                segments.append(
                    {
                        "epoch": state.epoch,
                        "kind": "drive",
                        "t0": cur_t,
                        "t1": cur_t + seg_t,
                        "gp_idx": -1,
                        "path_idx": int(a_idx),
                        "load0": cur_load,
                        "load1": cur_load,
                        "label": f"行驶 {from_gp} → {to_gp} ({dataset.path_ids[a_idx]})",
                    }
                )
                cur_t += seg_t
                if rem_b > 0:
                    take = min(rem_b, max(0, int(path_before[a_idx])))
                    if a_idx == base_paths[-1]:
                        take = rem_b
                    if take > 0:
                        dur_c = ops.tau_a * take
                        segments.append(
                            {
                                "epoch": state.epoch,
                                "kind": "collect",
                                "t0": cur_t,
                                "t1": cur_t + dur_c,
                                "gp_idx": -1,
                                "path_idx": int(a_idx),
                                "load0": cur_load,
                                "load1": cur_load + take,
                                "label": f"沿途收车 +{take} @ {dataset.path_ids[a_idx]}",
                            }
                        )
                        cur_t += dur_c
                        cur_load += take
                        rem_b -= take

        steps_log.append(
            {
                "epoch": state.epoch,
                "t0": round(t0, 2),
                "t1": round(next_state.time_min, 2),
                "from_gp": from_gp,
                "to_gp": to_gp,
                "is_wait": action.is_wait,
                "x_l": int(action.x_l),
                "x_r": int(action.x_r),
                "b_hat": int(b_hat),
                "load0": int(load0),
                "load1": int(load1),
                "travel_min": round(travel_min, 2),
                "cost": None if action.cost is None else round(float(action.cost), 2),
            }
        )
        state = next_state

    assert env.gp_inv_bins is not None
    assert env.gp_unmet_bins is not None
    assert env.gp_sat_bins is not None

    panel, sys_summary = compute_gp_state_panel(
        gp_inv_bins=env.gp_inv_bins,
        gp_unmet_bins=env.gp_unmet_bins,
        gp_capacity=dataset.gp_capacity,
        rates=rates,
        tau_l=cfg_h.cfa.tau_l,
        tau_d=cfg_h.cfa.tau_d,
        delta_t=ops.delta_t,
        tau_u=ops.tau_u,
        vehicle_capacity=ops.vehicle_capacity,
    )

    cfa_res = {
        "gp_inv_bins": env.gp_inv_bins,
        "gp_unmet_bins": env.gp_unmet_bins,
        "gp_sat_bins": env.gp_sat_bins,
        "segments": segments,
        "steps_log": steps_log,
        "total_demand": int(env.total_gp_demand),
        "satisfied": int(env.satisfied_gp_demand),
        "unmet": int(env.unmet_gp_demand),
        "panel": panel,
        "sys_summary": sys_summary,
    }
    nrp_res = {
        "gp_inv_bins": nrp_trace.gp_inv_bins,
        "gp_unmet_bins": nrp_trace.gp_unmet_bins,
        "gp_sat_bins": nrp_trace.gp_sat_bins,
        "total_demand": int(nrp_metrics.total_gp_demand),
        "satisfied": int(nrp_metrics.satisfied_gp_demand),
        "unmet": int(nrp_metrics.unmet_gp_demand),
    }
    return {"date": date_str, "nrp": nrp_res, "cfa": cfa_res, "tau_u": real.tau_u}


def _fmt_clock(t_min: float) -> str:
    total = int(round(390 + t_min))
    return f"{total // 60:02d}:{total % 60:02d}"


def _sample_state_at_time(
    t: float,
    segments: list[dict],
    gp_xy: np.ndarray,
    path_xy_map: dict[int, tuple[np.ndarray, np.ndarray]],
) -> dict:
    seg = segments[-1]
    for s in segments:
        if s["t0"] <= t <= s["t1"] + 1e-9 or t < s["t0"]:
            seg = s
            break

    dur = max(seg["t1"] - seg["t0"], 1e-9)
    frac = min(max((t - seg["t0"]) / dur, 0.0), 1.0)
    kind = seg["kind"]

    if kind == "drive" and seg["path_idx"] in path_xy_map:
        pts, dists = path_xy_map[seg["path_idx"]]
        x, y = _interp_polyline(pts, dists, frac)
        load = float(seg["load0"])
    elif kind == "collect" and seg["path_idx"] in path_xy_map:
        pts, _ = path_xy_map[seg["path_idx"]]
        x, y = float(pts[-1, 0]), float(pts[-1, 1])
        load = seg["load0"] + frac * (seg["load1"] - seg["load0"])
    else:
        g_idx = seg["gp_idx"] if seg["gp_idx"] >= 0 else 0
        x, y = float(gp_xy[g_idx, 0]), float(gp_xy[g_idx, 1])
        load = seg["load0"] + frac * (seg["load1"] - seg["load0"])

    return {
        "x": x,
        "y": y,
        "load": load,
        "kind": kind,
        "epoch": seg["epoch"],
        "path_idx": seg["path_idx"],
        "label": seg["label"],
    }


def _render_mp4(
    dataset: Dataset,
    sim: dict,
    gp_xy: np.ndarray,
    path_xy_map: dict[int, tuple[np.ndarray, np.ndarray]],
    config: SimulationConfig,
    out_mp4: Path,
) -> dict:
    """Render 1600x900 @ 20fps MP4 animation with 5-state GP regime encoding and HUD summary."""
    import cv2  # optional: only needed for video export

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )

    ops = config.operations
    q_cap = ops.vehicle_capacity
    cfa = sim["cfa"]
    nrp = sim["nrp"]
    panel = cfa["panel"]
    sys_sum = cfa["sys_summary"]
    tau_u = sim["tau_u"]
    n_bins = cfa["gp_sat_bins"].shape[0]
    t_bin_axis = np.arange(n_bins + 1) * tau_u

    cum_sat_cfa = np.concatenate([[0], np.cumsum(cfa["gp_sat_bins"].sum(axis=1))])
    cum_sat_nrp = np.concatenate([[0], np.cumsum(nrp["gp_sat_bins"].sum(axis=1))])
    cum_lift = cum_sat_cfa - cum_sat_nrp
    cum_unmet_cfa = np.concatenate([[0], np.cumsum(cfa["gp_unmet_bins"].sum(axis=1))])
    cum_unmet_nrp = np.concatenate([[0], np.cumsum(nrp["gp_unmet_bins"].sum(axis=1))])

    fps = 20
    times = list(np.linspace(0.0, ops.shift_duration_min, 961)) + [ops.shift_duration_min] * 40
    samples = [_sample_state_at_time(t, cfa["segments"], gp_xy, path_xy_map) for t in times]
    trail_x = [s["x"] for s in samples]
    trail_y = [s["y"] for s in samples]

    fig = plt.figure(figsize=(16.0, 9.0), dpi=100, facecolor="#0f172a")
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.55, 1.0],
        height_ratios=[0.78, 1.10, 1.12],
        left=0.04,
        right=0.97,
        top=0.92,
        bottom=0.06,
        wspace=0.14,
        hspace=0.34,
    )
    ax_map = fig.add_subplot(gs[:, 0], facecolor="#0b1220")
    ax_hud = fig.add_subplot(gs[0, 1], facecolor="#111c33")
    ax_kpi = fig.add_subplot(gs[1, 1], facecolor="#111c33")
    ax_log = fig.add_subplot(gs[2, 1], facecolor="#111c33")

    pad = 0.18
    ax_map.set_xlim(gp_xy[:, 0].min() - pad, gp_xy[:, 0].max() + pad)
    ax_map.set_ylim(gp_xy[:, 1].min() - pad, gp_xy[:, 1].max() + pad)
    ax_map.set_aspect("equal", adjustable="box")
    for _, (pts, _) in path_xy_map.items():
        ax_map.plot(pts[:, 0], pts[:, 1], color="#1e293b", linewidth=1.1, zorder=1)
    ax_map.tick_params(colors="#64748b", labelsize=8)
    ax_map.set_xlabel("中关村东西向相对坐标 (km)", color="#94a3b8", fontsize=9)
    ax_map.set_ylabel("中关村南北向相对坐标 (km)", color="#94a3b8", fontsize=9)
    for sp in ax_map.spines.values():
        sp.set_edgecolor("#1e293b")

    key_gps = {"GP01", "GP02", "GP03", "GP04", "GP05", "GP08", "GP09", "GP12", "GP26"}
    lbl_dx = {"GP26": -0.075, "GP05": -0.045, "GP09": 0.055, "GP15": 0.055, "GP28": -0.045}
    lbl_dy = {"GP07": -0.095, "GP05": 0.068}
    for i, gid in enumerate(dataset.gp_ids):
        lbl = gid if gid in key_gps else gid.replace("GP", "")
        dx = lbl_dx.get(gid, 0.0)
        dy = lbl_dy.get(gid, 0.052)
        ax_map.text(
            gp_xy[i, 0] + dx,
            gp_xy[i, 1] + dy,
            lbl,
            color="#e2e8f0" if gid in key_gps else "#64748b",
            fontsize=8.2 if gid in key_gps else 6.8,
            fontweight="bold" if gid in key_gps else "normal",
            ha="right" if dx < 0 else ("left" if dx > 0 else "center"),
            va="bottom",
            zorder=7,
        )

    gp_halo = ax_map.scatter(gp_xy[:, 0], gp_xy[:, 1], s=0, color="#ef4444", alpha=0.35, zorder=3)
    gp_watch = ax_map.scatter(
        gp_xy[:, 0],
        gp_xy[:, 1],
        s=0,
        facecolors="none",
        edgecolors="#a855f7",
        linewidths=2.0,
        linestyles="--",
        zorder=3.5,
    )
    gp_nodes = ax_map.scatter(
        gp_xy[:, 0], gp_xy[:, 1], s=70, color="#38bdf8", edgecolor="#f8fafc", linewidth=0.9, zorder=4
    )
    active_road, = ax_map.plot([], [], color="#38bdf8", linewidth=3.4, alpha=0.88, zorder=5)
    trail_line, = ax_map.plot([], [], color="#f59e0b", linewidth=2.0, alpha=0.65, zorder=6)
    truck_glow = ax_map.scatter([0], [0], s=340, color="#fbbf24", alpha=0.30, zorder=8)
    truck_dot = ax_map.scatter(
        [0], [0], s=140, marker="o", color="#f59e0b", edgecolor="white", linewidth=1.8, zorder=9
    )

    key_indices = [i for i in range(dataset.n_gp) if dataset.gp_ids[i] in key_gps]
    inv_texts = [
        ax_map.text(
            gp_xy[i, 0] + lbl_dx.get(dataset.gp_ids[i], 0.0),
            gp_xy[i, 1] - 0.050,
            "",
            color="#7dd3fc",
            fontsize=7.3,
            ha="right"
            if lbl_dx.get(dataset.gp_ids[i], 0.0) < 0
            else ("left" if lbl_dx.get(dataset.gp_ids[i], 0.0) > 0 else "center"),
            va="top",
            fontweight="bold",
            zorder=7,
        )
        for i in key_indices
    ]

    hub_tag = (
        f", γ={config.cfa.gamma_prepos}, {config.cfa.loading_horizon_mode}"
        if config.cfa.gamma_prepos > 0.0 or config.cfa.loading_horizon_mode != "window"
        else ""
    )
    ax_map.set_title(
        f"中关村真实路网动态调度与五态监测 · {sim['date']}  "
        f"(Q={q_cap}, β={config.cfa.beta}, μ={config.cfa.mu}, η={config.cfa.eta}, λ={config.cfa.lam}{hub_tag})",
        color="#f8fafc",
        fontsize=10.2,
        fontweight="bold",
        pad=8,
    )

    # Compact 5-state legend in lower-right empty corner of map
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#ef4444", markeredgecolor="#f8fafc", markersize=7, label="缺车中 (STOCKOUT)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#f97316", markeredgecolor="#f8fafc", markersize=7, label="濒危预警 (CRITICAL)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#a855f7", markeredgecolor="#f8fafc", markersize=7, label="潜缺核心 (WATCH_HUB)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#22c55e", markeredgecolor="#f8fafc", markersize=7, label="补给源 (SURPLUS)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#38bdf8", markeredgecolor="#f8fafc", markersize=7, label="平稳 (BALANCED)"),
    ]
    leg = ax_map.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        framealpha=0.92,
        fontsize=7.6,
        labelcolor="#e2e8f0",
        title="站点五态实时监测",
        title_fontsize=8.0,
    )
    leg.get_title().set_color("#7dd3fc")

    # HUD panel with live regime counts
    ax_hud.set_xlim(0, 1)
    ax_hud.set_ylim(0, 1)
    ax_hud.axis("off")
    hud_clock = ax_hud.text(0.03, 0.76, "06:30", color="#f8fafc", fontsize=24, fontweight="bold")
    hud_phase = ax_hud.text(
        0.27, 0.81, "", color="#38bdf8", fontsize=11.0, fontweight="bold", va="center"
    )
    hud_load_txt = ax_hud.text(0.03, 0.45, "", color="#cbd5e1", fontsize=10.0)
    hud_bar_bg = plt.Rectangle((0.36, 0.41), 0.60, 0.17, facecolor="#1e293b", edgecolor="#334155")
    hud_bar_fg = plt.Rectangle((0.36, 0.41), 0.0, 0.17, facecolor="#22c55e", edgecolor="none")
    ax_hud.add_patch(hud_bar_bg)
    ax_hud.add_patch(hud_bar_fg)
    hud_kpi_txt = ax_hud.text(0.03, 0.21, "", color="#fbbf24", fontsize=9.8, fontweight="bold")
    hud_reg_txt = ax_hud.text(0.03, 0.03, "", color="#cbd5e1", fontsize=9.0)

    # KPI chart
    ax_kpi.set_xlim(0, ops.shift_duration_min)
    ax_kpi.set_ylim(0, max(int(cum_sat_cfa[-1]), int(cum_sat_nrp[-1]), 100) * 1.12)
    ax_kpi.set_xticks(range(0, int(ops.shift_duration_min) + 1, 30))
    ax_kpi.set_xticklabels(
        [_fmt_clock(m) for m in range(0, int(ops.shift_duration_min) + 1, 30)],
        color="#94a3b8",
        fontsize=8,
    )
    ax_kpi.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax_kpi.grid(True, color="#1e293b", linestyle="--", linewidth=0.7)
    for sp in ax_kpi.spines.values():
        sp.set_edgecolor("#1e293b")
    ax_kpi.plot(t_bin_axis, cum_sat_nrp, color="#64748b", linestyle="--", lw=1.5, label="NRP 累计满足")
    line_sat_cfa, = ax_kpi.plot([], [], color="#38bdf8", lw=2.2, label="CFA 累计满足")
    ax_kpi.plot(
        t_bin_axis, cum_unmet_nrp, color="#ef4444", linestyle=":", lw=1.2, alpha=0.55, label="NRP 累计缺车"
    )
    line_unmet_cfa, = ax_kpi.plot([], [], color="#f97316", lw=1.8, label="CFA 累计缺车")
    ax_kpi.legend(
        loc="upper left",
        fontsize=8.0,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        ncol=2,
    )
    ax_kpi.set_title("实时累计满足需求与缺车对比（CFA vs NRP）", color="#e2e8f0", fontsize=10.2, pad=5)

    ax_log.set_xlim(0, 1)
    ax_log.set_ylim(0, 1)
    ax_log.axis("off")
    ax_log.text(
        0.02, 0.94, "最近决策日志（滚动 CFA 实时执行）", color="#e2e8f0",
        fontsize=10.2, fontweight="bold", va="top",
    )
    log_text = ax_log.text(
        0.02, 0.80, "", color="#cbd5e1", fontsize=8.8, va="top",
        family="Microsoft YaHei", linespacing=1.45,
    )

    fig.suptitle(
        "共享单车动态调度滚动 CFA 仿真回放（真实道路拓扑 · 五态站点监测与实时指标）",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    phase_colors = {
        "drive": "#38bdf8",
        "load": "#22c55e",
        "unload": "#ef4444",
        "collect": "#f59e0b",
        "wait": "#94a3b8",
        "dispatch": "#a855f7",
    }

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (1600, 900))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_mp4}")

    try:
        for f_idx, t in enumerate(times):
            s = samples[f_idx]
            b_idx = min(int(t // tau_u), n_bins)
            inv = cfa["gp_inv_bins"][b_idx]
            reg = panel.regime[b_idx]
            rc = sys_sum.regime_counts[b_idx]

            sizes = 44.0 + 205.0 * np.sqrt(np.clip(inv, 0, 250) / 250.0)
            colors = [REGIME_HEX[int(reg[i])] for i in range(dataset.n_gp)]
            gp_nodes.set_sizes(sizes)
            gp_nodes.set_color(colors)

            halo_sizes = [
                340.0 if reg[i] == REGIME_STOCKOUT else (230.0 if reg[i] == REGIME_CRITICAL else 0.0)
                for i in range(dataset.n_gp)
            ]
            halo_cols = [
                "#ef4444" if reg[i] == REGIME_STOCKOUT else "#f97316"
                for i in range(dataset.n_gp)
            ]
            gp_halo.set_sizes(halo_sizes)
            gp_halo.set_color(halo_cols)
            watch_sizes = [320.0 if reg[i] == REGIME_WATCH_HUB else 0.0 for i in range(dataset.n_gp)]
            gp_watch.set_sizes(watch_sizes)

            for txt, g_i in zip(inv_texts, key_indices):
                txt.set_text(f"{int(inv[g_i])}")
                txt.set_color(
                    "#fca5a5"
                    if reg[g_i] in (REGIME_STOCKOUT, REGIME_CRITICAL)
                    else ("#d8b4fe" if reg[g_i] == REGIME_WATCH_HUB else "#7dd3fc")
                )

            if s["path_idx"] >= 0 and s["path_idx"] in path_xy_map:
                pts, _ = path_xy_map[s["path_idx"]]
                active_road.set_data(pts[:, 0], pts[:, 1])
            else:
                active_road.set_data([], [])

            t_start_trail = max(0, f_idx - 56)
            trail_line.set_data(trail_x[t_start_trail : f_idx + 1], trail_y[t_start_trail : f_idx + 1])

            p_col = phase_colors.get(s["kind"], "#f59e0b")
            truck_dot.set_offsets([[s["x"], s["y"]]])
            truck_dot.set_color(p_col)
            truck_glow.set_offsets([[s["x"], s["y"]]])
            truck_glow.set_color(p_col)

            hud_clock.set_text(_fmt_clock(t))
            hud_phase.set_text(s["label"])
            hud_phase.set_color(p_col)
            hud_load_txt.set_text(f"车载量: {s['load']:4.1f} / {q_cap}")
            hud_bar_fg.set_width(0.60 * min(max(s["load"] / q_cap, 0.0), 1.0))
            hud_bar_fg.set_facecolor(p_col)
            hud_kpi_txt.set_text(
                f"累计满足: CFA {int(cum_sat_cfa[b_idx])} vs NRP {int(cum_sat_nrp[b_idx])}  "
                f"(提升 {int(cum_lift[b_idx]):+d} 辆)"
            )
            hud_reg_txt.set_text(
                f"五态站点: 缺车 {rc[REGIME_STOCKOUT]} | 濒危 {rc[REGIME_CRITICAL]} | "
                f"潜缺核心 {rc[REGIME_WATCH_HUB]} | 补给源 {rc[REGIME_SURPLUS]} | "
                f"窗口总缺口 ΣU={sys_sum.total_window_deficit[b_idx]:.0f} 辆"
            )

            line_sat_cfa.set_data(t_bin_axis[: b_idx + 1], cum_sat_cfa[: b_idx + 1])
            line_unmet_cfa.set_data(t_bin_axis[: b_idx + 1], cum_unmet_cfa[: b_idx + 1])

            recent = [st for st in cfa["steps_log"] if st["t0"] <= t + 1e-6][-7:]
            log_lines = []
            for st in reversed(recent):
                tag = "待命" if st["is_wait"] else f"{st['from_gp']}→{st['to_gp']}"
                act = (
                    "等待5m"
                    if st["is_wait"]
                    else f"xL={st['x_l']:+d}, 收车={st['b_hat']}, 车={st['load0']}→{st['load1']}"
                )
                log_lines.append(f"#{st['epoch']:02d} [{_fmt_clock(st['t0'])}] {tag:<11s} | {act}")
            log_text.set_text("\n".join(log_lines))

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)
    finally:
        writer.release()
        plt.close(fig)

    return {
        "mp4_path": str(out_mp4),
        "frames": len(times),
        "fps": fps,
        "duration_sec": round(len(times) / fps, 1),
        "resolution": "1600x900",
    }


def _build_interactive_html(
    dataset: Dataset,
    sim: dict,
    gp_xy: np.ndarray,
    path_xy_map: dict[int, tuple[np.ndarray, np.ndarray]],
    config: SimulationConfig,
    out_html: Path,
) -> dict:
    """Write a zero-dependency interactive HTML5 route player with live GP state indicators."""
    cfa = sim["cfa"]
    nrp = sim["nrp"]
    panel = cfa["panel"]
    sys_sum = cfa["sys_summary"]
    tau_u = sim["tau_u"]

    paths_json = {}
    for p_idx, (pts, dists) in path_xy_map.items():
        paths_json[str(p_idx)] = {
            "id": dataset.path_ids[p_idx],
            "pts": np.round(pts, 4).tolist(),
            "d": np.round(dists, 1).tolist(),
        }

    cum_unmet_gp_cfa = np.vstack(
        [np.zeros((1, dataset.n_gp), dtype=np.int64), np.cumsum(cfa["gp_unmet_bins"], axis=0)]
    )
    cum_unmet_gp_nrp = np.vstack(
        [np.zeros((1, dataset.n_gp), dtype=np.int64), np.cumsum(nrp["gp_unmet_bins"], axis=0)]
    )

    payload = {
        "date": sim["date"],
        "q_cap": config.operations.vehicle_capacity,
        "shift_min": config.operations.shift_duration_min,
        "tau_u": tau_u,
        "regime_labels_zh": list(REGIME_LABELS_ZH),
        "params": {
            "beta": config.cfa.beta,
            "mu": config.cfa.mu,
            "eta": config.cfa.eta,
            "lam": config.cfa.lam,
            "tau_l": config.cfa.tau_l,
            "tau_d": config.cfa.tau_d,
            "phi": config.cfa.phi,
        },
        "gps": [
            {
                "id": dataset.gp_ids[i],
                "x": round(float(gp_xy[i, 0]), 4),
                "y": round(float(gp_xy[i, 1]), 4),
                "cap": int(dataset.gp_capacity[i]),
                "init": int(dataset.gp_initial[i]),
            }
            for i in range(dataset.n_gp)
        ],
        "paths": paths_json,
        "segments": cfa["segments"],
        "steps_log": cfa["steps_log"],
        "gp_inv_bins": cfa["gp_inv_bins"].tolist(),
        "gp_unmet_bins": cfa["gp_unmet_bins"].tolist(),
        "cum_unmet_gp_cfa": cum_unmet_gp_cfa.tolist(),
        "cum_unmet_gp_nrp": cum_unmet_gp_nrp.tolist(),
        "cum_sat_cfa": np.concatenate([[0], np.cumsum(cfa["gp_sat_bins"].sum(axis=1))]).tolist(),
        "cum_sat_nrp": np.concatenate([[0], np.cumsum(nrp["gp_sat_bins"].sum(axis=1))]).tolist(),
        "cum_unmet_cfa": np.concatenate([[0], np.cumsum(cfa["gp_unmet_bins"].sum(axis=1))]).tolist(),
        "cum_unmet_nrp": np.concatenate([[0], np.cumsum(nrp["gp_unmet_bins"].sum(axis=1))]).tolist(),
        "gp_state": {
            "fill_ratio": np.round(panel.fill_ratio, 3).tolist(),
            "imbalance_q": np.round(panel.imbalance_q, 2).tolist(),
            "shift_balance_q": np.round(panel.shift_balance_q, 2).tolist(),
            "shortage_u": np.round(panel.shortage_u, 1).tolist(),
            "shortage_risk": np.round(panel.shortage_risk, 3).tolist(),
            "tts_min": _round_nullable(panel.tts_min, 1),
            "net_drain_30m": np.round(panel.net_drain_30m, 1).tolist(),
            "regime": panel.regime.astype(int).tolist(),
        },
        "sys_state": {
            "regime_counts": sys_sum.regime_counts.astype(int).tolist(),
            "total_deficit": np.round(sys_sum.total_window_deficit, 1).tolist(),
            "total_surplus": np.round(sys_sum.total_harvestable_surplus, 1).tolist(),
        },
        "totals": {
            "demand": cfa["total_demand"],
            "cfa_sat": cfa["satisfied"],
            "nrp_sat": nrp["satisfied"],
            "lift": cfa["satisfied"] - nrp["satisfied"],
        },
    }

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>滚动 CFA 动态调度与 GP 实时状态播放器 · {sim['date']}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    background: #0b1220; color: #e2e8f0; height: 100vh; display: flex; flex-direction: column;
  }}
  header {{
    padding: 9px 18px; background: #0f172a; border-bottom: 1px solid #1e293b;
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
  }}
  header h1 {{ font-size: 15.5px; color: #f8fafc; }}
  .badge {{
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: #1e293b; color: #7dd3fc; border: 1px solid #334155;
  }}
  main {{ flex: 1; display: grid; grid-template-columns: 1.52fr 1fr; gap: 10px; padding: 10px; min-height: 0; }}
  .card {{
    background: #111c33; border: 1px solid #1e293b; border-radius: 10px;
    padding: 10px; display: flex; flex-direction: column; min-height: 0;
  }}
  .map-wrap {{ position: relative; flex: 1; min-height: 0; }}
  #mapCanvas {{ width: 100%; height: 100%; border-radius: 8px; background: #09101d; cursor: pointer; }}
  .inspector {{
    position: absolute; top: 10px; right: 10px; width: 252px;
    background: rgba(15, 23, 42, 0.94); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 9px 11px; font-size: 11.5px; line-height: 1.55;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }}
  .inspector .ih {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
  .inspector .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3px 8px; }}
  .pill {{ display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700; color: #fff; }}
  .right {{ display: flex; flex-direction: column; gap: 8px; min-height: 0; }}
  .hud-row {{ display: flex; justify-content: space-between; align-items: center; }}
  .clock {{ font-size: 28px; font-weight: 700; color: #f8fafc; letter-spacing: 1px; }}
  .phase {{ font-size: 13px; font-weight: 600; color: #38bdf8; }}
  .bar-wrap {{ height: 13px; background: #1e293b; border-radius: 7px; overflow: hidden; margin-top: 5px; }}
  .bar-fill {{ height: 100%; width: 0%; background: #22c55e; transition: width 0.05s linear; }}
  .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 7px; }}
  .kpi {{ background: #0f172a; border-radius: 7px; padding: 6px; text-align: center; }}
  .kpi .v {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  .kpi .l {{ font-size: 10.5px; color: #94a3b8; }}
  .reg-bar {{
    display: flex; justify-content: space-between; gap: 5px; margin-top: 6px;
    background: #0f172a; border-radius: 7px; padding: 5px 8px; font-size: 11px;
  }}
  #kpiCanvas {{ width: 100%; height: 118px; background: #0f172a; border-radius: 8px; }}
  .strip-table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 4px; }}
  .strip-table th, .strip-table td {{ padding: 2.5px 5px; border-bottom: 1px solid #1e293b; text-align: right; }}
  .strip-table th:first-child, .strip-table td:first-child {{ text-align: left; }}
  .strip-table tr:hover td {{ background: #1e293b; cursor: pointer; }}
  .strip-table tr.pin td {{ background: #1e3a5f; font-weight: 600; }}
  .log-list {{
    flex: 1; overflow-y: auto; font-size: 11.5px; line-height: 1.48;
    background: #0f172a; border-radius: 8px; padding: 6px; margin-top: 4px;
  }}
  .log-item {{ padding: 2px 6px; border-radius: 4px; cursor: pointer; }}
  .log-item.active {{ background: #1d4ed8; color: #ffffff; font-weight: 600; }}
  footer {{
    padding: 9px 18px; background: #0f172a; border-top: 1px solid #1e293b;
    display: flex; align-items: center; gap: 12px;
  }}
  button {{
    background: #0284c7; color: white; border: none; padding: 6px 14px;
    border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px;
  }}
  button:hover {{ background: #0369a1; }}
  button.sec {{ background: #334155; }}
  input[type=range] {{ flex: 1; accent-color: #38bdf8; cursor: pointer; }}
  select {{
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    padding: 5px 8px; border-radius: 6px; font-size: 12px;
  }}
  .legend {{ display: flex; gap: 10px; font-size: 11px; color: #94a3b8; margin-top: 6px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
</style>
</head>
<body>
<header>
  <h1>滚动 CFA 动态调度与 GP 实时状态播放器 · {sim['date']}（历史回放）</h1>
  <div class="badge">Q={config.operations.vehicle_capacity} | β={config.cfa.beta}, γ={config.cfa.gamma_prepos}, μ={config.cfa.mu}, η={config.cfa.eta}, λ={config.cfa.lam} | {config.cfa.loading_horizon_mode} | 满足提升 {cfa['satisfied']-nrp['satisfied']:+d} 辆</div>
</header>
<main>
  <div class="card">
    <div class="map-wrap">
      <canvas id="mapCanvas"></canvas>
      <div class="inspector" id="gpInspector"></div>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#ef4444"></i>缺车中 (STOCKOUT)</span>
      <span><i class="dot" style="background:#f97316"></i>濒危预警 (CRITICAL)</span>
      <span><i class="dot" style="background:#a855f7"></i>潜缺核心 (WATCH_HUB)</span>
      <span><i class="dot" style="background:#22c55e"></i>补给源 (SURPLUS)</span>
      <span><i class="dot" style="background:#38bdf8"></i>平稳 / 填充率弧</span>
      <span style="margin-left:auto;color:#7dd3fc;">点击/悬停地图任意 GP 查看统计画像</span>
    </div>
  </div>
  <div class="right">
    <div class="card">
      <div class="hud-row">
        <div class="clock" id="clockTxt">06:30</div>
        <div class="phase" id="phaseTxt">准备出发</div>
      </div>
      <div style="font-size:11.5px;color:#cbd5e1;margin-top:4px;">
        当前车载单车数：<b id="loadTxt">0.0 / {config.operations.vehicle_capacity}</b>
      </div>
      <div class="bar-wrap"><div class="bar-fill" id="loadBar"></div></div>
      <div class="kpis">
        <div class="kpi"><div class="v" id="satCfa" style="color:#38bdf8">0</div><div class="l">CFA 累计满足</div></div>
        <div class="kpi"><div class="v" id="satNrp" style="color:#94a3b8">0</div><div class="l">NRP 累计满足</div></div>
        <div class="kpi"><div class="v" id="liftVal" style="color:#22c55e">+0</div><div class="l">实时净提升(辆)</div></div>
      </div>
      <div class="reg-bar" id="regBar"></div>
    </div>
    <div class="card">
      <div style="font-size:12px;font-weight:600;margin-bottom:4px;color:#e2e8f0;">实时累计满足与缺车曲线（蓝=CFA，灰虚=NRP，橙=CFA缺车）</div>
      <canvas id="kpiCanvas"></canvas>
    </div>
    <div class="card">
      <div style="font-size:12px;font-weight:600;color:#e2e8f0;">重点 GP 实时状态榜（Top-8 紧迫度排序，点击切换观察）</div>
      <table class="strip-table">
        <thead><tr><th>GP</th><th>状态</th><th>库存(ρ)</th><th>TTS</th><th>Δ/Q</th><th>U</th><th>累计损</th></tr></thead>
        <tbody id="topGpBody"></tbody>
      </table>
    </div>
    <div class="card" style="flex:1;">
      <div style="font-size:12px;font-weight:600;color:#e2e8f0;">决策日志（点击任意行跳转时刻）</div>
      <div class="log-list" id="logList"></div>
    </div>
  </div>
</main>
<footer>
  <button id="playBtn">▶ 播放</button>
  <button id="resetBtn" class="sec">↺ 重置</button>
  <input id="timeSlider" type="range" min="0" max="{int(config.operations.shift_duration_min)}" step="0.25" value="0">
  <span id="sliderLabel" style="font-size:12px;width:96px;text-align:right;">06:30 (0m)</span>
  <select id="speedSel">
    <option value="2.4">0.5× (约100s)</option>
    <option value="4.8" selected>1× (约50s标准)</option>
    <option value="9.6">2× (约25s加速)</option>
    <option value="19.2">4× (快进)</option>
  </select>
</footer>
<script>
const DATA = {json.dumps(payload, ensure_ascii=False, separators=(",", ":"))};
const mapCanvas = document.getElementById('mapCanvas');
const ctx = mapCanvas.getContext('2d');
const kpiCanvas = document.getElementById('kpiCanvas');
const kctx = kpiCanvas.getContext('2d');
const PHASE_COLOR = {{
  drive: '#38bdf8', load: '#22c55e', unload: '#ef4444',
  collect: '#f59e0b', wait: '#94a3b8', dispatch: '#a855f7'
}};
const REGIME_HEX = ['#38bdf8', '#22c55e', '#a855f7', '#f97316', '#ef4444'];
const REGIME_ZH = DATA.regime_labels_zh;
const KEY_GPS = new Set(['GP01','GP02','GP03','GP04','GP05','GP08','GP09','GP12','GP26']);

let curT = 0.0, playing = true, lastTs = null;
let pinnedGp = 0, hoverGp = -1;
let gpScreenPos = [];
const trail = [];

function fmtClock(t) {{
  const m = Math.round(390 + t);
  return String(Math.floor(m/60)).padStart(2,'0') + ':' + String(m%60).padStart(2,'0');
}}

function interpPoly(poly, frac) {{
  const pts = poly.pts, d = poly.d;
  if (pts.length <= 1 || d[d.length-1] <= 1e-9) return pts[0];
  const target = Math.max(0, Math.min(1, frac)) * d[d.length-1];
  let idx = 0;
  while (idx < d.length - 2 && d[idx + 1] < target) idx++;
  const seg = d[idx + 1] - d[idx];
  const a = seg > 1e-9 ? (target - d[idx]) / seg : 0;
  return [pts[idx][0] + a*(pts[idx+1][0]-pts[idx][0]), pts[idx][1] + a*(pts[idx+1][1]-pts[idx][1])];
}}

function sampleAt(t) {{
  let seg = DATA.segments[DATA.segments.length - 1];
  for (const s of DATA.segments) {{
    if (t <= s.t1 + 1e-9) {{ seg = s; break; }}
  }}
  const dur = Math.max(seg.t1 - seg.t0, 1e-9);
  const frac = Math.max(0, Math.min(1, (t - seg.t0) / dur));
  let xy, load;
  if (seg.kind === 'drive' && DATA.paths[String(seg.path_idx)]) {{
    xy = interpPoly(DATA.paths[String(seg.path_idx)], frac);
    load = seg.load0;
  }} else if (seg.kind === 'collect' && DATA.paths[String(seg.path_idx)]) {{
    const pts = DATA.paths[String(seg.path_idx)].pts;
    xy = pts[pts.length - 1];
    load = seg.load0 + frac * (seg.load1 - seg.load0);
  }} else {{
    const g = DATA.gps[seg.gp_idx >= 0 ? seg.gp_idx : 0];
    xy = [g.x, g.y];
    load = seg.load0 + frac * (seg.load1 - seg.load0);
  }}
  return {{ x: xy[0], y: xy[1], load, kind: seg.kind, epoch: seg.epoch, path_idx: seg.path_idx, label: seg.label }};
}}

const logList = document.getElementById('logList');
DATA.steps_log.forEach(st => {{
  const div = document.createElement('div');
  div.className = 'log-item';
  div.id = 'ep-' + st.epoch;
  const tag = st.is_wait ? '原地待命' : (st.from_gp + ' → ' + st.to_gp);
  const act = st.is_wait ? '等待5m' : (`xL=${{st.x_l>=0?'+':''}}${{st.x_l}}, 收车=${{st.b_hat}}, 车=${{st.load0}}→${{st.load1}}`);
  div.textContent = `#${{String(st.epoch).padStart(2,'0')}} [${{fmtClock(st.t0)}}] ${{tag}} | ${{act}}`;
  div.onclick = () => {{ curT = st.t0; trail.length = 0; render(); }};
  logList.appendChild(div);
}});

const xs = DATA.gps.map(g => g.x), ys = DATA.gps.map(g => g.y);
const minX = Math.min(...xs) - 0.16, maxX = Math.max(...xs) + 0.16;
const minY = Math.min(...ys) - 0.16, maxY = Math.max(...ys) + 0.16;

function resize() {{
  mapCanvas.width = mapCanvas.clientWidth * devicePixelRatio;
  mapCanvas.height = mapCanvas.clientHeight * devicePixelRatio;
  kpiCanvas.width = kpiCanvas.clientWidth * devicePixelRatio;
  kpiCanvas.height = kpiCanvas.clientHeight * devicePixelRatio;
  render();
}}
window.addEventListener('resize', resize);

function renderInspector(gIdx, bIdx) {{
  const g = DATA.gps[gIdx];
  const st = DATA.gp_state;
  const inv = DATA.gp_inv_bins[bIdx][gIdx];
  const reg = st.regime[bIdx][gIdx];
  const rho = (st.fill_ratio[bIdx][gIdx] * 100).toFixed(1);
  const imb = st.imbalance_q[bIdx][gIdx];
  const shImb = st.shift_balance_q[bIdx][gIdx];
  const uVal = st.shortage_u[bIdx][gIdx];
  const risk = (st.shortage_risk[bIdx][gIdx] * 100).toFixed(0);
  const tts = st.tts_min[bIdx][gIdx];
  const drain = st.net_drain_30m[bIdx][gIdx];
  const cfaU = DATA.cum_unmet_gp_cfa[bIdx][gIdx];
  const nrpU = DATA.cum_unmet_gp_nrp[bIdx][gIdx];

  document.getElementById('gpInspector').innerHTML = `
    <div class="ih">
      <b style="font-size:13px;color:#f8fafc;">${{g.id}} 实时状态画像</b>
      <span class="pill" style="background:${{REGIME_HEX[reg]}}">${{REGIME_ZH[reg]}}</span>
    </div>
    <div class="grid">
      <div>库存: <b>${{inv}} / ${{g.cap}}</b></div>
      <div>填充率 ρ: <b>${{rho}}%</b></div>
      <div>60m余缺: <b>${{imb>=0?'+':''}}${{imb.toFixed(2)}}Q</b></div>
      <div>全班余缺: <b>${{shImb>=0?'+':''}}${{shImb.toFixed(2)}}Q</b></div>
      <div>窗口缺口 U: <b>${{uVal.toFixed(1)}}</b> (${{risk}}%)</div>
      <div>耗尽 TTS: <b>${{tts===null?'安全':tts.toFixed(0)+'m'}}</b></div>
      <div>净流失率: <b>${{drain>=0?'+':''}}${{drain.toFixed(1)}}/半时</b></div>
      <div>累计损失: <b>${{cfaU}}</b> (NRP ${{nrpU}})</div>
    </div>
  `;
}}

function renderTopStrip(bIdx) {{
  const st = DATA.gp_state;
  const idx = Array.from({{length: DATA.gps.length}}, (_, i) => i);
  idx.sort((a, b) => (
    st.regime[bIdx][b] - st.regime[bIdx][a]
    || st.shortage_u[bIdx][b] - st.shortage_u[bIdx][a]
    || DATA.cum_unmet_gp_cfa[bIdx][b] - DATA.cum_unmet_gp_cfa[bIdx][a]
    || a - b
  ));
  const top8 = idx.slice(0, 8);
  const body = document.getElementById('topGpBody');
  body.innerHTML = top8.map(i => {{
    const reg = st.regime[bIdx][i];
    const tts = st.tts_min[bIdx][i];
    const imb = st.imbalance_q[bIdx][i];
    const inv = DATA.gp_inv_bins[bIdx][i];
    const rho = Math.round(st.fill_ratio[bIdx][i] * 100);
    return `
      <tr class="${{i === pinnedGp ? 'pin' : ''}}" data-gp="${{i}}">
        <td><b>${{DATA.gps[i].id}}</b></td>
        <td><span class="pill" style="background:${{REGIME_HEX[reg]}}">${{REGIME_ZH[reg]}}</span></td>
        <td>${{inv}} (${{rho}}%)</td>
        <td>${{tts === null ? '—' : tts.toFixed(0) + 'm'}}</td>
        <td>${{imb >= 0 ? '+' : ''}}${{imb.toFixed(1)}}</td>
        <td>${{st.shortage_u[bIdx][i].toFixed(1)}}</td>
        <td>${{DATA.cum_unmet_gp_cfa[bIdx][i]}}</td>
      </tr>
    `;
  }}).join('');
  body.querySelectorAll('tr').forEach(tr => {{
    tr.onclick = () => {{ pinnedGp = Number(tr.dataset.gp); render(); }};
  }});
}}

function render() {{
  const W = mapCanvas.width, H = mapCanvas.height;
  const pad = 28 * devicePixelRatio;
  const scale = Math.min((W - 2*pad)/(maxX - minX), (H - 2*pad)/(maxY - minY));
  const ox = (W - scale*(maxX - minX))/2, oy = (H - scale*(maxY - minY))/2;
  const px = x => ox + (x - minX) * scale;
  const py = y => H - (oy + (y - minY) * scale);

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1.2 * devicePixelRatio;
  for (const k in DATA.paths) {{
    const pts = DATA.paths[k].pts;
    ctx.beginPath();
    pts.forEach((p, idx) => idx ? ctx.lineTo(px(p[0]), py(p[1])) : ctx.moveTo(px(p[0]), py(p[1])));
    ctx.stroke();
  }}

  const s = sampleAt(curT);
  const bIdx = Math.min(Math.floor(curT / DATA.tau_u), DATA.gp_inv_bins.length - 1);
  const inv = DATA.gp_inv_bins[bIdx];
  const reg = DATA.gp_state.regime[bIdx];
  const rho = DATA.gp_state.fill_ratio[bIdx];

  if (s.path_idx >= 0 && DATA.paths[String(s.path_idx)]) {{
    const pts = DATA.paths[String(s.path_idx)].pts;
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3.5 * devicePixelRatio;
    ctx.beginPath();
    pts.forEach((p, idx) => idx ? ctx.lineTo(px(p[0]), py(p[1])) : ctx.moveTo(px(p[0]), py(p[1])));
    ctx.stroke();
  }}

  if (trail.length > 1) {{
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)'; ctx.lineWidth = 2.2 * devicePixelRatio;
    ctx.beginPath();
    trail.forEach((p, idx) => idx ? ctx.lineTo(px(p[0]), py(p[1])) : ctx.moveTo(px(p[0]), py(p[1])));
    ctx.stroke();
  }}

  gpScreenPos = [];
  const activeInspect = hoverGp >= 0 ? hoverGp : pinnedGp;
  DATA.gps.forEach((g, i) => {{
    const gx = px(g.x), gy = py(g.y);
    const r = (5.0 + 8.5 * Math.sqrt(Math.min(inv[i], 250) / 250)) * devicePixelRatio;
    gpScreenPos.push([gx, gy, r + 8 * devicePixelRatio]);

    // Regime halos
    if (reg[i] === 4) {{
      ctx.fillStyle = 'rgba(239, 68, 68, 0.34)';
      ctx.beginPath(); ctx.arc(gx, gy, r + 9 * devicePixelRatio, 0, Math.PI * 2); ctx.fill();
    }} else if (reg[i] === 3) {{
      ctx.fillStyle = 'rgba(249, 115, 22, 0.28)';
      ctx.beginPath(); ctx.arc(gx, gy, r + 7 * devicePixelRatio, 0, Math.PI * 2); ctx.fill();
    }} else if (reg[i] === 2) {{
      ctx.save(); ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 2 * devicePixelRatio;
      ctx.setLineDash([4 * devicePixelRatio, 3 * devicePixelRatio]);
      ctx.beginPath(); ctx.arc(gx, gy, r + 6 * devicePixelRatio, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }}

    // Base GP circle
    ctx.fillStyle = REGIME_HEX[reg[i]];
    ctx.strokeStyle = i === activeInspect ? '#fbbf24' : '#f8fafc';
    ctx.lineWidth = (i === activeInspect ? 2.6 : 1.1) * devicePixelRatio;
    ctx.beginPath(); ctx.arc(gx, gy, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    // Fill-ratio arc around node
    if (rho[i] > 0.01) {{
      ctx.strokeStyle = '#e0f2fe'; ctx.lineWidth = 2 * devicePixelRatio;
      ctx.beginPath();
      ctx.arc(gx, gy, r + 2.5 * devicePixelRatio, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, rho[i]));
      ctx.stroke();
    }}

    const isKey = KEY_GPS.has(g.id) || i === activeInspect;
    const dxPx = (g.id === 'GP26' ? -18 : (g.id === 'GP05' ? 18 : 0)) * devicePixelRatio;
    ctx.fillStyle = isKey ? '#f8fafc' : '#64748b';
    ctx.font = `${{isKey ? 'bold ' : ''}}${{(isKey ? 10.5 : 8.5) * devicePixelRatio}}px Microsoft YaHei`;
    ctx.textAlign = dxPx < 0 ? 'right' : (dxPx > 0 ? 'left' : 'center');
    ctx.fillText(isKey ? g.id : g.id.replace('GP',''), gx + dxPx, gy - r - 5*devicePixelRatio);
    if (isKey) {{
      ctx.fillStyle = reg[i] >= 3 ? '#fca5a5' : (reg[i] === 2 ? '#d8b4fe' : '#7dd3fc');
      ctx.font = `bold ${{9.5 * devicePixelRatio}}px Microsoft YaHei`;
      ctx.fillText(String(inv[i]), gx + dxPx, gy + r + 11*devicePixelRatio);
    }}
  }});

  // Moving truck marker
  const tx = px(s.x), ty = py(s.y), pcol = PHASE_COLOR[s.kind] || '#f59e0b';
  ctx.fillStyle = pcol + '55';
  ctx.beginPath(); ctx.arc(tx, ty, 15 * devicePixelRatio, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = pcol; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.2 * devicePixelRatio;
  ctx.beginPath(); ctx.arc(tx, ty, 8.5 * devicePixelRatio, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

  // HUD updates
  document.getElementById('clockTxt').textContent = fmtClock(curT);
  const pt = document.getElementById('phaseTxt');
  pt.textContent = s.label; pt.style.color = pcol;
  document.getElementById('loadTxt').textContent = `${{s.load.toFixed(1)}} / ${{DATA.q_cap}}`;
  const lb = document.getElementById('loadBar');
  lb.style.width = `${{Math.max(0, Math.min(100, 100*s.load/DATA.q_cap))}}%`;
  lb.style.background = pcol;
  const sc = DATA.cum_sat_cfa[bIdx], sn = DATA.cum_sat_nrp[bIdx];
  document.getElementById('satCfa').textContent = sc;
  document.getElementById('satNrp').textContent = sn;
  document.getElementById('liftVal').textContent = '+' + (sc - sn);
  document.getElementById('timeSlider').value = curT;
  document.getElementById('sliderLabel').textContent = `${{fmtClock(curT)}} (${{Math.round(curT)}}m)`;

  const rc = DATA.sys_state.regime_counts[bIdx];
  document.getElementById('regBar').innerHTML = `
    <span style="color:#ef4444">缺车 <b>${{rc[4]}}</b></span>
    <span style="color:#f97316">濒危 <b>${{rc[3]}}</b></span>
    <span style="color:#c084fc">潜缺 <b>${{rc[2]}}</b></span>
    <span style="color:#4ade80">补给 <b>${{rc[1]}}</b></span>
    <span style="color:#7dd3fc">ΣU <b>${{DATA.sys_state.total_deficit[bIdx].toFixed(0)}}</b></span>
  `;

  renderInspector(activeInspect, bIdx);
  renderTopStrip(bIdx);

  document.querySelectorAll('.log-item.active').forEach(el => el.classList.remove('active'));
  const activeEl = document.getElementById('ep-' + s.epoch);
  if (activeEl) {{ activeEl.classList.add('active'); activeEl.scrollIntoView({{block:'nearest'}}); }}

  // Mini KPI chart
  const KW = kpiCanvas.width, KH = kpiCanvas.height, kp = 18 * devicePixelRatio;
  kctx.clearRect(0, 0, KW, KH);
  const maxY2 = Math.max(DATA.cum_sat_cfa[DATA.cum_sat_cfa.length-1], 100) * 1.1;
  const kx = i => kp + (i / (DATA.cum_sat_cfa.length - 1)) * (KW - 2*kp);
  const ky = v => KH - kp - (v / maxY2) * (KH - 2*kp);
  const drawLine = (arr, limit, color, dash) => {{
    kctx.save(); kctx.strokeStyle = color; kctx.lineWidth = 2 * devicePixelRatio;
    if (dash) kctx.setLineDash(dash);
    kctx.beginPath();
    for (let i = 0; i <= limit; i++) {{
      i ? kctx.lineTo(kx(i), ky(arr[i])) : kctx.moveTo(kx(i), ky(arr[i]));
    }}
    kctx.stroke(); kctx.restore();
  }};
  drawLine(DATA.cum_sat_nrp, DATA.cum_sat_nrp.length - 1, '#64748b', [5*devicePixelRatio, 4*devicePixelRatio]);
  drawLine(DATA.cum_sat_cfa, bIdx, '#38bdf8', null);
  drawLine(DATA.cum_unmet_cfa, bIdx, '#f97316', null);
}}

function hitTestGp(e) {{
  const rect = mapCanvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * devicePixelRatio;
  const my = (e.clientY - rect.top) * devicePixelRatio;
  let best = -1, bestD = Infinity;
  gpScreenPos.forEach((p, idx) => {{
    const d = Math.hypot(mx - p[0], my - p[1]);
    if (d <= p[2] && d < bestD) {{ best = idx; bestD = d; }}
  }});
  return best;
}}

mapCanvas.onmousemove = e => {{
  const hit = hitTestGp(e);
  if (hit !== hoverGp) {{ hoverGp = hit; render(); }}
}};
mapCanvas.onmouseleave = () => {{ if (hoverGp >= 0) {{ hoverGp = -1; render(); }} }};
mapCanvas.onclick = e => {{
  const hit = hitTestGp(e);
  if (hit >= 0) {{ pinnedGp = hit; render(); }}
}};

function tick(ts) {{
  if (lastTs !== null && playing) {{
    const dtSec = Math.min((ts - lastTs) / 1000, 0.1);
    const speed = parseFloat(document.getElementById('speedSel').value);
    curT += dtSec * speed;
    if (curT >= DATA.shift_min) {{
      curT = DATA.shift_min; playing = false;
      document.getElementById('playBtn').textContent = '▶ 播放';
    }}
    const s = sampleAt(curT);
    trail.push([s.x, s.y]);
    if (trail.length > 60) trail.shift();
    render();
  }}
  lastTs = ts;
  requestAnimationFrame(tick);
}}

document.getElementById('playBtn').onclick = () => {{
  if (curT >= DATA.shift_min) {{ curT = 0; trail.length = 0; }}
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? '⏸ 暂停' : '▶ 播放';
}};
document.getElementById('resetBtn').onclick = () => {{
  curT = 0; trail.length = 0; playing = true;
  document.getElementById('playBtn').textContent = '⏸ 暂停'; render();
}};
document.getElementById('timeSlider').oninput = e => {{
  curT = parseFloat(e.target.value); trail.length = 0; render();
}};

resize();
document.getElementById('playBtn').textContent = '⏸ 暂停';
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return {"html_path": str(out_html), "size_kb": round(out_html.stat().st_size / 1024, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--date", type=str, default=DEFAULT_DATE)
    parser.add_argument("--oof-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-mp4", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    paths = (
        replace(cfg.paths, gp_pred_override_csv=args.oof_csv)
        if args.oof_csv is not None
        else cfg.paths
    )
    ds = load_dataset(paths)

    gp_lonlat, raw_paths = _load_geometry(cfg.paths.hw8_zip, ds)
    lon0 = float(gp_lonlat[:, 0].mean())
    lat0 = float(gp_lonlat[:, 1].mean())
    gp_xy = _lonlat_to_km(gp_lonlat, lon0, lat0)
    path_xy_map = {
        p_idx: (_lonlat_to_km(pts, lon0, lat0), dists)
        for p_idx, (pts, dists) in raw_paths.items()
    }

    sim = _simulate_detailed_day(ds, args.date, cfg)
    mp4_info: dict | None = None
    if not args.skip_mp4:
        import cv2
        from PIL import Image

        mp4_path = args.out_dir / f"cfa_route_{args.date}.mp4"
        mp4_info = _render_mp4(ds, sim, gp_xy, path_xy_map, cfg, mp4_path)
        cap = cv2.VideoCapture(str(mp4_path.resolve()))
        preview_dir = args.out_dir / "figures"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for label, frame_no in [("0735", 260), ("0905", 620), ("1015", 900)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                Image.fromarray(rgb).save(preview_dir / f"route_keyframe_{args.date}_{label}.png")
        cap.release()

    html_info = _build_interactive_html(
        ds, sim, gp_xy, path_xy_map, cfg, args.out_dir / f"cfa_route_player_{args.date}.html"
    )

    result = {
        "date": args.date,
        "cfa_satisfied": sim["cfa"]["satisfied"],
        "nrp_satisfied": sim["nrp"]["satisfied"],
        "lift": sim["cfa"]["satisfied"] - sim["nrp"]["satisfied"],
        "epochs": len(sim["cfa"]["steps_log"]),
        "mp4": mp4_info,
        "html": html_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
