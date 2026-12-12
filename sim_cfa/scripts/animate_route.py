"""Render a representative-day rolling CFA route animation (MP4 video + interactive HTML5 player).

The replay follows the Zhongguancun road polylines and compares cumulative served and unmet
demand against the same day without dispatch. Station inventories, alerts and the urgency
ranking update at the simulation bin boundaries.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import io
import json
import math
from pathlib import Path
import sys
import time
from tempfile import NamedTemporaryFile, TemporaryDirectory
import warnings
import zipfile

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sim_cfa.config import SimulationConfig, load_config  # noqa: E402
from sim_cfa.data import DEPOT_IDX, Dataset, decode_zip_name, load_dataset  # noqa: E402
from sim_cfa.diagnostics import (  # noqa: E402
    REGIME_BALANCED,
    REGIME_CRITICAL,
    REGIME_LABELS_ZH,
    REGIME_STOCKOUT,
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


def _visible_regimes(config: SimulationConfig) -> list[int]:
    regimes = list(range(REGIME_STOCKOUT, REGIME_BALANCED - 1, -1))
    if config.cfa.gamma_prepos == 0:
        regimes.remove(REGIME_WATCH_HUB)
    return regimes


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


class _ReplayEnvironment(Environment):
    """Keep the road inventories observed on arrival during the most recent action."""

    def step(self, state, action):
        self.arrival_inventory: dict[float, np.ndarray] = {}
        return super().step(state, action)

    def _advance_to(self, target_time: float) -> None:
        super()._advance_to(target_time)
        self.arrival_inventory.setdefault(target_time, self.path_inv.copy())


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
    env = _ReplayEnvironment(dataset=dataset, realization=real, config=cfg_h, record_bins=True)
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
                    "label": f"待命 {from_gp}",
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
                verb = "装车" if action.x_l > 0 else "卸车"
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
                        "label": f"{verb} {from_gp} · {abs(action.x_l)} 辆",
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
                        "label": f"行驶 {from_gp} → {to_gp}",
                    }
                )
                cur_t += seg_t
                if rem_b > 0:
                    take = min(rem_b, int(env.arrival_inventory[cur_t][a_idx]))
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
                                "label": f"沿途收车 {take} 辆",
                            }
                        )
                        cur_t += dur_c
                        cur_load += take
                        rem_b -= take
            if rem_b or not math.isclose(cur_t, next_state.time_min, abs_tol=1e-9):
                raise RuntimeError(f"Route timing differs from simulation at epoch {state.epoch}")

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
    for result in (cfa_res, nrp_res):
        result["cum_sat"] = np.r_[0, result["gp_sat_bins"].sum(axis=1).cumsum()]
        result["cum_unmet_gp"] = np.vstack(
            [np.zeros(dataset.n_gp, dtype=int), result["gp_unmet_bins"].cumsum(axis=0)]
        )
        result["cum_unmet"] = result["cum_unmet_gp"].sum(axis=1)

    # Rank with the full diagnostic regime and unrounded deficit; equal keys retain GP order.
    cfa_res["top_gp"] = np.lexsort(
        (-cfa_res["cum_unmet_gp"], -panel.shortage_u, -panel.regime), axis=1
    )[:, :5]
    display_regime = panel.regime.copy()
    if config.cfa.gamma_prepos == 0:
        # WATCH_HUB alone meets none of the current stockout, critical or surplus criteria.
        display_regime[display_regime == REGIME_WATCH_HUB] = REGIME_BALANCED
    cfa_res["display_regime"] = display_regime

    drive_min = 0.0
    for segment in segments:
        segment["drive_min_before"] = drive_min
        if segment["kind"] in ("dispatch", "drive"):
            drive_min += segment["t1"] - segment["t0"]
    return {"date": date_str, "nrp": nrp_res, "cfa": cfa_res, "tau_u": real.tau_u}


def _fmt_clock(t_min: float) -> str:
    total = 390 + math.floor(t_min)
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
        "drive_min": seg["drive_min_before"] + (
            frac * (seg["t1"] - seg["t0"]) if kind in ("drive", "dispatch") else 0.0
        ),
    }


def _english_action(segment, step):
    source, dest = step["from_gp"], step["to_gp"]
    kind = segment["kind"]
    if kind == "dispatch":
        return f"Depot Dispatch → {dest}"
    if kind == "wait":
        return f"Wait {segment['t1'] - segment['t0']:g} min @ {source}"
    if kind in ("load", "unload"):
        return f"{kind.title()} {abs(step['x_l'])} @ {source}"
    if kind == "collect":
        return f"Collect {segment['load1'] - segment['load0']} en-route"
    if kind == "drive":
        collected = step["b_hat"]
        return f"Move {source} → {dest}" + (f" (+{collected} en-route)" if collected else "")
    raise ValueError(f"Unknown replay action {kind!r}")


def _place_map_labels(ax, names, inventories, gp_xy, stock, roads, samples, legend):
    """Reserve space for each station label, its widest stock count and moving markers."""
    import cv2
    from matplotlib.transforms import IdentityTransform

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    width, height = ax.figure.canvas.get_width_height()
    occupied = np.zeros((height, width), np.uint8)
    label_mask = np.zeros_like(occupied)
    centers = ax.transData.transform(gp_xy)
    for pts, _ in roads.values():
        pixels = np.rint(ax.transData.transform(pts)).astype(np.int32)
        cv2.polylines(occupied, [pixels], False, 1, 5)
    truck = ax.transData.transform([(s["x"], s["y"]) for s in samples])
    for x, y in np.rint(np.vstack((truck, centers))).astype(int):
        cv2.circle(occupied, (x, y), 17, 1, -1)
    x0, y0, x1, y1 = np.rint(legend.get_window_extent(renderer).extents).astype(int)
    occupied[y0-2:y1+3, x0-2:x1+3] = 1
    # Prefer the nearest free location; keep each inventory with its own station ID.
    offsets = sorted(((x, y) for x in range(-80, 81, 4) for y in range(-80, 81, 4)),
                     key=lambda xy: (xy[0]**2 + xy[1]**2, -xy[1], abs(xy[0])))
    for i, (name, center) in enumerate(zip(names, centers, strict=True)):
        labels = [name]
        if i in inventories:
            inv = inventories[i]
            inv.set_text(str(stock[:, i].max()))
            labels.append(inv)
        boxes = [artist.get_window_extent(renderer) for artist in labels]
        w = max(box.width for box in boxes)
        h = sum(box.height for box in boxes) + len(boxes) - 1
        for dx, dy in offsets:
            cx, cy = center + (dx, dy)
            left, bottom = np.floor([cx-w/2-2, cy-h/2-2]).astype(int)
            right, top = np.ceil([cx+w/2+2, cy+h/2+2]).astype(int)
            if not (ax.bbox.contains(left, bottom) and ax.bbox.contains(right, top)):
                continue
            region = occupied[bottom:top+1, left:right+1]
            if region.any():
                continue
            edge = np.clip(center, (left, bottom), (right, top))
            connector = np.linspace(center, edge, int(np.linalg.norm(edge-center)) + 2)
            xx, yy = np.rint(connector).astype(int).T
            if label_mask[yy, xx].any():
                continue
            ax.plot([center[0], edge[0]], [center[1], edge[1]], transform=IdentityTransform(),
                    color="#91a7bc", linestyle=":", linewidth=.8, zorder=2)
            cv2.line(occupied, (xx[0], yy[0]), (xx[-1], yy[-1]), 1, 3)
            region[:] = 1
            label_mask[bottom:top+1, left:right+1] = 1
            cursor = cy + h/2
            for artist, box in zip(labels, boxes):
                artist.set(transform=IdentityTransform(), x=cx, y=cursor, ha="center", va="top")
                cursor -= box.height + 1
            break
        else:
            raise ValueError(f"No clear map label position for {name.get_text()}")


def _draw_english_frame(fig, frame_no):
    from plot_training_slides import NON_ENGLISH, drawn_text_boxes

    texts = drawn_text_boxes(fig)
    boxes = np.array([box.extents for _, box in texts])
    left, bottom, right, top = boxes.T
    outside = (left < 0) | (bottom < 0) | (right > fig.bbox.width) | (top > fig.bbox.height)
    for i, (label, _) in enumerate(texts):
        if outside[i] or NON_ENGLISH.search(label):
            raise ValueError(f"Frame {frame_no}: invalid English text or bounds: {label!r}")
    overlaps = ((left[:, None] < right) & (right[:, None] > left) &
                (bottom[:, None] < top) & (top[:, None] > bottom))
    for i, j in np.argwhere(np.triu(overlaps, k=1)):
        raise ValueError(f"Frame {frame_no}: overlapping labels {texts[i][0]!r}, {texts[j][0]!r}")


def _render_mp4(
    dataset: Dataset,
    sim: dict,
    gp_xy: np.ndarray,
    path_xy_map: dict[int, tuple[np.ndarray, np.ndarray]],
    config: SimulationConfig,
    out_mp4: Path,
    *, lang: str = "zh",
) -> dict:
    """Render the route, paired demand traces and five most urgent stations."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import MaxNLocator

    en = lang == "en"
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    ops = config.operations
    q_cap = ops.vehicle_capacity
    cfa, nrp = sim["cfa"], sim["nrp"]
    panel = cfa["panel"]
    tau_u = sim["tau_u"]
    n_bins = len(cfa["gp_sat_bins"])
    t_bin_axis = np.arange(n_bins + 1) * tau_u

    fps = 20
    times = list(np.linspace(0.0, ops.shift_duration_min, 961)) + [ops.shift_duration_min] * 40
    segments = cfa["segments"]
    if en:
        steps = {step["epoch"]: step for step in cfa["steps_log"]}
        segments = [dict(seg, label=_english_action(seg, steps[seg["epoch"]])) for seg in segments]
    samples = [_sample_state_at_time(t, segments, gp_xy, path_xy_map) for t in times]
    trail_x = [s["x"] for s in samples]
    trail_y = [s["y"] for s in samples]

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#0f172a")
    ink, secondary = "#f1f5f9", "#c2d0e1"
    card_bg, divider = "#17253a", "#34465e"

    # Section coordinates in output pixels, measured from the top left.
    def section(x, y, width, height):
        ax = fig.add_axes([x / 1600, 1 - (y + height) / 900, width / 1600, height / 900])
        ax.set(xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        return ax

    ax_map = fig.add_axes([0.042, 0.071, 0.502, 0.848], facecolor="#0b1220")
    ax_hud = section(900, 65, 670, 274)
    ax_table = section(900, 636, 670, 246)
    ax_kpi = fig.add_axes([957 / 1600, 304 / 900, 598 / 1600, 166 / 900], facecolor="#111c30")

    pad = 0.18
    ax_map.set_xlim(gp_xy[:, 0].min() - pad, gp_xy[:, 0].max() + pad)
    ax_map.set_ylim(gp_xy[:, 1].min() - pad, gp_xy[:, 1].max() + pad)
    ax_map.set_aspect("equal", adjustable="box")
    for _, (pts, _) in path_xy_map.items():
        ax_map.plot(pts[:, 0], pts[:, 1], color="#1e293b", linewidth=1.1, zorder=1)
    ax_map.tick_params(colors="#64748b", labelsize=8)
    ax_map.set_xlabel("Zhongguancun E–W Relative Coord (km)" if en else "中关村东西向相对坐标 (km)", color="#94a3b8", fontsize=9)
    ax_map.set_ylabel("Zhongguancun N–S Relative Coord (km)" if en else "中关村南北向相对坐标 (km)", color="#94a3b8", fontsize=9)
    for sp in ax_map.spines.values():
        sp.set_edgecolor("#1e293b")

    key_gps = {"GP01", "GP02", "GP03", "GP04", "GP05", "GP08", "GP09", "GP12", "GP26"}
    lbl_dx = {"GP26": -0.044, "GP05": 0.043, "GP09": 0.055, "GP15": 0.055,
              "GP28": 0.055, "GP01": -0.040, "GP03": -0.048}
    lbl_dy = {"GP07": -0.095, "GP05": 0.068}
    station_names = []
    for i, gid in enumerate(dataset.gp_ids):
        lbl = gid if gid in key_gps else gid.replace("GP", "")
        dx = lbl_dx.get(gid, 0.0)
        dy = lbl_dy.get(gid, 0.052)
        station_names.append(ax_map.text(
            gp_xy[i, 0] + dx,
            gp_xy[i, 1] + dy,
            lbl,
            color="#e2e8f0" if gid in key_gps else "#a6b7ce",
            fontsize=8.5 if gid in key_gps else 7.3,
            fontweight="bold",
            ha="right" if dx < 0 else ("left" if dx > 0 else "center"),
            va="bottom",
            zorder=7,
        ))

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

    regimes = ("Balanced", "Surplus", "Hub Watch", "Watch", "Shortage") if en else REGIME_LABELS_ZH
    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor=REGIME_HEX[r],
                   markeredgecolor="none", markersize=8, label=regimes[r])
        for r in _visible_regimes(config)
    ]
    leg = ax_map.legend(handles=legend_handles, loc="lower right", facecolor="#101b2e",
                        framealpha=1, edgecolor=divider, fontsize=10, labelcolor=ink,
                        title="GP Status" if en else "站点实时状态", title_fontsize=11, handlelength=1, borderpad=0.8)
    leg.get_title().set(color=ink, weight="bold")
    if en:
        _place_map_labels(ax_map, station_names, dict(zip(key_indices, inv_texts)), gp_xy,
                          cfa["gp_inv_bins"], path_xy_map, samples, leg)

    hud_clock = ax_hud.text(0, 22, "", color=ink, size=25, weight="bold", va="center")
    hud_phase = ax_hud.text(134 if en else 157, 22, "", size=12 if en else 14, weight="bold", va="center")
    hud_load = ax_hud.text(520, 13, "", color=ink, size=12, weight="bold", va="center")
    ax_hud.add_patch(plt.Rectangle((520, 31), 140, 6, color=divider))
    load_bar = ax_hud.add_patch(plt.Rectangle((520, 31), 0, 6, color="#38bdf8"))

    card_titles = (("Live Service Rate", "Satisfied Demand Gain", "Cumulative Unmet", "Active Shortage Alerts")
                   if en else ("实时服务率", "较无调度多满足", "累计未满足需求", "当前缺车预警站"))
    accents = ("#7dd3fc", "#86efac", "#fdba74", "#fda4af")
    card_values, card_notes = [], []
    for i, title in enumerate(card_titles):
        x, y = (i % 2) * 342, 55 + (i // 2) * 109
        ax_hud.add_patch(FancyBboxPatch(
            (x + 1, y), 326, 99, boxstyle="round,pad=0,rounding_size=10",
            facecolor=card_bg, edgecolor=divider, linewidth=0.8,
        ))
        ax_hud.text(x + 17, y + 20, title, color=ink, size=12, weight="bold", va="center")
        card_values.append(ax_hud.text(x + 17, y + 51, "", color=accents[i],
                                       size=16 if en and i == 3 else 21, weight="bold", va="center"))
        card_notes.append(ax_hud.text(x + 17, y + 82, "", color=secondary, size=11, va="center"))

    series = [
        (cfa["cum_sat"], "CFA Served" if en else "CFA 满足", "#55cdff", "-"),
        (nrp["cum_sat"], "NRP Served" if en else "无调度满足", "#bfdbfe", "--"),
        (cfa["cum_unmet"], "CFA Unmet" if en else "CFA 缺车", "#fb923c", "-"),
        (nrp["cum_unmet"], "NRP Unmet" if en else "无调度缺车", "#fda4af", "--"),
    ]
    lines = [
        ax_kpi.plot([], [], color=color, ls=style, lw=2.2, label=label)[0]
        for _, label, color, style in series
    ]
    ax_kpi.set(xlim=(0, ops.shift_duration_min),
               ylim=(0, max(1, max(values[-1] for values, *_ in series)) * 1.08))
    ax_kpi.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ticks = np.linspace(0, ops.shift_duration_min, 5)
    ax_kpi.set_xticks(ticks, [_fmt_clock(m) for m in ticks])
    ax_kpi.tick_params(colors=secondary, labelsize=10, length=0, pad=5)
    ax_kpi.tick_params(axis="x", pad=9)
    ax_kpi.set_axisbelow(True)
    ax_kpi.grid(axis="y", color=divider, linewidth=0.65)
    for spine in ax_kpi.spines.values():
        spine.set_edgecolor(divider)
    fig.text(900 / 1600, 1 - 358 / 900, "Cumulative Served vs. Unmet Demand" if en else "实时累计满足与未满足对比",
             color=ink, size=15, weight="bold", va="center")
    fig.legend(lines, [label for _, label, *_ in series], loc="center left",
               bbox_to_anchor=(950 / 1600, 1 - 395 / 900), ncol=4, borderaxespad=0,
               frameon=False, labelcolor=ink, fontsize=10.5, handlelength=2, columnspacing=1.5)
    fig.text(917 / 1600, 1 - 410 / 900, "Bikes" if en else "辆", color=secondary, size=10, va="center")

    ax_table.text(0, 16, "Key GPs (Top 5 by Shortage Urgency)" if en else "重点站点实时状态（按缺车紧迫度前 5）",
                  color=ink, size=15, weight="bold", va="center")
    columns = (16, 125, 335 if en else 367, 501, 645)
    headers = (("GP", "Status", "Inventory", "Window Deficit", "Cum. Unmet") if en else
               ("站点", "状态", "当前库存", "窗口缺口", "累计缺车"))
    ax_table.add_patch(plt.Rectangle((1, 41), 667, 30, color=card_bg))
    for col, (x, label) in enumerate(zip(columns, headers)):
        ax_table.text(x, 56, label, color=secondary, size=11, weight="bold",
                      ha="left" if col < 2 else "right", va="center")
    rows = []
    for i in range(5):
        y = 89 + 34 * i
        ax_table.plot([0, 668], [y + 17] * 2, color=divider, lw=0.6)
        dot, = ax_table.plot([columns[1] + 6], [y], marker="o", ms=8, markeredgewidth=0)
        cells = [
            ax_table.text(x + (22 if col == 1 else 0), y, "", color=ink, size=12,
                          weight="bold" if col < 2 else "normal",
                          ha="left" if col < 2 else "right", va="center")
            for col, x in enumerate(columns)
        ]
        rows.append((dot, cells))

    title = (f"Rolling CFA Bike Repositioning Replay ({sim['date']})" if en else
             f"共享单车动态调度滚动 CFA 仿真回放（{sim['date']}）")
    fig.suptitle(title,
                 color=ink, fontsize=18, weight="bold", y=0.983)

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
            reg = cfa["display_regime"][b_idx]
            rc = cfa["sys_summary"].regime_counts[b_idx]

            sizes = 44.0 + 205.0 * np.sqrt(np.clip(inv, 0, 250) / 250.0)
            colors = [REGIME_HEX[int(reg[i])] for i in range(dataset.n_gp)]
            gp_nodes.set_sizes(sizes)
            gp_nodes.set_facecolor(colors)

            halo_sizes = [
                340.0 if reg[i] == REGIME_STOCKOUT else (230.0 if reg[i] == REGIME_CRITICAL else 0.0)
                for i in range(dataset.n_gp)
            ]
            halo_cols = [
                "#ef4444" if reg[i] == REGIME_STOCKOUT else "#f97316"
                for i in range(dataset.n_gp)
            ]
            gp_halo.set_sizes(np.asarray(halo_sizes) * (1 + 0.24 * math.sin(2 * math.pi * f_idx / fps)))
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
            onboard = "Onboard" if en else "车载"
            hud_load.set_text(f"{onboard} {math.floor(s['load'] + 0.5)} / {q_cap}")
            load_bar.set_width(140 * s["load"] / q_cap)
            load_bar.set_facecolor(p_col)

            sat, base_sat = cfa["cum_sat"][b_idx], nrp["cum_sat"][b_idx]
            unmet, base_unmet = cfa["cum_unmet"][b_idx], nrp["cum_unmet"][b_idx]
            demand = sat + unmet
            rate = sat / demand if demand else 1.0
            base_rate = base_sat / demand if demand else 1.0
            unit = "bikes" if en else "辆"
            baseline = "NRP" if en else "无调度"
            served = "Served" if en else "累计满足"
            travel = "Travel" if en else "累计行驶"
            alerts = (f"Shortage {rc[REGIME_STOCKOUT]} · Watch {rc[REGIME_CRITICAL]}" if en else
                      f"缺车 {rc[REGIME_STOCKOUT]} · 濒危 {rc[REGIME_CRITICAL]}")
            values = (f"{rate:.1%}", f"{sat - base_sat:+d} {unit}", f"{unmet} {unit}", alerts)
            notes = (f"{baseline} {base_rate:.1%}", f"{served} {sat} {unit}",
                     f"{baseline} {base_unmet} {unit}", f"{travel} {math.floor(s['drive_min'] + 0.5)} min")
            for value_text, note_text, value, note in zip(card_values, card_notes, values, notes):
                value_text.set_text(value)
                note_text.set_text(note)

            for line, (counts, *_) in zip(lines, series):
                line.set_data(t_bin_axis[: b_idx + 1], counts[: b_idx + 1])

            for (dot, cells), g in zip(rows, cfa["top_gp"][b_idx]):
                r = reg[g]
                dot.set_color(REGIME_HEX[r])
                cells[1].set_color(REGIME_HEX[r])
                fields = (dataset.gp_ids[g], regimes[r], str(inv[g]),
                          f"{panel.shortage_u[b_idx, g]:.1f}", str(cfa["cum_unmet_gp"][b_idx, g]))
                for cell, field in zip(cells, fields):
                    cell.set_text(field)

            if en:
                _draw_english_frame(fig, f_idx)
            else:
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

    visible_regimes = _visible_regimes(config)
    legend_html = "".join(
        f'<span><i class="dot" style="background:{REGIME_HEX[r]}"></i>{REGIME_LABELS_ZH[r]}</span>'
        for r in visible_regimes
    )
    payload = {
        "date": sim["date"],
        "q_cap": config.operations.vehicle_capacity,
        "shift_min": config.operations.shift_duration_min,
        "tau_u": tau_u,
        "regime_labels_zh": list(REGIME_LABELS_ZH),
        "params": asdict(config.cfa),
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
        "cum_unmet_gp_cfa": cfa["cum_unmet_gp"].tolist(),
        "cum_unmet_gp_nrp": nrp["cum_unmet_gp"].tolist(),
        "cum_sat_cfa": cfa["cum_sat"].tolist(),
        "cum_sat_nrp": nrp["cum_sat"].tolist(),
        "cum_unmet_cfa": cfa["cum_unmet"].tolist(),
        "cum_unmet_nrp": nrp["cum_unmet"].tolist(),
        "top_gp": cfa["top_gp"].tolist(),
        "display_regime": cfa["display_regime"].tolist(),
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
  header h1 {{ width:100%; text-align:center; font-size:clamp(17px, 1.6vw, 25px); color: #f8fafc; }}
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
  .load {{ width:22%; min-width:92px; font-size:14px; }}
  .bar-wrap {{ height:6px; background:#334155; border-radius:4px; margin-top:4px; }}
  .bar-fill {{ height:100%; border-radius:4px; background:#38bdf8; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:8px; margin-top:9px; }}
  .kpi {{ background:#17253a; border:1px solid #34465e; border-radius:9px; padding:8px 12px; }}
  .kpi .v {{ display:block; font-size:clamp(17px, 1.55vw, 25px); line-height:1.35; }}
  .kpi small {{ color:#c2d0e1; font-size:clamp(11px, 0.9vw, 14px); }}
  h2, .kpi h3 {{ font-size:clamp(14px, 1.1vw, 18px); }}
  .kpi h3 {{ font-size:clamp(12px, 1vw, 16px); }}
  .series {{ display:flex; flex-wrap:wrap; gap:4px 16px; margin:7px 0; font-size:13px; }}
  .series i {{ display:inline-block; width:22px; border-top:3px solid; margin-right:5px; vertical-align:middle; }}
  .chart-card {{ flex:1; min-height:165px; }}
  #kpiCanvas {{ display:block; width:100%; height:0; flex:1; min-height:100px; }}
  .right {{ overflow-y:auto; }}
  .right > .card:not(.chart-card) {{ flex:none; }}
  .strip-table {{ width:100%; border-collapse:collapse; font-size:clamp(12px, 1vw, 16px); margin-top:7px; }}
  .strip-table th, .strip-table td {{ padding:5px; border-bottom:1px solid #34465e; text-align:right; }}
  .strip-table th:nth-child(-n+2), .strip-table td:nth-child(-n+2) {{ text-align:left; }}
  .strip-table thead {{ background:#17253a; }}
  .strip-table tr:hover td {{ background:#1e293b; cursor:pointer; }}
  .strip-table tr.pin td {{ background:#1e3a5f; }}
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
  .legend {{ position:absolute; bottom:10px; right:10px; display:grid; gap:4px; background:#101b2e;
    border:1px solid #34465e; border-radius:7px; padding:8px 12px; font-size:13px; pointer-events:none; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
</style>
</head>
<body>
<header>
  <h1>共享单车动态调度滚动 CFA 仿真回放（{sim['date']}）</h1>
</header>
<main>
  <div class="card">
    <div class="map-wrap">
      <canvas id="mapCanvas"></canvas>
      <div class="inspector" id="gpInspector"></div>
      <div class="legend"><b>站点实时状态</b>{legend_html}</div>
    </div>
  </div>
  <div class="right">
    <div class="card">
      <div class="hud-row">
        <div class="clock" id="clockTxt">06:30</div>
        <div class="phase" id="phaseTxt">准备出发</div>
        <div class="load"><b id="loadTxt"></b><div class="bar-wrap"><div class="bar-fill" id="loadBar"></div></div></div>
      </div>
      <div class="kpis">
        <div class="kpi"><h3>实时服务率</h3><b class="v" id="rateVal" style="color:#7dd3fc"></b><small id="rateNote"></small></div>
        <div class="kpi"><h3>较无调度多满足</h3><b class="v" id="liftVal" style="color:#86efac"></b><small id="liftNote"></small></div>
        <div class="kpi"><h3>累计未满足需求</h3><b class="v" id="unmetVal" style="color:#fdba74"></b><small id="unmetNote"></small></div>
        <div class="kpi"><h3>当前缺车预警站</h3><b class="v" id="riskVal" style="color:#fda4af"></b><small id="driveNote"></small></div>
      </div>
    </div>
    <div class="card chart-card">
      <h2>实时累计满足与未满足对比</h2>
      <div class="series">
        <span><i style="color:#55cdff"></i>CFA 满足</span><span><i style="color:#bfdbfe;border-top-style:dashed"></i>无调度满足</span>
        <span><i style="color:#fb923c"></i>CFA 缺车</span><span><i style="color:#fda4af;border-top-style:dashed"></i>无调度缺车</span>
      </div>
      <canvas id="kpiCanvas"></canvas>
    </div>
    <div class="card">
      <h2>重点站点实时状态（按缺车紧迫度前 5）</h2>
      <table class="strip-table">
        <thead><tr><th>站点</th><th>状态</th><th>当前库存</th><th>窗口缺口</th><th>累计缺车</th></tr></thead>
        <tbody id="topGpBody"></tbody>
      </table>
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
  const m = 390 + Math.floor(t);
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
  return {{ x: xy[0], y: xy[1], load, kind: seg.kind, epoch: seg.epoch, path_idx: seg.path_idx, label: seg.label,
    drive: seg.drive_min_before + (['drive', 'dispatch'].includes(seg.kind) ? frac * (seg.t1 - seg.t0) : 0) }};
}}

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
  const reg = DATA.display_regime[bIdx][gIdx];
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
      <div>填充率: <b>${{rho}}%</b></div>
      <div>预测期余缺: <b>${{imb>=0?'+':''}}${{imb.toFixed(2)}}×满载量</b></div>
      <div>全班余缺: <b>${{shImb>=0?'+':''}}${{shImb.toFixed(2)}}×满载量</b></div>
      <div>窗口缺口: <b>${{uVal.toFixed(1)}}</b> (${{risk}}%)</div>
      <div>预计耗尽: <b>${{tts===null?'安全':tts.toFixed(0)+'m'}}</b></div>
      <div>净流失率: <b>${{drain>=0?'+':''}}${{drain.toFixed(1)}}/半时</b></div>
      <div>累计损失: <b>${{cfaU}}</b> (无调度 ${{nrpU}})</div>
    </div>
  `;
}}

function renderTopStrip(bIdx) {{
  const st = DATA.gp_state;
  const body = document.getElementById('topGpBody');
  body.innerHTML = DATA.top_gp[bIdx].map(i => {{
    const reg = DATA.display_regime[bIdx][i];
    return `<tr class="${{i === pinnedGp ? 'pin' : ''}}" data-gp="${{i}}">
      <td><b>${{DATA.gps[i].id}}</b></td>
      <td style="color:${{REGIME_HEX[reg]}}"><i class="dot" style="background:currentColor"></i><b>${{REGIME_ZH[reg]}}</b></td>
      <td>${{DATA.gp_inv_bins[bIdx][i]}}</td><td>${{st.shortage_u[bIdx][i].toFixed(1)}}</td>
      <td>${{DATA.cum_unmet_gp_cfa[bIdx][i]}}</td></tr>`;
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
  const reg = DATA.display_regime[bIdx];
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
      ctx.beginPath(); ctx.arc(gx, gy, r + (9 + 3 * Math.sin(curT * Math.PI / 2.5)) * devicePixelRatio, 0, Math.PI * 2); ctx.fill();
    }} else if (reg[i] === 3) {{
      ctx.fillStyle = 'rgba(249, 115, 22, 0.28)';
      ctx.beginPath(); ctx.arc(gx, gy, r + (7 + 2 * Math.sin(curT * Math.PI / 2.5)) * devicePixelRatio, 0, Math.PI * 2); ctx.fill();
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
  document.getElementById('loadTxt').textContent = `车载 ${{s.load.toFixed(0)}} / ${{DATA.q_cap}}`;
  const lb = document.getElementById('loadBar');
  lb.style.width = `${{Math.max(0, Math.min(100, 100*s.load/DATA.q_cap))}}%`;
  lb.style.background = pcol;
  const sc = DATA.cum_sat_cfa[bIdx], sn = DATA.cum_sat_nrp[bIdx];
  const uc = DATA.cum_unmet_cfa[bIdx], demand = sc + uc;
  const rate = n => (demand ? 100 * n / demand : 100).toFixed(1) + '%';
  const rc = DATA.sys_state.regime_counts[bIdx];
  const lift = sc - sn;
  document.getElementById('rateVal').textContent = rate(sc);
  document.getElementById('rateNote').textContent = '无调度 ' + rate(sn);
  document.getElementById('liftVal').textContent = (lift >= 0 ? '+' : '') + lift + ' 辆';
  document.getElementById('liftNote').textContent = '累计满足 ' + sc + ' 辆';
  document.getElementById('unmetVal').textContent = uc + ' 辆';
  document.getElementById('unmetNote').textContent = '无调度 ' + DATA.cum_unmet_nrp[bIdx] + ' 辆';
  document.getElementById('riskVal').textContent = `缺车 ${{rc[4]}} · 濒危 ${{rc[3]}}`;
  document.getElementById('driveNote').textContent = `累计行驶 ${{s.drive.toFixed(0)}} min`;
  document.getElementById('timeSlider').value = curT;
  document.getElementById('sliderLabel').textContent = `${{fmtClock(curT)}} (${{Math.round(curT)}}m)`;

  renderInspector(activeInspect, bIdx);
  renderTopStrip(bIdx);

  const KW = kpiCanvas.width, KH = kpiCanvas.height, dp = devicePixelRatio;
  kctx.clearRect(0, 0, KW, KH);
  const maxValue = Math.max(1, ...[DATA.cum_sat_cfa, DATA.cum_sat_nrp,
    DATA.cum_unmet_cfa, DATA.cum_unmet_nrp].map(values => values[values.length - 1]));
  const tickStep = Math.max(1, Math.ceil(maxValue / 4 / 50) * 50);
  const maxY2 = Math.ceil(maxValue / tickStep) * tickStep;
  const kx = i => 40*dp + i / (DATA.cum_sat_cfa.length - 1) * (KW - 65*dp);
  const ky = v => KH - 22*dp - v / maxY2 * (KH - 33*dp);
  kctx.font = `${{12*dp}}px Microsoft YaHei`;
  kctx.fillStyle = '#c2d0e1'; kctx.strokeStyle = '#34465e'; kctx.textAlign = 'right';
  for (let v = 0; v <= maxY2; v += tickStep) {{
    kctx.fillText(String(v), 35*dp, ky(v) + 3*dp);
    kctx.beginPath(); kctx.moveTo(kx(0), ky(v));
    kctx.lineTo(kx(DATA.cum_sat_cfa.length - 1), ky(v)); kctx.stroke();
  }}
  kctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {{
    kctx.fillText(fmtClock(i * DATA.shift_min / 4), kx(i * (DATA.cum_sat_cfa.length - 1) / 4), KH - 4*dp);
  }}
  const drawLine = (arr, limit, color, dash) => {{
    kctx.save(); kctx.strokeStyle = color; kctx.lineWidth = 2 * devicePixelRatio;
    if (dash) kctx.setLineDash(dash);
    kctx.beginPath();
    for (let i = 0; i <= limit; i++) {{
      i ? kctx.lineTo(kx(i), ky(arr[i])) : kctx.moveTo(kx(i), ky(arr[i]));
    }}
    kctx.stroke(); kctx.restore();
  }};
  const dashed = [5*dp, 4*dp];
  drawLine(DATA.cum_sat_cfa, bIdx, '#55cdff', null);
  drawLine(DATA.cum_sat_nrp, bIdx, '#bfdbfe', dashed);
  drawLine(DATA.cum_unmet_cfa, bIdx, '#fb923c', null);
  drawLine(DATA.cum_unmet_nrp, bIdx, '#fda4af', dashed);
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


def _english_video(ds, sim, gp_xy, roads, cfg, dest):
    """Publish only after all frames pass layout checks and the first frame decodes."""
    import cv2
    from PIL import Image

    final_poster = dest.with_name(dest.stem + "_poster.png")
    # Stage siblings so published assets inherit the output directory's Windows ACL.
    with ExitStack() as cleanup, warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing from .*")
        with NamedTemporaryFile(dir=dest.parent, suffix=".mp4", delete=False) as tmp:
            video = Path(tmp.name)
        cleanup.callback(video.unlink, missing_ok=True)
        poster = video.with_suffix(".png")
        cleanup.callback(poster.unlink, missing_ok=True)
        info = _render_mp4(ds, sim, gp_xy, roads, cfg, video, lang="en")
        cap = cv2.VideoCapture(str(video))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != info["frames"]:
                raise ValueError("Encoded frame count differs from the replay")
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not decode the first frame of the replay")
        finally:
            cap.release()
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(poster)
        video.replace(dest)
        poster.replace(final_poster)
    return dict(info, mp4_path=str(dest), poster=str(final_poster),
                duration_sec=info["frames"] / info["fps"], audited_frames=info["frames"],
                text_overlaps=0, out_of_bounds=0, missing_glyphs=0, cjk_characters=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--date", type=str, default=DEFAULT_DATE)
    parser.add_argument("--oof-csv", type=Path, default=None)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--input-bundle", type=Path,
                        help="Read the two configured input ZIPs from the packaged run data")
    parser.add_argument("--skip-mp4", action="store_true")
    parser.add_argument("--skip-keyframes", action="store_true", help="Leave existing keyframe PNGs untouched")
    args = parser.parse_args(argv)

    en = args.lang == "en"
    if en and args.skip_mp4:
        parser.error("--lang en exports the MP4 and its first-frame poster")
    if args.out_dir is None:
        args.out_dir = OUT_DIR / "figures_en" if en else OUT_DIR
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    paths = (
        replace(cfg.paths, gp_pred_override_csv=args.oof_csv)
        if args.oof_csv is not None
        else cfg.paths
    )
    bundle = args.input_bundle
    if en and bundle is None and paths.hw8_zip.parent.name == "restricted_zgc_data":
        bundle = ROOT_DIR.parent / "sim_cfa_运行数据包_20261204.zip"
    if bundle is None:
        ds = load_dataset(paths)
        gp_lonlat, raw_paths = _load_geometry(paths.hw8_zip, ds)
    else:
        # Read the distributed copies without accessing the frozen input directory.
        with TemporaryDirectory(dir=args.out_dir) as tmp, zipfile.ZipFile(bundle) as archive:
            copies = {}
            for field in ("hw8_zip", "group3_zip"):
                original = getattr(paths, field)
                copy = Path(tmp) / original.name
                copy.write_bytes(archive.read(f"{original.parent.name}/{original.name}"))
                copies[field] = copy
            packed_paths = replace(paths, **copies)
            ds = load_dataset(packed_paths)
            gp_lonlat, raw_paths = _load_geometry(packed_paths.hw8_zip, ds)
    lon0 = float(gp_lonlat[:, 0].mean())
    lat0 = float(gp_lonlat[:, 1].mean())
    gp_xy = _lonlat_to_km(gp_lonlat, lon0, lat0)
    path_xy_map = {
        p_idx: (_lonlat_to_km(pts, lon0, lat0), dists)
        for p_idx, (pts, dists) in raw_paths.items()
    }

    sim = _simulate_detailed_day(ds, args.date, cfg)
    mp4_info: dict | None = None
    if en:
        mp4_path = args.out_dir / f"cfa_route_{args.date}_en.mp4"
        mp4_info = _english_video(ds, sim, gp_xy, path_xy_map, cfg, mp4_path)
    elif not args.skip_mp4:
        mp4_path = args.out_dir / f"cfa_route_{args.date}.mp4"
        mp4_info = _render_mp4(ds, sim, gp_xy, path_xy_map, cfg, mp4_path)
    if not en and not args.skip_mp4 and not args.skip_keyframes:
        import cv2
        from PIL import Image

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

    html_info = None if en else _build_interactive_html(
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
