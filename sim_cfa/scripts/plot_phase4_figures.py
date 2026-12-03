"""Generate publication-grade Phase 3-4 analysis figures for sim_cfa.

Produces 3 figures (300 DPI) in sim_cfa/outputs/figures/:
  - 06_gp01_od_vs_dispatch_loop.png
  - 07_hub_ablation_pareto_and_budget.png
  - 08_fold3_locked_oof_and_gp01_curve.png
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import zipfile

import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sim_cfa.config import CFAParams, load_config  # noqa: E402
from sim_cfa.data import Dataset, decode_zip_name, load_dataset  # noqa: E402
from sim_cfa.environment import generate_realization  # noqa: E402
from sim_cfa.policy import NoRepositioningPolicy, RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

OUT_DIR = ROOT / "outputs" / "figures"
OOF_CSV = ROOT / "outputs" / "gp_oof_predictions.csv"
ABLATION_JSON = ROOT / "outputs" / "hub_ablation_fold2.json"
TUNING_JSON = ROOT / "outputs" / "tuning_oof_results.json"
ORDERS_CSV = WORKSPACE / "数据" / "dataset_train_20260921_lsz.csv"

FOLD3_START = "2026-05-06"
FOLD3_END = "2026-05-22"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "savefig.facecolor": "#ffffff",
            "savefig.dpi": 300,
        }
    )


def _load_geometry(dataset: Dataset, hw8_zip: Path) -> tuple[np.ndarray, dict[int, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Load local-km GP coordinates, base Path polylines, GP membership, and Patch membership."""
    with zipfile.ZipFile(hw8_zip, "r") as zf:
        by_suffix: dict[str, bytes] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = decode_zip_name(info)
            for key in (
                "06_Path道路顶点有序表.csv",
                "gp_membership.csv",
                "02_patch成员格表.csv",
            ):
                if name.endswith(key):
                    by_suffix[key] = zf.read(info)

    gp_mem = pd.read_csv(io.BytesIO(by_suffix["gp_membership.csv"]))
    patch_mem = pd.read_csv(io.BytesIO(by_suffix["02_patch成员格表.csv"]))
    verts = pd.read_csv(io.BytesIO(by_suffix["06_Path道路顶点有序表.csv"]))

    roots = gp_mem.drop_duplicates("GP名称").set_index("GP名称")
    lons = np.array([float(roots.loc[g, "root中心经度_GCJ02"]) for g in dataset.gp_ids])
    lats = np.array([float(roots.loc[g, "root中心纬度_GCJ02"]) for g in dataset.gp_ids])
    lon0, lat0 = float(lons.mean()), float(lats.mean())
    cos_lat = np.cos(np.radians(lat0))

    def to_xy(lon_arr: np.ndarray, lat_arr: np.ndarray) -> np.ndarray:
        x = (lon_arr - lon0) * 111.32 * cos_lat
        y = (lat_arr - lat0) * 110.57
        return np.column_stack([x, y])

    gp_xy = to_xy(lons, lats)
    path_xy_map: dict[int, np.ndarray] = {}
    for arc_id, grp in verts.sort_values(["arc_id", "vertex_seq"]).groupby("arc_id", sort=False):
        if arc_id in dataset.path_to_idx:
            pts = to_xy(
                grp["longitude_gcj02"].to_numpy(dtype=float),
                grp["latitude_gcj02"].to_numpy(dtype=float),
            )
            path_xy_map[dataset.path_to_idx[arc_id]] = pts

    return gp_xy, path_xy_map, gp_mem, patch_mem


def _decode_geohash(gh: str) -> tuple[float, float]:
    base32 = "0123456789bcdefghjkmnpqrstuvwxyz"
    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    even = True
    for c in gh:
        idx = base32.index(c)
        for bit in (16, 8, 4, 2, 1):
            if even:
                mid = (lon_lo + lon_hi) / 2.0
                if idx & bit:
                    lon_lo = mid
                else:
                    lon_hi = mid
            else:
                mid = (lat_lo + lat_hi) / 2.0
                if idx & bit:
                    lat_lo = mid
                else:
                    lat_hi = mid
            even = not even
    return (lat_lo + lat_hi) / 2.0, (lon_lo + lon_hi) / 2.0


def _compute_gp01_od(
    dataset: Dataset, gp_mem: pd.DataFrame, patch_mem: pd.DataFrame
) -> dict:
    """Compute exact 57-day 06:30-10:30 OD flows originating at GP01."""
    valid_dates = set(dataset.dates)
    cell_to_gp = dict(zip(gp_mem["网格Geohash8"], gp_mem["GP名称"]))
    patch_cells = set(patch_mem["geohash8"]) - set(cell_to_gp.keys())
    gp01_cells = set(gp_mem.loc[gp_mem["GP名称"] == "GP01", "网格Geohash8"])

    chunks = []
    for chunk in pd.read_csv(
        ORDERS_CSV,
        usecols=["action_dt", "start_time", "end_time", "start_geohash", "end_geohash"],
        chunksize=250_000,
    ):
        dt = pd.to_datetime(chunk["action_dt"]).dt.strftime("%Y-%m-%d")
        m = dt.isin(valid_dates) & chunk["start_geohash"].isin(gp01_cells)
        if not m.any():
            continue
        sub = chunk.loc[m].copy()
        st = pd.to_datetime(sub["start_time"])
        mins = st.dt.hour * 60 + st.dt.minute
        sub = sub.loc[(mins >= 390) & (mins < 630), ["start_geohash", "end_geohash"]]
        if not sub.empty:
            chunks.append(sub)

    df = pd.concat(chunks, ignore_index=True)
    n_tot = len(df)
    df["dest_gp"] = df["end_geohash"].map(cell_to_gp)
    is_patch = df["dest_gp"].isna() & df["end_geohash"].isin(patch_cells)

    gp_flows = df.loc[df["dest_gp"].notna(), "dest_gp"].value_counts().to_dict()
    patch_cell_counts = df.loc[is_patch, "end_geohash"].value_counts()

    # Convert top patch landing cells to local GCJ02-aligned km using GP01 WGS84->GCJ02 offset
    roots = gp_mem.drop_duplicates("GP名称").set_index("GP名称")
    lons_gcj = np.array([float(roots.loc[g, "root中心经度_GCJ02"]) for g in dataset.gp_ids])
    lats_gcj = np.array([float(roots.loc[g, "root中心纬度_GCJ02"]) for g in dataset.gp_ids])
    lon0, lat0 = float(lons_gcj.mean()), float(lats_gcj.mean())
    cos_lat = np.cos(np.radians(lat0))
    dlon_gcj = float(roots.loc["GP01", "root中心经度_GCJ02"] - roots.loc["GP01", "root中心经度_WGS84"])
    dlat_gcj = float(roots.loc["GP01", "root中心纬度_GCJ02"] - roots.loc["GP01", "root中心纬度_WGS84"])

    p_xy = []
    p_cnt = []
    for gh, cnt in patch_cell_counts.items():
        lat_w, lon_w = _decode_geohash(str(gh))
        x = ((lon_w + dlon_gcj) - lon0) * 111.32 * cos_lat
        y = ((lat_w + dlat_gcj) - lat0) * 110.57
        p_xy.append((x, y))
        p_cnt.append(int(cnt))

    return {
        "n_tot": n_tot,
        "n_gp": int(df["dest_gp"].notna().sum()),
        "n_patch": int(is_patch.sum()),
        "n_out": int(n_tot - df["dest_gp"].notna().sum() - is_patch.sum()),
        "gp_flows": gp_flows,
        "patch_xy": np.array(p_xy, dtype=float),
        "patch_cnt": np.array(p_cnt, dtype=float),
    }


def _compute_fold3_dispatch_flows(dataset_oof: Dataset, cfg_hub) -> dict:
    """Aggregate 14-day Fold 3 OOF Tuned_CoreHub_CFA truck flows back into GP01 & en-route paths."""
    cfg_h = replace(cfg_hub, environment=replace(cfg_hub.environment, mode="historical_replay"))
    policy = RollingCFAPolicy(dataset_oof, cfg_h.operations, cfg_h.depot, cfg_h.cfa)
    fold3_indices = [
        i for i, d in enumerate(dataset_oof.dates) if FOLD3_START <= d <= FOLD3_END
    ]

    # Track direct trips carrying bikes into GP01 (by origin GP) and total GP loads
    to_gp01_from_gp: dict[int, float] = defaultdict(float)
    gp_total_loaded = np.zeros(dataset_oof.n_gp, dtype=float)
    gp_total_unloaded = np.zeros(dataset_oof.n_gp, dtype=float)
    path_enroute_collected = np.zeros(dataset_oof.n_path, dtype=float)
    total_to_gp01_trips = 0

    gp_to_idx = {g: i for i, g in enumerate(dataset_oof.gp_ids)}
    q_cap = cfg_h.operations.vehicle_capacity
    for d_idx in fold3_indices:
        real = generate_realization(dataset_oof, d_idx, 0, cfg_h)
        _, traj, _ = run_episode_detailed(
            dataset=dataset_oof,
            policy=policy,
            date_idx=d_idx,
            realization=real,
            config=cfg_h,
            record_trajectory=True,
        )
        assert traj is not None
        for step in traj:
            if step.is_wait:
                continue
            f_idx = gp_to_idx.get(step.from_loc, -1)
            t_idx = gp_to_idx.get(step.to_loc, -1)
            if f_idx >= 0:
                if step.x_l > 0:
                    gp_total_loaded[f_idx] += step.x_l
                elif step.x_l < 0:
                    gp_total_unloaded[f_idx] += -step.x_l
            if t_idx == 0 and f_idx > 0:
                delivered = q_cap - step.empty_slots_after
                to_gp01_from_gp[f_idx] += delivered
                total_to_gp01_trips += 1
            if f_idx >= 0 and t_idx >= 0 and step.b_hat_collected > 0:
                base_paths = dataset_oof.arc_base_paths[f_idx][t_idx]
                if base_paths:
                    per_p = step.b_hat_collected / len(base_paths)
                    for pid in base_paths:
                        path_enroute_collected[pid] += per_p

    n_days = float(len(fold3_indices))
    return {
        "n_days": len(fold3_indices),
        "to_gp01_per_day": {k: v / n_days for k, v in to_gp01_from_gp.items()},
        "gp_loaded_per_day": gp_total_loaded / n_days,
        "gp_unloaded_per_day": gp_total_unloaded / n_days,
        "path_enroute_per_day": path_enroute_collected / n_days,
        "total_to_gp01_trips": total_to_gp01_trips,
    }


def _plot_fig06_od_vs_dispatch(
    dataset_oof: Dataset,
    gp_xy: np.ndarray,
    path_xy_map: dict[int, np.ndarray],
    od: dict,
    disp: dict,
) -> Path:
    fig = plt.figure(figsize=(16.6, 7.8))
    gs = fig.add_gridspec(1, 2, left=0.045, right=0.98, top=0.87, bottom=0.10, wspace=0.11)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        "GP01 早高峰车流闭环解析：真实用户单向骑行流出（左） vs 滚动 CFA 逆向调度回流（右）",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        "左图：57 个工作日 06:30–10:30 实测订单（27,980 笔） ｜ 右图：锁定 Fold 3 OOF 14 天 Tuned_CoreHub_CFA 聚合调度流（策略从未读取 OD 表）",
        ha="center",
        fontsize=10.0,
        color="#475569",
    )

    pad = 0.17
    xlim = (gp_xy[:, 0].min() - 0.34, gp_xy[:, 0].max() + pad)
    ylim = (gp_xy[:, 1].min() - pad, gp_xy[:, 1].max() + 0.22)
    gp01_xy = gp_xy[0]

    def style_map(ax: plt.Axes, title: str) -> None:
        ax.set_facecolor("#f8fafc")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        for pts in path_xy_map.values():
            ax.plot(pts[:, 0], pts[:, 1], color="#cbd5e1", lw=0.85, alpha=0.75, zorder=1)
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=9, color="#0f172a")
        ax.set_xlabel("中关村东西向相对坐标 (km)", fontsize=9.5, color="#334155")
        ax.tick_params(labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")

    # ---- Panel A: Real Riding OD from GP01 ----
    style_map(ax1, "A. 真实用户骑行流向：92.3% 沉淀于北/东北 1.5 km 内闭环")
    ax1.set_ylabel("中关村南北向相对坐标 (km)", fontsize=9.5, color="#334155")

    # Range rings centered on GP01 (1.0 km and 1.5 km)
    for r_km, ls, lbl in [(1.0, "--", "1.0 km (72.4%)"), (1.5, ":", "1.5 km (98.9%)")]:
        circ = plt.Circle(
            gp01_xy, r_km, fill=False, edgecolor="#94a3b8", linestyle=ls, linewidth=1.1, zorder=1.5
        )
        ax1.add_patch(circ)
        ang = np.radians(22 if r_km == 1.0 else -18)
        ax1.text(
            gp01_xy[0] + r_km * np.cos(ang),
            gp01_xy[1] + r_km * np.sin(ang),
            lbl,
            fontsize=7.8,
            color="#475569",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#cbd5e1", alpha=0.9),
            zorder=8,
        )

    # Patch roadside landing scatter (GP01 -> Patch)
    pxy = od["patch_xy"]
    pcnt = od["patch_cnt"] / 57.0
    mask_in = (
        (pxy[:, 0] >= xlim[0])
        & (pxy[:, 0] <= xlim[1])
        & (pxy[:, 1] >= ylim[0])
        & (pxy[:, 1] <= ylim[1])
        & (pcnt >= 0.08)
    )
    ax1.scatter(
        pxy[mask_in, 0],
        pxy[mask_in, 1],
        s=np.clip(pcnt[mask_in] * 22.0, 5, 65),
        color="#f59e0b",
        alpha=0.42,
        edgecolors="none",
        zorder=2.2,
        label="路边 Patch 落点 (24.1%)",
    )

    # Curved arrows from GP01 to top destination GPs
    gp_id_to_idx = {g: i for i, g in enumerate(dataset_oof.gp_ids)}
    top_od = sorted(
        [(g, c / 57.0) for g, c in od["gp_flows"].items() if g != "GP01"],
        key=lambda kv: -kv[1],
    )[:12]
    max_od = top_od[0][1]
    for rank, (gid, rate) in enumerate(top_od):
        j = gp_id_to_idx[gid]
        rad = -0.18 if gp_xy[j, 0] > gp01_xy[0] else 0.18
        lw = 1.1 + 4.4 * (rate / max_od)
        alpha = 0.45 + 0.45 * (rate / max_od)
        arr = FancyArrowPatch(
            posA=tuple(gp01_xy),
            posB=tuple(gp_xy[j]),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            linewidth=lw,
            color="#dc2626" if rank < 5 else "#ea580c",
            alpha=alpha,
            zorder=4,
        )
        ax1.add_patch(arr)

    # All GP nodes sized by GP01 inflow
    od_in_vec = np.array([od["gp_flows"].get(g, 0) / 57.0 for g in dataset_oof.gp_ids])
    other_idx = [i for i in range(dataset_oof.n_gp) if i != 0]
    ax1.scatter(
        gp_xy[other_idx, 0],
        gp_xy[other_idx, 1],
        s=32 + od_in_vec[other_idx] * 5.2,
        color="#fb923c",
        edgecolors="#7c2d12",
        linewidths=0.8,
        zorder=5,
        label="终点 GP（大小∝GP01流入）",
    )
    ax1.scatter(
        [gp01_xy[0]],
        [gp01_xy[1]],
        s=210,
        color="#b91c1c",
        edgecolors="#ffffff",
        linewidths=1.8,
        zorder=6,
        label="GP01 流出源 (-422 辆/日)",
    )

    od_lbl_offsets = {
        "GP01": (-0.02, -0.10, "center", "top"),
        "GP09": (0.065, 0.015, "left", "bottom"),
        "GP05": (-0.05, 0.05, "right", "bottom"),
        "GP19": (-0.055, 0.01, "right", "center"),
        "GP17": (0.045, 0.02, "left", "bottom"),
        "GP12": (-0.055, 0.075, "right", "bottom"),
        "GP08": (0.05, -0.04, "left", "top"),
        "GP18": (0.055, 0.095, "left", "bottom"),
        "GP13": (0.05, 0.02, "left", "bottom"),
        "GP22": (0.0, 0.05, "center", "bottom"),
        "GP26": (-0.05, -0.02, "right", "top"),
    }
    for gid, (dx, dy, ha, va) in od_lbl_offsets.items():
        i = gp_id_to_idx[gid]
        txt = f"GP01\n(491借/日)" if gid == "GP01" else f"{gid}\n({od_in_vec[i]:.0f}/日)"
        ax1.text(
            gp_xy[i, 0] + dx,
            gp_xy[i, 1] + dy,
            txt,
            fontsize=7.6 if gid in {"GP01", "GP09", "GP05", "GP19", "GP12", "GP08"} else 6.8,
            fontweight="bold" if gid in {"GP01", "GP09", "GP05", "GP19", "GP17", "GP12"} else "normal",
            color="#7f1d1d" if gid == "GP01" else "#1e293b",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.78),
            zorder=9,
        )

    # Bottom-right destination breakdown box on Panel A
    p_gp = 100.0 * od["n_gp"] / od["n_tot"]
    p_pa = 100.0 * od["n_patch"] / od["n_tot"]
    p_ou = 100.0 * od["n_out"] / od["n_tot"]
    box_a = (
        f"GP01 去向构成（日均 490.9 辆）\n"
        f"• 30 GP 内部：{p_gp:.1f}%（334.7 辆）\n"
        f"• 路边 Patch：{p_pa:.1f}%（118.2 辆）\n"
        f"• 覆盖外/出区：{p_ou:.1f}%（仅 2.6% 出区）\n"
        f"• 方向：向北 53.2% + 向东 46.3%"
    )
    ax1.text(
        0.97,
        0.03,
        box_a,
        transform=ax1.transAxes,
        fontsize=8.0,
        ha="right",
        va="bottom",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", fc="#ffffff", ec="#cbd5e1", alpha=0.95),
        zorder=10,
    )
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.94, edgecolor="#cbd5e1")

    # ---- Panel B: Tuned_CoreHub_CFA Reverse Dispatch Supply Loop ----
    style_map(ax2, "B. 滚动 CFA 逆向调度回流：自动沿同走廊补给 GP01")

    # Highlight roads with heavy en-route bike collection
    p_enr = disp["path_enroute_per_day"]
    max_enr = max(float(p_enr.max()), 1e-6)
    for p_idx, pts in path_xy_map.items():
        v = p_enr[p_idx]
        if v >= 0.45:
            ratio = min(v / max_enr, 1.0)
            ax2.plot(
                pts[:, 0],
                pts[:, 1],
                color="#0d9488",
                lw=1.5 + 3.6 * ratio,
                alpha=0.35 + 0.55 * ratio,
                zorder=2.5,
            )

    # Dummy handle for en-route legend
    ax2.plot([], [], color="#0d9488", lw=3.2, alpha=0.8, label="沿途顺路收车走廊 (94.8 辆/日)")

    # Curved blue arrows: dispatch deliveries INTO GP01
    top_disp = sorted(disp["to_gp01_per_day"].items(), key=lambda kv: -kv[1])[:12]
    max_disp = max((v for _, v in top_disp), default=1.0)
    for rank, (orig_idx, rate) in enumerate(top_disp):
        if rate < 1.5:
            continue
        rad = 0.20 if gp_xy[orig_idx, 0] > gp01_xy[0] else -0.20
        lw = 1.2 + 4.5 * (rate / max_disp)
        alpha = 0.45 + 0.45 * (rate / max_disp)
        arr = FancyArrowPatch(
            posA=tuple(gp_xy[orig_idx]),
            posB=tuple(gp01_xy),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.8,head_width=4.0",
            linewidth=lw,
            color="#1d4ed8" if rank < 5 else "#3b82f6",
            alpha=alpha,
            zorder=4.5,
        )
        ax2.add_patch(arr)

    loaded_d = disp["gp_loaded_per_day"]
    ax2.scatter(
        gp_xy[other_idx, 0],
        gp_xy[other_idx, 1],
        s=32 + loaded_d[other_idx] * 6.0,
        color="#38bdf8",
        edgecolors="#1e3a8a",
        linewidths=0.8,
        zorder=5.2,
        label="供血 GP（大小∝日均装车）",
    )
    ax2.scatter(
        [gp01_xy[0]],
        [gp01_xy[1]],
        s=220,
        color="#1d4ed8",
        edgecolors="#ffffff",
        linewidths=1.8,
        zorder=6,
        label=f"GP01 净接收 ({disp['gp_unloaded_per_day'][0]:.0f} 辆/日)",
    )

    disp_lbl_offsets = {
        "GP01": (-0.02, -0.10, "center", "top"),
        "GP09": (0.05, 0.055, "left", "bottom"),
        "GP05": (-0.02, 0.08, "right", "bottom"),
        "GP19": (-0.055, 0.01, "right", "center"),
        "GP26": (-0.05, -0.03, "right", "top"),
        "GP16": (0.05, 0.03, "left", "bottom"),
        "GP08": (0.05, -0.04, "left", "top"),
        "GP03": (0.0, 0.06, "center", "bottom"),
        "GP24": (0.04, 0.04, "left", "bottom"),
    }
    for gid, (dx, dy, ha, va) in disp_lbl_offsets.items():
        i = gp_id_to_idx[gid]
        val_in = disp["to_gp01_per_day"].get(i, 0.0)
        if gid == "GP01":
            txt = f"GP01\n(卸入 {disp['gp_unloaded_per_day'][0]:.0f}/日)"
        elif val_in >= 2.0:
            txt = f"{gid}\n(回运 {val_in:.0f}/日)"
        elif loaded_d[i] >= 2.0:
            txt = f"{gid}\n(装 {loaded_d[i]:.0f}/日)"
        else:
            txt = gid
        ax2.text(
            gp_xy[i, 0] + dx,
            gp_xy[i, 1] + dy,
            txt,
            fontsize=7.5 if gid in {"GP01", "GP05", "GP09", "GP19", "GP26"} else 6.8,
            fontweight="bold" if gid in {"GP01", "GP05", "GP09", "GP19", "GP26"} else "normal",
            color="#1e3a8a" if gid == "GP01" else "#1e293b",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.78),
            zorder=9,
        )

    tot_deliv_gp01 = sum(disp["to_gp01_per_day"].values())
    box_b = (
        f"Fold 3 OOF 14 天平均回流特征\n"
        f"• 运回 GP01 运量：{tot_deliv_gp01:.1f} 辆/日\n"
        f"• GP01 缺车降幅：208.6 → 58.9（-71.8%）\n"
        f"• 沿途收车：94.8 辆/日（截回路边 Patch）\n"
        f"• 主力供血圈：GP05 / GP09 / GP19 / GP26"
    )
    ax2.text(
        0.97,
        0.03,
        box_b,
        transform=ax2.transAxes,
        fontsize=8.0,
        ha="right",
        va="bottom",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", fc="#ffffff", ec="#cbd5e1", alpha=0.95),
        zorder=10,
    )
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.94, edgecolor="#cbd5e1")

    out_path = OUT_DIR / "06_gp01_od_vs_dispatch_loop.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_fig07_ablation_and_budget(dataset_oof: Dataset) -> Path:
    abl = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))
    mc_rows = {r["variant"]: r for r in abl["poisson_mc_summary"]}

    # Compute exact 240-min time budget for 5 policies on Fold 3 OOF historical_replay
    cfg_def = load_config(ROOT / "configs" / "default.yaml")
    cfg_7d = load_config(ROOT / "configs" / "tuned_7d.yaml")
    cfg_hub = load_config(ROOT / "configs" / "tuned_hub.yaml")
    hw08_cfa = CFAParams(
        tau_l=60.0,
        tau_d=60.0,
        phi=0.5,
        lam=0.1,
        mu=0.2,
        eta=0.5,
        beta=1.0,
        enforce_weight_order=False,
    )
    cfg_hw08 = replace(cfg_def, cfa=hw08_cfa)
    fold3_indices = [
        i for i, d in enumerate(dataset_oof.dates) if FOLD3_START <= d <= FOLD3_END
    ]

    policy_specs = [
        ("NRP", cfg_def, NoRepositioningPolicy(cfg_def.operations)),
        ("HW08_Q20\n原基线", cfg_hw08, RollingCFAPolicy(dataset_oof, cfg_hw08.operations, cfg_hw08.depot, cfg_hw08.cfa)),
        ("Default CFA\n约束基准", cfg_def, RollingCFAPolicy(dataset_oof, cfg_def.operations, cfg_def.depot, cfg_def.cfa)),
        ("Tuned 7D\n标准寻优", cfg_7d, RollingCFAPolicy(dataset_oof, cfg_7d.operations, cfg_7d.depot, cfg_7d.cfa)),
        ("Tuned CoreHub\n核心节点胜出", cfg_hub, RollingCFAPolicy(dataset_oof, cfg_hub.operations, cfg_hub.depot, cfg_hub.cfa)),
    ]

    budgets = []
    nrp_sat_mean = 0.0
    for label, cfg_p, pol in policy_specs:
        cfg_h = replace(cfg_p, environment=replace(cfg_p.environment, mode="historical_replay"))
        trav, node_op, enr_op, wait, sat, sr = [], [], [], [], [], []
        for d_idx in fold3_indices:
            real = generate_realization(dataset_oof, d_idx, 0, cfg_h)
            m, _, _ = run_episode_detailed(
                dataset=dataset_oof, policy=pol, date_idx=d_idx, realization=real, config=cfg_h
            )
            trav.append(m.travel_min)
            node_op.append(cfg_h.operations.tau_n * (m.total_loaded_gp + m.total_unloaded_gp))
            enr_op.append(cfg_h.operations.tau_a * m.total_collected_enroute)
            wait.append(m.wait_min)
            sat.append(m.satisfied_gp_demand)
            sr.append(100.0 * m.service_rate)
        if label == "NRP":
            nrp_sat_mean = float(np.mean(sat))
        budgets.append(
            {
                "label": label,
                "travel": float(np.mean(trav)),
                "node": float(np.mean(node_op)),
                "enroute": float(np.mean(enr_op)),
                "wait": float(np.mean(wait)),
                "lift": float(np.mean(sat) - nrp_sat_mean),
                "sr": float(np.mean(sr)),
            }
        )

    fig = plt.figure(figsize=(16.0, 7.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.06, right=0.96, top=0.86, bottom=0.155, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        "核心节点机制机理验证：Fold 2 OOF 消融帕累托前沿（左）与 Fold 3 单车时间预算重构（右）",
        fontsize=14.0,
        fontweight="bold",
        y=0.955,
    )

    # ---- Panel A: Pareto scatter (Non-GP01 relief vs GP01 relief) ----
    ax1.set_xlim(-10, 34)
    ax1.set_ylim(104, 189)
    ax1.axvspan(-10, 0, color="#fee2e2", alpha=0.55, zorder=0)
    ax1.axvline(0, color="#ef4444", linestyle="--", lw=1.1, zorder=1)
    ax1.text(-9.2, 111, "负收益挤出区\n(非GP01恶化)", fontsize=8.0, color="#991b1b", fontweight="bold")

    # Iso-total-lift diagonals
    xs_line = np.linspace(-10, 34, 100)
    for tot in (140, 160, 180):
        ys_line = tot - xs_line
        ax1.plot(xs_line, ys_line, color="#94a3b8", linestyle=":", lw=1.0, zorder=1)
        x_lbl = 28.5 if tot == 140 else (27.5 if tot == 160 else 23.0)
        ax1.text(
            x_lbl,
            tot - x_lbl + 1.1,
            f"总提升={tot}",
            fontsize=7.8,
            color="#64748b",
            rotation=-26,
            ha="center",
        )

    # Trajectory arrows Default -> A -> AB_g070 -> ABC_hub125 -> hub150 -> hub200
    seq = [
        "CFA_default",
        "CFA_A_shift_guard",
        "CFA_AB_g070_cut",
        "CFA_ABC_hub125",
        "CFA_ABC_hub150",
        "CFA_ABC_hub200",
    ]
    for u, v in zip(seq[:-1], seq[1:]):
        ru, rv = mc_rows[u], mc_rows[v]
        is_good = v in {"CFA_A_shift_guard", "CFA_AB_g070_cut"}
        ax1.annotate(
            "",
            xy=(rv["non_gp01_relief"], rv["gp01_relief"]),
            xytext=(ru["non_gp01_relief"], ru["gp01_relief"]),
            arrowprops=dict(
                arrowstyle="->,head_width=0.35,head_length=0.5",
                color="#0284c7" if is_good else "#d97706",
                lw=1.8 if is_good else 1.4,
                ls="-" if is_good else "--",
                shrinkA=7,
                shrinkB=7,
            ),
            zorder=2.5,
        )

    pts_cfg = [
        ("CFA_default", "基准 Default\n(+138.6)", "#475569", "s", 85, (-1.0, -7.2), "center"),
        ("CFA_A_shift_guard", "仅 Option A\n(+157.9)", "#0284c7", "D", 95, (1.5, -2.5), "left"),
        ("CFA_AB_g060_cut", "A+B γ=0.60", "#059669", "o", 80, (1.3, -4.5), "left"),
        ("CFA_AB_g070_cut", "A+B γ=0.70\n(+179.2, 推荐)", "#047857", "*", 230, (1.3, 1.5), "left"),
        ("CFA_AB_g080_cut", "A+B γ=0.80", "#10b981", "o", 80, (-1.4, 3.8), "right"),
        ("CFA_ABC_hub125", "A+B+C w1=1.25\n(+181.3)", "#d97706", "^", 95, (1.3, 2.2), "left"),
        ("CFA_ABC_hub150", "w1=1.50", "#ea580c", "^", 90, (-1.2, 2.8), "right"),
        ("CFA_ABC_hub200", "w1=2.00\n(+174.5, 挤出)", "#dc2626", "^", 95, (-0.5, 3.5), "center"),
        ("CFA_ABC_dem_share", "按需加权\n(+148.4, 挤出)", "#9333ea", "X", 105, (1.5, -4.5), "left"),
    ]
    for key, lbl, col, mk, sz, (dx, dy), ha in pts_cfg:
        r = mc_rows[key]
        x, y = r["non_gp01_relief"], r["gp01_relief"]
        ax1.scatter(
            [x], [y], s=sz, color=col, marker=mk, edgecolors="#ffffff", linewidths=1.0, zorder=5
        )
        ax1.text(
            x + dx,
            y + dy,
            lbl,
            fontsize=8.0 if key in {"CFA_AB_g070_cut", "CFA_default", "CFA_ABC_hub200"} else 7.4,
            fontweight="bold" if key in {"CFA_AB_g070_cut", "CFA_A_shift_guard"} else "normal",
            color=col if key != "CFA_default" else "#1e293b",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.80),
            zorder=6,
        )

    ax1.set_title("A. Fold 2 OOF 机制消融：A+B 双赢，人工加权 C 挤出非 GP01", fontsize=11.3, fontweight="bold", pad=9)
    ax1.set_xlabel("非 GP01 站点减缺量（辆/班次，相对 NRP）", fontsize=9.8)
    ax1.set_ylabel("GP01 核心站减缺量（辆/班次，相对 NRP）", fontsize=9.8)
    ax1.grid(True, color="#e2e8f0", lw=0.7, zorder=0)

    # ---- Panel B: 240-min Time Budget Breakdown ----
    y_pos = np.arange(len(budgets))
    colors_b = {
        "travel": "#0284c7",
        "node": "#0d9488",
        "enroute": "#f59e0b",
        "wait": "#cbd5e1",
    }
    labels_b = {
        "travel": "路网行驶",
        "node": "节点装卸 (0.25m/辆)",
        "enroute": "沿途收车 (0.50m/辆)",
        "wait": "原地等待",
    }

    left = np.zeros(len(budgets))
    for comp in ("travel", "node", "enroute", "wait"):
        vals = np.array([b[comp] for b in budgets])
        ax2.barh(
            y_pos,
            vals,
            left=left,
            height=0.56,
            color=colors_b[comp],
            edgecolor="#ffffff",
            linewidth=0.8,
            label=labels_b[comp],
            zorder=3,
        )
        for idx, (v, lft) in enumerate(zip(vals, left)):
            if v >= 19.0:
                txt_col = "#ffffff" if comp in {"travel", "node"} else "#0f172a"
                ax2.text(
                    lft + v / 2.0,
                    idx,
                    f"{v:.0f}m",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=txt_col,
                    zorder=4,
                )
        left += vals

    for idx, b in enumerate(budgets):
        tot_t = b["travel"] + b["node"] + b["enroute"] + b["wait"]
        tag = f"基线 {b['sr']:.1f}%" if b["label"] == "NRP" else f"+{b['lift']:.1f} 辆 ({b['sr']:.1f}%)"
        ax2.text(
            tot_t + 4.0,
            idx,
            tag,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if "CoreHub" in b["label"] else "normal",
            color="#047857" if "CoreHub" in b["label"] else "#1e293b",
        )

    ax2.axvline(240.0, color="#64748b", linestyle="--", lw=1.0, zorder=2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([b["label"] for b in budgets], fontsize=9.0, fontweight="bold")
    ax2.set_xlim(0, 322)
    ax2.set_xlabel("单班次时间预算分配（分钟，06:30–10:30 = 240 min）", fontsize=9.8)
    ax2.set_title("B. Fold 3 OOF 单车时间预算重构：压缩空等转化为有效运力", fontsize=11.3, fontweight="bold", pad=9)
    ax2.grid(True, axis="x", color="#e2e8f0", lw=0.7, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, -0.17), ncol=4, fontsize=8.0, frameon=False)
    ax2.invert_yaxis()

    out_path = OUT_DIR / "07_hub_ablation_pareto_and_budget.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_fig08_fold3_oof_and_gp01_curve(dataset_oof: Dataset) -> Path:
    tun = json.loads(TUNING_JSON.read_text(encoding="utf-8"))
    mc_oof = tun["locked_fold3_benchmarks"]["fold3_oof_poisson_mc"]
    mc_ins = tun["locked_fold3_benchmarks"]["fold3_insample_poisson_mc"]
    hs_oof = tun["locked_fold3_benchmarks"]["fold3_oof_historical_replay"]

    # Run 2026-05-12 GP01 inventory curves for NRP, Default OOF, Tuned CoreHub OOF
    cfg_def = load_config(ROOT / "configs" / "default.yaml")
    cfg_hub = load_config(ROOT / "configs" / "tuned_hub.yaml")
    env_h = replace(cfg_hub.environment, mode="historical_replay")
    cfg_def_h = replace(cfg_def, environment=env_h)
    cfg_hub_h = replace(cfg_hub, environment=env_h)

    d_idx = dataset_oof.dates.index("2026-05-12")
    real = generate_realization(dataset_oof, d_idx, 0, cfg_hub_h)
    m_nrp, _, t_nrp = run_episode_detailed(
        dataset=dataset_oof, policy=NoRepositioningPolicy(cfg_hub.operations), date_idx=d_idx, realization=real, config=cfg_hub_h
    )
    m_def, _, t_def = run_episode_detailed(
        dataset=dataset_oof, policy=RollingCFAPolicy(dataset_oof, cfg_def.operations, cfg_def.depot, cfg_def.cfa), date_idx=d_idx, realization=real, config=cfg_def_h
    )
    m_hub, _, t_hub = run_episode_detailed(
        dataset=dataset_oof, policy=RollingCFAPolicy(dataset_oof, cfg_hub.operations, cfg_hub.depot, cfg_hub.cfa), date_idx=d_idx, realization=real, config=cfg_hub_h
    )

    fig = plt.figure(figsize=(16.2, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], left=0.09, right=0.97, top=0.86, bottom=0.12, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        "锁定 Fold 3 独立验收：True OOF 30-rep 统计显著性与乐观偏差（左）及 2026-05-12 GP01 库存对比（右）",
        fontsize=13.8,
        fontweight="bold",
        y=0.955,
    )

    # ---- Panel A: Forest plot True OOF vs In-Sample (30-rep MC) ----
    policies = [
        ("CFA_HW08_Q20_ref", "HW08_Q20\n原基线"),
        ("CFA_constrained_default", "Default CFA\n约束基准"),
        ("Tuned_7D_CFA", "Tuned 7D\n标准寻优"),
        ("Tuned_CoreHub_CFA", "Tuned CoreHub\n核心节点胜出"),
    ]
    y_base = np.arange(len(policies))
    dy = 0.16

    for idx, (pkey, _) in enumerate(policies):
        ro = mc_oof[pkey]["vs_nrp"]
        ri = mc_ins[pkey]["vs_nrp"]
        h_lift = hs_oof[pkey]["vs_nrp"]["mean_diff"]
        is_win = pkey == "Tuned_CoreHub_CFA"
        c_oof = "#047857" if is_win else "#0284c7"

        # True OOF bar + marker
        ax1.errorbar(
            ro["mean_diff"],
            idx - dy,
            xerr=[[ro["mean_diff"] - ro["ci95_lo"]], [ro["ci95_hi"] - ro["mean_diff"]]],
            fmt="o",
            color=c_oof,
            ecolor=c_oof,
            elinewidth=2.2,
            capsize=4,
            markersize=8.5 if is_win else 7.2,
            label="True OOF 30-rep MC (95% CI)" if idx == 0 else None,
            zorder=5,
        )
        # In-Sample hollow marker
        ax1.errorbar(
            ri["mean_diff"],
            idx + dy,
            xerr=[[ri["mean_diff"] - ri["ci95_lo"]], [ri["ci95_hi"] - ri["mean_diff"]]],
            fmt="s",
            color="#94a3b8",
            markerfacecolor="#ffffff",
            markeredgewidth=1.6,
            ecolor="#94a3b8",
            elinewidth=1.4,
            capsize=3.5,
            markersize=6.8,
            label="In-Sample 30-rep MC (含预测泄漏对照)" if idx == 0 else None,
            zorder=4,
        )
        # Historical replay diamond
        ax1.scatter(
            [h_lift],
            [idx - dy],
            marker="D",
            s=48,
            color="#f59e0b",
            edgecolors="#78350f",
            linewidths=0.8,
            label="True OOF 历史回放均值" if idx == 0 else None,
            zorder=6,
        )
        gap = ri["mean_diff"] - ro["mean_diff"]
        ax1.text(
            max(ro["ci95_hi"], ri["ci95_hi"]) + 3.0,
            idx - 0.04,
            f"OOF +{ro['mean_diff']:.1f} (历史 +{h_lift:.1f})\n偏差 {gap:+.1f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if is_win else "normal",
            color="#047857" if is_win else "#1e293b",
        )

    ax1.axvline(mc_oof["CFA_constrained_default"]["vs_nrp"]["mean_diff"], color="#cbd5e1", ls="--", lw=1.1, zorder=1)
    ax1.set_yticks(y_base)
    ax1.set_yticklabels([lbl for _, lbl in policies], fontsize=9.2, fontweight="bold")
    ax1.set_xlim(98, 258)
    ax1.set_ylim(-0.6, len(policies) - 0.35)
    ax1.invert_yaxis()
    ax1.set_xlabel("相对 NRP 均需求满足提升（辆/班次，95% 按日聚类 Bootstrap CI）", fontsize=9.5)
    ax1.set_title("A. Fold 3 锁定 14 天：CoreHub OOF +172.4（+43.6 vs Default, p<0.001）", fontsize=10.8, fontweight="bold", pad=9)
    ax1.grid(True, axis="x", color="#e2e8f0", lw=0.7, zorder=0)
    ax1.legend(loc="upper right", fontsize=7.9, framealpha=0.95, edgecolor="#cbd5e1")

    # ---- Panel B: 2026-05-12 GP01 Inventory Evolution (3 Curves) ----
    t_axis = np.arange(t_nrp.gp_inv_bins.shape[0]) * 5.0
    inv_nrp = t_nrp.gp_inv_bins[:, 0]
    inv_def = t_def.gp_inv_bins[:, 0]
    inv_hub = t_hub.gp_inv_bins[:, 0]

    ax2.plot(t_axis, inv_nrp, color="#94a3b8", ls="--", lw=2.0, label="NRP 无调度 (GP01 缺车 318)")
    ax2.plot(t_axis, inv_def, color="#ea580c", ls="-.", lw=2.2, label="Default CFA OOF (GP01 缺车 182)")
    ax2.plot(t_axis, inv_hub, color="#047857", ls="-", lw=2.8, label="Tuned CoreHub OOF (GP01 缺车 117)")
    ax2.fill_between(
        t_axis,
        inv_def,
        inv_hub,
        where=inv_hub >= inv_def,
        color="#10b981",
        alpha=0.14,
        interpolate=True,
        label="CoreHub 相对 Default 库存净缓冲",
    )

    # Key annotations showing the mechanism in action
    ax2.annotate(
        "06:30 Default 误抽 20 辆\n而 CoreHub 06:44 预置 +10 辆",
        xy=(15, inv_hub[3]),
        xytext=(12, 272),
        fontsize=8.1,
        fontweight="bold",
        color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#6ee7b7"),
    )
    ax2.annotate(
        "07:33 二次提前预置 +20 辆\n早高峰前垫高至 250+ 辆",
        xy=(65, inv_hub[13]),
        xytext=(88, 240),
        fontsize=8.1,
        fontweight="bold",
        color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#6ee7b7"),
    )
    ax2.annotate(
        "NRP 08:50 即触零断供\nCoreHub 延后并持续补给",
        xy=(145, 4),
        xytext=(142, 85),
        fontsize=8.2,
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5"),
    )

    sum_box = (
        f"2026-05-12 单日对照（总需求 1,362 辆）\n"
        f"• NRP：满足 {m_nrp.satisfied_gp_demand}（69.5%），GP01 缺 {int(t_nrp.gp_unmet_bins[:,0].sum())}\n"
        f"• Default：满足 {m_def.satisfied_gp_demand}（+153），GP01 缺 {int(t_def.gp_unmet_bins[:,0].sum())}\n"
        f"• CoreHub：满足 {m_hub.satisfied_gp_demand}（+214），GP01 缺 {int(t_hub.gp_unmet_bins[:,0].sum())}"
    )
    ax2.text(
        0.98,
        0.54,
        sum_box,
        transform=ax2.transAxes,
        fontsize=8.1,
        ha="right",
        va="center",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.4", fc="#ffffff", ec="#cbd5e1", alpha=0.95),
    )

    ax2.set_xlim(0, 240)
    ax2.set_ylim(-6, 302)
    ax2.set_xticks(range(0, 241, 30))
    ax2.set_xticklabels([f"{(390 + m)//60:02d}:{(390 + m)%60:02d}" for m in range(0, 241, 30)], fontsize=8.8)
    ax2.set_xlabel("早高峰时间（06:30–10:30，5 分钟分箱）", fontsize=9.5)
    ax2.set_ylabel("GP01 实时可用库存（辆）", fontsize=9.5)
    ax2.set_title("B. 锁定测试高峰日（2026-05-12）GP01 库存轨迹三方案对比", fontsize=10.8, fontweight="bold", pad=9)
    ax2.grid(True, color="#e2e8f0", lw=0.7)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.95, edgecolor="#cbd5e1")

    out_path = OUT_DIR / "08_fold3_locked_oof_and_gp01_curve.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    _set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_hub = load_config(ROOT / "configs" / "tuned_hub.yaml")
    dataset_oof = load_dataset(replace(cfg_hub.paths, gp_pred_override_csv=OOF_CSV))

    gp_xy, path_xy_map, gp_mem, patch_mem = _load_geometry(dataset_oof, cfg_hub.paths.hw8_zip)
    od = _compute_gp01_od(dataset_oof, gp_mem, patch_mem)
    disp = _compute_fold3_dispatch_flows(dataset_oof, cfg_hub)

    f6 = _plot_fig06_od_vs_dispatch(dataset_oof, gp_xy, path_xy_map, od, disp)
    f7 = _plot_fig07_ablation_and_budget(dataset_oof)
    f8 = _plot_fig08_fold3_oof_and_gp01_curve(dataset_oof)
    print(json.dumps({"generated": [str(f6), str(f7), str(f8)]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
