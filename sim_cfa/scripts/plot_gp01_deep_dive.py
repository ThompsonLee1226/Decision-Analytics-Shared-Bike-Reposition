"""Build the GP01 trip-chain, dispatch-throughput and counterfactual figure."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-json", action="store_true",
                        help="redraw from gp01_deep_dive_summary.json without reading raw inputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sim_cfa.config import load_config  # noqa: E402
from sim_cfa.data import _read_zip_csv, load_dataset  # noqa: E402
from sim_cfa.environment import generate_realization  # noqa: E402
from sim_cfa.policy import RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

OUTPUT = ROOT / "outputs"
CACHE = OUTPUT / "gp01_deep_dive_summary.json"
FIGURE = OUTPUT / "figures" / "11_gp01_deep_dive_bottleneck.png"
ORDERS = ROOT.parent / "数据" / "dataset_train_20260921_lsz.csv"
HUB_CONFIG = ROOT / "configs" / "tuned_hub.yaml"
OOF = OUTPUT / "gp_oof_predictions.csv"
LOCKED = OUTPUT / "fold3_locked_test.csv"
START, SPLIT, END = 390, 510, 630  # minutes since midnight
FOLD = ("2026-05-06", "2026-05-22")
DESTINATIONS = ("Patch", "GP05", "GP09", "GP19", "GP17", "GP12", "GP08")
SOURCES = ("GP19", "GP05", "GP09", "GP26")
FATES = ("no_continuation", "continued_without_return_before_cutoff", "returned_gp01")
BASE, ORACLE, LARGE, NIGHT = ("CoreHub_OOF", "CoreHub_Oracle", "CoreHub_Q30", "CoreHub_GP01+60")
INK, BLUE, TEAL, ORANGE, GRID = "#1e293b", "#285883", "#188174", "#c45627", "#e2e8f0"


def clock(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def order_window(dates, cell_to_gp, patch_cells):
    cols = ["action_dt", "bike_id", "order_id", "start_time", "end_time",
            "start_geohash", "end_geohash"]
    blocks = []
    for chunk in pd.read_csv(ORDERS, usecols=cols, dtype="string", chunksize=250_000):
        date = pd.to_datetime(chunk.action_dt).dt.strftime("%Y-%m-%d")
        block = chunk.loc[date.isin(dates)].copy()
        if block.empty:
            continue
        start = pd.to_datetime(block.start_time)
        if start.isna().any():
            raise ValueError("Missing trip start time on a study date")
        midnight = start.dt.normalize()
        start_min = (start - midnight).dt.total_seconds() / 60
        block = block.loc[(start_min >= START) & (start_min < END)].copy()
        end = pd.to_datetime(block.end_time)
        if (block[["bike_id", "order_id", "start_geohash", "end_geohash"]].isna().any().any()
                or end.isna().any() or (end < start.loc[block.index]).any()):
            raise ValueError("Morning order has missing identity, missing cell or invalid end")
        dest = block.end_geohash.map(cell_to_gp)
        dest = dest.fillna(block.end_geohash.isin(patch_cells).map({True: "Patch", False: "Other"}))
        blocks.append(pd.DataFrame({
            "date": date.loc[block.index], "bike_id": block.bike_id, "order_id": block.order_id,
            "start_min": start_min.loc[block.index],
            "end_min": (end - midnight.loc[block.index]).dt.total_seconds() / 60, "dest": dest,
            "outbound": block.start_geohash.map(cell_to_gp).eq("GP01") & dest.ne("GP01"),
        }))
    return pd.concat(blocks, ignore_index=True)


def follow_bikes(trips):
    """A subsequent departure must follow the focal drop-off; return needs an observed arrival."""
    keys = ["date", "bike_id"]
    relevant = trips.loc[trips.outbound, keys].drop_duplicates()
    order = [*keys, "start_min", "end_min", "order_id"]
    chains = trips.merge(relevant, on=keys, validate="many_to_one").sort_values(
        order, ignore_index=True,
    )
    if chains.duplicated(order).any():
        raise ValueError("Duplicate trip ordering key including order_id")
    codes = np.full(len(chains), -1, dtype=int)
    for _, ride in chains.groupby(keys, sort=False):
        start, end = ride.start_min.to_numpy(), ride.end_min.to_numpy()
        focal = np.flatnonzero(ride.outbound)
        next_idx = np.maximum(focal + 1, np.searchsorted(start, end[focal], side="left"))
        returns = np.flatnonzero(ride.dest.eq("GP01").to_numpy() & (end < END))
        has_return = np.searchsorted(returns, next_idx) < len(returns)
        codes[ride.index.to_numpy()[focal]] = np.where(has_return, 2, (next_idx < len(ride)))
    out = chains.loc[chains.outbound].copy()
    out["fate"] = np.asarray(FATES)[codes[out.index]]
    out["period"] = np.where(out.start_min < SPLIT, "early", "peak")
    return out


def trip_summary(ds, hw8):
    gp = _read_zip_csv(hw8, "gp_membership.csv")
    patch = _read_zip_csv(hw8, "02_patch成员格表.csv")
    membership = gp[["网格Geohash8", "GP名称"]].drop_duplicates()
    lookup = membership.set_index("网格Geohash8", verify_integrity=True)["GP名称"]
    trips = order_window(ds.dates, lookup, set(patch["geohash8"]) - set(lookup.index))
    if set(trips.date) != set(ds.dates):
        raise ValueError("Order window does not cover all study dates")
    out = follow_bikes(trips)
    fate = out.fate.value_counts().reindex(FATES, fill_value=0)
    dest = out.groupby(["period", "dest"]).size().unstack(fill_value=0)
    count = len(out)
    if not count or count != int(trips.outbound.sum()) or int(dest.to_numpy().sum()) != count:
        raise ValueError("Inconsistent GP01 outbound denominators")
    centers = gp.drop_duplicates("GP名称").set_index("GP名称")
    lon, lat = centers.loc[["GP01", "GP05"], ["root中心经度_GCJ02", "root中心纬度_GCJ02"]].T.values
    bearing = np.degrees(np.arctan2(np.diff(lon)[0] * np.cos(np.radians(lat.mean())),
                                    np.diff(lat)[0])) % 360
    periods = {}
    for key in ("early", "peak"):
        counts = dest.loc[key]
        n = int(counts.sum())
        gp_counts = counts[counts.index.isin(ds.gp_ids)]
        periods[key] = {"n": n, "count": counts.to_dict(), "pct": (100 * counts / n).to_dict(),
                        "gp05_rank_among_gps": int(1 + (gp_counts > counts.get("GP05", 0)).sum())}
    daily = out.groupby(["date", "period", "dest", "fate"]).size().reset_index(name="n")
    return {
        "dates": list(ds.dates), "n_outbound": count, "fate_counts": fate.to_dict(),
        "fate_pct": (100 * fate / count).to_dict(), "periods": periods,
        "outbound_ending_after_cutoff": int((out.end_min > END).sum()),
        "gp05_bearing_deg_from_gp01": float(bearing), "daily_counts": daily.to_dict("records"),
        "cohort": "All GP01 to non-GP01 departures, including unmapped destinations; "
                  "period splits use departure time, [06:30,08:30) and [08:30,10:30).",
        "fate_rule": "Sort by date, bike_id, start_min, end_min, then order_id (string). "
                     "Count later starts at/after focal end and before 10:30. A later GP01 "
                     "arrival counts as a return only before 10:30 (end_min < 630). "
                     "If a bike continues but never returns before cutoff, classify it in the "
                     "middle group, including GP01 arrivals at or after 10:30.",
        "spatial_rule": "GP membership takes precedence over roadside Patch; Other is unmapped.",
        "gp05_context": "Office district designation from the brief; bearing from GP root cells.",
    }


def shuttle_limits(ds, ops):
    g = ds.gp_to_idx["GP01"]
    routes = {}
    for name in SOURCES:
        j = ds.gp_to_idx[name]
        outbound, inbound = ds.arc_travel_time[g, j], ds.arc_travel_time[j, g]
        handling = 2 * ops.vehicle_capacity * ops.tau_n
        cycle = float(outbound + inbound + handling)
        routes[name] = {
            "out_min": float(outbound), "back_min": float(inbound), "handling_min": handling,
            "cycle_min": cycle,
            "bikes_per_slot": ops.slot_duration_min * ops.vehicle_capacity / cycle,
        }
    return routes


def replay_summary(ds, cfg):
    g = ds.gp_to_idx["GP01"]
    days = [(i, d) for i, d in enumerate(ds.dates) if FOLD[0] <= d <= FOLD[1]]
    if len(days) != 14:
        raise ValueError(f"Expected 14 locked dates, found {len(days)}")
    locked = pd.read_csv(LOCKED)
    locked = locked.loc[(locked.policy_label == "Tuned_CoreHub_CFA")
                        & (locked.forecast_source == "oof")
                        & (locked["mode"] == "historical_replay")
                        & (locked.replication == 0)].set_index("date", verify_integrity=True)
    if set(locked.index) != {d for _, d in days}:
        raise ValueError("Locked reference episodes disagree with Fold 3 dates")
    ops = cfg.operations
    initial = ds.gp_initial.copy()
    initial[g] += 60
    if initial[g] > ds.gp_capacity[g]:
        raise ValueError("GP01+60 would exceed the station capacity")
    # Keep the starting truck payload constant when enlarging its capacity.
    large = replace(ops, vehicle_capacity=30,
                    initial_empty_slots=30 - (ops.vehicle_capacity - ops.initial_empty_slots))
    scenarios = {
        BASE: (ds, cfg), ORACLE: (replace(ds, gp_pred_dep=ds.gp_act_dep,
                                         gp_pred_arr=ds.gp_act_arr), cfg),
        LARGE: (ds, replace(cfg, operations=large)), NIGHT: (replace(ds, gp_initial=initial), cfg),
    }
    policies = {k: RollingCFAPolicy(data, c.operations, c.depot, c.cfa)
                for k, (data, c) in scenarios.items()}
    episodes, slots = [], []
    for i, date in days:
        real = generate_realization(ds, i, 0, cfg)
        for label, (data, c) in scenarios.items():
            m, _, trace = run_episode_detailed(data, i, real, policies[label], c, False)
            if m.conservation_residual != 0:
                raise AssertionError(f"{date} {label}: bike balance {m.conservation_residual}")
            unmet = trace.slot_unmet()[:, g]
            n = int(unmet.sum())
            episodes.append({
                "date": date, "scenario": label, "gp01_unmet": n,
                "other_unmet": m.unmet_gp_demand - n, "demand": m.total_gp_demand,
                "satisfied": m.satisfied_gp_demand, "service_pct": 100 * m.service_rate,
                "conservation_residual": m.conservation_residual,
            })
            if label != BASE:
                continue
            ref = locked.loc[date]
            np.testing.assert_array_equal(
                [n, m.unmet_gp_demand - n, m.total_gp_demand, m.satisfied_gp_demand],
                [ref.gp01_unmet, ref.non_gp01_unmet, ref.total_demand, ref.satisfied],
                err_msg=f"{date}: CoreHub OOF historical replay differs from locked reference",
            )
            dep = trace.slot_demand()[:, g]
            arr = real.gp_supply[:, g].reshape(ops.n_slots, trace.bins_per_slot).sum(axis=1)
            inv = trace.gp_inv_bins[::trace.bins_per_slot, g]
            rep = trace.slot_reposition()[:, g]
            overflow = trace.gp_overflow_bins[:, g].reshape(ops.n_slots, -1).sum(axis=1)
            np.testing.assert_array_equal(np.diff(inv), arr - dep + unmet + rep - overflow,
                                          err_msg=f"{date}: GP01 slot balance")
            for s in range(ops.n_slots):
                slots.append({"date": date, "slot": s, "dep": int(dep[s]), "arr": int(arr[s]),
                              "drain": int(dep[s] - arr[s]), "rep": int(rep[s]),
                              "unmet": int(unmet[s]), "overflow": int(overflow[s]),
                              "inv_start": int(inv[s]), "inv_end": int(inv[s+1])})
    frame = pd.DataFrame(episodes)
    means = frame.groupby("scenario")[["gp01_unmet", "other_unmet", "service_pct"]].mean()
    for metric in ("gp01_unmet", "other_unmet", "service_pct"):
        means["change_" + metric] = means[metric] - means.at[BASE, metric]
    means["change_gp01_pct"] = 100 * means.change_gp01_unmet / means.at[BASE, "gp01_unmet"]
    slot_means = pd.DataFrame(slots).drop(columns="date").groupby("slot").mean()
    routes = shuttle_limits(ds, ops)
    rates = [r["bikes_per_slot"] for r in routes.values()]
    focus = slot_means.loc[int((570 - START) / ops.slot_duration_min)]
    bottleneck = {
        "window": ["09:30", "10:00"],
        "share_of_shift_gp01_unmet_pct": 100 * focus.unmet / slot_means.unmet.sum(),
        "drain_over_net_delivery": float(focus.drain / focus.rep) if focus.rep else None,
        "shuttle_limit_range": [min(rates), max(rates)],
        "net_delivery_pct_of_mean_shuttle_limit": 100 * focus.rep / np.mean(rates),
    }
    return {
        "dates": [d for _, d in days], "episodes": episodes, "means": means.to_dict("index"),
        "daily_slots": slots, "slot_means": slot_means.reset_index().to_dict("records"),
        "bottleneck": bottleneck, "routes": routes, "gp01_capacity": int(ds.gp_capacity[g]),
        "gp01_initial": int(ds.gp_initial[g]), "gp01_night_initial": int(initial[g]),
        "operations": asdict(ops), "depot": asdict(cfg.depot), "cfa": asdict(cfg.cfa),
        "environment": asdict(cfg.environment), "replication": 0,
        "max_abs_conservation_residual": int(frame.conservation_residual.abs().max()),
        "service_definition": "Arithmetic mean of daily all-GP satisfied / all-GP demand (%)",
        "scenario_changes": {BASE: "OOF GP forecasts", ORACLE: "Actual GP half-hour arrivals and "
                             "departures as policy rates only", LARGE: asdict(large),
                             NIGHT: "Add 60 bikes to GP01 initial inventory only; fleet +60"},
        "drain_definition": "Net demand = requested departures minus arrivals, before unmet demand.",
        "limit_definition": "One Q=20 vehicle on a steady single-route full-load shuttle; "
                            "bikes per slot = "
                            "slot_min * Q / (out_min + back_min + 2 * Q * tau_n).",
    }


def compute():
    cfg = load_config(HUB_CONFIG)
    cfg = replace(cfg, paths=replace(cfg.paths, gp_pred_override_csv=OOF),
                  environment=replace(cfg.environment, mode="historical_replay"))
    ds = load_dataset(cfg.paths)
    if (len(ds.dates) != 57 or cfg.operations.n_slots != 8
            or cfg.operations.slot_duration_min != 30 or cfg.operations.vehicle_capacity != 20):
        raise ValueError("Expected the 57-day, eight half-hour, Q20 baseline")
    paths = (ORDERS, cfg.paths.hw8_zip, cfg.paths.group3_zip, HUB_CONFIG, OOF, LOCKED)
    return {"sources": [p.relative_to(ROOT.parent).as_posix() for p in paths],
            "orders": trip_summary(ds, cfg.paths.hw8_zip), "replay": replay_summary(ds, cfg)}


def heading(ax, letter, title, detail):
    ax.set_axis_off()
    ax.text(0, .79, f"{letter}   {title}", fontsize=15, weight="bold", color=INK)
    ax.text(0, .24, detail, fontsize=10, color="#475569")


def notes(ax, lines):
    ax.set_axis_off()
    ax.plot([0, 1], [1, 1], transform=ax.transAxes, lw=.8, color=GRID)
    for i, line in enumerate(lines):
        ax.text(0, .87 - i * .195, line, transform=ax.transAxes, va="top",
                fontsize=9.3, color=INK if i == 0 else "#475569", weight="bold" if i == 0 else None)


def destinations_panel(fig, grid, orders):
    sub = grid.subgridspec(4, 1, height_ratios=(.62, 1.06, 3.12, 1.25), hspace=.22)
    heading(fig.add_subplot(sub[0]), "A", "离开 GP01 的车去了哪里？",
            f"{len(orders['dates'])} 个工作日  ·  {orders['n_outbound']:,} 笔离站订单")
    band = fig.add_subplot(sub[1])
    band.set(xlim=(0, 100), ylim=(0, 1))
    band.set_axis_off()
    left = 0
    for i, (key, color, title) in enumerate(zip(
        FATES, (BLUE, "#8eabc3", TEAL),
        ("截至 10:30 无续骑", "有续骑但10:30前未回GP01", "10:30 前骑回 GP01"),
    )):
        pct = orders["fate_pct"][key]
        band.barh(.84, pct, left=left, height=.18, color=color, edgecolor="white", linewidth=.6)
        left += pct
        x = (i + .5) * 100 / 3
        band.text(x, .49, f"{pct:.1f}%", ha="center", color=color, fontsize=14, weight="bold")
        band.text(x, .19, title, ha="center", color=INK, fontsize=9)
    ax = fig.add_subplot(sub[2])
    pos = np.arange(len(DESTINATIONS))
    peak = orders["periods"]["peak"]
    early = orders["periods"]["early"]
    highest = 0
    for period, dy, color, label in ((early, -.17, "#94abc1", "06:30–08:30"),
                                     (peak, .17, BLUE, "08:30–10:30")):
        values = [period["pct"].get(k, 0.) for k in DESTINATIONS]
        bars = ax.barh(pos + dy, values, .29, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        highest = max(highest, max(values))
    ax.set_xlim(0, highest * 1.22)
    ax.set_yticks(pos, ["路边 Patch", *DESTINATIONS[1:]])
    ax.invert_yaxis()
    ax.set_xlabel("占当时段全部 GP01 离站订单（%）")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=.7)
    angle = orders["gp05_bearing_deg_from_gp01"]
    direction = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")[int((angle+22.5)//45) % 8]
    notes(fig.add_subplot(sub[3]), [
        f"{direction}侧写字楼片区 GP05，高峰期在各 GP 落点中排第 {peak['gp05_rank_among_gps']}。",
        f"路边 Patch 落点占比   早段 {early['pct'].get('Patch', 0):.1f}%"
        f"   高峰 {peak['pct'].get('Patch', 0):.1f}%。",
        "按出发时间分段。分母包含其他落点，图中只列七处。",
        "按同日同车追踪。无续骑含 10:30 时首程仍在途的订单。",
        "首次续骑回到 GP01 时若已到 10:30，仍计入中组。",
    ])


def flow_panel(fig, grid, replay):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sub = grid.subgridspec(4, 1, height_ratios=(.62, .81, 3.37, 1.25), hspace=.22)
    heading(fig.add_subplot(sub[0]), "B", "为什么 09:30 仍然缺车？",
            "锁定 Fold 3  ·  CoreHub 历史回放  ·  GP01 每日均值")
    key_ax = fig.add_subplot(sub[1])
    key_ax.set_axis_off()
    handles = [Patch(color=BLUE, label="净需求 (借−还)"), Patch(color=TEAL, label="实际净投车"),
               Line2D([], [], color=ORANGE, marker="o", label="未满足需求"),
               Patch(facecolor="#e4e9ed", edgecolor="#64748b", label="单车(Q=20)满载往返吞吐参考带")]
    key_ax.legend(handles=handles, loc="center left", ncol=2, frameon=False,
                  columnspacing=1.3, handlelength=1.6, fontsize=9)
    ax = fig.add_subplot(sub[2])
    slots = pd.DataFrame(replay["slot_means"]).set_index("slot")
    x = slots.index.to_numpy()
    width = replay["operations"]["slot_duration_min"]
    starts = START + width * x
    focus, surge = (int(np.flatnonzero(starts == m)[0]) for m in (570, 510))
    bottleneck = replay["bottleneck"]
    low, high = bottleneck["shuttle_limit_range"]
    ax.axvspan(focus-.47, focus+.47, color="#fff1e6", zorder=0)
    ax.axhspan(low, high, color="#e4e9ed", zorder=1)
    for edge in (low, high):
        ax.axhline(edge, color="#697887", ls="--", lw=.8, zorder=1.1)
    ax.bar(x-.18, slots.drain, .34, color=BLUE, zorder=2)
    ax.bar(x+.18, slots.rep, .34, color=TEAL, zorder=2)
    ax.plot(x, slots.unmet, color=ORANGE, marker="o", lw=2.1, ms=4.8, zorder=3)
    ax.axhline(0, color="#64748b", lw=.8)
    ax.set_xticks(x, [clock(t) for t in starts], fontsize=9)
    ax.set_xlim(-.55, len(x)-.45)
    ax.margins(y=.17)
    ax.set_ylabel("辆 / 半小时")
    ax.set_xlabel("时槽起点")
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.annotate(f"{slots.at[surge, 'drain']:.1f}", (surge-.18, slots.at[surge, "drain"]),
                xytext=(0, 5), textcoords="offset points", ha="center", color=BLUE, weight="bold")
    f, s = slots.loc[focus], slots.loc[surge]
    ax.annotate(f"{f.unmet:.1f}", (focus, f.unmet), xytext=(0, 12), textcoords="offset points",
                ha="center", color=ORANGE, weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    multiple = bottleneck["drain_over_net_delivery"]
    ratio = f"{multiple:.1f} 倍" if multiple is not None else "无净投车"
    share = bottleneck["share_of_shift_gp01_unmet_pct"]
    utilization = bottleneck["net_delivery_pct_of_mean_shuttle_limit"]
    notes(fig.add_subplot(sub[3]), [
        f"09:30–10:00 缺 {f.unmet:.1f} 辆，占全班次缺车量 {share:.1f}%。",
        f"净需求 {f.drain:.1f} 辆，净投 {f.rep:.1f} 辆，二者之比为 {ratio}。",
        f"06:30 初存 {replay['gp01_initial']} 辆，08:30 前净投 {slots.rep[starts < SPLIT].sum():.1f} 辆。",
        f"08:30–09:00 洪峰将库存从 {s.inv_start:.1f} 辆推至 {s.inv_end:.1f} 辆。",
        f"满载四线 {low:.1f}–{high:.1f} 辆/半小时，净投达均值的"
        f" {utilization:.0f}%。",
    ])


def interventions_panel(fig, grid, replay):
    from matplotlib.patches import Patch

    sub = grid.subgridspec(4, 1, height_ratios=(.62, .81, 3.37, 1.25), hspace=.22)
    heading(fig.add_subplot(sub[0]), "C", "哪种干预能减少残余缺口？",
            f"{len(replay['dates'])} 天配对历史回放  ·  同日共用相同需求与到达")
    legend = fig.add_subplot(sub[1])
    legend.set_axis_off()
    handles = [Patch(color=ORANGE, label="GP01 缺车"), Patch(color=BLUE, label="非 GP01 缺车")]
    legend.legend(handles=handles, loc="center left", frameon=False, ncol=2, fontsize=9)
    chart = sub[2].subgridspec(1, 2, width_ratios=(3.25, 1.05), wspace=.05)
    ax = fig.add_subplot(chart[0])
    table = fig.add_subplot(chart[1], sharey=ax)
    table.set_axis_off()
    table.set_xlim(0, 1)
    table.text(.5, 1.01, "全网服务率", transform=table.transAxes, ha="center", fontsize=9)
    m = replay["means"]
    ax.set_ylim(3.6, -.76)
    ax.set_yticks([])
    ax.set_xlabel("日均未满足需求（辆）")
    ax.grid(axis="x", color=GRID, lw=.7)
    for y, (key, label) in enumerate(((BASE, "OOF 基准"), (ORACLE, "Oracle 实测速率"),
                                      (LARGE, "Q30 大车"), (NIGHT, "GP01 初存 +60"))):
        row = m[key]
        a, b = row["gp01_unmet"], row["other_unmet"]
        ax.text(0, y-.27, label, va="bottom", fontsize=9, weight="bold", color=INK)
        for left, value, color in ((0, a, ORANGE), (a, b, BLUE)):
            ax.barh(y, value, .42, left=left, color=color)
            ax.text(left + value/2, y, f"{value:.1f}", va="center", ha="center",
                    color="white", fontsize=9, weight="bold")
        rate = row["service_pct"]
        table.text(.5, y-.07, f"{rate:.1f}%", ha="center", va="center", weight="bold", fontsize=12)
        delta = "基准" if key == BASE else f"{row['change_service_pct']:+.1f} pp"
        table.text(.5, y+.18, delta, ha="center", va="center", fontsize=9, color="#475569")
    oracle, night = m[ORACLE], m[NIGHT]
    n, cap = replay["gp01_night_initial"], replay["gp01_capacity"]
    notes(fig.add_subplot(sub[3]), [
        f"Oracle 的 GP01 缺车变化 {oracle['change_gp01_unmet']:+.1f} 辆，"
        f"其余站 {oracle['change_other_unmet']:+.1f} 辆。",
        f"夜间预置使 GP01 缺车变化 {night['change_gp01_pct']:+.1f}%，"
        f"全网服务率 {night['service_pct']:.1f}%。",
        f"静态夜间预置仅改变初始快照，全网初始车数增加 60 辆。",
        f"GP01 开班库存 {n}/{cap} 辆，占站点容量 {100*n/cap:.1f}%。",
        "Oracle 使用实测半小时率。服务率为逐日服务率的均值。",
    ])


def render(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_phase4_figures import _set_style

    with plt.rc_context():
        _set_style()
        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                             "axes.axisbelow": True, "font.size": 10})
        fig = plt.figure(figsize=(21, 8))
        grid = fig.add_gridspec(1, 3, left=.045, right=.987, bottom=.07, top=.94,
                                width_ratios=(1, 1.15, 1.08), wspace=.18)
        destinations_panel(fig, grid[0], summary["orders"])
        flow_panel(fig, grid[1], summary["replay"])
        interventions_panel(fig, grid[2], summary["replay"])
        fig.text(.045, .025,
                 "单车(Q=20)满载往返吞吐参考带按 GP01 与 GP19、GP05、GP09、GP26 的逐线往返计算，"
                 "往返路程和两端装卸均计时，假定供车充足且没有等待。",
                 fontsize=9, color="#475569")
        try:
            FIGURE.parent.mkdir(exist_ok=True)
            fig.savefig(FIGURE, dpi=300, facecolor="white")
        finally:
            plt.close(fig)


def main(reuse):
    if reuse:
        summary = json.loads(CACHE.read_text(encoding="utf-8"))
    else:
        summary = compute()
        CACHE.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
                         encoding="utf-8")
    render(summary)


if __name__ == "__main__":
    main(args.reuse_json)
