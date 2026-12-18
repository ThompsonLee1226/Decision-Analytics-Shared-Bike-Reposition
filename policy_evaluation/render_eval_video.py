"""Render the paired 2026-06-04 real-GP replays, or just one with --scenario."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_policy_real import load_gp_actuals_5min  # noqa: E402
from peval import data_adapter, paths, runner  # noqa: E402
from sim_cfa.config import SimulationConfig  # noqa: E402
from sim_cfa.data import load_dataset  # noqa: E402
from sim_cfa.environment import ExogenousRealization  # noqa: E402
from sim_cfa.policy import RollingCFAPolicy  # noqa: E402
from sim_cfa.simulator import run_episode_detailed  # noqa: E402

sys.path.insert(0, str(paths.REPO_ROOT / "sim_cfa" / "scripts"))
import animate_route as route  # noqa: E402

DATE = "2026-06-04"
REP = 0
MODE = "historical_replay"
OUTPUT = paths.DEFAULT_OUT_DIR / f"videos_{DATE}"
REFERENCE = paths.DEFAULT_OUT_DIR / "eval_init07_retuned_cem_real_historical_replay.csv"
FLOWS = ("gp_demand", "gp_supply", "path_demand", "path_supply")
KEYFRAMES = {260: "0735", 620: "0905", 900: "1015"}


@dataclass(frozen=True)
class Scenario:
    label: str
    base: Path
    policy: Path
    stock: tuple[int, int]


INIT07 = "init07_gp600_path255_cem"
INIT01 = "init01_gp459_path396_cem"
SCENARIOS = {
    INIT07: Scenario(
        "新07",
        paths.DEFAULT_BASE_CONFIG.with_name("default_init07_gp600_path255.yaml"),
        paths.DEFAULT_POLICY_YAML.with_name("tuned_rl_rl_7d_deep_init07.yaml"),
        (600, 255),
    ),
    INIT01: Scenario("原01", paths.DEFAULT_BASE_CONFIG, paths.DEFAULT_POLICY_YAML, (459, 396)),
}


def load_pair() -> tuple[
    dict[str, tuple[data_adapter.RealReplayDataset, SimulationConfig]], ExogenousRealization
]:
    """Keep the observed-date index intact, including days before the rendered day."""
    panel = data_adapter.load_gp_forecast(paths.DEFAULT_GP_FORECAST_CSV)
    dates = [day for day, ok in zip(panel.dates, panel.observed) if ok]
    gp = panel.select(dates)
    if (
        len(dates) != 24
        or dates[0] != "2026-05-25"
        or dates[-1] != "2026-06-26"
        or gp.date_to_idx.get(DATE) != 8
    ):
        raise ValueError(f"Unexpected observed calendar for the CRN seed: {dates}")
    actuals = load_gp_actuals_5min(gp)
    inputs = {}
    realizations = []
    for name, scenario in SCENARIOS.items():
        base = runner.load_main_config(scenario.base)
        cfg = runner.load_main_config(scenario.policy)
        ops = cfg.operations
        if ops != base.operations or (ops.tau_u, ops.slot_duration_min) != (5, 30):
            raise ValueError(f"{name}: incompatible operations for real 5-minute replay")
        topology = load_dataset(base.paths)
        arc = data_adapter.load_arc_forecast(
            paths.DEFAULT_ARC_FORECAST_CSV, dates, topology.path_ids
        )
        ds = data_adapter.build_eval_dataset(topology, gp, arc, path_source="forecast")
        ds = data_adapter.RealReplayDataset(**vars(ds), gp_actuals_5min=actuals)
        stock = int(ds.gp_initial.sum()), int(ds.path_initial.sum())
        if stock != scenario.stock:
            raise ValueError(f"{name}: expected GP/Path {scenario.stock}, got {stock}")
        inputs[name] = ds, cfg
        realization = data_adapter.build_realization(
            ds, ds.date_to_idx[DATE], REP, cfg=cfg, mode=MODE
        )
        realizations.append(realization)

    first, second = realizations
    for field in FLOWS:
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field), err_msg=field)
    np.testing.assert_array_equal(
        np.stack((first.gp_demand, first.gp_supply), axis=-1), actuals[DATE]
    )
    print(f"[CRN] {len(dates)} dates, date_idx={gp.date_to_idx[DATE]}, rep={REP}, flows identical")
    return inputs, first


def reference_row(name: str, ds: data_adapter.RealReplayDataset, cfg: SimulationConfig) -> dict:
    policy = SCENARIOS[name].policy
    if name == INIT07:
        # Preserve the original binary floats, including the last digits of travel_min.
        table = pd.read_csv(REFERENCE, float_precision="round_trip")
        rows = table.loc[
            (table.policy == policy.stem) & (table.date == DATE) & (table.replication == REP)
        ]
        if len(rows) != 1:
            raise ValueError(f"{REFERENCE}: expected one matching row, found {len(rows)}")
        return rows.iloc[0].to_dict()

    spec = runner.load_policy_spec(policy.stem, yaml_path=policy)
    (row,) = runner._evaluate_pair(
        ds.date_to_idx[DATE],
        REP,
        ds,
        cfg,
        [spec],
        MODE,
        initial_overrides=None,
        observed_by_date=dict.fromkeys(ds.dates, True),
    )
    return row


def verify_trace(ds, cfg, real, sim):
    # The player's step log rounds times to 0.01 min. Get full precision and conservation
    # from the simulator and verify that it followed the rendered actions and GP bins.
    cfa = sim["cfa"]
    policy = RollingCFAPolicy(ds, cfg.operations, cfg.depot, cfg.cfa)
    metrics, steps, trace = run_episode_detailed(ds, ds.date_to_idx[DATE], real, policy, cfg)
    for step, log in zip(steps, cfa["steps_log"], strict=True):
        action = step.to_loc, step.x_l, step.x_r_planned, step.b_hat_collected, step.is_wait
        if action != (log["to_gp"], log["x_l"], log["x_r"], log["b_hat"], log["is_wait"]):
            raise ValueError(f"Rendered action differs at epoch {step.epoch}")
    for field in ("gp_inv_bins", "gp_sat_bins", "gp_unmet_bins"):
        np.testing.assert_array_equal(cfa[field], getattr(trace, field), err_msg=field)
    for result in (cfa, sim["nrp"]):
        np.testing.assert_array_equal(
            result["gp_sat_bins"] + result["gp_unmet_bins"], real.gp_demand
        )
    if metrics.conservation_residual != 0:
        raise ValueError(f"Conservation residual {metrics.conservation_residual}")
    return metrics


def simulate(
    name: str, ds: data_adapter.RealReplayDataset, cfg: SimulationConfig, real: ExogenousRealization
) -> tuple[dict, dict]:
    # The route helper hardcodes its training-period generator. Scope the replacement
    # to this one call so both NRP and _ReplayEnvironment receive the same realization.
    with patch.object(route, "generate_realization", return_value=real):
        sim = route._simulate_detailed_day(ds, DATE, cfg)
    metrics = verify_trace(ds, cfg, real, sim)
    cfa, nrp = sim["cfa"], sim["nrp"]
    demand = cfa["total_demand"]
    summary = {
        "date": real.date,
        "date_idx": ds.date_to_idx[DATE],
        "rep": real.replication,
        "policy": SCENARIOS[name].policy.stem,
        "mode": MODE,
        "path_source": "forecast",
        "realization_sha256": hashlib.sha256(
            b"".join(getattr(real, k).tobytes() for k in FLOWS)
        ).hexdigest(),
        "initial_gp": int(ds.gp_initial.sum()),
        "initial_path": int(ds.path_initial.sum()),
        "total_demand": demand,
        "nrp_satisfied": nrp["satisfied"],
        "cfa_satisfied": cfa["satisfied"],
        "lift": cfa["satisfied"] - nrp["satisfied"],
        "nrp_service_rate_pct": nrp["satisfied"] / demand * 100,
        "cfa_service_rate_pct": cfa["satisfied"] / demand * 100,
        "travel_min": metrics.travel_min,
        "wait_min": metrics.wait_min,
        "epochs": len(cfa["steps_log"]),
        "conservation_residual": metrics.conservation_residual,
    }
    reference = reference_row(name, ds, cfg)
    for field in (
        "date_idx",
        "total_demand",
        "cfa_satisfied",
        "nrp_satisfied",
        "lift",
        "travel_min",
        "wait_min",
        "epochs",
        "conservation_residual",
    ):
        expected = reference["satisfied" if field == "cfa_satisfied" else field]
        if summary[field] != expected:
            raise ValueError(f"{name}: {field}={summary[field]!r}, expected {expected!r}")
    print(f"[{name}] exact parity: {summary}", flush=True)
    return sim, summary


def decode_keyframes(video: Path) -> None:
    """Decode every frame in order, including the 40-frame end hold."""
    figures = video.parent / "figures"
    figures.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        for index in range(1001):
            ok, frame = cap.read()
            if not ok or frame.shape != (900, 1600, 3):
                raise ValueError(f"{video}: invalid or missing frame {index}")
            if index in KEYFRAMES:
                png = figures / f"route_keyframe_{DATE}_{KEYFRAMES[index]}.png"
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(png)
        if cap.read()[0]:
            raise ValueError(f"{video}: more than 1001 frames")
    finally:
        cap.release()


def format_player(player: Path, title: str, offsets: list[tuple[int, int]]) -> None:
    """Use the MP4's label placements on the HTML canvas, keeping its replay data intact."""
    html = player.read_text(encoding="utf-8")
    for tag in ("title", "h1"):
        start = html.index(f"<{tag}>") + len(tag) + 2
        html = html[:start] + title + html[html.index(f"</{tag}>", start) :]

    # The original fixed offsets put GP05 on GP09 and GP03's count on GP07.
    start = html.index("const dxPx =")
    end = html.index("ctx.fillStyle = isKey", start)
    html = (
        html[:start]
        + """const [dx, dy] = labelOffsets[i];
    const lx = gx + dx * devicePixelRatio, ly = gy + dy * devicePixelRatio;
    const length = Math.hypot(dx, dy);
    const from = (r / devicePixelRatio + 1) / length;
    const to = 1 - (isKey ? 16 : 8) / length;
    ctx.save();
    ctx.strokeStyle = '#91a7bc';
    ctx.setLineDash([1, 2]);
    ctx.lineWidth = devicePixelRatio;
    ctx.beginPath();
    ctx.moveTo(gx + from * (lx - gx), gy + from * (ly - gy));
    ctx.lineTo(gx + to * (lx - gx), gy + to * (ly - gy));
    ctx.stroke();
    ctx.restore();
    """
        + html[end:]
    )
    # The first render populates the table, changing the chart's available height.
    replacements = {
        "const DATA = ": f"const labelOffsets = {json.dumps(offsets)};\nconst DATA = ",
        "ctx.textAlign = dxPx < 0 ? 'right' : (dxPx > 0 ? 'left' : 'center');": "ctx.textAlign = 'center'; ctx.textBaseline = 'middle';",
        "gx + dxPx, gy - r - 5*devicePixelRatio": "lx, ly - (isKey ? 6 : 0)*devicePixelRatio",
        "gx + dxPx, gy + r + 11*devicePixelRatio": "lx, ly + 6*devicePixelRatio",
        "width: 252px;": "width: 322px;",
        "\nresize();\n": "\nresize();\nrequestAnimationFrame(resize);\n",
    }
    for old, new in replacements.items():
        if html.count(old) != 1:
            raise ValueError(f"Unexpected route player template at {old!r}")
        html = html.replace(old, new)
    player.write_text(html, encoding="utf-8")


def render_video(ds, sim, xy, roads, cfg, video, title) -> list[tuple[int, int]]:
    from matplotlib.figure import Figure

    # The engine sets the title once after building the map. Enable its collision-free
    # label placement here too (normally English-only) without changing the Chinese HUD.
    suptitle = Figure.suptitle
    offsets = []

    def title_and_labels(fig, _, **style):
        heading = suptitle(fig, title, **style)
        ax = fig.axes[0]
        names = ax.texts[: ds.n_gp]
        keys = [i for i, text in enumerate(names) if text.get_text() == ds.gp_ids[i]]
        inventories = dict(zip(keys, ax.texts[ds.n_gp :], strict=True))
        samples = [
            route._sample_state_at_time(t, sim["cfa"]["segments"], xy, roads)
            for t in np.linspace(0, cfg.operations.shift_duration_min, 961)
        ]
        route._place_map_labels(
            ax, names, inventories, xy, sim["cfa"]["gp_inv_bins"], roads, samples, ax.get_legend()
        )
        # Matplotlib measures from the bottom, HTML canvas from the top.
        for i, (text, (x, y)) in enumerate(zip(names, ax.transData.transform(xy), strict=True)):
            top = text.get_window_extent().y1
            bottom = inventories.get(i, text).get_window_extent().y0
            offsets.append((round(text.get_position()[0] - x), round(y - (top + bottom) / 2)))
        return heading

    with patch.object(Figure, "suptitle", title_and_labels):
        route._render_mp4(ds, sim, xy, roads, cfg, video)
    return offsets


def render(
    name: str, ds: data_adapter.RealReplayDataset, cfg: SimulationConfig, real: ExogenousRealization
) -> None:
    sim, summary = simulate(name, ds, cfg, real)
    lonlat, raw = route._load_geometry(cfg.paths.hw8_zip, ds)
    center = lonlat.mean(axis=0)
    xy = route._lonlat_to_km(lonlat, *center)
    roads = {i: (route._lonlat_to_km(pts, *center), dist) for i, (pts, dist) in raw.items()}
    dest = OUTPUT / name
    dest.mkdir(parents=True, exist_ok=True)
    video = dest / f"cfa_route_{DATE}.mp4"
    player = dest / f"cfa_route_player_{DATE}.html"
    stock = f"GP{summary['initial_gp']}/Path{summary['initial_path']}"
    title = f"共享单车动态调度仿真回放（{DATE}｜{SCENARIOS[name].label}初始分布 {stock}）"

    offsets = render_video(ds, sim, xy, roads, cfg, video, title)
    decode_keyframes(video)
    route._build_interactive_html(ds, sim, xy, roads, cfg, player)
    format_player(player, title, offsets)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{name}] decoded 1001 frames at 1600x900; saved outputs in {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, help="Default: render both scenarios")
    args = parser.parse_args()
    inputs, shared = load_pair()
    names = [args.scenario] if args.scenario else SCENARIOS
    for name in names:
        render(name, *inputs[name], shared)


if __name__ == "__main__":
    main()
