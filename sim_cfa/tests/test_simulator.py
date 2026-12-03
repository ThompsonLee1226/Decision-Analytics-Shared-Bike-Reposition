"""Environment transition, conservation laws, multi-hop collection, and end-to-end tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim_cfa.config import DepotConfig, load_config
from sim_cfa.data import Dataset, load_dataset
from sim_cfa.diagnostics import (
    REGIME_CRITICAL,
    REGIME_STOCKOUT,
    REGIME_SURPLUS,
    REGIME_WATCH_HUB,
    compute_gp_state_panel,
)
from sim_cfa.environment import Environment, ExogenousRealization, generate_realization
from sim_cfa.policy import Action, NoRepositioningPolicy, RollingCFAPolicy
from sim_cfa.rates import DailyDemandRates
from sim_cfa.simulator import run_comparison, run_episode, run_episode_detailed

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def base_cfg_and_dataset():
    cfg = load_config(CONFIG_PATH)
    ds = load_dataset(cfg.paths)
    return cfg, ds


def test_historical_replay_exact_integer_conservation(base_cfg_and_dataset) -> None:
    cfg, ds = base_cfg_and_dataset
    cfg_hist = replace(cfg, environment=replace(cfg.environment, mode="historical_replay"))
    date_idx = 0
    real = generate_realization(ds, date_idx, replication=0, config=cfg_hist)

    bins_per_slot = cfg_hist.operations.bins_per_slot
    # Every 30-min slot's GP actuals must be conserved exactly
    gp_dem_slots = real.gp_demand.reshape(ds.n_slots, bins_per_slot, ds.n_gp).sum(axis=1)
    gp_sup_slots = real.gp_supply.reshape(ds.n_slots, bins_per_slot, ds.n_gp).sum(axis=1)
    assert np.array_equal(gp_dem_slots, ds.gp_act_dep[date_idx])
    assert np.array_equal(gp_sup_slots, ds.gp_act_arr[date_idx])

    # Every 30-min slot's total Patch actuals must be conserved exactly across the 173 base Paths
    path_dem_slots = real.path_demand.reshape(ds.n_slots, bins_per_slot, ds.n_path).sum(axis=(1, 2))
    path_sup_slots = real.path_supply.reshape(ds.n_slots, bins_per_slot, ds.n_path).sum(axis=(1, 2))
    assert np.array_equal(path_dem_slots, ds.patch_act_dep[date_idx].sum(axis=1))
    assert np.array_equal(path_sup_slots, ds.patch_act_arr[date_idx].sum(axis=1))


def test_multihop_enroute_collection_caps_when_path_depleted(base_cfg_and_dataset) -> None:
    cfg, ds = base_cfg_and_dataset
    # Arc GP01 -> GP02 uses 3 base Paths: A0004 | A0115 | A0118 (total ~5.76 min)
    u, v = ds.gp_to_idx["GP01"], ds.gp_to_idx["GP02"]
    seq = ds.arc_base_paths[u][v]
    assert len(seq) == 3

    # Build a controlled realization that removes ALL bikes from the 3rd segment in bin 0 [0, 5)
    # before the mover reaches segment 3 (at ~5.76 min)
    n_bins = cfg.operations.n_bins
    gp_zero = np.zeros((n_bins, ds.n_gp), dtype=np.int64)
    path_dem = np.zeros((n_bins, ds.n_path), dtype=np.int64)
    path_sup = np.zeros((n_bins, ds.n_path), dtype=np.int64)
    path_dem[0, seq[2]] = 1000  # depletes segment 3 during [0, 5)

    real = ExogenousRealization(
        date=ds.dates[0],
        replication=0,
        tau_u=cfg.operations.tau_u,
        gp_demand=gp_zero,
        gp_supply=gp_zero,
        path_demand=path_dem,
        path_supply=path_sup,
    )
    cfg_gp = replace(cfg, depot=DepotConfig(mode="gp_start", start_gp="GP01"))
    env = Environment(ds, real, cfg_gp)
    # Give segments known initial stock: [2, 3, 5] -> total 10 at t=0, but seg 3 depleted at t=5
    env.path_inv[seq[0]] = 2
    env.path_inv[seq[1]] = 3
    env.path_inv[seq[2]] = 5
    state = env.initial_state()

    # Plan to collect 8 bikes along GP01 -> GP02
    action = Action(x_l=0, x_d=v, x_r=8, is_wait=False)
    next_state, b_hat, travel_min = env.step(state, action)

    # Segments 0 and 1 occur before t=5 (collect 2 + 3 = 5), segment 2 completes after t=5 (0 left)
    assert b_hat == 5
    assert b_hat < action.x_r
    assert next_state.empty_slots == state.empty_slots - b_hat
    assert abs(next_state.time_min - (travel_min + cfg.operations.tau_a * b_hat)) < 1e-9
    assert int(next_state.path_inventory[seq[0]]) == 0
    assert int(next_state.path_inventory[seq[1]]) == 0
    assert int(next_state.path_inventory[seq[2]]) == 0


@pytest.mark.parametrize("env_mode", ["poisson_mc", "historical_replay"])
@pytest.mark.parametrize("depot_mode", ["virtual_zero", "virtual_uniform", "gp_start"])
def test_episode_conservation_and_bounds(
    base_cfg_and_dataset, env_mode: str, depot_mode: str
) -> None:
    cfg, ds = base_cfg_and_dataset
    cfg_run = replace(
        cfg,
        environment=replace(cfg.environment, mode=env_mode, n_replications=1),
        depot=DepotConfig(mode=depot_mode, uniform_travel_time_min=3.0, start_gp="GP01"),
    )
    real = generate_realization(ds, date_idx=0, replication=0, config=cfg_run)

    for pol in (
        NoRepositioningPolicy(cfg_run.operations),
        RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, cfg_run.cfa),
    ):
        metrics, traj = run_episode(ds, 0, real, pol, cfg_run, record_trajectory=True)
        assert metrics.conservation_residual == 0
        assert metrics.end_time_min >= cfg_run.operations.shift_duration_min - 1e-9
        assert metrics.satisfied_gp_demand + metrics.unmet_gp_demand == metrics.total_gp_demand
        assert 0 <= metrics.final_vehicle_load <= cfg_run.operations.vehicle_capacity
        for step in traj:
            assert 0 <= step.b_hat_collected <= step.x_r_planned
            assert 0 <= step.empty_slots_after <= cfg_run.operations.vehicle_capacity


def test_crn_reproducibility_and_comparison_runner(base_cfg_and_dataset) -> None:
    cfg, ds = base_cfg_and_dataset
    df1 = run_comparison(ds, cfg, dates=[ds.dates[0], ds.dates[1]], n_replications=2)
    df2 = run_comparison(ds, cfg, dates=[ds.dates[0], ds.dates[1]], n_replications=2)
    assert df1.equals(df2)
    assert (df1["conservation_residual"] == 0).all()

    # CRN guarantees NRP and CFA face identical total GP demand on every (date, replication)
    nrp = df1[df1["policy"] == "NRP"].reset_index(drop=True)
    cfa = df1[df1["policy"] == "CFA"].reset_index(drop=True)
    assert (nrp["total_gp_demand"] == cfa["total_gp_demand"]).all()


def test_empty_dates_and_cli_validation(base_cfg_and_dataset) -> None:
    from sim_cfa.cli import main as cli_main

    cfg, ds = base_cfg_and_dataset
    with pytest.raises(ValueError, match="At least one date"):
        run_comparison(ds, cfg, dates=[], n_replications=1)
    with pytest.raises(ValueError, match="--dates"):
        cli_main(["run", "--config", str(CONFIG_PATH), "--dates", ""])
    with pytest.raises(ValueError, match="--n-days"):
        cli_main(["run", "--config", str(CONFIG_PATH), "--n-days", "0"])


def test_run_episode_detailed_matches_run_episode_and_conserves_bins(base_cfg_and_dataset) -> None:
    cfg, ds = base_cfg_and_dataset
    cfg_h = replace(cfg, environment=replace(cfg.environment, mode="historical_replay"))
    date_idx = ds.date_to_idx["2026-05-12"]
    real = generate_realization(ds, date_idx, replication=0, config=cfg_h)
    pol = RollingCFAPolicy(ds, cfg_h.operations, cfg_h.depot, cfg_h.cfa)

    m_fast, _ = run_episode(ds, date_idx, real, pol, cfg_h)
    m_det, traj, trace = run_episode_detailed(ds, date_idx, real, pol, cfg_h)

    assert m_det == m_fast
    assert trace.gp_inv_bins.shape == (cfg_h.operations.n_bins + 1, ds.n_gp)
    assert trace.gp_unmet_bins.shape == (cfg_h.operations.n_bins, ds.n_gp)
    assert trace.slot_unmet().shape == (cfg_h.operations.n_slots, ds.n_gp)
    assert int(trace.gp_dem_bins.sum()) == m_det.total_gp_demand
    assert int(trace.gp_sat_bins.sum()) == m_det.satisfied_gp_demand
    assert int(trace.gp_unmet_bins.sum()) == m_det.unmet_gp_demand
    assert int(trace.gp_overflow_bins.sum()) == m_det.gp_overflow
    assert int(trace.gp_reposition_bins.sum()) == (m_det.total_unloaded_gp - m_det.total_loaded_gp)
    assert np.array_equal(trace.gp_inv_bins[0], ds.gp_initial)
    assert len(traj) == m_det.epochs


def test_gp_state_panel_indicators_and_regimes(base_cfg_and_dataset) -> None:
    cfg, ds = base_cfg_and_dataset
    cfg_h = replace(cfg, environment=replace(cfg.environment, mode="historical_replay"))
    date_idx = ds.date_to_idx["2026-05-12"]
    real = generate_realization(ds, date_idx, replication=0, config=cfg_h)
    pol = RollingCFAPolicy(ds, cfg_h.operations, cfg_h.depot, cfg_h.cfa)

    _, _, trace = run_episode_detailed(ds, date_idx, real, pol, cfg_h)
    rates = DailyDemandRates(
        ds.gp_pred_dep[date_idx], ds.gp_pred_arr[date_idx], cfg_h.operations.slot_duration_min
    )
    panel, summary = compute_gp_state_panel(
        gp_inv_bins=trace.gp_inv_bins,
        gp_unmet_bins=trace.gp_unmet_bins,
        gp_capacity=ds.gp_capacity,
        rates=rates,
        tau_l=cfg_h.cfa.tau_l,
        tau_d=cfg_h.cfa.tau_d,
        delta_t=cfg_h.operations.delta_t,
        tau_u=cfg_h.operations.tau_u,
        vehicle_capacity=cfg_h.operations.vehicle_capacity,
    )

    n_times = cfg_h.operations.n_bins + 1
    assert panel.fill_ratio.shape == (n_times, ds.n_gp)
    assert (panel.fill_ratio >= 0.0).all() and (panel.fill_ratio <= 1.0 + 1e-12).all()
    assert (panel.shortage_risk >= 0.0).all() and (panel.shortage_risk <= 1.0 + 1e-12).all()
    assert np.array_equal(summary.regime_counts.sum(axis=1), np.full(n_times, ds.n_gp))

    # On 2026-05-12 at 06:30 (t=0), GP01 has 230 bikes (positive 60m imbalance, negative shift)
    assert panel.imbalance_q[0, 0] > 0.0
    assert panel.shift_balance_q[0, 0] < -1.0
    assert panel.regime[0, 0] == REGIME_WATCH_HUB
    assert np.isfinite(panel.tts_min[0, 0]) and 90.0 <= panel.tts_min[0, 0] <= 200.0

    # Later in the morning peak, GP01 hits CRITICAL and STOCKOUT while surplus GPs emerge
    assert (panel.regime[:, 0] == REGIME_CRITICAL).any()
    assert (panel.regime[:, 0] == REGIME_STOCKOUT).any()
    assert (panel.regime == REGIME_SURPLUS).any()
    assert summary.gp01_cum_unmet_share[-1] > 0.4
    assert summary.top3_cum_unmet_share[-1] >= summary.gp01_cum_unmet_share[-1]


def test_zero_stock_imminent_shortage_is_critical_not_balanced() -> None:
    """Zero-inventory GP with quiet current slot but imminent U >= 5 must be CRITICAL."""
    dep = np.zeros((8, 1), dtype=np.float64)
    arr = np.zeros((8, 1), dtype=np.float64)
    dep[1, 0] = 5.4  # Slot 0 [0, 30): drain=0; Slot 1 [30, 60): demand 5.4 -> U(60m)=5.4 at t=0
    rates = DailyDemandRates(dep, arr, slot_duration_min=30.0)
    inv_bins = np.zeros((49, 1), dtype=np.int64)
    unmet_bins = np.zeros((48, 1), dtype=np.int64)

    panel, _ = compute_gp_state_panel(
        gp_inv_bins=inv_bins,
        gp_unmet_bins=unmet_bins,
        gp_capacity=np.array([100], dtype=np.int64),
        rates=rates,
        tau_l=60.0,
        tau_d=60.0,
        delta_t=5.0,
        tau_u=5.0,
        vehicle_capacity=20,
    )
    assert panel.shortage_u[0, 0] == pytest.approx(5.4)
    assert panel.regime[0, 0] == REGIME_CRITICAL
