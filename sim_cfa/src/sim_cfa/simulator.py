"""Episode simulation loop, KPI aggregation, and CRN CFA-vs-NRP comparison runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .data import DEPOT_IDX, Dataset
from .environment import Environment, ExogenousRealization, generate_realization
from .policy import NoRepositioningPolicy, Policy, RollingCFAPolicy
from .rates import DailyDemandRates

_EPS = 1e-12


@dataclass(frozen=True)
class StepRecord:
    """Single decision-epoch transition record for trajectory inspection."""

    epoch: int
    t_start: float
    t_end: float
    from_loc: str
    to_loc: str
    is_wait: bool
    x_l: int
    x_r_planned: int
    b_hat_collected: int
    travel_min: float
    empty_slots_before: int
    empty_slots_after: int
    cfa_cost: float | None


@dataclass(frozen=True)
class EpisodeMetrics:
    """End-of-shift [0, T] performance and conservation metrics for one episode."""

    policy: str
    date: str
    replication: int
    total_gp_demand: int
    satisfied_gp_demand: int
    unmet_gp_demand: int
    service_rate: float
    gp_overflow: int
    epochs: int
    wait_count: int
    wait_min: float
    travel_min: float
    total_loaded_gp: int
    total_unloaded_gp: int
    total_planned_enroute: int
    total_collected_enroute: int
    final_vehicle_load: int
    final_gp_bikes: int
    final_path_bikes: int
    end_time_min: float
    conservation_residual: int


@dataclass(frozen=True)
class EpisodeBinTrace:
    """Per-GP bin-level inventory, demand, unmet loss, overflow, and mover net flow."""

    policy: str
    date: str
    replication: int
    tau_u: float
    bins_per_slot: int
    gp_inv_bins: np.ndarray         # int64, (N_BINS + 1, N_GP)
    gp_dem_bins: np.ndarray         # int64, (N_BINS, N_GP)
    gp_sat_bins: np.ndarray         # int64, (N_BINS, N_GP)
    gp_unmet_bins: np.ndarray       # int64, (N_BINS, N_GP)
    gp_overflow_bins: np.ndarray    # int64, (N_BINS, N_GP)
    gp_reposition_bins: np.ndarray  # int64, (N_BINS, N_GP); >0 unload into GP, <0 load out

    @property
    def n_bins(self) -> int:
        return int(self.gp_dem_bins.shape[0])

    @property
    def n_slots(self) -> int:
        return self.n_bins // self.bins_per_slot

    def _agg_slots(self, arr: np.ndarray) -> np.ndarray:
        return arr.reshape(self.n_slots, self.bins_per_slot, arr.shape[1]).sum(axis=1)

    def slot_demand(self) -> np.ndarray:
        return self._agg_slots(self.gp_dem_bins)

    def slot_satisfied(self) -> np.ndarray:
        return self._agg_slots(self.gp_sat_bins)

    def slot_unmet(self) -> np.ndarray:
        return self._agg_slots(self.gp_unmet_bins)

    def slot_reposition(self) -> np.ndarray:
        return self._agg_slots(self.gp_reposition_bins)


def _loc_name(dataset: Dataset, loc: int) -> str:
    return "DEPOT" if loc == DEPOT_IDX else dataset.gp_ids[loc]


def _run_episode_core(
    dataset: Dataset,
    date_idx: int,
    realization: ExogenousRealization,
    policy: Policy,
    config: SimulationConfig,
    record_trajectory: bool,
    record_bins: bool,
) -> tuple[EpisodeMetrics, list[StepRecord], EpisodeBinTrace | None]:
    """Execute one shift [0, T] under a policy with optional trajectory and bin traces."""
    ops = config.operations
    rates = DailyDemandRates(
        gp_dep_counts=dataset.gp_pred_dep[date_idx],
        gp_arr_counts=dataset.gp_pred_arr[date_idx],
        slot_duration_min=ops.slot_duration_min,
    )
    env = Environment(
        dataset=dataset,
        realization=realization,
        config=config,
        record_bins=record_bins,
    )
    state = env.initial_state()

    initial_total_bikes = (
        int(state.gp_inventory.sum())
        + int(state.path_inventory.sum())
        + (ops.vehicle_capacity - state.empty_slots)
    )

    wait_count = 0
    wait_min = 0.0
    total_travel_min = 0.0
    total_loaded_gp = 0
    total_unloaded_gp = 0
    total_planned_enroute = 0
    total_collected_enroute = 0
    trajectory: list[StepRecord] = []

    while state.time_min < ops.shift_duration_min - _EPS:
        action = policy.select_action(state, rates)
        next_state, b_hat, travel_min = env.step(state, action)

        if action.is_wait:
            wait_count += 1
            wait_min += next_state.time_min - state.time_min
        else:
            total_travel_min += travel_min
            if action.x_l > 0:
                total_loaded_gp += action.x_l
            elif action.x_l < 0:
                total_unloaded_gp += -action.x_l
            total_planned_enroute += action.x_r
            total_collected_enroute += b_hat

        if record_trajectory:
            trajectory.append(
                StepRecord(
                    epoch=state.epoch,
                    t_start=state.time_min,
                    t_end=next_state.time_min,
                    from_loc=_loc_name(dataset, state.location),
                    to_loc=_loc_name(dataset, next_state.location),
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

    # Verify global exact integer bike conservation over [0, T]
    final_vehicle_load = ops.vehicle_capacity - state.empty_slots
    final_gp_bikes = int(state.gp_inventory.sum())
    final_path_bikes = int(state.path_inventory.sum())
    final_total_bikes = final_gp_bikes + final_path_bikes + final_vehicle_load

    expected_final_bikes = (
        initial_total_bikes
        + (env.total_gp_supply - env.gp_overflow)
        - env.satisfied_gp_demand
        + (env.total_path_supply - env.path_overflow)
        - env.satisfied_path_demand
    )
    conservation_residual = final_total_bikes - expected_final_bikes

    service_rate = (
        env.satisfied_gp_demand / env.total_gp_demand if env.total_gp_demand > 0 else 1.0
    )

    metrics = EpisodeMetrics(
        policy=policy.name,
        date=dataset.dates[date_idx],
        replication=realization.replication,
        total_gp_demand=env.total_gp_demand,
        satisfied_gp_demand=env.satisfied_gp_demand,
        unmet_gp_demand=env.unmet_gp_demand,
        service_rate=service_rate,
        gp_overflow=env.gp_overflow,
        epochs=state.epoch,
        wait_count=wait_count,
        wait_min=wait_min,
        travel_min=total_travel_min,
        total_loaded_gp=total_loaded_gp,
        total_unloaded_gp=total_unloaded_gp,
        total_planned_enroute=total_planned_enroute,
        total_collected_enroute=total_collected_enroute,
        final_vehicle_load=final_vehicle_load,
        final_gp_bikes=final_gp_bikes,
        final_path_bikes=final_path_bikes,
        end_time_min=state.time_min,
        conservation_residual=conservation_residual,
    )

    trace: EpisodeBinTrace | None = None
    if record_bins:
        assert env.gp_inv_bins is not None
        assert env.gp_dem_bins is not None
        assert env.gp_sat_bins is not None
        assert env.gp_unmet_bins is not None
        assert env.gp_overflow_bins is not None
        assert env.gp_reposition_bins is not None
        trace = EpisodeBinTrace(
            policy=policy.name,
            date=dataset.dates[date_idx],
            replication=realization.replication,
            tau_u=realization.tau_u,
            bins_per_slot=ops.bins_per_slot,
            gp_inv_bins=env.gp_inv_bins,
            gp_dem_bins=env.gp_dem_bins,
            gp_sat_bins=env.gp_sat_bins,
            gp_unmet_bins=env.gp_unmet_bins,
            gp_overflow_bins=env.gp_overflow_bins,
            gp_reposition_bins=env.gp_reposition_bins,
        )
    return metrics, trajectory, trace


def run_episode(
    dataset: Dataset,
    date_idx: int,
    realization: ExogenousRealization,
    policy: Policy,
    config: SimulationConfig,
    record_trajectory: bool = False,
) -> tuple[EpisodeMetrics, list[StepRecord]]:
    """Run one complete shift [0, T] under a given policy and CRN realization."""
    metrics, trajectory, _ = _run_episode_core(
        dataset=dataset,
        date_idx=date_idx,
        realization=realization,
        policy=policy,
        config=config,
        record_trajectory=record_trajectory,
        record_bins=False,
    )
    return metrics, trajectory


def run_episode_detailed(
    dataset: Dataset,
    date_idx: int,
    realization: ExogenousRealization,
    policy: Policy,
    config: SimulationConfig,
    record_trajectory: bool = True,
) -> tuple[EpisodeMetrics, list[StepRecord], EpisodeBinTrace]:
    """Run one shift [0, T] and return metrics, trajectory, and per-GP bin-level traces."""
    metrics, trajectory, trace = _run_episode_core(
        dataset=dataset,
        date_idx=date_idx,
        realization=realization,
        policy=policy,
        config=config,
        record_trajectory=record_trajectory,
        record_bins=True,
    )
    assert trace is not None
    return metrics, trajectory, trace


def run_comparison(
    dataset: Dataset,
    config: SimulationConfig,
    dates: list[str] | None = None,
    n_replications: int | None = None,
) -> pd.DataFrame:
    """Evaluate CFA and NRP on identical CRN realizations across dates and replications."""
    selected_dates = list(dataset.dates) if dates is None else list(dates)
    if not selected_dates:
        raise ValueError("At least one date must be selected")
    for d in selected_dates:
        if d not in dataset.date_to_idx:
            raise ValueError(
                f"Date {d!r} not found in dataset ({dataset.dates[0]}..{dataset.dates[-1]})"
            )

    reps = config.environment.n_replications if n_replications is None else int(n_replications)
    if reps < 1:
        raise ValueError(f"n_replications must be >= 1, got {reps}")

    policies: list[Policy] = [
        NoRepositioningPolicy(config.operations),
        RollingCFAPolicy(dataset, config.operations, config.depot, config.cfa),
    ]

    rows: list[dict] = []
    for date_str in selected_dates:
        date_idx = dataset.date_to_idx[date_str]
        for rep in range(reps):
            realization = generate_realization(dataset, date_idx, rep, config)
            for pol in policies:
                metrics, _ = run_episode(dataset, date_idx, realization, pol, config)
                rows.append(asdict(metrics))

    return pd.DataFrame(rows)
