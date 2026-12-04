"""Exogenous demand realization (CRN) and MDP state transition S^M(S_k, x_k, W_{k+1})."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .data import DEPOT_IDX, Dataset
from .policy import Action, State, build_depot_travel_times

_EPS = 1e-12


@dataclass(frozen=True)
class ExogenousRealization:
    """Pre-generated bin-level integer exogenous supply and demand for CRN evaluation."""

    date: str
    replication: int
    tau_u: float
    gp_demand: np.ndarray    # int64, (N_BINS, N_GP)
    gp_supply: np.ndarray    # int64, (N_BINS, N_GP)
    path_demand: np.ndarray  # int64, (N_BINS, N_PATH)
    path_supply: np.ndarray  # int64, (N_BINS, N_PATH)

    @property
    def n_bins(self) -> int:
        return int(self.gp_demand.shape[0])


def generate_realization(
    dataset: Dataset,
    date_idx: int,
    replication: int,
    config: SimulationConfig,
) -> ExogenousRealization:
    """Generate one CRN exogenous realization over [0, T] in tau_u-min sub-periods."""
    ops = config.operations
    env_cfg = config.environment
    n_slots = ops.n_slots
    bins_per_slot = ops.bins_per_slot
    n_bins = ops.n_bins

    if dataset.n_slots != n_slots:
        raise ValueError(
            f"Config expects {n_slots} slots ({ops.shift_duration_min}/{ops.slot_duration_min}), "
            f"but dataset has {dataset.n_slots} slots"
        )

    ss = np.random.SeedSequence([env_cfg.seed, date_idx, replication])
    rng = np.random.default_rng(ss)

    if env_cfg.mode == "poisson_mc":
        scale = ops.tau_u / ops.slot_duration_min
        if env_cfg.gp_rate_source == "actuals":
            gp_dep_rates = dataset.gp_act_dep[date_idx].astype(np.float64) * scale
            gp_arr_rates = dataset.gp_act_arr[date_idx].astype(np.float64) * scale
        else:
            gp_dep_rates = dataset.gp_pred_dep[date_idx] * scale
            gp_arr_rates = dataset.gp_pred_arr[date_idx] * scale

        path_dep_rates = dataset.path_act_dep[date_idx] * scale
        path_arr_rates = dataset.path_act_arr[date_idx] * scale

        gp_demand = rng.poisson(np.repeat(gp_dep_rates, bins_per_slot, axis=0)).astype(np.int64)
        gp_supply = rng.poisson(np.repeat(gp_arr_rates, bins_per_slot, axis=0)).astype(np.int64)
        path_demand = rng.poisson(np.repeat(path_dep_rates, bins_per_slot, axis=0)).astype(
            np.int64
        )
        path_supply = rng.poisson(np.repeat(path_arr_rates, bins_per_slot, axis=0)).astype(
            np.int64
        )
    elif env_cfg.mode == "historical_replay":
        gp_demand = np.zeros((n_bins, dataset.n_gp), dtype=np.int64)
        gp_supply = np.zeros((n_bins, dataset.n_gp), dtype=np.int64)
        path_demand = np.zeros((n_bins, dataset.n_path), dtype=np.int64)
        path_supply = np.zeros((n_bins, dataset.n_path), dtype=np.int64)

        uniform_bins = np.full(bins_per_slot, 1.0 / bins_per_slot, dtype=np.float64)

        # Split exact integer GP actuals across bins within each 30-min slot
        for s in range(n_slots):
            b0 = s * bins_per_slot
            b1 = b0 + bins_per_slot
            for g in range(dataset.n_gp):
                c_dep = int(dataset.gp_act_dep[date_idx, s, g])
                if c_dep > 0:
                    gp_demand[b0:b1, g] = rng.multinomial(c_dep, uniform_bins)
                c_arr = int(dataset.gp_act_arr[date_idx, s, g])
                if c_arr > 0:
                    gp_supply[b0:b1, g] = rng.multinomial(c_arr, uniform_bins)

        # Allocate exact integer Patch actuals directly across (covering_paths x bins_per_slot)
        # via multinomial using allocate_patches weights -> zero rounding drift, 100% conservation.
        patch_ptr = dataset.patch_ptr
        link_path_idx = dataset.link_path_idx
        link_weights_day = dataset.link_weights[date_idx]
        n_patch = len(dataset.patch_ids)

        for s in range(n_slots):
            b0 = s * bins_per_slot
            b1 = b0 + bins_per_slot
            w_slot = link_weights_day[s]
            for p in range(n_patch):
                c_dep = int(dataset.patch_act_dep[date_idx, s, p])
                c_arr = int(dataset.patch_act_arr[date_idx, s, p])
                if c_dep == 0 and c_arr == 0:
                    continue
                lo = int(patch_ptr[p])
                hi = int(patch_ptr[p + 1])
                paths_p = link_path_idx[lo:hi]
                w_p = w_slot[lo:hi]
                probs = np.repeat(w_p, bins_per_slot) / bins_per_slot
                probs = probs / probs.sum()
                n_cov = len(paths_p)

                if c_dep > 0:
                    draws = rng.multinomial(c_dep, probs).reshape(n_cov, bins_per_slot)
                    path_demand[b0:b1, paths_p] += draws.T
                if c_arr > 0:
                    draws = rng.multinomial(c_arr, probs).reshape(n_cov, bins_per_slot)
                    path_supply[b0:b1, paths_p] += draws.T
    else:
        raise ValueError(f"Unsupported environment.mode: {env_cfg.mode!r}")

    return ExogenousRealization(
        date=dataset.dates[date_idx],
        replication=replication,
        tau_u=ops.tau_u,
        gp_demand=gp_demand,
        gp_supply=gp_supply,
        path_demand=path_demand,
        path_supply=path_supply,
    )


class Environment:
    """Stateful MDP transition engine over [0, T] following Luo et al. (2022) Section 3 & 5.1."""

    def __init__(
        self,
        dataset: Dataset,
        realization: ExogenousRealization,
        config: SimulationConfig,
        record_bins: bool = False,
    ) -> None:
        self.dataset = dataset
        self.realization = realization
        self.config = config
        self.ops = config.operations
        self.depot_travel_time = build_depot_travel_times(dataset, config.depot)
        self.record_bins = bool(record_bins)

        self.gp_inv = dataset.gp_initial.copy()
        self.path_inv = dataset.path_initial.copy()
        if self.ops.enforce_path_capacity and (self.path_inv > dataset.path_capacity).any():
            raise ValueError("Initial Path inventory exceeds Path capacity")
        self.next_bin = 0

        # Cumulative [0, T] accounting counters
        self.total_gp_demand = 0
        self.satisfied_gp_demand = 0
        self.unmet_gp_demand = 0
        self.total_gp_supply = 0
        self.gp_overflow = 0

        self.total_path_demand = 0
        self.satisfied_path_demand = 0
        self.total_path_supply = 0
        self.path_overflow = 0

        # Opt-in bin-level per-GP traces (zero allocation when record_bins=False)
        self.gp_inv_bins: np.ndarray | None = None
        self.gp_dem_bins: np.ndarray | None = None
        self.gp_sat_bins: np.ndarray | None = None
        self.gp_unmet_bins: np.ndarray | None = None
        self.gp_overflow_bins: np.ndarray | None = None
        self.gp_reposition_bins: np.ndarray | None = None
        if self.record_bins:
            n_bins = realization.n_bins
            n_gp = dataset.n_gp
            self.gp_inv_bins = np.zeros((n_bins + 1, n_gp), dtype=np.int64)
            self.gp_inv_bins[0] = self.gp_inv
            self.gp_dem_bins = realization.gp_demand.copy()
            self.gp_sat_bins = np.zeros((n_bins, n_gp), dtype=np.int64)
            self.gp_unmet_bins = np.zeros((n_bins, n_gp), dtype=np.int64)
            self.gp_overflow_bins = np.zeros((n_bins, n_gp), dtype=np.int64)
            self.gp_reposition_bins = np.zeros((n_bins, n_gp), dtype=np.int64)

    def initial_state(self) -> State:
        """Construct S_0 = (0, (l_0, Q_0), N_0^N, N_0^Path)."""
        depot = self.config.depot
        if depot.mode == "gp_start":
            start_loc = self.dataset.gp_to_idx[depot.start_gp]
        else:
            start_loc = DEPOT_IDX
        return State(
            epoch=0,
            time_min=0.0,
            location=start_loc,
            empty_slots=self.ops.initial_empty_slots,
            gp_inventory=self.gp_inv.copy(),
            path_inventory=self.path_inv.copy(),
        )

    def _advance_to(self, target_time: float) -> None:
        """Apply all unprocessed exogenous bins with bin_end <= min(target_time, T)."""
        clipped = min(target_time, self.ops.shift_duration_min)
        n_bins = self.realization.n_bins
        tau_u = self.realization.tau_u
        gp_cap = self.dataset.gp_capacity
        path_cap = self.dataset.path_capacity
        enforce_path_cap = self.ops.enforce_path_capacity

        while self.next_bin < n_bins and (self.next_bin + 1) * tau_u <= clipped + _EPS:
            m = self.next_bin

            # GP bin update (Luo et al. Fig. 11 & hw8_2.pdf Eq. 6-7)
            d_minus = self.realization.gp_demand[m]
            d_plus = self.realization.gp_supply[m]
            unmet = np.maximum(0, d_minus - d_plus - self.gp_inv)
            satisfied = d_minus - unmet
            raw_next = self.gp_inv + d_plus - d_minus
            overflow = np.maximum(0, raw_next - gp_cap)
            self.gp_inv = np.clip(raw_next, 0, gp_cap)

            self.total_gp_demand += int(d_minus.sum())
            self.satisfied_gp_demand += int(satisfied.sum())
            self.unmet_gp_demand += int(unmet.sum())
            self.total_gp_supply += int(d_plus.sum())
            self.gp_overflow += int(overflow.sum())

            if self.record_bins:
                assert self.gp_sat_bins is not None
                assert self.gp_unmet_bins is not None
                assert self.gp_overflow_bins is not None
                assert self.gp_inv_bins is not None
                self.gp_sat_bins[m] = satisfied
                self.gp_unmet_bins[m] = unmet
                self.gp_overflow_bins[m] = overflow
                self.gp_inv_bins[m + 1] = self.gp_inv

            # Base Path bin update (unbounded upper capacity by default per Luo et al. Sec 5.1)
            pd_minus = self.realization.path_demand[m]
            pd_plus = self.realization.path_supply[m]
            p_unmet = np.maximum(0, pd_minus - pd_plus - self.path_inv)
            p_sat = pd_minus - p_unmet
            p_raw_next = self.path_inv + pd_plus - pd_minus
            if enforce_path_cap:
                p_overflow = np.maximum(0, p_raw_next - path_cap)
                self.path_inv = np.clip(p_raw_next, 0, path_cap)
            else:
                p_overflow = np.zeros_like(p_raw_next)
                self.path_inv = np.maximum(0, p_raw_next)

            self.total_path_demand += int(pd_minus.sum())
            self.satisfied_path_demand += int(p_sat.sum())
            self.total_path_supply += int(pd_plus.sum())
            self.path_overflow += int(p_overflow.sum())

            self.next_bin += 1

    def step(self, state: State, action: Action) -> tuple[State, int, float]:
        """Execute action x_k from state S_k and return (S_{k+1}, b_hat_{k+1}, travel_min)."""
        ops = self.ops
        t_k = state.time_min

        if action.is_wait:
            if action.x_l != 0 or action.x_r != 0 or action.x_d != state.location:
                raise ValueError(f"Invalid wait action: {action}")
            t_next = t_k + ops.tau_w
            self._advance_to(t_next)
            if t_next >= ops.shift_duration_min - _EPS:
                self._advance_to(ops.shift_duration_min)
            next_state = State(
                epoch=state.epoch + 1,
                time_min=t_next,
                location=state.location,
                empty_slots=state.empty_slots,
                gp_inventory=self.gp_inv.copy(),
                path_inventory=self.path_inv.copy(),
            )
            return next_state, 0, 0.0

        # Validate physical feasibility of move/load/unload action at t_k
        if action.x_d < 0 or action.x_d >= self.dataset.n_gp or action.x_d == state.location:
            raise ValueError(f"Invalid destination x_d={action.x_d} from location={state.location}")
        if action.x_r < 0:
            raise ValueError(f"x_r must be nonnegative, got {action.x_r}")

        if state.location == DEPOT_IDX:
            if action.x_l != 0:
                raise ValueError(f"Cannot load/unload at depot 0, got x_l={action.x_l}")
        else:
            l_k = state.location
            new_gp_inv = int(self.gp_inv[l_k]) - action.x_l
            if new_gp_inv < 0 or new_gp_inv > int(self.dataset.gp_capacity[l_k]):
                raise ValueError(
                    f"Action x_l={action.x_l} violates GP {self.dataset.gp_ids[l_k]} bounds "
                    f"(inv={self.gp_inv[l_k]}, cap={self.dataset.gp_capacity[l_k]})"
                )

        rem_after_load = state.empty_slots - action.x_l
        if rem_after_load < 0 or rem_after_load > ops.vehicle_capacity:
            raise ValueError(
                f"Action x_l={action.x_l} violates vehicle capacity "
                f"(empty_slots={state.empty_slots}, Q={ops.vehicle_capacity})"
            )
        if action.x_r > rem_after_load:
            raise ValueError(
                f"Planned en-route collection x_r={action.x_r} exceeds remaining slots "
                f"{rem_after_load}"
            )

        # 1. Apply x_k^L at current node l_k and advance clock by tau^N * |x_k^L|
        if state.location != DEPOT_IDX and action.x_l != 0:
            self.gp_inv[state.location] -= action.x_l
            if self.record_bins:
                assert self.gp_reposition_bins is not None
                bin_idx = min(self.next_bin, self.realization.n_bins - 1)
                self.gp_reposition_bins[bin_idx, state.location] -= action.x_l
        cur_time = t_k + ops.tau_n * abs(action.x_l)
        self._advance_to(cur_time)

        # 2. Traverse directed arc and collect scattered bikes sequentially along base_arc_sequence
        b_collected = 0
        if state.location == DEPOT_IDX:
            travel_min = float(self.depot_travel_time[action.x_d])
            cur_time += travel_min
            self._advance_to(cur_time)
        else:
            base_paths = self.dataset.arc_base_paths[state.location][action.x_d]
            travel_min = 0.0
            for a_idx in base_paths:
                seg_t = float(self.dataset.path_travel_time[a_idx])
                travel_min += seg_t
                cur_time += seg_t
                self._advance_to(cur_time)

                if b_collected < action.x_r:
                    avail = int(self.path_inv[a_idx])
                    take = min(action.x_r - b_collected, avail)
                    if take > 0:
                        self.path_inv[a_idx] -= take
                        b_collected += take
                        cur_time += ops.tau_a * take
                        self._advance_to(cur_time)

        t_next = cur_time
        if t_next >= ops.shift_duration_min - _EPS:
            self._advance_to(ops.shift_duration_min)

        next_empty_slots = state.empty_slots - action.x_l - b_collected
        next_state = State(
            epoch=state.epoch + 1,
            time_min=t_next,
            location=action.x_d,
            empty_slots=next_empty_slots,
            gp_inventory=self.gp_inv.copy(),
            path_inventory=self.path_inv.copy(),
        )
        return next_state, b_collected, travel_min
