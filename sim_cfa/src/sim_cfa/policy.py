"""State/Action types, Rolling CFA policy (hw8_2.pdf Eq. 1-10), and NRP baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import CFAParams, DepotConfig, OperationsConfig
from .data import DEPOT_IDX, Dataset
from .rates import DailyDemandRates

_TIE_TOL = 1e-12
_FLOOR_EPS = 1e-12
_HORIZON_EPS = 1e-9
_UNIQUE_KEY_DTYPE = np.dtype([("g", np.int64), ("t", np.float64)])


@dataclass(frozen=True)
class State:
    """MDP state S_k = (t_k, (l_k, Q_k), N_k^N, N_k^Path) at decision epoch k."""

    epoch: int
    time_min: float
    location: int               # DEPOT_IDX (-1) for depot 0, or 0..N_GP-1 for GP01..GP30
    empty_slots: int            # Q_k in [0, Q]
    gp_inventory: np.ndarray    # int64, (N_GP,)
    path_inventory: np.ndarray  # int64, (N_PATH,)


@dataclass(frozen=True)
class Action:
    """MDP decision x_k = (x_k^L, x_k^D, x_k^R)."""

    x_l: int
    x_d: int                    # target GP index 0..N_GP-1, or state.location if waiting
    x_r: int
    is_wait: bool
    cost: float | None = None
    est_arrival_min: float | None = None


class Policy(Protocol):
    name: str

    def select_action(self, state: State, rates: DailyDemandRates) -> Action:
        ...


def build_depot_travel_times(dataset: Dataset, depot: DepotConfig) -> np.ndarray:
    """Return travel times tau_{0, i} (min) from virtual depot 0 to each GP i."""
    if depot.mode == "virtual_zero":
        return np.zeros(dataset.n_gp, dtype=np.float64)
    if depot.mode == "virtual_uniform":
        return np.full(dataset.n_gp, depot.uniform_travel_time_min, dtype=np.float64)
    if depot.mode == "gp_start":
        if depot.start_gp not in dataset.gp_to_idx:
            raise ValueError(f"Unknown depot.start_gp: {depot.start_gp!r}")
        return np.zeros(dataset.n_gp, dtype=np.float64)
    raise ValueError(f"Unsupported depot.mode: {depot.mode!r}")


class NoRepositioningPolicy:
    """Benchmark NRP (Luo et al. 2022 Sec 5.2): mover stays idle for the entire shift."""

    name = "NRP"

    def __init__(self, ops: OperationsConfig) -> None:
        self.ops = ops

    def select_action(self, state: State, rates: DailyDemandRates) -> Action:
        return Action(
            x_l=0,
            x_d=state.location,
            x_r=0,
            is_wait=True,
            cost=0.0,
            est_arrival_min=state.time_min + self.ops.tau_w,
        )


class RollingCFAPolicy:
    """Team 1's Rolling CFA policy without virtual post-arrival actions (hw8_2.pdf Sec 3-4)."""

    name = "CFA"

    def __init__(
        self,
        dataset: Dataset,
        ops: OperationsConfig,
        depot: DepotConfig,
        params: CFAParams,
    ) -> None:
        self.dataset = dataset
        self.ops = ops
        self.depot = depot
        self.params = params
        self.depot_travel_time = build_depot_travel_times(dataset, depot)

        # Precompute per-origin target arrays, time caps, and path incidence matrices
        n_gp = dataset.n_gp
        n_path = dataset.n_path
        self._gp_cap_f = dataset.gp_capacity.astype(np.float64)
        self._depot_targets = np.arange(n_gp, dtype=np.int64)
        self._depot_r_cap = np.floor(
            params.phi * self.depot_travel_time / ops.tau_a + _FLOOR_EPS
        ).astype(np.int64)
        self._depot_n_arc = np.zeros(n_gp, dtype=np.int64)

        self._gp_targets: list[np.ndarray] = []
        self._gp_tau: list[np.ndarray] = []
        self._gp_r_cap: list[np.ndarray] = []
        self._arc_path_inc: list[np.ndarray] = []
        for u in range(n_gp):
            targets = np.array([v for v in range(n_gp) if v != u], dtype=np.int64)
            tau_u = dataset.arc_travel_time[u, targets].copy()
            r_cap_u = np.floor(params.phi * tau_u / ops.tau_a + _FLOOR_EPS).astype(np.int64)
            inc = np.zeros((len(targets), n_path), dtype=np.float64)
            for row_idx, v in enumerate(targets):
                bp = dataset.arc_base_paths[u][int(v)]
                if bp:
                    inc[row_idx, list(bp)] = 1.0
            self._gp_targets.append(targets)
            self._gp_tau.append(tau_u)
            self._gp_r_cap.append(r_cap_u)
            self._arc_path_inc.append(inc)

        # Optional per-GP static priority weights (Option C)
        self._static_gp_weights: np.ndarray | None = None
        if params.gp_weight_mode == "uniform":
            self._static_gp_weights = np.ones(n_gp, dtype=np.float64)
        elif params.gp_weight_mode == "hub_boost":
            if params.hub_gp not in dataset.gp_to_idx:
                raise ValueError(f"Unknown cfa.hub_gp: {params.hub_gp!r}")
            w = np.ones(n_gp, dtype=np.float64)
            w[dataset.gp_to_idx[params.hub_gp]] = params.hub_weight
            self._static_gp_weights = w

    def _gp_weights(self, rates: DailyDemandRates) -> np.ndarray:
        if self._static_gp_weights is not None:
            return self._static_gp_weights
        # gp_weight_mode == "demand_share": normalized mean-1 predicted departures (zero leakage)
        dep_sum = rates.rate_minus.sum(axis=0)
        mean_dep = float(dep_sum.mean())
        if mean_dep <= 1e-12:
            return np.ones(self.dataset.n_gp, dtype=np.float64)
        return dep_sum / mean_dep

    def generate_loading_candidates(self, state: State, rates: DailyDemandRates) -> list[int]:
        """Step 1: Eq. (1)-(2) integer loading/unloading candidate set X_k^L."""
        if state.location == DEPOT_IDX:
            return [0]

        l_k = state.location
        t_k = state.time_min
        n_lk = int(state.gp_inventory[l_k])
        q_lk = int(self.dataset.gp_capacity[l_k])
        q_rem = state.empty_slots
        q_cap = self.ops.vehicle_capacity
        shift_end = self.ops.shift_duration_min

        t_end = min(t_k + self.params.tau_l, shift_end)
        delta_win = n_lk + rates.integral_net(t_k, t_end, l_k)

        if self.params.loading_horizon_mode == "shift_guarded":
            delta_shift = n_lk + rates.integral_net(t_k, shift_end, l_k)
            delta_min = min(delta_win, delta_shift)
            if delta_min > 0.0:
                max_load = min(math.floor(delta_min + _FLOOR_EPS), q_rem, n_lk)
                return list(range(0, max_load + 1))
            if delta_win < 0.0 or (self.params.gamma_prepos > 0.0 and delta_shift < 0.0):
                max_unload = min(math.floor(-delta_min + _FLOOR_EPS), q_cap - q_rem, q_lk - n_lk)
                return list(range(-max_unload, 1))
            return [0]

        if delta_win > 0.0:
            max_load = min(math.floor(delta_win + _FLOOR_EPS), q_rem, n_lk)
            return list(range(0, max_load + 1))
        if delta_win < 0.0:
            max_unload = min(math.floor(-delta_win + _FLOOR_EPS), q_cap - q_rem, q_lk - n_lk)
            return list(range(-max_unload, 1))
        return [0]

    def _arc_travel_and_inventory(
        self, from_loc: int, to_gp: int, path_inv: np.ndarray
    ) -> tuple[float, int]:
        if from_loc == DEPOT_IDX:
            return float(self.depot_travel_time[to_gp]), 0
        tau_ij = float(self.dataset.arc_travel_time[from_loc, to_gp])
        base_paths = self.dataset.arc_base_paths[from_loc][to_gp]
        n_arc = int(path_inv[list(base_paths)].sum()) if base_paths else 0
        return tau_ij, n_arc

    def select_action(self, state: State, rates: DailyDemandRates) -> Action:
        """Steps 1-4: enumerate X_k^CFA(S_k), evaluate Eq. (5)-(10), apply wait fallback."""
        ops = self.ops
        p = self.params
        t_k = state.time_min
        shift_end = ops.shift_duration_min
        q_cap = ops.vehicle_capacity
        q_rem = state.empty_slots
        current_load = q_cap - q_rem
        # Waiting advances the clock by tau_w without a separate travel-time charge.
        wait_past_end = p.terminal_load_cutoff and (t_k + ops.tau_w >= shift_end - _HORIZON_EPS)
        wait_cost = 0.0 if wait_past_end else -p.mu * current_load

        gp_weights = self._gp_weights(rates)
        x_l_cands = self.generate_loading_candidates(state, rates)
        # Eq. (2) returns a contiguous integer interval which always contains zero.
        min_x_l = x_l_cands[0]
        xl_vals = np.asarray(x_l_cands, dtype=np.int64)
        n_xl = xl_vals.shape[0]
        local_gain = np.zeros(n_xl, dtype=np.float64)
        if n_xl > 1:
            loc = state.location
            inventories = state.gp_inventory[loc] - xl_vals
            cap_loc = float(self.dataset.gp_capacity[loc])
            local_unmet = rates.local_shortages(
                t_k, inventories, cap_loc, loc, p.tau_d, ops.delta_t
            )
            g_win = local_unmet[-min_x_l] - local_unmet
            if p.gamma_prepos > 0.0:
                rem_shift = max(shift_end - t_k, 0.0)
                local_unmet_sh = rates.local_shortages(
                    t_k, inventories, cap_loc, loc, rem_shift, ops.delta_t
                )
                g_sh = local_unmet_sh[-min_x_l] - local_unmet_sh
                local_gain = gp_weights[loc] * (g_win + p.gamma_prepos * (g_sh - g_win))
            else:
                local_gain = gp_weights[loc] * g_win

        # Vectorized candidate (target_i, x_l, x_r) enumeration across all target GPs (Eq. 3)
        if state.location == DEPOT_IDX:
            targets = self._depot_targets
            tau_vec = self.depot_travel_time
            arc_cap_vec = np.minimum(self._depot_r_cap, self._depot_n_arc)
        else:
            loc = state.location
            targets = self._gp_targets[loc]
            tau_vec = self._gp_tau[loc]
            n_arc_vec = (self._arc_path_inc[loc] @ state.path_inventory).astype(np.int64)
            arc_cap_vec = np.minimum(self._gp_r_cap[loc], n_arc_vec)

        xr_max_mat = np.minimum(arc_cap_vec[:, None], q_rem - xl_vals[None, :])
        counts = np.maximum(xr_max_mat + 1, 0)
        flat_counts = counts.ravel()
        total_pairs = int(flat_counts.sum())
        if total_pairs == 0:
            return Action(
                x_l=0,
                x_d=state.location,
                x_r=0,
                is_wait=True,
                cost=wait_cost,
                est_arrival_min=t_k + ops.tau_w,
            )

        pos_idx = np.flatnonzero(flat_counts)
        pos_counts = flat_counts[pos_idx]
        pair_idx = np.repeat(pos_idx, pos_counts)
        t_pos = pair_idx // n_xl
        xl_pos = pair_idx - t_pos * n_xl

        target_arr = targets[t_pos]
        xl_arr = xl_vals[xl_pos]
        cum_counts = np.cumsum(pos_counts)
        starts = np.repeat(cum_counts - pos_counts, pos_counts)
        xr_arr = np.arange(total_pairs, dtype=np.int64) - starts

        # Eq. (4): estimated arrival times for all candidates
        abs_xl_arr = np.abs(xl_arr)
        dt_arr = ops.tau_n * abs_xl_arr + tau_vec[t_pos] + ops.tau_a * xr_arr
        t_arr = t_k + dt_arr

        # Globally deduplicate (target_i, round(t_arr, 12)) and run ONE batched rollout
        keys = np.empty(total_pairs, dtype=_UNIQUE_KEY_DTYPE)
        keys["g"] = target_arr
        keys["t"] = np.round(t_arr, 12)
        _, first_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)

        uniq_gp = target_arr[first_idx]
        uniq_t_arr = t_arr[first_idx]
        use_dual = p.loading_horizon_mode == "shift_guarded" or p.gamma_prepos > 0.0
        if use_dual:
            u_uniq, e_uniq, u_sh_uniq, e_sh_uniq = rates.evaluate_multi_gp_dual_horizon_batch(
                t_k=t_k,
                t_arrs=uniq_t_arr,
                init_invs=state.gp_inventory[uniq_gp],
                caps=self._gp_cap_f[uniq_gp],
                gp_indices=uniq_gp,
                tau_d=p.tau_d,
                tau_l=p.tau_l,
                delta_t=ops.delta_t,
            )
            if p.loading_horizon_mode == "shift_guarded":
                e_uniq = np.minimum(e_uniq, np.where(u_sh_uniq > _HORIZON_EPS, 0.0, e_sh_uniq))
            u_sh_arr = u_sh_uniq[inv_idx]
        else:
            u_uniq, e_uniq = rates.evaluate_multi_gp_lookahead_batch(
                t_k=t_k,
                t_arrs=uniq_t_arr,
                init_invs=state.gp_inventory[uniq_gp],
                caps=self._gp_cap_f[uniq_gp],
                gp_indices=uniq_gp,
                tau_d=p.tau_d,
                tau_l=p.tau_l,
                delta_t=ops.delta_t,
            )
            u_sh_arr = None

        u_arr = u_uniq[inv_idx]
        e_arr = e_uniq[inv_idx]

        # Eq. (5) & Eq. (10): 3-bucket partition (immediate, pre-pos, excess retained)
        r_arr = (current_load + xl_arr + xr_arr).astype(np.float64)
        relieved = np.minimum(r_arr, u_arr)
        w_target = gp_weights[target_arr]
        mu_eff: float | np.ndarray = (
            np.where(t_arr < shift_end - _HORIZON_EPS, p.mu, 0.0)
            if p.terminal_load_cutoff
            else p.mu
        )
        if p.gamma_prepos > 0.0 and u_sh_arr is not None:
            prepos_rel = np.minimum(r_arr - relieved, np.maximum(u_sh_arr - u_arr, 0.0))
            excess_retained = r_arr - relieved - prepos_rel
            cost_arr = (
                p.lam * dt_arr
                - w_target * p.beta * relieved
                - w_target * p.gamma_prepos * prepos_rel
                - p.eta * np.minimum(q_cap - r_arr, e_arr)
                - mu_eff * excess_retained
                - local_gain[xl_pos]
            )
        else:
            cost_arr = (
                p.lam * dt_arr
                - w_target * p.beta * relieved
                - p.eta * np.minimum(q_cap - r_arr, e_arr)
                - mu_eff * (r_arr - relieved)
                - local_gain[xl_pos]
            )

        # Pure travel forgoes the shortage relief or collection opportunity here.
        if state.location != DEPOT_IDX:
            j = state.location
            u0, e0 = rates.evaluate_node_lookahead_batch(
                t_k, np.array([t_k]), state.gp_inventory[j], self._gp_cap_f[j],
                j, p.tau_d, p.tau_l, ops.delta_t,
            )
            opportunity = (p.beta - p.mu) * min(current_load, u0[0]) + p.eta * min(q_rem, e0[0])
            cost_arr[(xl_arr == 0) & (xr_arr == 0)] += opportunity

        global_min = float(cost_arr.min())
        # Step 4 fallback: wait at current node if no move beats waiting cost
        if global_min >= wait_cost - _TIE_TOL:
            return Action(
                x_l=0,
                x_d=state.location,
                x_r=0,
                is_wait=True,
                cost=wait_cost,
                est_arrival_min=t_k + ops.tau_w,
            )

        # Exact global pooled tie-breaking: (dt, abs(x_l), x_r, target_i)
        tied = np.flatnonzero(cost_arr <= global_min + _TIE_TOL)
        best_idx = int(
            min(
                tied,
                key=lambda i: (
                    float(dt_arr[i]),
                    int(abs_xl_arr[i]),
                    int(xr_arr[i]),
                    int(target_arr[i]),
                ),
            )
        )
        return Action(
            x_l=int(xl_arr[best_idx]),
            x_d=int(target_arr[best_idx]),
            x_r=int(xr_arr[best_idx]),
            is_wait=False,
            cost=float(cost_arr[best_idx]),
            est_arrival_min=t_k + float(dt_arr[best_idx]),
        )
