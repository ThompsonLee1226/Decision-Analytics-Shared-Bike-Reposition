"""Piecewise-constant half-hourly demand rates, O(1) integrals, and Eq. (6)-(9) lookahead."""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12
_HORIZON_EPS = 1e-9


class DailyDemandRates:
    """One day's piecewise-constant GP supply/demand rates (bikes/min) over [0, T]."""

    def __init__(
        self,
        gp_dep_counts: np.ndarray,
        gp_arr_counts: np.ndarray,
        slot_duration_min: float = 30.0,
    ) -> None:
        """Initialize from half-hourly (N_SLOT, N_GP) predicted departures and arrivals."""
        dep = np.asarray(gp_dep_counts, dtype=np.float64)
        arr = np.asarray(gp_arr_counts, dtype=np.float64)
        if dep.ndim != 2 or dep.shape != arr.shape:
            raise ValueError(
                f"Expected matching 2D (N_SLOT, N_GP) arrays, got {dep.shape}, {arr.shape}"
            )
        if slot_duration_min <= 0:
            raise ValueError(f"slot_duration_min must be > 0, got {slot_duration_min}")

        self.n_slots, self.n_gp = dep.shape
        self.slot_duration_min = float(slot_duration_min)
        self.horizon_min = self.n_slots * self.slot_duration_min

        # Instantaneous rates lambda^+ (supply/arrivals) and lambda^- (demand/departures)
        self.rate_plus = arr / self.slot_duration_min
        self.rate_minus = dep / self.slot_duration_min
        self.net_rate = self.rate_plus - self.rate_minus  # (N_SLOT, N_GP)

        # Cumulative net supply integral at slot boundaries 0..N_SLOT
        self.cum_net = np.zeros((self.n_slots + 1, self.n_gp), dtype=np.float64)
        np.cumsum(self.net_rate * self.slot_duration_min, axis=0, out=self.cum_net[1:])

    def cumulative_net_scalar(self, t: float, gp_idx: int) -> float:
        """Exact integral of (lambda^+ - lambda^-) from 0 to clipped t for one GP."""
        t_clip = min(max(float(t), 0.0), self.horizon_min)
        if t_clip >= self.horizon_min:
            return float(self.cum_net[self.n_slots, gp_idx])
        slot = min(int(t_clip // self.slot_duration_min), self.n_slots - 1)
        rem = t_clip - slot * self.slot_duration_min
        return float(self.cum_net[slot, gp_idx] + self.net_rate[slot, gp_idx] * rem)

    def _cumulative_net_clamped(self, t: np.ndarray, gp_idx: int | np.ndarray) -> np.ndarray:
        """Exact integral of (lambda^+ - lambda^-) for t already clamped to [0, T]."""
        slots = (t // self.slot_duration_min).astype(np.int64)
        np.minimum(slots, self.n_slots - 1, out=slots)
        rem = t - slots * self.slot_duration_min
        return self.cum_net[slots, gp_idx] + self.net_rate[slots, gp_idx] * rem

    def cumulative_net_array(self, t: np.ndarray, gp_idx: int) -> np.ndarray:
        """Vectorized exact integral of (lambda^+ - lambda^-) from 0 to clipped t for one GP."""
        t_clip = np.clip(t, 0.0, self.horizon_min)
        return self._cumulative_net_clamped(t_clip, gp_idx)

    def integral_net(self, t0: float, t1: float, gp_idx: int) -> float:
        """Exact integral of (lambda^+ - lambda^-) over [t0, t1] clipped to [0, T]."""
        if t1 <= t0:
            return 0.0
        return self.cumulative_net_scalar(t1, gp_idx) - self.cumulative_net_scalar(t0, gp_idx)

    def _rollout_segment_batch(
        self,
        n_bar: np.ndarray,
        t_start: np.ndarray,
        t_end: np.ndarray,
        cap: float | np.ndarray,
        gp_idx: int | np.ndarray,
        delta_t: float,
        accum_shortage: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance Eq. (6) inventory and optional Eq. (7) shortage over [t_start, t_end].

        Supports both single-GP (scalar cap, int gp_idx) and heterogeneous multi-GP
        (1D array cap, 1D int64 gp_idx) batches with exact boundary-aligned delta_t steps.
        """
        t_s = np.clip(t_start, 0.0, self.horizon_min)
        t_e = np.clip(t_end, 0.0, self.horizon_min)
        durations = np.maximum(t_e - t_s, 0.0)
        shortage = np.zeros_like(n_bar)
        max_dur = float(durations.max()) if durations.size else 0.0
        if max_dur <= _EPS:
            return n_bar, shortage

        max_steps = int(math.ceil(max_dur / delta_t))
        n_curr = n_bar.copy()
        a = np.minimum(t_s, t_e)
        cum_a = self._cumulative_net_clamped(a, gp_idx)

        for _ in range(max_steps):
            b = np.minimum(a + delta_t, t_e)
            active = (b - a) > _EPS
            if not active.any():
                break
            cum_b = self._cumulative_net_clamped(b, gp_idx)
            delta_net = cum_b - cum_a
            if accum_shortage:
                shortage += np.where(active, np.maximum(-delta_net - n_curr, 0.0), 0.0)
            n_next = np.minimum(np.maximum(n_curr + delta_net, 0.0), cap)
            n_curr = np.where(active, n_next, n_curr)
            a = b
            cum_a = cum_b
        return n_curr, shortage

    def local_shortages(
        self,
        t_k: float,
        inventories: np.ndarray,
        cap: float,
        gp_idx: int,
        horizon: float,
        delta_t: float,
    ) -> np.ndarray:
        """Forecast unserved pickups at this GP for each post-action inventory."""
        start = np.full(inventories.shape, t_k, dtype=np.float64)
        end = np.full_like(start, min(t_k + horizon, self.horizon_min))
        _, shortages = self._rollout_segment_batch(
            inventories.astype(np.float64),
            start,
            end,
            cap,
            gp_idx,
            delta_t,
            accum_shortage=True,
        )
        return shortages

    def evaluate_node_lookahead_batch(
        self,
        t_k: float,
        t_arrs: np.ndarray,
        init_inv: float,
        cap: float,
        gp_idx: int,
        tau_d: float,
        tau_l: float,
        delta_t: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Eq. (6)-(9) (U, E) for a batch of candidate arrival times at one GP.

        Follows boundary-aligned discretization:
        1. [t_k, t_arr]: natural inventory evolution (no shortage counted in U).
        2. Post-arrival windows [t_arr, min(t_arr + tau_d, T)] (for U) and
           [t_arr, min(t_arr + tau_l, T)] (for E) evolve from n_bar(t_arr) on their own
           boundary-aligned delta_t grids (shared single rollout when tau_d == tau_l).
        When t_arr >= T, both post-arrival windows are empty so U = 0 and E = 0.
        """
        t_arr_vec = np.asarray(t_arrs, dtype=np.float64)
        n_items = t_arr_vec.shape[0]
        u_out = np.zeros(n_items, dtype=np.float64)
        e_out = np.zeros(n_items, dtype=np.float64)
        if n_items == 0:
            return u_out, e_out

        valid = t_arr_vec < (self.horizon_min - _HORIZON_EPS)
        if not valid.any():
            return u_out, e_out

        t_arr_v = t_arr_vec[valid]
        t_k_vec = np.full_like(t_arr_v, float(t_k))
        n_bar = np.full_like(t_arr_v, float(init_inv))

        # Segment 1: [t_k, t_arr] — travel/action window before arriving at node i
        n_arr, _ = self._rollout_segment_batch(
            n_bar, t_k_vec, t_arr_v, cap, gp_idx, delta_t, accum_shortage=False
        )

        t_end_d = np.minimum(t_arr_v + tau_d, self.horizon_min)
        t_end_l = np.minimum(t_arr_v + tau_l, self.horizon_min)

        if abs(tau_d - tau_l) <= _EPS:
            n_end, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap, gp_idx, delta_t, accum_shortage=True
            )
            e_v = n_end
        else:
            _, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap, gp_idx, delta_t, accum_shortage=True
            )
            e_v, _ = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_l, cap, gp_idx, delta_t, accum_shortage=False
            )

        u_out[valid] = u_v
        e_out[valid] = e_v
        return u_out, e_out

    def evaluate_multi_gp_lookahead_batch(
        self,
        t_k: float,
        t_arrs: np.ndarray,
        init_invs: np.ndarray,
        caps: np.ndarray,
        gp_indices: np.ndarray,
        tau_d: float,
        tau_l: float,
        delta_t: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Eq. (6)-(9) (U, E) across multiple target GPs in a single vectorized pass."""
        t_arr_vec = np.asarray(t_arrs, dtype=np.float64)
        n_items = t_arr_vec.shape[0]
        u_out = np.zeros(n_items, dtype=np.float64)
        e_out = np.zeros(n_items, dtype=np.float64)
        if n_items == 0:
            return u_out, e_out

        valid = t_arr_vec < (self.horizon_min - _HORIZON_EPS)
        if not valid.any():
            return u_out, e_out

        t_arr_v = t_arr_vec[valid]
        gp_v = np.asarray(gp_indices, dtype=np.int64)[valid]
        init_v = np.asarray(init_invs, dtype=np.float64)[valid]
        cap_v = np.asarray(caps, dtype=np.float64)[valid]
        t_k_vec = np.full_like(t_arr_v, float(t_k))

        n_arr, _ = self._rollout_segment_batch(
            init_v, t_k_vec, t_arr_v, cap_v, gp_v, delta_t, accum_shortage=False
        )

        t_end_d = np.minimum(t_arr_v + tau_d, self.horizon_min)
        t_end_l = np.minimum(t_arr_v + tau_l, self.horizon_min)

        if abs(tau_d - tau_l) <= _EPS:
            e_v, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap_v, gp_v, delta_t, accum_shortage=True
            )
        else:
            _, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap_v, gp_v, delta_t, accum_shortage=True
            )
            e_v, _ = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_l, cap_v, gp_v, delta_t, accum_shortage=False
            )

        u_out[valid] = u_v
        e_out[valid] = e_v
        return u_out, e_out

    def evaluate_multi_gp_dual_horizon_batch(
        self,
        t_k: float,
        t_arrs: np.ndarray,
        init_invs: np.ndarray,
        caps: np.ndarray,
        gp_indices: np.ndarray,
        tau_d: float,
        tau_l: float,
        delta_t: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute window (U, E) and full-shift (U_shift, E_shift) in a single batched pass."""
        t_arr_vec = np.asarray(t_arrs, dtype=np.float64)
        n_items = t_arr_vec.shape[0]
        u_out = np.zeros(n_items, dtype=np.float64)
        e_out = np.zeros(n_items, dtype=np.float64)
        u_sh_out = np.zeros(n_items, dtype=np.float64)
        e_sh_out = np.zeros(n_items, dtype=np.float64)
        if n_items == 0:
            return u_out, e_out, u_sh_out, e_sh_out

        valid = t_arr_vec < (self.horizon_min - _HORIZON_EPS)
        if not valid.any():
            return u_out, e_out, u_sh_out, e_sh_out

        t_arr_v = t_arr_vec[valid]
        gp_v = np.asarray(gp_indices, dtype=np.int64)[valid]
        init_v = np.asarray(init_invs, dtype=np.float64)[valid]
        cap_v = np.asarray(caps, dtype=np.float64)[valid]
        t_k_vec = np.full_like(t_arr_v, float(t_k))

        n_arr, _ = self._rollout_segment_batch(
            init_v, t_k_vec, t_arr_v, cap_v, gp_v, delta_t, accum_shortage=False
        )

        t_end_d = np.minimum(t_arr_v + tau_d, self.horizon_min)
        t_end_l = np.minimum(t_arr_v + tau_l, self.horizon_min)
        t_end_sh = np.full_like(t_arr_v, self.horizon_min)

        if abs(tau_d - tau_l) <= _EPS:
            e_v, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap_v, gp_v, delta_t, accum_shortage=True
            )
        else:
            _, u_v = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_d, cap_v, gp_v, delta_t, accum_shortage=True
            )
            e_v, _ = self._rollout_segment_batch(
                n_arr, t_arr_v, t_end_l, cap_v, gp_v, delta_t, accum_shortage=False
            )

        e_sh_v, u_sh_v = self._rollout_segment_batch(
            n_arr, t_arr_v, t_end_sh, cap_v, gp_v, delta_t, accum_shortage=True
        )

        u_out[valid] = u_v
        e_out[valid] = e_v
        u_sh_out[valid] = u_sh_v
        e_sh_out[valid] = e_sh_v
        return u_out, e_out, u_sh_out, e_sh_out
