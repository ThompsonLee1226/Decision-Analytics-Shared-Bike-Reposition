"""Real-time per-GP statistical state indicators and system-level state summaries."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .rates import DailyDemandRates

REGIME_BALANCED = 0
REGIME_SURPLUS = 1
REGIME_WATCH_HUB = 2
REGIME_CRITICAL = 3
REGIME_STOCKOUT = 4

REGIME_NAMES: tuple[str, ...] = (
    "BALANCED",
    "SURPLUS_SOURCE",
    "WATCH_HUB",
    "CRITICAL",
    "STOCKOUT",
)

REGIME_LABELS_ZH: tuple[str, ...] = (
    "平稳",
    "补给源",
    "潜缺核心",
    "濒危预警",
    "缺车中",
)

_EPS = 1e-12


@dataclass(frozen=True)
class GPStatePanel:
    """Six per-GP statistical state indicators over the (N_BINS + 1) shift time grid."""

    times_min: np.ndarray        # float64, (N_TIMES,)
    fill_ratio: np.ndarray       # float64, (N_TIMES, N_GP), n_{t,i} / q_i
    imbalance_q: np.ndarray      # float64, (N_TIMES, N_GP), Delta(tau_l) / Q
    shift_balance_q: np.ndarray  # float64, (N_TIMES, N_GP), Delta(T - t) / Q
    shortage_u: np.ndarray       # float64, (N_TIMES, N_GP), U_{t,i}(tau_d)
    surplus_e: np.ndarray        # float64, (N_TIMES, N_GP), E_{t,i}(tau_l)
    shortage_risk: np.ndarray    # float64, (N_TIMES, N_GP), U(tau_d) / max(D(tau_d), 1)
    tts_min: np.ndarray          # float64, (N_TIMES, N_GP), minutes to stockout (NaN if safe)
    net_drain_30m: np.ndarray    # float64, (N_TIMES, N_GP), (lambda^- - lambda^+) * 30
    regime: np.ndarray           # int8,    (N_TIMES, N_GP), 0..4


@dataclass(frozen=True)
class SystemStateSummary:
    """Cross-sectional network summary statistics across all GPs at each time bin."""

    times_min: np.ndarray                  # float64, (N_TIMES,)
    regime_counts: np.ndarray              # int64,   (N_TIMES, 5)
    total_window_deficit: np.ndarray       # float64, (N_TIMES,)
    total_harvestable_surplus: np.ndarray  # float64, (N_TIMES,)
    network_l1_imbalance_q: np.ndarray     # float64, (N_TIMES,)
    gp01_cum_unmet_share: np.ndarray       # float64, (N_TIMES,)
    top3_cum_unmet_share: np.ndarray       # float64, (N_TIMES,)


def _cumulative_dep_at_times(rates: DailyDemandRates, times: np.ndarray) -> np.ndarray:
    """Return cumulative departure integral (len(times), N_GP) from 0 to clipped times."""
    cum_dep = np.zeros((rates.n_slots + 1, rates.n_gp), dtype=np.float64)
    np.cumsum(rates.rate_minus * rates.slot_duration_min, axis=0, out=cum_dep[1:])
    t_clip = np.clip(times, 0.0, rates.horizon_min)
    slots = np.minimum((t_clip // rates.slot_duration_min).astype(np.int64), rates.n_slots - 1)
    rem = (t_clip - slots * rates.slot_duration_min)[:, None]
    return cum_dep[slots] + rates.rate_minus[slots] * rem


def _cumulative_net_at_times(rates: DailyDemandRates, times: np.ndarray) -> np.ndarray:
    """Return cumulative net integral (len(times), N_GP) from 0 to clipped times."""
    t_clip = np.clip(times, 0.0, rates.horizon_min)
    slots = np.minimum((t_clip // rates.slot_duration_min).astype(np.int64), rates.n_slots - 1)
    rem = (t_clip - slots * rates.slot_duration_min)[:, None]
    return rates.cum_net[slots] + rates.net_rate[slots] * rem


def _compute_tts_matrix(
    gp_inv: np.ndarray,
    gp_cap: np.ndarray,
    times_min: np.ndarray,
    rates: DailyDemandRates,
    delta_t: float,
    net_drain_30m: np.ndarray,
    active_unmet: np.ndarray,
) -> np.ndarray:
    """Compute exact Eq. (6) time-to-stockout (min) over [t, T]; NaN if no stockout before T."""
    n_times, n_gp = gp_inv.shape
    tts = np.full((n_times, n_gp), np.nan, dtype=np.float64)
    if n_times <= 1:
        return tts

    n_active_t = n_times - 1  # Exclude terminal time t = T (remaining horizon is 0)
    t_start = np.repeat(times_min[:n_active_t], n_gp)
    t_end = np.full_like(t_start, rates.horizon_min)
    gp_idx = np.tile(np.arange(n_gp, dtype=np.int64), n_active_t)
    cap_flat = np.tile(gp_cap, n_active_t)
    n_curr = gp_inv[:n_active_t].reshape(-1).astype(np.float64).copy()

    drain_flat = net_drain_30m[:n_active_t].reshape(-1)
    unmet_flat = active_unmet[:n_active_t].reshape(-1)

    tts_flat = np.full(n_curr.shape, np.nan, dtype=np.float64)
    already_out = (n_curr <= _EPS) & ((drain_flat > 1e-9) | (unmet_flat > 0.0))
    tts_flat[already_out] = 0.0
    hit = already_out.copy()

    max_dur = float(np.maximum(t_end - t_start, 0.0).max())
    if max_dur > _EPS:
        max_steps = int(math.ceil(max_dur / delta_t))
        a = np.minimum(t_start, t_end)
        cum_a = rates._cumulative_net_clamped(a, gp_idx)

        for _ in range(max_steps):
            b = np.minimum(a + delta_t, t_end)
            step_len = b - a
            active = (step_len > _EPS) & (~hit)
            if not active.any():
                break
            cum_b = rates._cumulative_net_clamped(b, gp_idx)
            dnet = cum_b - cum_a

            crossing = active & (dnet < -_EPS) & ((n_curr + dnet) <= _EPS)
            if crossing.any():
                frac = np.clip(n_curr[crossing] / (-dnet[crossing]), 0.0, 1.0)
                tts_flat[crossing] = (a[crossing] - t_start[crossing]) + step_len[crossing] * frac
                hit[crossing] = True

            n_next = np.minimum(np.maximum(n_curr + dnet, 0.0), cap_flat)
            n_curr = np.where(active, n_next, n_curr)
            a = b
            cum_a = cum_b

    tts[:n_active_t] = tts_flat.reshape(n_active_t, n_gp)
    return tts


def compute_gp_state_panel(
    gp_inv_bins: np.ndarray,
    gp_unmet_bins: np.ndarray,
    gp_capacity: np.ndarray,
    rates: DailyDemandRates,
    tau_l: float,
    tau_d: float,
    delta_t: float,
    tau_u: float,
    vehicle_capacity: int,
) -> tuple[GPStatePanel, SystemStateSummary]:
    """Compute all 6 per-GP state indicators, 5-regime tags, and network summaries."""
    inv = np.asarray(gp_inv_bins, dtype=np.float64)
    unmet = np.asarray(gp_unmet_bins, dtype=np.float64)
    cap = np.asarray(gp_capacity, dtype=np.float64)
    if inv.ndim != 2 or unmet.ndim != 2 or inv.shape[1] != cap.shape[0]:
        raise ValueError(
            f"Incompatible shapes: inv={inv.shape}, unmet={unmet.shape}, cap={cap.shape}"
        )
    if inv.shape[0] != unmet.shape[0] + 1:
        raise ValueError(
            f"Expected inv rows == unmet rows + 1, got {inv.shape[0]} vs {unmet.shape[0]}"
        )

    n_times, n_gp = inv.shape
    n_bins = n_times - 1
    q_cap = float(vehicle_capacity)
    times_min = np.arange(n_times, dtype=np.float64) * float(tau_u)

    # 1. Fill Ratio: n_{t,i} / q_i
    fill_ratio = inv / np.maximum(cap[None, :], 1.0)

    # 2. Vehicle-Unit Lookahead Imbalance & Full-Shift Balance
    cum_now = _cumulative_net_at_times(rates, times_min)
    cum_tau_l = _cumulative_net_at_times(rates, np.minimum(times_min + tau_l, rates.horizon_min))
    cum_end = rates.cum_net[rates.n_slots][None, :]

    delta_tau_l = inv + (cum_tau_l - cum_now)
    delta_shift = inv + (cum_end - cum_now)
    imbalance_q = delta_tau_l / q_cap
    shift_balance_q = delta_shift / q_cap

    # 3. Lookahead Shortage U(tau_d), Surplus E(tau_l), and Shortage Risk Ratio
    t_flat = np.repeat(times_min, n_gp)
    gp_flat = np.tile(np.arange(n_gp, dtype=np.int64), n_times)
    inv_flat = inv.reshape(-1)
    cap_flat = np.tile(cap, n_times)
    t_end_d = np.minimum(t_flat + tau_d, rates.horizon_min)
    t_end_l = np.minimum(t_flat + tau_l, rates.horizon_min)

    if abs(tau_d - tau_l) <= _EPS:
        e_flat, u_flat = rates._rollout_segment_batch(
            inv_flat, t_flat, t_end_d, cap_flat, gp_flat, delta_t, accum_shortage=True
        )
    else:
        _, u_flat = rates._rollout_segment_batch(
            inv_flat, t_flat, t_end_d, cap_flat, gp_flat, delta_t, accum_shortage=True
        )
        e_flat, _ = rates._rollout_segment_batch(
            inv_flat, t_flat, t_end_l, cap_flat, gp_flat, delta_t, accum_shortage=False
        )

    shortage_u = u_flat.reshape(n_times, n_gp)
    surplus_e = e_flat.reshape(n_times, n_gp)
    shortage_u[-1] = 0.0
    surplus_e[-1] = 0.0

    dep_now = _cumulative_dep_at_times(rates, times_min)
    dep_tau_d = _cumulative_dep_at_times(rates, np.minimum(times_min + tau_d, rates.horizon_min))
    dep_win = np.maximum(dep_tau_d - dep_now, 0.0)
    shortage_risk = np.clip(shortage_u / np.maximum(dep_win, 1.0), 0.0, 1.0)

    # 5. Instantaneous Net Drain Rate (bikes / 30 min)
    slot_idx = np.minimum(
        (times_min // rates.slot_duration_min).astype(np.int64), rates.n_slots - 1
    )
    net_drain_30m = (rates.rate_minus[slot_idx] - rates.rate_plus[slot_idx]) * 30.0

    # Active realized unmet associated with each time boundary (bin b for b < n_bins; last bin at T)
    active_unmet = np.zeros((n_times, n_gp), dtype=np.float64)
    if n_bins > 0:
        active_unmet[:n_bins] = unmet
        active_unmet[n_bins] = unmet[-1]

    # 4. Time-to-Stockout (minutes)
    tts_min = _compute_tts_matrix(
        inv, cap, times_min, rates, delta_t, net_drain_30m, active_unmet
    )

    # 6. Five-State Regime Classification (STOCKOUT > CRITICAL > WATCH_HUB > SURPLUS > BALANCED)
    regime = np.full((n_times, n_gp), REGIME_BALANCED, dtype=np.int8)
    is_surplus = (delta_shift >= 0.0) & (surplus_e >= 5.0)
    is_watch = (shortage_u < 5.0) & (delta_shift < -q_cap)
    is_critical = (np.isfinite(tts_min) & (tts_min <= 30.0)) | (shortage_u >= 5.0)
    is_stockout = (inv <= _EPS) & ((net_drain_30m > 1e-9) | (active_unmet > 0.0))

    # Terminal time t=T has empty future lookahead: classify only STOCKOUT / SURPLUS / BALANCED
    is_surplus[-1] = inv[-1] >= 5.0
    is_watch[-1] = False
    is_critical[-1] = False
    is_stockout[-1] = (inv[-1] <= _EPS) & (active_unmet[-1] > 0.0)

    regime[is_surplus] = REGIME_SURPLUS
    regime[is_watch] = REGIME_WATCH_HUB
    regime[is_critical] = REGIME_CRITICAL
    regime[is_stockout] = REGIME_STOCKOUT

    panel = GPStatePanel(
        times_min=times_min,
        fill_ratio=fill_ratio,
        imbalance_q=imbalance_q,
        shift_balance_q=shift_balance_q,
        shortage_u=shortage_u,
        surplus_e=surplus_e,
        shortage_risk=shortage_risk,
        tts_min=tts_min,
        net_drain_30m=net_drain_30m,
        regime=regime,
    )

    # System-level cross-sectional summary series
    regime_counts = np.zeros((n_times, len(REGIME_NAMES)), dtype=np.int64)
    for code in range(len(REGIME_NAMES)):
        regime_counts[:, code] = (regime == code).sum(axis=1)

    total_window_deficit = shortage_u.sum(axis=1)
    total_harvestable_surplus = surplus_e.sum(axis=1)
    network_l1_imbalance_q = 0.5 * np.abs(imbalance_q).sum(axis=1)

    cum_unmet_gp = np.zeros((n_times, n_gp), dtype=np.float64)
    if n_bins > 0:
        np.cumsum(unmet, axis=0, out=cum_unmet_gp[1:])
    cum_unmet_tot = cum_unmet_gp.sum(axis=1)
    safe_tot = np.where(cum_unmet_tot > _EPS, cum_unmet_tot, 1.0)
    gp01_cum_unmet_share = np.where(cum_unmet_tot > _EPS, cum_unmet_gp[:, 0] / safe_tot, 0.0)
    top3_sum = np.sort(cum_unmet_gp, axis=1)[:, -min(3, n_gp) :].sum(axis=1)
    top3_cum_unmet_share = np.where(cum_unmet_tot > _EPS, top3_sum / safe_tot, 0.0)

    summary = SystemStateSummary(
        times_min=times_min,
        regime_counts=regime_counts,
        total_window_deficit=total_window_deficit,
        total_harvestable_surplus=total_harvestable_surplus,
        network_l1_imbalance_q=network_l1_imbalance_q,
        gp01_cum_unmet_share=gp01_cum_unmet_share,
        top3_cum_unmet_share=top3_cum_unmet_share,
    )
    return panel, summary
