"""Exact formula spot checks, boundary cases, and scalar-reference equivalence for CFA."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from sim_cfa.config import (
    CFAParams,
    DepotConfig,
    OperationsConfig,
    load_config,
    validate_weight_constraints,
)
from sim_cfa.data import DEPOT_IDX, Dataset, load_dataset
from sim_cfa.policy import Action, RollingCFAPolicy, State
from sim_cfa.rates import DailyDemandRates

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _make_toy_dataset(
    gp_cap: tuple[int, int, int] = (50, 50, 50),
    travel_01: float = 4.0,
    travel_02: float = 6.0,
    travel_12: float = 5.0,
) -> Dataset:
    gp_ids = ("GP01", "GP02", "GP03")
    gp_to_idx = {g: i for i, g in enumerate(gp_ids)}
    path_ids = ("A0001", "A0002", "A0003", "A0004", "A0005", "A0006")
    path_to_idx = {p: i for i, p in enumerate(path_ids)}
    arc_tt = np.array(
        [
            [0.0, travel_01, travel_02],
            [travel_01, 0.0, travel_12],
            [travel_02, travel_12, 0.0],
        ],
        dtype=np.float64,
    )
    arc_bp = (
        ((), (0,), (1,)),
        ((2,), (), (3,)),
        ((4,), (5,), ()),
    )
    path_tt = np.array(
        [travel_01, travel_02, travel_01, travel_12, travel_02, travel_12], dtype=np.float64
    )
    zeros_gp = np.zeros((1, 8, 3), dtype=np.float64)
    zeros_gp_i = np.zeros((1, 8, 3), dtype=np.int64)
    zeros_p = np.zeros((1, 8, 6), dtype=np.float64)
    return Dataset(
        gp_ids=gp_ids,
        gp_to_idx=gp_to_idx,
        gp_initial=np.array([10, 10, 10], dtype=np.int64),
        gp_capacity=np.array(gp_cap, dtype=np.int64),
        path_ids=path_ids,
        path_to_idx=path_to_idx,
        path_initial=np.zeros(6, dtype=np.int64),
        path_capacity=np.full(6, 100, dtype=np.int64),
        path_travel_time=path_tt,
        arc_travel_time=arc_tt,
        arc_base_paths=arc_bp,
        dates=("2026-03-02",),
        date_to_idx={"2026-03-02": 0},
        n_slots=8,
        gp_pred_dep=zeros_gp,
        gp_pred_arr=zeros_gp,
        gp_act_dep=zeros_gp_i,
        gp_act_arr=zeros_gp_i,
        path_act_dep=zeros_p,
        path_act_arr=zeros_p,
        patch_ids=("P0001",),
        patch_act_dep=np.zeros((1, 8, 1), dtype=np.int64),
        patch_act_arr=np.zeros((1, 8, 1), dtype=np.int64),
        patch_ptr=np.array([0, 1], dtype=np.int64),
        link_path_idx=np.array([0], dtype=np.int64),
        link_weights=np.ones((1, 8, 1), dtype=np.float64),
    )


def _scalar_cfa_reference(
    policy: RollingCFAPolicy, state: State, rates: DailyDemandRates
) -> Action:
    """Scalar reference with current-GP marginal relief and weighted destination relief."""
    ops = policy.ops
    p = policy.params
    t_k = state.time_min
    t_max_horizon = ops.shift_duration_min
    q_cap = ops.vehicle_capacity
    q_rem = state.empty_slots
    load = q_cap - q_rem

    def rollout_seg(
        n_bar: float, a: float, b: float, cap: float, i: int, count_u: bool
    ) -> tuple[float, float]:
        u_acc = 0.0
        cur = a
        while cur < b - 1e-12:
            nxt = min(cur + ops.delta_t, b)
            dnet = rates.integral_net(cur, nxt, i)
            if count_u:
                u_acc += max(-dnet - n_bar, 0.0)
            n_bar = min(max(n_bar + dnet, 0.0), cap)
            cur = nxt
        return n_bar, u_acc

    x_l_cands = policy.generate_loading_candidates(state, rates)
    local_gain = {0: 0.0}
    opportunity = 0.0
    if state.location != DEPOT_IDX:
        loc = state.location
        end = min(t_k + p.tau_d, t_max_horizon)
        stock = float(state.gp_inventory[loc])
        cap = float(policy.dataset.gp_capacity[loc])
        _, baseline = rollout_seg(stock, t_k, end, cap, loc, count_u=True)
        end_l = min(t_k + p.tau_l, t_max_horizon)
        surplus, _ = rollout_seg(stock, t_k, end_l, cap, loc, count_u=False)
        opportunity = (p.beta - p.mu) * min(load, baseline) + p.eta * min(q_rem, surplus)
        for x_l in x_l_cands:
            _, after = rollout_seg(stock - x_l, t_k, end, cap, loc, count_u=True)
            local_gain[x_l] = baseline - after
    cands: list[tuple[float, float, int, int, int, int]] = []

    for i in range(policy.dataset.n_gp):
        if i == state.location:
            continue
        if state.location == DEPOT_IDX:
            tau_ij = float(policy.depot_travel_time[i])
            n_arc = 0
        else:
            tau_ij = float(policy.dataset.arc_travel_time[state.location, i])
            bp = policy.dataset.arc_base_paths[state.location][i]
            n_arc = int(state.path_inventory[list(bp)].sum())

        r_time_cap = math.floor(p.phi * tau_ij / ops.tau_a + 1e-12)
        cap_i = float(policy.dataset.gp_capacity[i])
        n0_i = float(state.gp_inventory[i])

        for x_l in x_l_cands:
            xr_max = min(r_time_cap, n_arc, q_rem - x_l)
            for x_r in range(xr_max + 1):
                dt = ops.tau_n * abs(x_l) + tau_ij + ops.tau_a * x_r
                t_arr = t_k + dt
                past_end = t_arr >= t_max_horizon - 1e-9
                if past_end:
                    u_val = 0.0
                    e_val = 0.0
                else:
                    n_arr, _ = rollout_seg(n0_i, t_k, t_arr, cap_i, i, count_u=False)
                    t_end_d = min(t_arr + p.tau_d, t_max_horizon)
                    t_end_l = min(t_arr + p.tau_l, t_max_horizon)
                    if abs(p.tau_d - p.tau_l) <= 1e-12:
                        e_val, u_val = rollout_seg(n_arr, t_arr, t_end_d, cap_i, i, count_u=True)
                    else:
                        _, u_val = rollout_seg(n_arr, t_arr, t_end_d, cap_i, i, count_u=True)
                        e_val, _ = rollout_seg(n_arr, t_arr, t_end_l, cap_i, i, count_u=False)

                r_val = float(load + x_l + x_r)
                rel = min(r_val, u_val)
                mu_eff = 0.0 if p.terminal_load_cutoff and past_end else p.mu
                cost = (
                    p.lam * dt
                    - local_gain[x_l]
                    - p.beta * rel
                    - p.eta * min(q_cap - r_val, e_val)
                    - mu_eff * (r_val - rel)
                )
                if x_l == 0 and x_r == 0:
                    cost += opportunity
                cands.append((cost, dt, abs(x_l), x_r, i, x_l))

    wait_past_end = p.terminal_load_cutoff and (t_k + ops.tau_w >= t_max_horizon - 1e-9)
    wait_thr = 0.0 if wait_past_end else -p.mu * load
    min_c = min(c[0] for c in cands)
    tied = [c for c in cands if c[0] <= min_c + 1e-12]
    best = min(tied, key=lambda c: (c[1], c[2], c[3], c[4]))
    if min_c >= wait_thr - 1e-12:
        return Action(0, state.location, 0, True, wait_thr, t_k + ops.tau_w)
    return Action(best[5], best[4], best[3], False, best[0], t_k + best[1])


def test_loading_candidates_eq1_eq2_boundaries() -> None:
    ds = _make_toy_dataset(gp_cap=(12, 50, 50))
    ops = OperationsConfig(vehicle_capacity=10, initial_empty_slots=10)
    params = CFAParams(tau_l=30.0, tau_d=30.0)
    pol = RollingCFAPolicy(ds, ops, DepotConfig(), params)

    # Constant 30-min slot counts for GP01: arr=3.7, dep=0.0 -> net = +3.7 in 30 min
    dep = np.zeros((8, 3))
    arr = np.zeros((8, 3))
    arr[:, 0] = 3.7
    rates = DailyDemandRates(dep, arr, slot_duration_min=30.0)

    # Depot forces {0}
    s_depot = State(0, 0.0, DEPOT_IDX, 10, np.array([5, 0, 0]), np.zeros(6, dtype=np.int64))
    assert pol.generate_loading_candidates(s_depot, rates) == [0]

    # Delta = 2 + 3.7 = 5.7 > 0 -> floor(5.7)=5, but n_lk=2 caps it at 2
    s_surplus = State(1, 0.0, 0, 10, np.array([2, 0, 0]), np.zeros(6, dtype=np.int64))
    assert pol.generate_loading_candidates(s_surplus, rates) == [0, 1, 2]

    # 0 < Delta < 1 -> floor(Delta) = 0 -> {0}
    arr_small = np.zeros((8, 3))
    arr_small[:, 0] = 0.8
    rates_small = DailyDemandRates(dep, arr_small, slot_duration_min=30.0)
    s_small = State(1, 0.0, 0, 10, np.array([0, 0, 0]), np.zeros(6, dtype=np.int64))
    assert pol.generate_loading_candidates(s_small, rates_small) == [0]

    # Deficit: gp_cap=12, n_lk=10 (room=2), net=-15.4 -> Delta=-5.4 -> room=2 caps unload
    dep_def = np.zeros((8, 3))
    dep_def[:, 0] = 15.4
    rates_def = DailyDemandRates(dep_def, np.zeros((8, 3)), slot_duration_min=30.0)
    s_def = State(1, 0.0, 0, 6, np.array([10, 0, 0]), np.zeros(6, dtype=np.int64))
    assert pol.generate_loading_candidates(s_def, rates_def) == [-2, -1, 0]

    # Exact Delta == 0 -> {0}
    rates_zero = DailyDemandRates(np.zeros((8, 3)), np.zeros((8, 3)), slot_duration_min=30.0)
    s_zero = State(1, 0.0, 0, 5, np.array([0, 0, 0]), np.zeros(6, dtype=np.int64))
    assert pol.generate_loading_candidates(s_zero, rates_zero) == [0]


def test_lookahead_slot_alignment_and_late_arrival() -> None:
    # Slot 0 [0, 30): net = -30/30 = -1 bike/min; Slot 1 [30, 60): net = +15/30 = +0.5 bike/min
    dep = np.zeros((8, 3))
    arr = np.zeros((8, 3))
    dep[0, 1] = 30.0
    arr[1, 1] = 15.0
    rates = DailyDemandRates(dep, arr, slot_duration_min=30.0)

    # Start at t_k=22.0 with init_inv=10.0, arrive at t_arr=27.3 (non-multiple of delta_t=5.0)
    # Segment 1 [22.0, 27.3]: slots [22,27] (-5 -> 5), [27,27.3] (-0.3 -> 4.7)
    # tau_d=10.0 -> t_end_d=37.3; tau_l=20.0 -> t_end_l=47.3
    # Segment 2 [27.3, 37.3]:
    #   [27.3, 32.3]: int = -2.7 + 1.15 = -1.55 -> n_bar = 4.7 - 1.55 = 3.15, u = 0
    #   [32.3, 37.3]: int = +2.5 -> n_bar = 5.65, u = 0
    # Segment 3 [37.3, 47.3]: +5.0 -> n_bar = 10.65
    u_arr, e_arr = rates.evaluate_node_lookahead_batch(
        t_k=22.0,
        t_arrs=np.array([27.3, 240.0, 245.5]),
        init_inv=10.0,
        cap=50.0,
        gp_idx=1,
        tau_d=10.0,
        tau_l=20.0,
        delta_t=5.0,
    )
    assert math.isclose(u_arr[0], 0.0, abs_tol=1e-12)
    assert math.isclose(e_arr[0], 10.65, abs_tol=1e-12)
    # t_arr >= T -> U = 0, E = 0
    assert u_arr[1] == 0.0 and e_arr[1] == 0.0
    assert u_arr[2] == 0.0 and e_arr[2] == 0.0


def test_lookahead_independent_grids_no_phase_reset() -> None:
    """Non-multiple (tau_l=4, tau_d=10, delta_t=5) must not reset U's delta_t grid at t_arr+4."""
    # Slot 0 [0, 30): net = -60/30 = -2 bikes/min; Slot 1 [30, 60): net = +60/30 = +2 bikes/min
    dep = np.zeros((8, 3))
    arr = np.zeros((8, 3))
    dep[0, 1] = 60.0
    arr[1, 1] = 60.0
    rates = DailyDemandRates(dep, arr, slot_duration_min=30.0)

    # Arrive at t_arr=26.0 with init_inv=0.0, tau_l=4.0 -> [26, 30], tau_d=10.0 -> [26, 36]:
    # Independent U grid on [26, 36] with delta_t=5:
    #   slot [26, 31]: int = -2*4 + 2*1 = -6 -> u=6, n_bar=0
    #   slot [31, 36]: int = +2*5 = +10 -> u=0, n_bar=10  => U = 6.0
    # (A phase-reset grid [26, 30], [30, 35], [35, 36] would erroneously give U = 8.0.)
    # Independent E grid on [26, 30] with delta_t=5:
    #   slot [26, 30]: int = -8 -> n_bar = 0.0  => E = 0.0
    u_arr, e_arr = rates.evaluate_node_lookahead_batch(
        t_k=26.0,
        t_arrs=np.array([26.0]),
        init_inv=0.0,
        cap=50.0,
        gp_idx=1,
        tau_d=10.0,
        tau_l=4.0,
        delta_t=5.0,
    )
    assert math.isclose(u_arr[0], 6.0, abs_tol=1e-12)
    assert math.isclose(e_arr[0], 0.0, abs_tol=1e-12)


def test_enroute_floor_ulp_tolerance() -> None:
    """0.3 * 1.0 / 0.1 = 2.9999999999999996 in IEEE-754 must floor to 3, not 2."""
    ds = _make_toy_dataset(travel_01=1.0, travel_02=10.0, travel_12=10.0)
    ops = OperationsConfig(vehicle_capacity=10, initial_empty_slots=10, tau_a=0.1)
    params = CFAParams(tau_l=30.0, tau_d=30.0, phi=0.3, lam=0.0, mu=0.5, eta=0.0)
    pol = RollingCFAPolicy(ds, ops, DepotConfig(), params)

    # GP02 needs 10 bikes; arc GP01->GP02 (path 0) has 5 scattered bikes -> cap should be 3
    dep = np.zeros((8, 3))
    dep[0, 1] = 30.0
    rates = DailyDemandRates(dep, np.zeros((8, 3)), slot_duration_min=30.0)
    path_inv = np.array([5, 0, 0, 0, 0, 0], dtype=np.int64)
    state = State(1, 0.0, 0, 10, np.array([0, 0, 0]), path_inv)
    action = pol.select_action(state, rates)
    assert not action.is_wait
    assert action.x_d == 1
    assert action.x_r == 3


def test_wait_fallback_when_no_profitable_move() -> None:
    ds = _make_toy_dataset(travel_01=1.0)
    ops = OperationsConfig(vehicle_capacity=25, initial_empty_slots=15)  # 10 bikes on truck
    params = CFAParams(tau_l=60.0, tau_d=60.0, phi=0.5, lam=0.2, mu=0.5, eta=0.5)
    pol = RollingCFAPolicy(ds, ops, DepotConfig(), params)

    # Even a one-minute move with no benefit should lose to a five-minute wait.
    rates = DailyDemandRates(np.zeros((8, 3)), np.zeros((8, 3)), slot_duration_min=30.0)
    state = State(3, 30.0, 0, 15, np.array([0, 0, 0]), np.zeros(6, dtype=np.int64))
    action = pol.select_action(state, rates)
    assert action.is_wait
    assert action.x_l == 0 and action.x_d == 0 and action.x_r == 0
    assert action.est_arrival_min == 35.0
    assert action.cost == pytest.approx(-0.5 * 10.0)


def test_pure_travel_requires_an_improvement_over_staying() -> None:
    ds = _make_toy_dataset(travel_01=1.0)
    ops = OperationsConfig(vehicle_capacity=20, initial_empty_slots=20)
    pol = RollingCFAPolicy(ds, ops, DepotConfig(), CFAParams())
    arrivals = np.zeros((8, 3))
    arrivals[0, 0] = 5  # Future local surplus, no bikes to load yet.
    rates = DailyDemandRates(np.zeros_like(arrivals), arrivals)
    state = State(1, 0.0, 0, 20, np.array([0, 5, 0]), np.zeros(6, dtype=np.int64))
    assert pol.select_action(state, rates).is_wait
    better = replace(state, gp_inventory=np.array([0, 10, 0]))
    move = pol.select_action(better, rates)
    assert not move.is_wait and (move.x_l, move.x_d, move.x_r) == (0, 1, 0)


@pytest.mark.parametrize("tau_d,tau_l", [(60.0, 60.0), (90.0, 45.0), (45.0, 90.0), (10.0, 4.0)])
def test_vectorized_policy_matches_scalar_reference_on_real_data(
    tau_d: float, tau_l: float
) -> None:
    cfg = load_config(CONFIG_PATH)
    ds = load_dataset(cfg.paths)
    params = CFAParams(tau_l=tau_l, tau_d=tau_d, phi=0.5, lam=0.1, mu=0.5, eta=0.5)
    pol = RollingCFAPolicy(ds, cfg.operations, cfg.depot, params)
    rates = DailyDemandRates(ds.gp_pred_dep[0], ds.gp_pred_arr[0], cfg.operations.slot_duration_min)

    test_states = [
        State(
            0,
            0.0,
            DEPOT_IDX,
            cfg.operations.initial_empty_slots,
            ds.gp_initial.copy(),
            ds.path_initial.copy(),
        ),
        State(4, 37.25, 0, 18, ds.gp_initial.copy(), ds.path_initial.copy()),
        State(12, 198.4, 5, 10, ds.gp_initial.copy(), ds.path_initial.copy()),
        State(20, 236.5, 2, 12, ds.gp_initial.copy(), ds.path_initial.copy()),
    ]
    for st in test_states:
        fast = pol.select_action(st, rates)
        ref = _scalar_cfa_reference(pol, st, rates)
        assert fast.is_wait == ref.is_wait
        assert (fast.x_l, fast.x_d, fast.x_r) == (ref.x_l, ref.x_d, ref.x_r)
        assert fast.cost is not None and ref.cost is not None
        assert abs(fast.cost - ref.cost) < 1e-12


@pytest.mark.parametrize("beta", [0.5, 1.0, 1.5])
def test_only_destination_shortage_has_beta(beta: float) -> None:
    ds = _make_toy_dataset()
    ops = OperationsConfig(vehicle_capacity=6, initial_empty_slots=6, tau_n=0)
    params = CFAParams(
        tau_d=30, tau_l=30, lam=0, eta=0, mu=0.2, beta=beta, enforce_weight_order=False
    )
    policy = RollingCFAPolicy(ds, ops, DepotConfig(), params)
    dep = np.zeros((8, 3))
    dep[:, 0] = 2
    dep[:, 1] = 3
    rates = DailyDemandRates(dep, np.zeros_like(dep))
    state = State(1, 0, 0, 0, np.zeros(3, dtype=int), np.zeros(6, dtype=int))
    action = policy.select_action(state, rates)
    assert (action.x_l, action.x_d, action.x_r) == (-2, 1, 0)
    # Two local pickups (weight 1), three potential destination pickups (weight beta), one retained
    assert action.cost == pytest.approx(-2 - beta * 3 - 0.2)


def test_weight_constraint_validation() -> None:
    cfg = load_config(CONFIG_PATH)
    tau_n = 0.25

    # Valid closed and strict-interior parameters (lam*tau_n = 0.025, 1 - lam*tau_n = 0.975)
    valid = CFAParams(lam=0.1, beta=0.95, mu=0.5, eta=0.45, enforce_weight_order=True)
    validate_weight_constraints(valid, tau_n, strict_interior=False)
    validate_weight_constraints(valid, tau_n, strict_interior=True)
    replace(cfg, cfa=valid).validate()

    # Valid closed boundary (eta=0, beta=1-lam*tau_n), rejected under strict_interior
    boundary_eta0 = CFAParams(lam=0.1, beta=0.975, mu=0.5, eta=0.0, enforce_weight_order=True)
    validate_weight_constraints(boundary_eta0, tau_n, strict_interior=False)
    with pytest.raises(ValueError, match="eta"):
        validate_weight_constraints(boundary_eta0, tau_n, strict_interior=True)

    # Deadlock mu == beta passes closed, rejected under strict_interior
    boundary_eq = CFAParams(lam=0.1, beta=0.5, mu=0.5, eta=0.5, enforce_weight_order=True)
    validate_weight_constraints(boundary_eq, tau_n, strict_interior=False)
    with pytest.raises(ValueError, match="mu"):
        validate_weight_constraints(boundary_eq, tau_n, strict_interior=True)

    # beta - eta <= lam*tau_n rejected under strict_interior
    narrow_gap = CFAParams(lam=0.1, beta=0.50, mu=0.49, eta=0.48, enforce_weight_order=True)
    validate_weight_constraints(narrow_gap, tau_n, strict_interior=False)
    with pytest.raises(ValueError, match="beta - eta"):
        validate_weight_constraints(narrow_gap, tau_n, strict_interior=True)

    # Invalid closed constraints raise ValueError when enforce_weight_order=True
    invalid_cases = [
        CFAParams(lam=0.1, beta=0.95, mu=0.2, eta=0.5),    # eta > mu
        CFAParams(lam=0.1, beta=0.4, mu=0.5, eta=0.2),     # mu > beta
        CFAParams(lam=0.1, beta=1.0, mu=0.5, eta=0.4),     # beta > 1 - lam*tau_n (0.975)
        CFAParams(lam=1.0, beta=0.2, mu=0.1, eta=0.05),    # beta < lam*tau_n (0.25)
    ]
    for bad in invalid_cases:
        with pytest.raises(ValueError, match="Weight order violated"):
            validate_weight_constraints(bad, tau_n, strict_interior=False)
        with pytest.raises(ValueError, match="Weight order violated"):
            replace(cfg, cfa=bad).validate()

    # Opt-out allows exploratory baselines (e.g. HW08_Q20 beta=1.0, mu=0.2, eta=0.5 or beta=1.5)
    q20_base = CFAParams(lam=0.1, beta=1.0, mu=0.2, eta=0.5, enforce_weight_order=False)
    replace(cfg, cfa=q20_base).validate()
    beta_high = CFAParams(lam=0.0, beta=1.5, mu=0.2, eta=0.0, enforce_weight_order=False)
    replace(cfg, cfa=beta_high).validate()


@pytest.mark.parametrize("tau_d,tau_l", [(60.0, 60.0), (45.0, 90.0)])
def test_batched_policy_full_episode_parity_with_scalar_reference(
    tau_d: float, tau_l: float
) -> None:
    """Verify multi-GP batched enumeration matches scalar reference at every epoch."""
    from sim_cfa.environment import Environment, generate_realization

    cfg = load_config(CONFIG_PATH)
    ds = load_dataset(cfg.paths)
    params = replace(cfg.cfa, tau_d=tau_d, tau_l=tau_l)
    cfg_run = replace(cfg, cfa=params)
    pol = RollingCFAPolicy(ds, cfg_run.operations, cfg_run.depot, params)

    for date_idx in (0, 20):
        real = generate_realization(ds, date_idx, replication=0, config=cfg_run)
        env = Environment(ds, real, cfg_run)
        state = env.initial_state()
        rates = DailyDemandRates(
            ds.gp_pred_dep[date_idx], ds.gp_pred_arr[date_idx], cfg_run.operations.slot_duration_min
        )
        epochs_checked = 0
        while state.time_min < cfg_run.operations.shift_duration_min - 1e-12:
            fast = pol.select_action(state, rates)
            ref = _scalar_cfa_reference(pol, state, rates)
            assert fast.is_wait == ref.is_wait
            assert (fast.x_l, fast.x_d, fast.x_r) == (ref.x_l, ref.x_d, ref.x_r)
            assert fast.cost is not None and ref.cost is not None
            assert abs(fast.cost - ref.cost) < 1e-12
            state, _, _ = env.step(state, fast)
            epochs_checked += 1
        assert epochs_checked > 10


def test_core_hub_options_a_b_c_mechanics() -> None:
    """Verify Option A shift guard, Option B pre-positioning & cutoff, and Option C weighting."""
    ds = _make_toy_dataset(gp_cap=(100, 100, 100), travel_01=6.0, travel_02=6.0, travel_12=6.0)
    ops = OperationsConfig(vehicle_capacity=20, initial_empty_slots=20)

    # GP01: 30 bikes, zero demand in [0, 60), heavy demand -60 in [90, 120) -> shift net -30
    # GP02: 30 bikes, zero demand all shift -> true surplus
    dep = np.zeros((8, 3))
    arr = np.zeros((8, 3))
    dep[3, 0] = 60.0
    rates = DailyDemandRates(dep, arr, slot_duration_min=30.0)

    # Option A: shift_guarded blocks loading out of GP01 at t=0 despite delta_60m = +30 > 0
    s_at_gp01 = State(1, 0.0, 0, 20, np.array([30, 30, 0]), np.zeros(6, dtype=np.int64))
    p_win = RollingCFAPolicy(ds, ops, DepotConfig(), CFAParams(loading_horizon_mode="window"))
    p_guard = RollingCFAPolicy(
        ds, ops, DepotConfig(), CFAParams(loading_horizon_mode="shift_guarded")
    )
    assert max(p_win.generate_loading_candidates(s_at_gp01, rates)) == 20
    assert p_guard.generate_loading_candidates(s_at_gp01, rates) == [0]

    # Option B: loaded truck at GP02 waits under gamma=0, pre-positions to GP01 under gamma=0.70
    s_loaded_gp02 = State(2, 0.0, 1, 0, np.array([30, 10, 0]), np.zeros(6, dtype=np.int64))
    act_base = p_guard.select_action(s_loaded_gp02, rates)
    assert act_base.is_wait

    p_prepos = RollingCFAPolicy(
        ds,
        ops,
        DepotConfig(),
        CFAParams(loading_horizon_mode="shift_guarded", gamma_prepos=0.70),
    )
    act_pre = p_prepos.select_action(s_loaded_gp02, rates)
    assert not act_pre.is_wait and act_pre.x_d == 0
    # Once arrived at GP01 with 20 bikes, shift_guarded + gamma>0 permits early unloading (-20..0)
    s_arr_gp01 = State(3, 2.0, 0, 0, np.array([30, 10, 0]), np.zeros(6, dtype=np.int64))
    assert min(p_prepos.generate_loading_candidates(s_arr_gp01, rates)) == -20

    # Option B 3-bucket monotonicity: urgent immediate shortage (GP03) beats future-only (GP01)
    dep_mono = np.zeros((8, 3))
    dep_mono[3, 0] = 20.0   # GP01: slot 3 [90, 120) -> U_win=0, U_shift=20
    dep_mono[1, 2] = 20.0   # GP03: slot 1 [30, 60) -> U_win=20, U_shift=20 at t_arr=2.0
    rates_mono = DailyDemandRates(dep_mono, np.zeros_like(dep_mono), slot_duration_min=30.0)
    s_mono = State(2, 0.0, 1, 0, np.array([0, 0, 0]), np.zeros(6, dtype=np.int64))
    act_mono = p_prepos.select_action(s_mono, rates_mono)
    assert not act_mono.is_wait and act_mono.x_d == 2
    assert act_mono.cost == pytest.approx(0.1 * 6.0 - 0.95 * 20.0)

    # Weight constraint validation for gamma_prepos order: 0 < eta <= mu < gamma < beta
    validate_weight_constraints(
        CFAParams(lam=0.1, beta=0.95, gamma_prepos=0.70, mu=0.50, eta=0.45),
        0.25,
        strict_interior=True,
    )
    with pytest.raises(ValueError, match="gamma_prepos"):
        validate_weight_constraints(
            CFAParams(lam=0.1, beta=0.95, gamma_prepos=0.40, mu=0.50, eta=0.45),
            0.25,
            strict_interior=False,
        )
    with pytest.raises(ValueError, match="gamma_prepos"):
        validate_weight_constraints(
            CFAParams(lam=0.1, beta=0.95, gamma_prepos=0.50, mu=0.50, eta=0.45),
            0.25,
            strict_interior=True,
        )

    # Option B terminal_load_cutoff: when every move arrives past T=240, blocks late hoarding
    s_late_gp02 = State(40, 238.5, 1, 20, np.array([0, 30, 0]), np.zeros(6, dtype=np.int64))
    act_no_cut = p_win.select_action(s_late_gp02, rates)
    assert not act_no_cut.is_wait and act_no_cut.x_l == 20
    p_cut = RollingCFAPolicy(ds, ops, DepotConfig(), CFAParams(terminal_load_cutoff=True))
    act_cut = p_cut.select_action(s_late_gp02, rates)
    assert act_cut.is_wait

    # A loaded truck waiting exactly until shift end also loses its retained-load value.
    at_cutoff = replace(s_loaded_gp02, time_min=ops.shift_duration_min - ops.tau_w)
    wait = p_cut.select_action(at_cutoff, rates)
    assert wait.is_wait and wait.cost == pytest.approx(0.0)
    assert _scalar_cfa_reference(p_cut, at_cutoff, rates) == wait

    # Option C hub_boost: equidistant GP01 vs GP03 with equal shortage -> hub_boost picks GP03
    dep_tie = np.zeros((8, 3))
    dep_tie[0, 0] = 20.0
    dep_tie[0, 2] = 20.0
    rates_tie = DailyDemandRates(dep_tie, np.zeros_like(dep_tie), slot_duration_min=30.0)
    s_tie = State(1, 0.0, 1, 0, np.array([0, 0, 0]), np.zeros(6, dtype=np.int64))
    p_boost_gp03 = RollingCFAPolicy(
        ds,
        ops,
        DepotConfig(),
        CFAParams(gp_weight_mode="hub_boost", hub_gp="GP03", hub_weight=1.5),
    )
    act_boost = p_boost_gp03.select_action(s_tie, rates_tie)
    assert not act_boost.is_wait and act_boost.x_d == 2


def test_gp_pred_override_csv_applies_oof_forecasts() -> None:
    cfg = load_config(CONFIG_PATH)
    oof_path = Path(__file__).resolve().parents[1] / "outputs" / "gp_oof_predictions.csv"
    if not oof_path.exists():
        pytest.skip("gp_oof_predictions.csv not yet generated")
    ds_base = load_dataset(cfg.paths)
    ds_oof = load_dataset(replace(cfg.paths, gp_pred_override_csv=oof_path))
    # Block 0 (date_idx 0) unchanged; Fold 2 (2026-04-21) & Fold 3 (2026-05-12) overridden
    assert np.array_equal(ds_base.gp_pred_dep[0], ds_oof.gp_pred_dep[0])
    assert not np.array_equal(
        ds_base.gp_pred_dep[ds_base.date_to_idx["2026-04-21"]],
        ds_oof.gp_pred_dep[ds_oof.date_to_idx["2026-04-21"]],
    )
    assert not np.array_equal(
        ds_base.gp_pred_dep[ds_base.date_to_idx["2026-05-12"]],
        ds_oof.gp_pred_dep[ds_oof.date_to_idx["2026-05-12"]],
    )
