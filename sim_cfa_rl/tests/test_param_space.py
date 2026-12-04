"""Data-free tests for the rejection-free parameter encoding."""

import numpy as np
import pytest

from cfa_rl.param_space import ParamSpace
from sim_cfa.config import validate_weight_constraints


@pytest.mark.parametrize("track,dim", [("standard_7d", 7), ("core_hub_8d", 8)])
def test_dim_bounds_describe(track, dim):
    ps = ParamSpace(track)
    assert ps.dim == dim
    assert ps.low.shape == (dim,)
    assert ps.high.shape == (dim,)
    assert np.allclose(ps.low, 0.0) and np.allclose(ps.high, 1.0)
    assert ps.bounds.shape == (dim, 2)
    assert len(ps.describe()) == dim
    assert ps.metadata()["dim"] == dim


@pytest.mark.parametrize("track", ["standard_7d", "core_hub_8d"])
def test_random_actions_always_valid(track):
    ps = ParamSpace(track)
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = ps.to_params(rng.random(ps.dim))
        # Must satisfy strict-interior ordering (no exceptions).
        validate_weight_constraints(p, ps.tau_n, strict_interior=True)
        if ps.hub_mode:
            assert 0.0 < p.mu < p.gamma_prepos < p.beta
            assert p.loading_horizon_mode == "shift_guarded"
            assert p.terminal_load_cutoff is True
        else:
            assert p.gamma_prepos == 0.0
            assert p.loading_horizon_mode == "window"
    assert ps.fallback_count == 0


@pytest.mark.parametrize("track", ["standard_7d", "core_hub_8d"])
def test_roundtrip_idempotent(track):
    ps = ParamSpace(track)
    rng = np.random.default_rng(1)
    for _ in range(100):
        p1 = ps.to_params(rng.random(ps.dim))
        p2 = ps.to_params(ps.to_action(p1))
        for f in ("tau_l", "tau_d", "phi", "lam", "beta", "mu", "eta"):
            assert abs(getattr(p1, f) - getattr(p2, f)) < 1e-6, (track, f)
        if ps.hub_mode:
            assert abs(p1.gamma_prepos - p2.gamma_prepos) < 1e-6
        assert p1.gp_weight_mode == p2.gp_weight_mode


def test_out_of_box_actions_are_clipped():
    ps = ParamSpace("core_hub_8d")
    for raw in (np.full(ps.dim, -10.0), np.full(ps.dim, 10.0)):
        p = ps.to_params(raw)
        validate_weight_constraints(p, ps.tau_n, strict_interior=True)


def test_warm_start_encoding():
    ps = ParamSpace("core_hub_8d")
    p = ps.to_params(np.full(ps.dim, 0.5))
    a = ps.warm_start_action(p)
    assert a.shape == (ps.dim,)
    assert np.all(a >= 0.0) and np.all(a <= 1.0)
