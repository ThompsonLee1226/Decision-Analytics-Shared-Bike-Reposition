"""Data ingestion, schema invariant, and Patch-to-Path allocation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim_cfa.config import load_config
from sim_cfa.data import load_dataset

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def dataset():
    cfg = load_config(CONFIG_PATH)
    return load_dataset(cfg.paths)


def test_network_counts_and_initial_stocks(dataset) -> None:
    assert dataset.n_gp == 30
    assert dataset.n_path == 173
    assert dataset.n_dates == 57
    assert dataset.n_slots == 8
    assert len(dataset.patch_ids) == 322

    assert int(dataset.gp_initial.sum()) == 459
    assert int(dataset.path_initial.sum()) == 396
    assert int(dataset.gp_capacity.min()) == 100
    assert int(dataset.gp_capacity.max()) == 740

    # Verify all 870 ordered GP pairs have distinct constituent base Paths and additive travel times
    n_arcs = 0
    for u in range(dataset.n_gp):
        assert dataset.arc_travel_time[u, u] == 0.0
        assert dataset.arc_base_paths[u][u] == ()
        for v in range(dataset.n_gp):
            if u == v:
                continue
            seq = dataset.arc_base_paths[u][v]
            assert 1 <= len(seq) <= 7
            assert len(seq) == len(set(seq))
            t_sum = float(dataset.path_travel_time[list(seq)].sum())
            assert abs(dataset.arc_travel_time[u, v] - t_sum) < 1e-5
            n_arcs += 1
    assert n_arcs == 870


def test_initial_stock_override(dataset) -> None:
    cfg = load_config(CONFIG_PATH.with_name("default_init07_gp600_path255.yaml"))
    init07 = load_dataset(cfg.paths)

    assert init07.gp_initial.sum() == 600
    assert init07.gp_initial[0] == 392
    assert init07.path_initial.sum() == 255
    assert dataset.gp_initial.sum() == 459
    assert dataset.gp_initial[0] == 230
    assert dataset.path_initial.sum() == 396


def test_patch_to_path_allocation_conservation(dataset) -> None:
    # Weights per (date, slot, patch) must sum to 1.0
    patch_w_sum = np.add.reduceat(dataset.link_weights, dataset.patch_ptr[:-1], axis=2)
    assert np.allclose(patch_w_sum, 1.0, atol=1e-12)
    assert (dataset.link_weights >= 0.0).all()

    # Allocated Path departures and arrivals conserve 100% of Patch actuals per (date, slot)
    dep_diff = np.abs(dataset.path_act_dep.sum(axis=2) - dataset.patch_act_dep.sum(axis=2))
    arr_diff = np.abs(dataset.path_act_arr.sum(axis=2) - dataset.patch_act_arr.sum(axis=2))
    assert float(dep_diff.max()) < 1e-9
    assert float(arr_diff.max()) < 1e-9

    # Path A0024 has 0 covering patches -> 0 allocated departures & arrivals
    a24 = dataset.path_to_idx["A0024"]
    assert dataset.path_initial[a24] == 0
    assert float(dataset.path_act_dep[:, :, a24].sum()) == 0.0
    assert float(dataset.path_act_arr[:, :, a24].sum()) == 0.0
