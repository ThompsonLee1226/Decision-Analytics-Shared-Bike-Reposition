"""Tests for the saved 3-tier rainfall GP/Patch/Arc models and allocation rules."""

from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from bike_forecast.features import GP_FEATURES, PoissonTrend, rain_level
from bike_forecast.gp_patch import GPPatchModel
from bike_forecast.patch_arc import allocate_patches

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
sys.path.insert(0, str(ROOT / "scripts"))


def test_rain_level_thresholds():
    values = np.array([0.0, 0.1, 2.49999, 2.5, 5.0])
    np.testing.assert_array_equal(rain_level(values), [0, 1, 1, 2, 2])
    assert GP_FEATURES == ("slot", "rain_level")


def test_saved_models_predict_new_date_without_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Prediction tried to train a model")

    monkeypatch.setattr(xgb.XGBRegressor, "fit", forbidden)
    monkeypatch.setattr(PoissonTrend, "fit", forbidden)

    model = GPPatchModel.load(MODELS / "gp_patch_2026-06-29.json")
    assert model.training_days == 81
    assert model.trained_until == "2026-06-26"
    assert model.weights_trained_until == "2026-05-22"
    assert model.patch_to_arc_by_slot is not None
    assert model.patch_to_arc_by_slot.shape == (8, 2053)

    frames, allocations = model.predict_day(date(2026, 6, 29), [1] * 8)
    assert set(frames) == {"gp", "arc"}
    assert "patch" not in frames
    gp, arc = frames["gp"], frames["arc"]
    assert len(gp) == 30 * 8
    assert len(arc) == 173 * 8
    assert list(gp) == ["gp_id", "date", "slot", "departure", "arrival"]
    assert list(arc) == ["arc_id", "from_gp", "to_gp", "date", "slot", "arrival"]
    assert (gp[["departure", "arrival"]] >= 0).all().all()
    assert (allocations[["allocated_departures", "allocated_arrivals"]] >= 0).all().all()
    assert np.isfinite(arc.arrival).all() and (arc.arrival < 0).any()
    assert (arc.loc[arc.arc_id.eq("A0024"), "arrival"] == 0).all()

    np.testing.assert_allclose(
        allocations.groupby(["patch_id", "slot"]).weight.sum(), 1.0, rtol=0, atol=1e-12
    )
    alloc_totals = allocations.groupby("slot")[["allocated_arrivals", "allocated_departures"]].sum()
    np.testing.assert_allclose(
        arc.groupby("slot").arrival.sum(),
        alloc_totals.allocated_arrivals - alloc_totals.allocated_departures,
        rtol=0,
        atol=1e-12,
    )


def test_new_date_requires_valid_rain_levels():
    model = GPPatchModel.load(MODELS / "gp_patch_2026-05-25.json")
    with pytest.raises(ValueError, match="--rain-level"):
        model.predict_day(date(2026, 5, 25))
    with pytest.raises(ValueError, match="0/1/2"):
        model.predict_day(date(2026, 5, 25), [0] * 7)
    with pytest.raises(ValueError, match="0/1/2"):
        model.predict_day(date(2026, 5, 25), [0, 1, 2, 3, 0, 0, 0, 0])


def test_all_six_weekly_models_load():
    expected = [
        ("gp_patch_2026-05-25.json", 57, "2026-05-22"),
        ("gp_patch_2026-06-01.json", 62, "2026-05-29"),
        ("gp_patch_2026-06-08.json", 67, "2026-06-05"),
        ("gp_patch_2026-06-15.json", 72, "2026-06-12"),
        ("gp_patch_2026-06-22.json", 76, "2026-06-18"),
        ("gp_patch_2026-06-29.json", 81, "2026-06-26"),
    ]
    for filename, days, until in expected:
        model = GPPatchModel.load(MODELS / filename)
        assert model.training_days == days
        assert model.trained_until == until


def test_missing_trend_coefficients_are_rejected():
    with pytest.raises(ValueError, match="missing its coefficients"):
        PoissonTrend.from_state({"w0": "2026-03-02"})


def test_positive_scores_equal_split_and_signed_net():
    day = pd.Timestamp("2026-05-25")
    arcs = pd.DataFrame(
        [("AB", "A", "B"), ("AC", "A", "C"), ("BA", "B", "A")],
        columns=["arc_id", "from_gp", "to_gp"],
    )
    links = pd.DataFrame([("P", "AB"), ("P", "AC")], columns=["patch_id", "arc_id"])
    gp = pd.DataFrame(
        [("A", 0, 8, 1), ("B", 0, 2, 1), ("C", 0, 1, 6),
         ("A", 1, 0, 1), ("B", 1, 2, 1), ("C", 1, 1, 6)],
        columns=["unit", "slot", "departures", "arrivals"],
    ).assign(date=day)
    patches = pd.DataFrame(
        [("P", 0, 8, 5), ("P", 1, 2, 6)],
        columns=["patch_id", "slot", "departures", "arrivals"],
    ).assign(date=day)
    result, detail = allocate_patches(patches, arcs, links, gp)
    weights = detail.pivot(index="slot", columns="arc_id", values="weight")
    np.testing.assert_allclose(weights.to_numpy(), [[1, 0], [.5, .5]])
    totals = detail.groupby("slot")[["allocated_departures", "allocated_arrivals"]].sum()
    np.testing.assert_allclose(totals.to_numpy(), [[8, 5], [2, 6]])
    net = result.pivot(index="slot", columns="arc_id", values="arrival")
    np.testing.assert_allclose(net.to_numpy(), [[-3, 0, 0], [2, 2, 0]])
