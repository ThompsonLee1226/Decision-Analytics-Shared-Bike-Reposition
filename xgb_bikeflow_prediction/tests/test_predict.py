"""Smoke tests for the saved models and the current Arc allocation rules."""

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from bike_forecast.features import PoissonTrend
from bike_forecast.gp_patch import GPPatchModel
from bike_forecast.patch_arc import allocate_patches

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "gp_patch.json"


def test_saved_models_predict_a_new_date_without_fitting(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Prediction tried to train a model")

    monkeypatch.setattr(xgb.XGBRegressor, "fit", forbidden)
    monkeypatch.setattr(PoissonTrend, "fit", forbidden)
    model = GPPatchModel.load(MODEL_PATH)
    result, allocations = model.predict_day(date(2026, 5, 26), [0] * 8)
    gp, patch, arc = result["gp"], result["patch"], result["arc"]
    assert (len(gp), len(patch), len(arc)) == (30 * 8, 298 * 8, 153 * 8)
    assert list(patch) == ["patch_id", "date", "slot", "departure", "arrival"]
    expected = patch.groupby("slot")[["departure", "arrival"]].sum()
    assigned = allocations.groupby("slot")[["allocated_departures", "allocated_arrivals"]].sum()
    np.testing.assert_allclose(assigned.to_numpy(), expected.to_numpy(), atol=1e-10)
    np.testing.assert_allclose(arc.groupby("slot").arrival.sum(),
                               expected.arrival - expected.departure, atol=1e-10)
    assert list(gp) == ["gp_id", "date", "slot", "departure", "arrival"]
    assert list(arc) == ["arc_id", "from_gp", "to_gp", "date", "slot", "arrival"]
    assert (gp[["departure", "arrival"]] >= 0).all().all()
    assert np.isfinite(arc.arrival).all() and (arc.arrival < 0).any()
    assert (arc.loc[arc.arc_id.eq("A0046"), "arrival"] == 0).all()


def test_new_date_requires_weather_flags():
    model = GPPatchModel.load(MODEL_PATH)
    with pytest.raises(ValueError, match="--is-raining"):
        model.predict_day(date(2026, 5, 26))
    with pytest.raises(ValueError, match="eight 0/1 flags"):
        model.predict_day(date(2026, 5, 26), [0] * 7)


def test_corrupt_saved_arc_mapping_cannot_drop_patch_demand(monkeypatch):
    state = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    state["links"] = [link for link in state["links"] if link["patch_id"] != "P0097"]
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: json.dumps(state))
    with pytest.raises(ValueError, match="incomplete Arc"):
        GPPatchModel.load(MODEL_PATH)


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
