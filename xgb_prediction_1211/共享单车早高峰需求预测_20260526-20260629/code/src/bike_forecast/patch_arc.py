"""Fit and load grid profiles, then allocate patch demand to directed arcs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendar as cal
from .cli import CONFIG, TrainingInputs, load_inputs
from .features import CHANNELS, PoissonTrend, fit_daily_trend

ARC_FORMAT = "bike_forecast_arc_v1"
PERIOD = ["date", "slot"]
GRID_KEY = ["geohash8", "slot"]
PATCH_KEY = ["patch_id", *PERIOD]
ARC_KEY = ["arc_id", *PERIOD]
ENDPOINTS = ["arc_id", "from_gp", "to_gp"]
GRID_COLUMNS = [*GRID_KEY, "patch_id", *CHANNELS]


def validate_mappings(arcs: pd.DataFrame, cells: pd.DataFrame, links: pd.DataFrame) -> None:
    if arcs[ENDPOINTS].isna().any().any() or arcs.arc_id.duplicated().any():
        raise ValueError("Directed arcs must have distinct IDs and populated endpoints.")
    if arcs.from_gp.eq(arcs.to_gp).any():
        raise ValueError("A directed arc cannot join a GP to itself.")
    if cells.isna().any().any() or cells.geohash8.duplicated().any():
        raise ValueError("A grid must belong to exactly one patch.")
    if links.isna().any().any() or links.duplicated().any():
        raise ValueError("Arc-patch links must have distinct, populated keys.")
    if set(cells.patch_id) != set(links.patch_id) or set(links.arc_id) - set(arcs.arc_id):
        raise ValueError("Arc-patch links must refer to the frozen arcs and cover all patches.")


def fit_grid_model(inputs: TrainingInputs) -> dict:
    """Estimate the grid means and two shared trends once from training dates."""
    cells = inputs.cells
    arcs = inputs.arcs
    links = inputs.links
    validate_mappings(arcs, cells, links)
    if (set(arcs.from_gp) | set(arcs.to_gp)) - set(inputs.membership.gp_id):
        raise ValueError("An arc endpoint is missing from the GP membership.")

    train = inputs.counts[inputs.counts.date.isin(inputs.days)].merge(
        cells, on="geohash8", validate="many_to_one",
    )
    values = train[list(CHANNELS)].to_numpy()
    if (train.duplicated(["geohash8", *PERIOD]).any()
            or not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any()):
        raise ValueError("Training grid counts must be unique, finite and nonnegative integers.")
    index = pd.MultiIndex.from_product([sorted(cells.geohash8), range(cal.N_SLOTS)], names=GRID_KEY)
    means = train.groupby(GRID_KEY)[list(CHANNELS)].sum().reindex(index, fill_value=0)
    means = means.div(len(inputs.days))
    totals = train.groupby("date")[list(CHANNELS)].sum().reindex(inputs.days, fill_value=0)
    trends = {
        channel: fit_daily_trend(
            totals[channel], pd.Series(means[channel].sum(), index=inputs.days),
        ).state()
        for channel in CHANNELS
    }
    by_grid = means.reset_index().merge(cells, on="geohash8", validate="many_to_one")
    return {
        "format": ARC_FORMAT, "trained_until": inputs.days[-1].date().isoformat(),
        "training_days": len(inputs.days),
        "grid_means": list(by_grid[GRID_COLUMNS].itertuples(index=False, name=None)),
        "trend": trends,
        "arcs": arcs[ENDPOINTS].to_dict("records"),
        "links": links[["patch_id", "arc_id"]].to_dict("records"),
    }


def load_arc_model(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        state = json.load(stream)
    if state.get("format") != ARC_FORMAT:
        raise ValueError(f"{path}: expected a saved {ARC_FORMAT} model")
    grids = pd.DataFrame(state["grid_means"], columns=GRID_COLUMNS)
    validate_mappings(
        pd.DataFrame(state["arcs"], columns=ENDPOINTS),
        grids[["geohash8", "patch_id"]].drop_duplicates(),
        pd.DataFrame(state["links"], columns=["patch_id", "arc_id"]),
    )
    return state


def forecast_patches(state: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict the grids and sum them to one borrow and return count per patch."""
    grid = pd.DataFrame(state["grid_means"], columns=GRID_COLUMNS).merge(
        pd.DataFrame({"date": dates}), how="cross",
    )
    for channel in CHANNELS:
        trend = PoissonTrend.from_state(state["trend"][channel])
        grid[channel] *= trend.transform(grid.date)
    return grid.groupby(PATCH_KEY, as_index=False)[list(CHANNELS)].sum()


def allocate_patches(
    patches: pd.DataFrame, arcs: pd.DataFrame, links: pd.DataFrame, gp: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate patch demand with nonnegative scores and return signed Arc arrivals."""
    outgoing = arcs.groupby("from_gp").size()
    incoming = arcs.groupby("to_gp").size()
    origins = gp[["unit", *PERIOD, "departures"]].rename(columns={"unit": "from_gp"})
    destinations = gp[["unit", *PERIOD, "arrivals"]].rename(columns={"unit": "to_gp"})
    scores = arcs[ENDPOINTS].merge(origins, on="from_gp")
    scores = scores.merge(destinations, on=["to_gp", *PERIOD], validate="many_to_one")
    scores["raw_score"] = (scores.departures / scores.from_gp.map(outgoing)
                           - scores.arrivals / scores.to_gp.map(incoming))
    rows = patches.merge(links, on="patch_id")
    rows = rows.merge(scores[ARC_KEY + ["raw_score"]], on=ARC_KEY, how="left", validate="many_to_one")
    if rows.raw_score.isna().any():
        raise ValueError("The GP forecasts do not cover every arc endpoint and time slot.")
    score = rows.raw_score.clip(lower=0)
    groups = score.groupby([rows[key] for key in PATCH_KEY])
    mass = groups.transform("sum")
    rows["weight"] = (score / mass.where(mass.gt(0))).where(mass.gt(0), 1 / groups.transform("size"))
    rows["allocated_departures"] = rows.departures * rows.weight
    rows["allocated_arrivals"] = rows.arrivals * rows.weight

    times = patches[PERIOD].drop_duplicates()
    output = arcs[ENDPOINTS].merge(times, how="cross")
    net = rows.allocated_arrivals - rows.allocated_departures
    counts = rows.assign(arrival=net).groupby(ARC_KEY, as_index=False).arrival.sum()
    output = output.merge(counts, on=ARC_KEY, how="left", validate="one_to_one")
    output["arrival"] = output.arrival.fillna(0)
    return output, rows


def transfer_weights(
    gp_history: pd.DataFrame, arcs: pd.DataFrame, links: pd.DataFrame,
) -> pd.DataFrame:
    """Precompute one fixed Patch->Arc weight matrix from historical GP flows.

    The coefficient is the same one `allocate_patches` uses: an arc scores
    ``departures[from_gp] / n_outgoing[from_gp] - arrivals[to_gp] / n_incoming[to_gp]``,
    negative scores are clipped to zero, and a Patch's demand is shared across its
    arcs in proportion to those clipped scores (equal shares when all are zero).
    The only substitution is that the GP flows are the mean over the training
    window instead of a single day's forecast, so the weights are fixed, can be
    written into the model, and are reused by every prediction.
    """
    outgoing = arcs.groupby("from_gp").size()
    incoming = arcs.groupby("to_gp").size()
    means = gp_history.groupby("unit")[list(CHANNELS)].mean()
    scores = arcs[ENDPOINTS].copy()
    scores["score"] = (scores.from_gp.map(means["departures"]) / scores.from_gp.map(outgoing)
                       - scores.to_gp.map(means["arrivals"]) / scores.to_gp.map(incoming))
    if scores.score.isna().any():
        raise ValueError("The GP history does not cover every arc endpoint.")
    rows = links[["patch_id", "arc_id"]].merge(
        scores[["arc_id", "score"]], on="arc_id", validate="many_to_one",
    )
    score = rows.score.clip(lower=0)
    groups = score.groupby(rows.patch_id)
    mass = groups.transform("sum")
    rows["weight"] = (score / mass.where(mass.gt(0))).where(mass.gt(0), 1 / groups.transform("size"))
    return rows[["patch_id", "arc_id", "weight"]].reset_index(drop=True)


def allocate_with_weights(
    patches: pd.DataFrame, weights: pd.DataFrame, arcs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate Patch demand to Arcs in one step with the fixed weight matrix."""
    rows = patches.merge(weights, on="patch_id")
    rows["allocated_departures"] = rows.departures * rows.weight
    rows["allocated_arrivals"] = rows.arrivals * rows.weight
    net = rows.allocated_arrivals - rows.allocated_departures
    counts = rows.assign(arrival=net).groupby(ARC_KEY, as_index=False).arrival.sum()
    times = patches[PERIOD].drop_duplicates()
    output = arcs[ENDPOINTS].merge(times, how="cross")
    output = output.merge(counts, on=ARC_KEY, how="left", validate="one_to_one")
    output["arrival"] = output.arrival.fillna(0)
    return output, rows


def forecast_arcs(state: dict, gp: pd.DataFrame) -> pd.DataFrame:
    patches = forecast_patches(state, pd.DatetimeIndex(sorted(gp.date.unique())))
    result, _ = allocate_patches(
        patches, pd.DataFrame(state["arcs"]), pd.DataFrame(state["links"]), gp,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True, help="explicit path for a fresh Arc state")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Arc state output already exists: {args.out}")
    state = fit_grid_model(load_inputs(args.config))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(state, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
