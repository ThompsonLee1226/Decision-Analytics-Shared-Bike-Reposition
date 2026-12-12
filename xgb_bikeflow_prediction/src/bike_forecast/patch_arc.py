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


def validate_arcs(arcs: pd.DataFrame) -> None:
    if arcs[ENDPOINTS].isna().any().any() or arcs.arc_id.duplicated().any():
        raise ValueError("Directed arcs must have distinct IDs and populated endpoints.")
    if arcs.from_gp.eq(arcs.to_gp).any():
        raise ValueError("A directed arc cannot join a GP to itself.")


def validate_mappings(arcs: pd.DataFrame, cells: pd.DataFrame, links: pd.DataFrame) -> None:
    validate_arcs(arcs)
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


def validate_slot_weights(links: pd.DataFrame, slot_weights: np.ndarray) -> np.ndarray:
    """Validate the eight rows in the supplied link order and return float64 weights."""
    weights = np.asarray(slot_weights)
    if links.empty or weights.shape != (cal.N_SLOTS, len(links)) or weights.dtype.kind not in "fiu":
        raise ValueError(f"Expected a numeric Patch–Arc matrix of shape ({cal.N_SLOTS}, {len(links)}).")
    weights = weights.astype(np.float64, copy=False)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Patch–Arc weights must be finite and nonnegative.")
    totals = pd.DataFrame(weights.T).groupby(links.patch_id.to_numpy()).sum()
    if not np.allclose(totals, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("Patch–Arc weights must sum to one for every (slot, patch_id).")
    return weights


def transfer_weights_by_slot(
    gp_panel: pd.DataFrame, arcs: pd.DataFrame, links: pd.DataFrame,
) -> np.ndarray:
    """Freeze each slot's transfer from unmodified historical GP means, in link order."""
    means = gp_panel.groupby(["unit", "slot"])[list(CHANNELS)].mean()
    # Degrees are computed on the entire directed network, including arcs with no Patch.
    linked = arcs.set_index("arc_id", verify_integrity=True).reindex(links.arc_id)
    slots = range(cal.N_SLOTS)
    departures = means.departures.unstack().reindex(index=linked.from_gp, columns=slots)
    arrivals = means.arrivals.unstack().reindex(index=linked.to_gp, columns=slots)
    out_degree = linked.from_gp.map(arcs.from_gp.value_counts()).to_numpy()[:, None]
    in_degree = linked.to_gp.map(arcs.to_gp.value_counts()).to_numpy()[:, None]
    raw = departures.to_numpy() / out_degree - arrivals.to_numpy() / in_degree
    if not np.isfinite(raw).all():
        raise ValueError("GP history must cover both endpoints of each linked arc in every slot.")
    scores = pd.DataFrame(np.maximum(raw, 0.0))
    groups = scores.groupby(links.patch_id.to_numpy())
    mass = groups.transform("sum").to_numpy()
    equal = 1.0 / groups[0].transform("size").to_numpy()[:, None]
    weights = np.divide(scores.to_numpy(), mass, where=mass > 0,
                        out=np.broadcast_to(equal, mass.shape).copy())
    return validate_slot_weights(links, weights.T)


def allocate_with_slot_weights(
    patches: pd.DataFrame, arcs: pd.DataFrame, links: pd.DataFrame, slot_weights: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate departures and arrivals by local slot, retaining unserved arcs at zero."""
    weights = validate_slot_weights(links, slot_weights)
    if not patches.slot.isin(range(cal.N_SLOTS)).all():
        raise ValueError("Patch slots must be covered by the weight matrix (0 through 7).")
    rows = patches.merge(links[["patch_id", "arc_id"]].assign(link_pos=np.arange(len(links))),
                         on="patch_id", how="left")
    rows["weight"] = weights[rows.slot.to_numpy(dtype=int), rows.pop("link_pos").to_numpy()]
    rows["allocated_departures"] = rows.departures * rows.weight
    rows["allocated_arrivals"] = rows.arrivals * rows.weight
    net = (rows.arrivals - rows.departures) * rows.weight
    counts = rows.assign(arrival=net).groupby(ARC_KEY, as_index=False).arrival.sum()
    output = arcs[ENDPOINTS].merge(patches[PERIOD].drop_duplicates(), how="cross")
    output = output.merge(counts, on=ARC_KEY, how="left", validate="one_to_one")
    output["arrival"] = output.arrival.fillna(0.0)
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
