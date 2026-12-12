"""Predict one morning from the saved GP/Patch model and directed Arc mapping."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
# Make the script runnable from a shared checkout as well as an editable install.
sys.path.insert(0, str(ROOT / "src"))

from bike_forecast import calendar as cal  # noqa: E402
from bike_forecast.features import (  # noqa: E402
    CHANNELS, GP_FEATURES, PoissonTrend, RainTable, gp_features, gp_margin,
)
from bike_forecast.gp_patch import GPPatchModel  # noqa: E402
from bike_forecast.patch_arc import forecast_arcs, load_arc_model  # noqa: E402


def load_gp_model(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        state = json.load(stream)
    if (
        state.get("format") != "gp_arc_halfhourly_v2"
        or state.get("panel") != "gp"
        or not state.get("per_channel")
        or tuple(state.get("features", ())) != GP_FEATURES
        or state.get("rain_definition") != "slot_hour"
        or state.get("rain_lag_minutes") != 0
        or state.get("trend_damping") != 1.0
    ):
        raise ValueError(f"{path}: expected the fixed-parameter half-hour GP model.")
    for channel in CHANNELS:
        part = state["channels"][channel]
        booster = xgb.Booster()
        booster.load_model(bytearray(json.dumps(part["booster"]).encode()))
        offset = part["offset"]
        part["booster"] = booster
        part["offset"] = pd.Series(
            offset["value"], index=pd.MultiIndex.from_arrays([offset["unit"], offset["slot"]]),
        )
        state["trend"][channel] = PoissonTrend.from_state(state["trend"][channel])
    state["rain"] = RainTable.from_state(state["rain"])
    return state


def forecast_gp(model: dict, day: date, rain_levels: list[int] | None = None) -> pd.DataFrame:
    """Apply the saved GP baselines, trends and boosters to a full morning."""
    frame = pd.MultiIndex.from_product(
        [sorted(model["units"]), [pd.Timestamp(day)], range(cal.N_SLOTS)],
        names=["unit", "date", "slot"],
    ).to_frame(index=False)
    if rain_levels is None:
        try:
            rain = model["rain"].slot_flag(frame.date, frame.slot)
        except KeyError as exc:
            raise ValueError(f"No saved weather for {day}. Supply eight 0/1/2 levels via --rain-level.") from exc
    else:
        levels = np.asarray(rain_levels)
        if levels.shape != (cal.N_SLOTS,) or levels.dtype.kind not in "iu" or not np.isin(levels, [0, 1, 2]).all():
            raise ValueError("Supply eight 0/1/2 levels in chronological order via --rain-level.")
        rain = levels[frame.slot.to_numpy()]
    features = gp_features(frame.slot, rain)
    key = pd.MultiIndex.from_frame(frame[["unit", "slot"]])
    for channel in CHANNELS:
        part = model["channels"][channel]
        offset = part["offset"].loc[key].to_numpy()
        margin = gp_margin(frame.date, offset, model["trend"][channel])
        frame[channel] = part["booster"].predict(xgb.DMatrix(features, base_margin=margin))
    return frame


def predict_day(
    day: date, rain_levels: list[int] | None = None, models: Path = ROOT / "models",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gp = forecast_gp(load_gp_model(models / "gp.json"), day, rain_levels)
    arc = forecast_arcs(load_arc_model(models / "arc.json"), gp)
    gp = gp.rename(columns={"unit": "gp_id", "departures": "departure", "arrivals": "arrival"})
    return gp, arc


def records(frame: pd.DataFrame) -> list[dict]:
    return frame.assign(date=frame.date.dt.strftime("%Y-%m-%d")).to_dict("records")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--rain-level", type=int, choices=[0, 1, 2], nargs=cal.N_SLOTS,
                        metavar="LEVEL", help="eight precipitation levels, from 06:30 to 10:00")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--models", type=Path, help="directory containing the legacy GP and Arc models")
    model.add_argument("--gp-patch-model", type=Path,
                       help="saved GP/Patch model")
    args = parser.parse_args()
    try:
        if args.models is not None:
            gp, arc = predict_day(args.date, args.rain_level, args.models)
            frames = {"gp": gp, "arc": arc}
        else:
            frames, _ = GPPatchModel.load(args.gp_patch_model).predict_day(
                args.date, args.rain_level,
            )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({name: records(frame) for name, frame in frames.items()}, allow_nan=False))


if __name__ == "__main__":
    main()
