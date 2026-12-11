"""Run the group_xgb release recipe on the complete week13 network."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rolling_patch import FIRST, ROOT, cal, operating_days, read_orders
from bike_forecast.cli import load_inputs
from bike_forecast.features import CHANNELS, RainTable
from bike_forecast.gp_patch import GPPatchModel, LEGACY
from bike_forecast.patch_arc import transfer_weights
from bike_forecast.train_gp_patch import fit_selected, target_panels


def run(config, output):
    history = load_inputs(config)
    folder = ROOT.parent
    fresh, observed = read_orders(next(folder.glob("dataset_test_*.csv")))
    counts = pd.concat([history.counts, fresh], ignore_index=True)
    known = pd.DatetimeIndex(observed).union(history.counts.date.unique())
    weather = pd.read_csv(folder / "weather_30min.csv")
    hour = pd.to_datetime(weather.precipitation_source_time).dt.tz_localize(None)
    mm = weather.precipitation_hour_mm
    if mm.isna().any() or mm.lt(0).any() or mm.groupby(hour).nunique().max() != 1:
        raise ValueError("Invalid hourly precipitation")
    flags = mm.groupby(hour).first().gt(0).astype(int)
    rain = RainTable().fit(history.weather)
    rain.hourly = pd.concat([rain.hourly, flags])
    rain.hourly = rain.hourly[~rain.hourly.index.duplicated(keep="last")].sort_index()
    last = pd.to_datetime(weather.slot_start).dt.tz_localize(None).max().normalize()
    dates = operating_days(history.days.min(), last)
    targets = dates[dates >= FIRST]
    gp_ids = set(history.membership.gp_id)
    assert (set(history.arcs.from_gp) | set(history.arcs.to_gp)) <= gp_ids
    panels = target_panels(replace(history, counts=counts, days=dates))
    choices = {kind: dict.fromkeys(CHANNELS, LEGACY) for kind in panels}
    sizes = {"gp": len(gp_ids), "patch": history.cells.patch_id.nunique(), "arc": len(history.arcs)}
    results = {name: [] for name in sizes}
    schedule = []
    (output / "models").mkdir()
    # Build the Patch->Arc transfer matrix once from the initial 57 training days
    # and reuse it for every batch, so the weights never move with the window.
    first_train_days = dates[dates < targets[0]]
    assert len(first_train_days) == 57
    weights = transfer_weights(
        panels["gp"][panels["gp"].date.isin(first_train_days)], history.arcs, history.links,
    )
    for i in range(0, len(targets), 5):
        block = targets[i:i+5]
        train_days = dates[dates < block[0]]
        assert len(train_days) == 57+i and train_days.isin(known).all()
        train = {name: frame[frame.date.isin(train_days)] for name, frame in panels.items()}
        training_rain = RainTable()
        training_rain.hourly = rain.hourly[rain.hourly.index.normalize().isin(train_days)]
        model = fit_selected(train, choices, replace(history, days=train_days), training_rain, weights)
        model_date = block[0].date().isoformat()
        path = output / "models" / f"gp_patch_{model_date}.json"
        path.write_text(json.dumps(model.state(), separators=(",", ":")), encoding="utf-8")
        model = GPPatchModel.load(path)
        schedule.append(dict(model_date=model_date, train_days=len(train_days),
                             trained_until=model.trained_until, predict_dates=" ".join(str(d.date()) for d in block)))
        for day in block:
            slots = pd.Series(range(cal.N_SLOTS))
            day_flags = rain.slot_flag(pd.Series(day, index=slots.index), slots).astype(int)
            frames, allocations = model.predict_day(day.date(), day_flags.tolist())
            np.testing.assert_allclose(allocations.groupby(["patch_id", "slot"]).weight.sum(), 1, atol=1e-12)
            patch = frames["patch"].groupby("slot")[["arrival", "departure"]].sum()
            np.testing.assert_allclose(frames["arc"].groupby("slot").arrival.sum(),
                                       patch.arrival-patch.departure, atol=1e-8)
            for name, frame in frames.items():
                frame = frame.rename(columns={"departure":"pred_departures",
                                              "arrival":"pred_net_arrivals" if name=="arc" else "pred_arrivals"})
                if name in panels and day in known:
                    actual = panels[name].loc[panels[name].date.eq(day)].rename(columns={"unit":name+"_id"})
                    frame = frame.merge(actual, on=[name+"_id","date","slot"], validate="one_to_one")
                frame["model_date"] = model_date
                frame["time"] = frame.slot.map(dict(enumerate(cal.SLOTS)))
                frame["is_raining"] = day_flags[frame.slot.to_numpy()]
                results[name].append(frame)
    for name, frames in results.items():
        frame = pd.concat(frames, ignore_index=True)
        assert len(frame) == len(targets)*8*sizes[name]
        assert not frame.duplicated([name+"_id","date","slot"]).any()
        pred = frame.filter(regex="^pred_").to_numpy()
        assert np.isfinite(pred).all() and (name=="arc" or pred.min()>=0)
        frame.to_csv(output / f"{name}_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(schedule).to_csv(output / "schedule.csv",index=False,encoding="utf-8-sig")
    print(sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        run(args.config, stage)
        stage.rename(args.output)
