"""Run the group_xgb release recipe on the complete week13 network."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rolling_patch import FIRST, LAST, ROOT, cal, read_orders, weekly_blocks
from bike_forecast.cli import load_inputs
from bike_forecast.features import CHANNELS, RainTable, rain_level
from bike_forecast.gp_patch import GPPatchModel, LEGACY
from bike_forecast.patch_arc import transfer_weights_by_slot
from bike_forecast.train_gp_patch import fit_selected, target_panels


def order_file(orders: Path | None) -> Path:
    if orders is None:
        search_dirs = (ROOT / "data" / "validation", ROOT.parent)
        matches = []
        for folder in search_dirs:
            if folder.is_dir():
                matches = sorted(folder.glob("dataset_test_*.csv"))
                if matches:
                    break
        if len(matches) != 1:
            raise ValueError(f"Expected one dataset_test_*.csv in data/validation/ or {ROOT.parent}, found "
                             f"{len(matches)}. Supply the order CSV with --orders.")
        orders = matches[0]
    if not orders.is_file():
        raise FileNotFoundError(f"Order CSV not found: {orders}")
    return orders


def read_rain(history_weather: Path, weather: Path | None, rain_levels_csv: Path | None):
    if rain_levels_csv is not None and weather is not None:
        raise ValueError("Supply either --rain-levels-csv or --weather.")
    exact = rain_levels_csv is not None
    default_weather = ROOT / "data" / "validation" / "weather_30min.csv"
    if not default_weather.is_file():
        default_weather = ROOT.parent / "weather_30min.csv"
    path = rain_levels_csv if exact else (weather or default_weather)
    if not path.is_file():
        raise FileNotFoundError(f"Weather CSV not found: {path}. Supply --weather or --rain-levels-csv.")
    frame = pd.read_csv(path)
    required = ({"time", "rain_level"} if exact else
                {"slot_start", "precipitation_source_time", "precipitation_hour_mm"})
    if frame.empty or not required.issubset(frame):
        raise ValueError(f"{path}: expected rows with columns {sorted(required)}")
    hours = cal.beijing_time(frame["time" if exact else "precipitation_source_time"])
    if hours.isna().any() or not hours.eq(hours.dt.floor("h")).all():
        raise ValueError(f"{path}: expected populated hourly timestamps.")
    if exact:
        values = frame.rain_level
        if not values.isin([0, 1, 2]).all() or hours.duplicated().any():
            raise ValueError(f"{path}: expected one 0/1/2 rain_level value per hour.")
        hourly = pd.Series(values.to_numpy(dtype=int), index=hours)
        last = hours.max()
    else:
        stamps = cal.beijing_time(frame.slot_start)
        mm = frame.precipitation_hour_mm
        if (stamps.isna().any() or not np.isfinite(mm).all() or mm.lt(0).any()
                or mm.groupby(hours).nunique().gt(1).any()):
            raise ValueError(f"{path}: missing slot or invalid/inconsistent hourly precipitation.")
        hourly_mm = mm.groupby(hours).first()
        levels = pd.Series(rain_level(hourly_mm.to_numpy()), index=hourly_mm.index)
        historical = RainTable().fit(history_weather).hourly
        hourly = pd.concat([historical, levels])
        if hourly.groupby(level=0).nunique().gt(1).any():
            raise ValueError(f"{path}: conflicting rain levels in the historical overlap.")
        hourly = hourly[~hourly.index.duplicated()]
        last = stamps.max()
    rain = RainTable()
    rain.hourly = hourly.sort_index()
    return rain, last.normalize()


def run(config, output, orders=None, weather=None, rain_levels_csv=None):
    path = order_file(orders)
    history = load_inputs(config)
    rain, _ = read_rain(history.weather, weather, rain_levels_csv)
    fresh, observed = read_orders(path)
    counts = pd.concat([history.counts, fresh], ignore_index=True)
    known = pd.DatetimeIndex(observed).union(history.counts.date.unique())
    dates = cal.workdays(history.days[0], LAST)
    morning_hours = pd.DatetimeIndex([day + pd.Timedelta(hours=int(slot[:2]) + 1)
                                      for day in dates for slot in cal.SLOTS]).unique()
    missing = morning_hours.difference(rain.hourly.index)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} required Beijing rain hours, first: {missing[0]}")
    targets = dates[dates >= FIRST]
    gp_ids = set(history.membership.gp_id)
    if (set(history.arcs.from_gp) | set(history.arcs.to_gp)) - gp_ids:
        raise ValueError("GP membership does not cover every arc endpoint.")
    panels = target_panels(replace(history, counts=counts, days=dates))
    choices = {kind: dict.fromkeys(CHANNELS, LEGACY) for kind in panels}
    sizes = {"gp": len(gp_ids), "arc": len(history.arcs)}
    results = {name: [] for name in sizes}
    schedule = []
    (output / "models").mkdir()
    first_train_days = dates[dates < FIRST]
    if len(first_train_days) != 57 or not first_train_days.equals(history.days):
        raise ValueError("Expected the original 57 training days from 2026-03-02 through 2026-05-22.")
    cutoff = first_train_days[-1].date().isoformat()
    weights = transfer_weights_by_slot(
        panels["gp"][panels["gp"].date.isin(first_train_days)], history.arcs, history.links,
    )
    for monday, block in weekly_blocks(targets):
        train_days = dates[dates < monday]
        if not train_days.isin(known).all():
            raise ValueError(f"Incomplete training history before {monday.date()}.")
        train = {name: frame[frame.date.isin(train_days)] for name, frame in panels.items()}
        training_rain = RainTable()
        training_rain.hourly = rain.hourly[rain.hourly.index.normalize().isin(train_days)]
        model = fit_selected(train, choices, replace(history, days=train_days), training_rain,
                             patch_to_arc_by_slot=weights, weights_trained_until=cutoff)
        model_date = monday.date().isoformat()
        path = output / "models" / f"gp_patch_{model_date}.json"
        path.write_text(json.dumps(model.state(), separators=(",", ":"), allow_nan=False), encoding="utf-8")
        model = GPPatchModel.load(path)
        schedule.append(dict(model_date=model_date, train_days=len(train_days),
                             trained_until=model.trained_until, predict_dates=" ".join(str(d.date()) for d in block)))
        for day in block:
            slots = pd.Series(range(cal.N_SLOTS))
            day_levels = rain.slot_flag(pd.Series(day, index=slots.index), slots).astype(int)
            frames, allocations = model.predict_day(day.date(), day_levels.tolist())
            np.testing.assert_allclose(allocations.groupby(["patch_id", "slot"]).weight.sum(), 1, rtol=0, atol=1e-12)
            alloc_totals = allocations.groupby("slot")[["allocated_arrivals", "allocated_departures"]].sum()
            np.testing.assert_allclose(frames["arc"].groupby("slot").arrival.sum(),
                                       alloc_totals.allocated_arrivals - alloc_totals.allocated_departures,
                                       rtol=0, atol=1e-12)
            for name, frame in frames.items():
                frame = frame.rename(columns={"departure":"pred_departures",
                                              "arrival":"pred_net_arrivals" if name=="arc" else "pred_arrivals"})
                if name in panels and day in known:
                    actual = panels[name].loc[panels[name].date.eq(day)].rename(columns={"unit":name+"_id"})
                    frame = frame.merge(actual, on=[name+"_id","date","slot"], validate="one_to_one")
                frame["model_date"] = model_date
                frame["time"] = frame.slot.map(dict(enumerate(cal.SLOTS)))
                frame["rain_level"] = day_levels[frame.slot.to_numpy()]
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
    parser.add_argument("--orders", type=Path, help="subsequent real order CSV")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--weather", type=Path, help="30-minute weather CSV")
    sources.add_argument("--rain-levels-csv", type=Path, help="hourly levels CSV (time, rain_level)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        run(args.config, stage, args.orders, args.weather, args.rain_levels_csv)
        copytree(stage, args.output, copy_function=copyfile)
