"""Weekly expanding forecasts on the original 298 service patches."""
import argparse
import json
import sys
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bike_forecast import calendar as cal
from bike_forecast.bundle_20261117 import cell_counts
from bike_forecast.features import CHANNELS, RainTable
from bike_forecast.gp_patch import PointChannel, fit_profile, fit_tree, morning

FIRST = pd.Timestamp("2026-05-25")
LAST = pd.Timestamp("2026-06-29")


def weekly_blocks(targets):
    mondays = targets - pd.to_timedelta(targets.dayofweek, unit="D")
    return targets.groupby(mondays).items()


def read_orders(path):
    orders = pd.read_csv(path)
    keys = {"order_id", "action_dt", "start_time", "end_time", "start_geohash", "end_geohash"}
    if orders.empty or not keys.issubset(orders):
        raise ValueError(f"{path}: expected order rows with columns {sorted(keys)}.")
    if orders.order_id.duplicated().any() or orders[list(keys)].isna().any().any():
        raise ValueError(f"{path}: duplicate order IDs or missing values.")
    counts = []
    for channel, prefix in zip(CHANNELS, ("start", "end")):
        stamp = cal.beijing_time(orders[f"{prefix}_time"])
        minutes = stamp.dt.hour * 60 + stamp.dt.minute
        rows = pd.DataFrame(dict(date=stamp.dt.normalize(), slot=cal.slot_of(minutes),
                                 geohash8=orders[f"{prefix}_geohash"]))
        rows = rows[rows.slot.between(0, 7)]
        counts.append(rows.groupby(["geohash8", "date", "slot"]).size().rename(channel))
    return pd.concat(counts, axis=1).fillna(0).reset_index(), cal.beijing_time(orders.action_dt).dt.normalize().unique()


def run(history_path, output):
    folder = ROOT.parent
    saved = json.loads((ROOT / "models/gp_patch.json").read_text(encoding="utf-8"))
    arc = json.loads((folder / "xgb_bikeflow_prediction-main/models/arc.json").read_text(encoding="utf-8"))
    assert saved["arcs"] == arc["arcs"] and saved["links"] == arc["links"]
    mapping = pd.DataFrame(arc["grid_means"]).iloc[:, [0, 2]].drop_duplicates()
    mapping.columns = ["geohash8", "unit"]
    assert mapping.geohash8.is_unique and mapping.unit.nunique() == 298
    history = cell_counts(history_path)
    fresh, recorded = read_orders(next(folder.glob("dataset_test_*.csv")))
    counts = pd.concat([history, fresh], ignore_index=True)
    if counts.duplicated(["geohash8", "date", "slot"]).any():
        raise ValueError("Historical counts overlap new orders")
    totals = counts.merge(mapping, on="geohash8").groupby(["unit", "date", "slot"])[list(CHANNELS)].sum()
    # Verify that the historical input and grid mapping reproduce every saved Patch mean.
    old_means = totals[totals.index.get_level_values("date").isin(history.date.unique())].groupby(
        level=["unit", "slot"]).sum() / saved["training_days"]
    for channel in CHANNELS:
        ref = pd.DataFrame(saved["patch"][channel]["means"], columns=["unit", "slot", "value"])
        ref = ref.set_index(["unit", "slot"]).value
        np.testing.assert_allclose(old_means[channel].reindex(ref.index, fill_value=0), ref, atol=1e-12)

    weather = pd.read_csv(folder / "weather_30min.csv")
    weather["hour"] = pd.to_datetime(weather.precipitation_source_time).dt.tz_localize(None)
    if weather.precipitation_hour_mm.isna().any() or weather.groupby("hour").precipitation_hour_mm.nunique().max() != 1:
        raise ValueError("Hourly precipitation missing or inconsistent")
    flags = (weather.groupby("hour").precipitation_hour_mm.first() > 0).astype(int)
    rain = RainTable.from_state(saved["rain"])
    rain.hourly = pd.concat([rain.hourly, flags])
    rain.hourly = rain.hourly[~rain.hourly.index.duplicated(keep="last")].sort_index()
    dates = cal.workdays(history.date.min(), LAST)
    targets = dates[dates >= FIRST]
    known = set(pd.DatetimeIndex(recorded)) | set(history.date.unique())
    panel_index = pd.MultiIndex.from_product([sorted(mapping.unit.unique()), dates, range(8)],
                                              names=["unit", "date", "slot"])
    panel = totals.reindex(panel_index, fill_value=0).reset_index()
    results, schedule = [], []
    (output / "models").mkdir()
    for monday, block in weekly_blocks(targets):
        train_days = dates[dates < monday]
        if not train_days.isin(known).all():
            raise ValueError(f"Incomplete training history before {monday.date()}.")
        train = panel[panel.date.isin(train_days)]
        fitted = {}
        for channel in CHANNELS:
            profile = fit_profile(train, channel)
            fitted[channel] = fit_tree(train, channel, profile, rain.slot_flag(train.date, train.slot))
        model_date = str(monday.date())
        path = output / "models" / f"patch_{model_date}.json"
        state = dict(format="weekly_patch_channels_v1", train_dates=[str(d.date()) for d in train_days],
                     channels={c: v.state() for c, v in fitted.items()})
        path.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
        fitted = {c: PointChannel.from_state(v) for c,v in json.loads(path.read_text())["channels"].items()}
        schedule.append(dict(model_date=model_date, train_days=len(train_days),
                             trained_until=train_days[-1].date(), predict_dates=" ".join(str(d.date()) for d in block)))
        for day in block:
            rows = morning(fitted, day.date())
            flags = rain.slot_flag(rows.date, rows.slot)
            rows["model_date"] = model_date
            rows["time"] = rows.slot.map(dict(enumerate(cal.SLOTS)))
            rows["is_raining"] = flags.astype(int)
            for channel in CHANNELS:
                rows[f"pred_{channel}"] = fitted[channel].predict(rows, flags)
            if day in known:
                rows = rows.merge(panel[panel.date == day], on=["unit", "date", "slot"], validate="one_to_one")
            results.append(rows)
    result = pd.concat(results, ignore_index=True).rename(columns={"unit":"patch_id"})
    assert len(result) == len(targets)*298*8 and not result.duplicated(["patch_id","date","slot"]).any()
    pred = result[["pred_departures","pred_arrivals"]].to_numpy()
    assert np.isfinite(pred).all() and pred.min() >= 0
    result.to_csv(output / "patch_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(schedule).to_csv(output / "schedule.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        run(args.history, stage)
        copytree(stage, args.output, copy_function=copyfile)
