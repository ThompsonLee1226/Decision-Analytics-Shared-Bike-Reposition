"""Reproduce the fixed-parameter GP fit and expanding-window backtest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from . import bundle_20261117 as bundle
from . import metrics
from .cli import CONFIG, load_inputs
from .features import (
    CHANNELS,
    GP_FEATURES,
    OFFSET_FLOOR,
    TREND_POWER,
    PoissonTrend,
    RainTable,
    fit_daily_trend,
    gp_features,
    gp_margin,
)

PARAMS = {
    "objective": "count:poisson",
    "tree_method": "hist",
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_child_weight": 2.0,
    "subsample": 0.85,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "base_score": 0.0,
    "eval_metric": "poisson-nloglik",
    "random_state": 0,
    "n_jobs": 1,
    "verbosity": 0,
}


def forward_folds(days: pd.DatetimeIndex):
    """Split calendar weeks into four contiguous blocks and expand the history."""
    weeks = (days - days[0]).days // 7
    if len(np.unique(weeks)) < 4:
        raise ValueError("The GP backtest needs at least four calendar weeks.")
    blocks = np.array_split(np.unique(weeks), 4)
    for number in range(1, len(blocks)):
        yield number, days[weeks.isin(np.concatenate(blocks[:number]))], days[weeks.isin(blocks[number])]


def fit_channel(train: pd.DataFrame, channel: str, rain: RainTable):
    offsets = train.groupby(["unit", "slot"])[channel].mean().clip(lower=OFFSET_FLOOR)
    levels = offsets.reindex(pd.MultiIndex.from_frame(train[["unit", "slot"]])).to_numpy()
    exposure = pd.Series(levels, index=train.date).groupby(level=0).sum()
    trend = fit_daily_trend(train.groupby("date")[channel].sum(), exposure)
    matrix = gp_features(train.slot, rain.slot_flag(train.date, train.slot))
    booster = xgb.XGBRegressor(**PARAMS)
    booster.fit(
        matrix, train[channel].to_numpy(float), base_margin=gp_margin(train.date, levels, trend),
    )
    return offsets, trend, booster


def predict_channel(
    frame: pd.DataFrame, offsets: pd.Series, trend: PoissonTrend,
    booster: xgb.XGBRegressor, rain: RainTable,
) -> np.ndarray:
    levels = offsets.loc[pd.MultiIndex.from_frame(frame[["unit", "slot"]])].to_numpy()
    matrix = gp_features(frame.slot, rain.slot_flag(frame.date, frame.slot))
    return booster.predict(matrix, base_margin=gp_margin(frame.date, levels, trend))


def backtest(panel: pd.DataFrame, rain: RainTable) -> pd.DataFrame:
    days = pd.DatetimeIndex(sorted(panel.date.unique()))
    forecasts = []
    for fold, train_days, valid_days in forward_folds(days):
        train = panel[panel.date.isin(train_days)]
        valid = panel[panel.date.isin(valid_days)]
        for channel in CHANNELS:
            offsets, trend, booster = fit_channel(train, channel, rain)
            forecast = valid[["unit", "date", "slot"]].assign(
                fold=fold, channel_name=channel, y=valid[channel],
                pred=predict_channel(valid, offsets, trend, booster, rain),
            )
            forecasts.append(forecast)
    return pd.concat(forecasts, ignore_index=True)


def fit_gp(panel: pd.DataFrame, rain: RainTable) -> dict:
    result = {
        "format": "gp_arc_halfhourly_v2", "panel": "gp", "per_channel": True,
        "features": list(GP_FEATURES), "params": PARAMS,
        "n_days": panel.date.nunique(), "trained_until": panel.date.max().date().isoformat(),
        "baseline": "ridge", "trend_power": TREND_POWER, "trend_damping": 1.0,
        "rain": rain.state(), "rain_definition": "slot_hour", "rain_lag_minutes": 0,
        "units": {unit: {"distance_m": 0.0} for unit in sorted(panel.unit.unique())},
        "channels": {}, "trend": {},
    }
    for channel in CHANNELS:
        offsets, trend, booster = fit_channel(panel, channel, rain)
        result["channels"][channel] = {
            "params": PARAMS,
            "booster": json.loads(booster.get_booster().save_raw(raw_format="json")),
            "offset": {
                "unit": offsets.index.get_level_values("unit").tolist(),
                "slot": offsets.index.get_level_values("slot").tolist(),
                "value": offsets.tolist(),
            },
        }
        result["trend"][channel] = trend.state()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="explicit path for a fresh GP model")
    action.add_argument("--backtest", action="store_true", help="compute the three held-out scores")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        raise FileExistsError(f"GP model output already exists: {args.out}")
    inputs = load_inputs(args.config)
    rain = RainTable().fit(inputs.weather)
    panel = bundle.gp_frame(inputs.counts, inputs.membership, inputs.days)
    if args.backtest:
        scored = backtest(panel, rain)
        print(json.dumps({
            ch: metrics.summary(group.y, group.pred)
            for ch, group in scored.groupby("channel_name")
        }, indent=2))
    else:
        payload = fit_gp(panel, rain)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False)


if __name__ == "__main__":
    main()
