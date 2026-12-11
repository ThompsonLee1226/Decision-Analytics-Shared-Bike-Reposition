"""Point-level GP and Patch models and their derived directed-Arc forecast."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from . import calendar as cal
from .features import (
    CHANNELS, OFFSET_FLOOR, PoissonTrend, RainTable, fit_daily_trend, gp_features, gp_margin,
)
from .patch_arc import ENDPOINTS, allocate_with_weights
from .train_gp import PARAMS, fit_channel

FORMAT = "bike_forecast_gp_patch_v2"
PROFILE = "profile"
FLOORED_PROFILE = "floored_profile"
TREE = "point_tree"
LEGACY = "legacy_weather"
PUBLIC_CHANNELS = {"departures": "departure", "arrivals": "arrival"}


def point_features(frame: pd.DataFrame, means: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "slot": frame.slot.to_numpy(float),
        "weekday": frame.date.dt.dayofweek.to_numpy(float),
        "log_point_mean": np.log1p(means),
    })


@dataclass(frozen=True)
class PointChannel:
    kind: str
    means: pd.Series
    trend: PoissonTrend
    booster: xgb.Booster | None = None

    def predict(self, frame: pd.DataFrame, rain: np.ndarray | None = None) -> np.ndarray:
        means = self.means.loc[pd.MultiIndex.from_frame(frame[["unit", "slot"]])].to_numpy()
        if self.booster is None:
            baseline = means * self.trend.transform(frame.date)
            return np.maximum(baseline, OFFSET_FLOOR) if self.kind == FLOORED_PROFILE else baseline
        if self.kind == LEGACY:
            if rain is None:
                raise ValueError("This channel requires precipitation flags.")
            matrix = gp_features(frame.slot, rain)
        else:
            matrix = point_features(frame, means)
        margin = gp_margin(frame.date, means, self.trend)
        prediction = self.booster.predict(xgb.DMatrix(matrix, base_margin=margin, nthread=1))
        # Keep Patch totals and weighted Arc allocations in the same precision.
        return prediction.astype(np.float64)

    def state(self) -> dict:
        return {
            "kind": self.kind,
            "means": [[unit, int(slot), float(value)] for (unit, slot), value in self.means.items()],
            "trend": self.trend.state(),
            "booster": None if self.booster is None else json.loads(
                self.booster.save_raw(raw_format="json"),
            ),
        }

    @classmethod
    def from_state(cls, state: dict) -> PointChannel:
        means = pd.DataFrame(state["means"], columns=["unit", "slot", "value"])
        kind = state["kind"]
        booster = None
        if kind in (TREE, LEGACY):
            booster = xgb.Booster(params={"nthread": 1})
            booster.load_model(bytearray(json.dumps(state["booster"]).encode()))
        elif kind not in (PROFILE, FLOORED_PROFILE) or state["booster"] is not None:
            raise ValueError(f"Invalid GP/Patch channel kind: {kind!r}")
        return cls(kind, means.set_index(["unit", "slot"], verify_integrity=True).value,
                   PoissonTrend.from_state(state["trend"]), booster)


def fit_profile(train: pd.DataFrame, channel: str) -> PointChannel:
    means = train.groupby(["unit", "slot"])[channel].mean()
    daily = train.groupby("date")[channel].sum()
    trend = fit_daily_trend(daily, pd.Series(means.sum(), index=daily.index))
    return PointChannel(PROFILE, means, trend)


def fit_tree(
    train: pd.DataFrame, channel: str, profile: PointChannel, rain: np.ndarray | None = None,
) -> PointChannel:
    key = pd.MultiIndex.from_frame(train[["unit", "slot"]])
    means = profile.means.loc[key].to_numpy()
    kind = TREE if rain is None else LEGACY
    features = point_features(train, means) if rain is None else gp_features(train.slot, rain)
    tree = xgb.XGBRegressor(**PARAMS)
    tree.fit(features, train[channel].to_numpy(float),
             base_margin=gp_margin(train.date, means, profile.trend))
    return PointChannel(kind, profile.means, profile.trend, tree.get_booster())


def fit_legacy(train: pd.DataFrame, channel: str, rain: RainTable) -> PointChannel:
    means, trend, tree = fit_channel(train, channel, rain)
    return PointChannel(LEGACY, means, trend, tree.get_booster())


@dataclass(frozen=True)
class GPPatchModel:
    gp: dict[str, PointChannel]
    patch: dict[str, PointChannel]
    arcs: pd.DataFrame
    links: pd.DataFrame
    patch_to_arc: pd.DataFrame
    rain: RainTable | None
    training_days: int
    trained_until: str

    def state(self) -> dict:
        return {
            "format": FORMAT,
            "gp": {channel: model.state() for channel, model in self.gp.items()},
            "patch": {channel: model.state() for channel, model in self.patch.items()},
            "arcs": self.arcs[ENDPOINTS].to_dict("records"),
            "links": self.links[["patch_id", "arc_id"]].to_dict("records"),
            "patch_to_arc": [
                {"patch_id": pid, "arc_id": aid, "weight": float(weight)}
                for pid, aid, weight in zip(
                    self.patch_to_arc.patch_id, self.patch_to_arc.arc_id,
                    self.patch_to_arc.weight,
                )
            ],
            "rain": None if self.rain is None else self.rain.state(),
            "training_days": self.training_days,
            "trained_until": self.trained_until,
        }

    @classmethod
    def load(cls, path: Path) -> GPPatchModel:
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("format") != FORMAT:
            raise ValueError(f"{path}: expected a saved {FORMAT} model")
        gp = {channel: PointChannel.from_state(state["gp"][channel]) for channel in CHANNELS}
        patch = {channel: PointChannel.from_state(state["patch"][channel]) for channel in CHANNELS}
        arcs = pd.DataFrame(state["arcs"], columns=ENDPOINTS)
        links = pd.DataFrame(state["links"], columns=["patch_id", "arc_id"])
        weights = pd.DataFrame(state["patch_to_arc"], columns=["patch_id", "arc_id", "weight"])
        patch_ids = set(patch[CHANNELS[0]].means.index.get_level_values("unit"))
        if (set(links.patch_id) != patch_ids or links.duplicated().any()
                or not set(links.arc_id) <= set(arcs.arc_id) or arcs.arc_id.duplicated().any()):
            raise ValueError(f"{path}: invalid or incomplete Arc–Patch mapping")
        if (set(zip(weights.patch_id, weights.arc_id)) != set(zip(links.patch_id, links.arc_id))
                or not np.isfinite(weights.weight).all()
                or not np.allclose(weights.groupby("patch_id").weight.sum(), 1.0, atol=1e-9)):
            raise ValueError(f"{path}: invalid Patch–Arc weight matrix")
        rain = None if state["rain"] is None else RainTable.from_state(state["rain"])
        return cls(gp, patch, arcs, links, weights, rain,
                   state["training_days"], state["trained_until"])

    def predict_day(
        self, day: date, rain_flags: list[int] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        gp = morning(self.gp, day)
        patch = morning(self.patch, day)
        gp_rain = patch_rain = None
        if self.rain is not None:
            slots = pd.Series(range(cal.N_SLOTS))
            if rain_flags is None:
                try:
                    flags = self.rain.slot_flag(pd.Series(pd.Timestamp(day), index=slots.index), slots)
                except KeyError as exc:
                    raise ValueError(
                        f"No saved weather for {day}. Supply eight 0/1 flags via --is-raining."
                    ) from exc
            else:
                flags = np.asarray(rain_flags, dtype=float)
                if flags.shape != (cal.N_SLOTS,) or not np.isin(flags, [0, 1]).all():
                    raise ValueError("Supply eight 0/1 flags in chronological order via --is-raining.")
            gp_rain = flags[gp.slot.to_numpy()]
            patch_rain = flags[patch.slot.to_numpy()]
        for channel in CHANNELS:
            gp[channel] = self.gp[channel].predict(gp, gp_rain)
            patch[channel] = self.patch[channel].predict(patch, patch_rain)
        patch = patch.rename(columns={"unit": "patch_id"})
        arc, allocations = allocate_with_weights(patch, self.patch_to_arc, self.arcs)
        return {
            "gp": gp.rename(columns={"unit": "gp_id", **PUBLIC_CHANNELS}),
            "patch": patch.rename(columns=PUBLIC_CHANNELS),
            "arc": arc,
        }, allocations


def morning(models: dict[str, PointChannel], day: date) -> pd.DataFrame:
    units = models[CHANNELS[0]].means.index.get_level_values("unit").unique().sort_values()
    return pd.MultiIndex.from_product(
        [units, [pd.Timestamp(day)], range(cal.N_SLOTS)], names=["unit", "date", "slot"],
    ).to_frame(index=False)
