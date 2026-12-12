"""Train and evaluate GP and aggregated Patch targets on expanding time folds."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import bundle_20261117 as bundle
from . import calendar as cal
from . import metrics
from .cli import CONFIG, TrainingInputs, load_inputs
from .features import CHANNELS, RainTable
from .gp_patch import (
    FLOORED_PROFILE, GPPatchModel, LEGACY, PROFILE, TREE, fit_legacy, fit_profile, fit_tree,
)
from .patch_arc import transfer_weights_by_slot, validate_mappings, validate_slot_weights
from .train_gp import forward_folds

KEY = ["unit", "date", "slot"]
STORM_DAY = pd.Timestamp("2026-05-22")


def target_panels(inputs: TrainingInputs) -> dict[str, pd.DataFrame]:
    validate_mappings(inputs.arcs, inputs.cells, inputs.links)
    target_grids = set(inputs.membership.geohash8) | set(inputs.cells.geohash8)
    counts = inputs.counts[
        inputs.counts.geohash8.isin(target_grids) & inputs.counts.date.isin(inputs.days)
    ]
    values = counts[list(CHANNELS)].to_numpy()
    if (counts.duplicated(["geohash8", "date", "slot"]).any()
            or not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any()):
        raise ValueError("Target-grid counts must be unique, finite, nonnegative integers.")

    gp = bundle.gp_frame(counts, inputs.membership, inputs.days)
    patch_counts = counts.merge(inputs.cells, on="geohash8", validate="many_to_one")
    patch_counts = patch_counts.rename(columns={"patch_id": "unit"})
    index = pd.MultiIndex.from_product(
        [sorted(inputs.cells.patch_id.unique()), inputs.days, range(cal.N_SLOTS)], names=KEY,
    )
    patch = patch_counts.groupby(KEY)[list(CHANNELS)].sum().reindex(index, fill_value=0)
    return {"gp": gp, "patch": patch.reset_index()}


def row_metrics(frame: pd.DataFrame) -> dict:
    unit_loss = frame.groupby("unit").deviance.mean()
    slot_error = frame.groupby(["date", "slot"]).error.sum()
    positive = frame.y > 0
    return {
        "n": len(frame),
        "poisson_deviance": unit_loss.mean(),
        "mae": frame.error.abs().mean(),
        "positive_mae": frame.loc[positive, "error"].abs().mean(),
        "slot_total_bias": slot_error.mean(),
        "slot_total_mae": slot_error.abs().mean(),
        "calibration": frame.pred.sum() / frame.y.sum() if positive.any() else np.nan,
    }


def scored_rows(frame: pd.DataFrame, channel: str, predicted: np.ndarray) -> pd.DataFrame:
    if not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError(f"Nonfinite or negative point forecast for {channel}.")
    y = frame[channel].to_numpy()
    return frame[KEY].assign(
        y=y, pred=predicted, error=predicted - y, deviance=metrics.poisson_deviance_rows(y, predicted),
    )


def score_panel(
    name: str, panel: pd.DataFrame, rain: RainTable, patch_rain: bool,
) -> tuple[pd.DataFrame, list[dict]]:
    held_out, training = [], []
    for fold, train_days, test_days in forward_folds(pd.DatetimeIndex(sorted(panel.date.unique()))):
        train = panel[panel.date.isin(train_days)]
        test = panel[panel.date.isin(test_days)]
        uses_weather = name == "gp" or patch_rain
        train_rain = rain.slot_flag(train.date, train.slot) if uses_weather else None
        test_rain = rain.slot_flag(test.date, test.slot) if uses_weather else None
        for channel in CHANNELS:
            if patch_rain and name == "gp":
                models = [fit_legacy(train, channel, rain)]
            else:
                profile = fit_profile(train, channel)
                if patch_rain:
                    models = [replace(profile, kind=FLOORED_PROFILE),
                              fit_tree(train, channel, profile, train_rain)]
                else:
                    models = [profile, fit_tree(train, channel, profile)]
                    if name == "gp":
                        models.insert(0, fit_legacy(train, channel, rain))
                    else:
                        models.append(replace(profile, kind=FLOORED_PROFILE))
            for model in models:
                train_score = scored_rows(train, channel, model.predict(train, train_rain))
                training.append({
                    "panel": name, "channel": channel, "model": model.kind,
                    "scope": f"train_fold_{fold}",
                    "post_hoc": model.kind == FLOORED_PROFILE and not patch_rain,
                    **row_metrics(train_score),
                })
                holdout = scored_rows(test, channel, model.predict(test, test_rain))
                held_out.append(holdout.assign(fold=fold, channel=channel, model=model.kind))
    return pd.concat(held_out, ignore_index=True), training


def choose_model(held_out: pd.DataFrame, baseline: str) -> tuple[str, str]:
    """Pick on folds 1 and 2, then compare that choice once against fold 3."""
    candidates = {kind: scores for kind, scores in held_out.groupby("model", sort=False)}
    development = {
        kind: row_metrics(rows[rows.fold < 3])["poisson_deviance"]
        for kind, rows in candidates.items()
    }
    best = min(development, key=lambda kind: (development[kind], kind != baseline))
    last = row_metrics(candidates[best][candidates[best].fold == 3])["poisson_deviance"]
    base_last = row_metrics(candidates[baseline][candidates[baseline].fold == 3])["poisson_deviance"]
    return best, best if last < base_last else baseline


def scoped_scores(scores: pd.DataFrame, detailed: bool):
    yield "all", "", scores
    yield "development", "", scores[scores.fold < 3]
    for fold, rows in scores.groupby("fold"):
        yield f"fold_{fold}", "", rows
    storm = scores.date.eq(STORM_DAY)
    if storm.any() and (~storm).any():
        yield "storm_day", "", scores[storm]
        yield "excluding_storm_day", "", scores[~storm]
    if detailed:
        for unit, rows in scores.groupby("unit"):
            yield "unit", unit, rows
            yield "unit_fold_3", unit, rows[rows.fold == 3]


def evaluate(
    panels: dict[str, pd.DataFrame], rain: RainTable, patch_rain: bool = False,
) -> tuple[dict, pd.DataFrame]:
    selections, metrics_rows = {}, []
    for name, panel in panels.items():
        held_out, training = score_panel(name, panel, rain, patch_rain)
        metrics_rows.extend(training)
        baseline = LEGACY if name == "gp" else PROFILE
        if patch_rain and name == "patch":
            baseline = FLOORED_PROFILE
        selections[name] = {}
        for channel, channel_scores in held_out.groupby("channel"):
            development_choice, selected = choose_model(channel_scores, baseline)
            if patch_rain:
                selected = LEGACY
            selections[name][channel] = selected
            for kind, scores in channel_scores.groupby("model"):
                for scope, unit, rows in scoped_scores(scores, kind in {baseline, selected}):
                    metrics_rows.append({
                        "panel": name, "channel": channel, "model": kind, "scope": scope,
                        "unit": unit, "baseline": kind == baseline,
                        "post_hoc": kind == FLOORED_PROFILE and not patch_rain,
                        "development_choice": kind == development_choice,
                        "selected": kind == selected, **row_metrics(rows),
                    })
    return selections, pd.DataFrame(metrics_rows)


def fit_selected(
    panels: dict[str, pd.DataFrame], choices: dict, inputs: TrainingInputs, rain: RainTable,
    patch_to_arc_by_slot: np.ndarray | None = None, weights_trained_until: str | None = None,
) -> GPPatchModel:
    if (patch_to_arc_by_slot is None) != (weights_trained_until is None):
        raise ValueError("Provide both the fixed slot weights and their training cutoff.")
    if patch_to_arc_by_slot is None:
        patch_to_arc_by_slot = transfer_weights_by_slot(panels["gp"], inputs.arcs, inputs.links)
        weights_trained_until = inputs.days[-1].date().isoformat()
    else:
        patch_to_arc_by_slot = validate_slot_weights(inputs.links, patch_to_arc_by_slot)
    fitted = {}
    for name, panel in panels.items():
        fitted[name] = {}
        for channel in CHANNELS:
            kind = choices[name][channel]
            if kind == LEGACY and name == "gp":
                model = fit_legacy(panel, channel, rain)
            else:
                model = fit_profile(panel, channel)
                if kind == TREE:
                    model = fit_tree(panel, channel, model)
                elif kind == FLOORED_PROFILE:
                    model = replace(model, kind=FLOORED_PROFILE)
                elif kind == LEGACY:
                    model = fit_tree(panel, channel, model, rain.slot_flag(panel.date, panel.slot))
            fitted[name][channel] = model
    return GPPatchModel(
        fitted["gp"], fitted["patch"], inputs.arcs, inputs.links, patch_to_arc_by_slot,
        weights_trained_until,
        rain if any(LEGACY in kinds.values() for kinds in choices.values()) else None,
        len(inputs.days), inputs.days[-1].date().isoformat(),
    )


def export_forecasts(model: GPPatchModel, days: pd.DatetimeIndex, folder: Path) -> None:
    results = {name: [] for name in ("gp", "patch", "arc")}
    for day in days:
        forecasts, allocations = model.predict_day(day.date())
        weights = allocations.groupby(["patch_id", "slot"]).weight.sum()
        if not np.allclose(weights, 1, rtol=0, atol=1e-12):
            raise ValueError(f"Arc weights do not sum to one on {day.date()}.")
        patch = forecasts["patch"].groupby("slot")[["departure", "arrival"]].sum()
        allocated = allocations.groupby("slot")[["allocated_departures", "allocated_arrivals"]].sum()
        if not np.allclose(patch, allocated, rtol=0, atol=1e-9):
            raise ValueError(f"Arc allocation does not conserve Patch counts on {day.date()}.")
        arc_net = forecasts["arc"].groupby("slot").arrival.sum()
        if not np.allclose(arc_net, patch.arrival - patch.departure, rtol=0, atol=1e-9):
            raise ValueError(f"Arc output does not conserve signed Patch changes on {day.date()}.")
        for name, frame in forecasts.items():
            results[name].append(frame)
    for name, frames in results.items():
        frame = pd.concat(frames, ignore_index=True)
        frame.sort_values(["date", "slot", f"{name}_id"]).to_csv(
            folder / f"{name}_predictions.csv", index=False, encoding="utf-8-sig",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True, help="a new experiment directory")
    parser.add_argument("--patch-rain", action="store_true",
                        help="reproduce the release with slot and rain trees for both panels")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Experiment output already exists: {args.out}")

    inputs = load_inputs(args.config)
    panels = target_panels(inputs)
    rain = RainTable().fit(inputs.weather)
    choices, comparison = evaluate(panels, rain, args.patch_rain)
    model = fit_selected(panels, choices, inputs, rain)

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gp_patch_", dir=out.parent) as scratch:
        stage = Path(scratch).resolve() / "result"
        stage.mkdir()
        path = stage / "model.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(model.state(), stream, separators=(",", ":"), allow_nan=False)
        comparison.to_csv(stage / "metrics.csv", index=False, encoding="utf-8-sig")
        export_forecasts(GPPatchModel.load(path), inputs.days, stage)
        if stage.parent.parent != out.parent or out.exists():
            raise FileExistsError(f"Cannot publish experiment output: {out}")
        stage.rename(out)
    print(json.dumps({"panel_rows": {k: len(v) for k, v in panels.items()}, "selected": choices}))


if __name__ == "__main__":
    main()
