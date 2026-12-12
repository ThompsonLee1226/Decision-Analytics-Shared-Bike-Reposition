"""Inspect the training inputs without fitting or writing a model."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from . import bundle_20261117 as bundle
from . import calendar as cal

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "training.yaml"


@dataclass(frozen=True)
class TrainingInputs:
    days: pd.DatetimeIndex
    counts: pd.DataFrame
    membership: pd.DataFrame
    arcs: pd.DataFrame
    cells: pd.DataFrame
    links: pd.DataFrame
    weather: Path


def load_inputs(config: Path = CONFIG) -> TrainingInputs:
    with config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    paths = {name: (config.parent / value).resolve() for name, value in settings["source"].items()}
    arcs, cells, links = bundle.arc_tables(paths["arcs"])
    return TrainingInputs(
        cal.workdays(**settings["days"]),
        bundle.cell_counts(paths["counts"]),
        bundle.gp_membership(paths["gp_membership"]),
        arcs,
        cells,
        links,
        paths["weather"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    inputs = load_inputs(args.config)
    gp = bundle.gp_frame(inputs.counts, inputs.membership, inputs.days)
    print(json.dumps({
        "workdays": len(inputs.days),
        "slots_per_day": cal.N_SLOTS,
        "gp_units": gp.unit.nunique(),
        "gp_rows": len(gp),
        "patches": inputs.cells.patch_id.nunique(),
        "patch_grids": len(inputs.cells),
        "directed_arcs": len(inputs.arcs),
    }))


if __name__ == "__main__":
    main()
