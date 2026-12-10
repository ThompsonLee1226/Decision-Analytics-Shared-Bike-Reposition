#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bike_forecast/bundle_20261117.py
===============================
The 2026-11-17 arc/patch bundle, with **one** counting base for both panels.

Why a new module
----------------
The previous Arc panel came from the 2026-11-06 package's frozen 329-patch
tensor, while the GP panel was rebuilt from the cleaned order file.  Those two
turned out not to be the same quantity: they disagree on 139 of 27,360
cell-slots.  The archived package also ships `cell_slot_counts_sparse.csv.gz`,
a (geohash8, date, slot) count table, and it reproduces both frozen answers
exactly:

    aggregate over the 883 GP cells      -> 69,618 / 71,287  (= the GP table)
    aggregate over the 329 old patches   -> 37,816 / 42,751  (= the tensor)

So the cell table is the common base.  This module builds both panels from it:

* GP   -> the 2026-11-17 long table's member cells (identical to the old 883);
* Arc  -> the 2026-11-17 patch membership (298 patches, 2,526 cells) summed
          per Arc through the 2026-11-17 Arc/patch table (153 Arcs).

Inputs
------
    data/training/gp_membership.csv              GP -> member cells
    data/training/arc_patch.zip                  01/02/03 tables of the 11-17 bundle
    data/training/cell_slot_counts_sparse.csv.gz archived cell-slot count table

The bundle ships structure only; it carries no demand counts, which is why the
count table comes from the older archive.  That is not a workaround: the same
table is what produced every count in that archive (verified row by row).
"""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import pandas as pd

from . import calendar as cal

#: Names inside the patch bundle; the export uses these prefixes, the suffix is
#: Chinese, so matching on the numeric prefix keeps this file ASCII.
ARC_TABLE = "01_"
PATCH_CELLS = "02_"
ARC_PATCH = "03_"

SLOT_LABELS = list(cal.SLOTS)


def _read_csv_bytes(raw: bytes, **kwargs) -> pd.DataFrame:
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    for encoding in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding, **kwargs)
        except UnicodeDecodeError:
            continue
    raise ValueError("could not decode a CSV in the bundle")


def _member(zf: zipfile.ZipFile, prefix: str) -> pd.DataFrame:
    names = [n for n in zf.namelist()
             if n.split("/")[-1].startswith(prefix) and n.endswith(".csv")]
    if len(names) != 1:
        raise ValueError(f"expected exactly one CSV starting {prefix!r}, got {names}")
    return _read_csv_bytes(zf.read(names[0]))


def cell_counts(path: str | Path) -> pd.DataFrame:
    """Read grid counts from the compressed table or the original archive."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith("cell_slot_counts_sparse.csv.gz")]
            if len(names) != 1:
                raise ValueError(f"expected one cell-slot count table, got {names}")
            raw = zf.read(names[0])
    else:
        raw = path.read_bytes()
    frame = _read_csv_bytes(raw)
    frame["slot"] = frame["slot_start"].str.slice(11, 16)
    if not set(frame["slot"].unique()) <= set(SLOT_LABELS):
        raise ValueError("the count table carries slots outside 06:30-10:00")
    # The panel uses integer slot indices 0-7; map through `calendar.SLOT_INDEX`
    # rather than assuming the labels sort into the same order.
    frame["slot"] = frame["slot"].map(cal.SLOT_INDEX).astype("int64")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame[["geohash8", "date", "slot", "departures", "arrivals"]]


def gp_membership(path: str | Path) -> pd.DataFrame:
    """`GP名称 -> 网格Geohash8` from the 2026-11-17 long table."""
    frame = _read_csv_bytes(Path(path).read_bytes())
    # Two geohash columns exist: the member cell and the GP's root cell.  The
    # member is the one that is not the root.
    cells = [c for c in frame.columns if "Geohash8" in c and not c.startswith("root")]
    if len(cells) != 1:
        raise ValueError(f"expected one member-geohash column, got {cells}")
    out = frame[["GP名称", cells[0]]].rename(columns={"GP名称": "gp_id", cells[0]: "geohash8"})
    if out.duplicated().any():
        raise ValueError("the GP long table repeats a (GP, cell) pair")
    return out


def arc_tables(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`(arcs, patch_cells, arc_patch)` from the 2026-11-17 patch bundle."""
    with zipfile.ZipFile(path) as zf:
        arcs = _member(zf, ARC_TABLE)
        patch_cells = _member(zf, PATCH_CELLS)
        arc_patch = _member(zf, ARC_PATCH)
    arcs = arcs[["arc_id", "from_gp", "to_gp", "road_distance_m"]].rename(
        columns={"road_distance_m": "distance_m"})
    if arcs.duplicated("arc_id").any():
        raise ValueError("duplicate arc_id in the bundle")
    if (arcs.from_gp == arcs.to_gp).any():
        raise ValueError("self-loop arc in the bundle")
    return arcs, patch_cells[["patch_id", "geohash8"]], arc_patch[["arc_id", "patch_id"]]


def _grid(dates: pd.DatetimeIndex, units: list[str]) -> pd.DataFrame:
    return pd.MultiIndex.from_product([units, dates, range(cal.N_SLOTS)],
                                      names=["unit", "date", "slot"]).to_frame(index=False)


def gp_frame(counts: pd.DataFrame, membership: pd.DataFrame,
             dates: pd.DatetimeIndex) -> pd.DataFrame:
    """30 GPs x 8 slots x days, zero-filled, from the shared cell table."""
    joined = (counts.merge(membership, on="geohash8", how="inner")
                    .groupby(["gp_id", "date", "slot"])[["departures", "arrivals"]]
                    .sum().reset_index())
    units = sorted(membership.gp_id.unique())
    frame = _grid(dates, units).merge(joined, left_on=["unit", "date", "slot"],
                                      right_on=["gp_id", "date", "slot"], how="left")
    frame[["departures", "arrivals"]] = frame[["departures", "arrivals"]].fillna(0)
    return frame[["unit", "date", "slot", "departures", "arrivals"]]


def arc_frame(counts: pd.DataFrame, arcs: pd.DataFrame, patch_cells: pd.DataFrame,
              arc_patch: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """153 Arcs x 8 slots x days: each Arc totals its own patch union.

    Patches are shared between Arcs, so an Arc's label repeats demand that
    another Arc also carries; the panel is not a partition of the network and the
    Arc totals must not be added up.  An Arc with no patch (A0046) is a
    structural zero and keeps an explicit flag.
    """
    per_patch = (counts.merge(patch_cells, on="geohash8", how="inner")
                       .groupby(["patch_id", "date", "slot"])[["departures", "arrivals"]]
                       .sum().reset_index())
    per_arc = (arc_patch.merge(per_patch, on="patch_id", how="inner")
                       .groupby(["arc_id", "date", "slot"])[["departures", "arrivals"]]
                       .sum().reset_index())
    has_patch = set(arc_patch.arc_id.unique())
    units = sorted(arcs.arc_id.unique())
    frame = _grid(dates, units).merge(per_arc, left_on=["unit", "date", "slot"],
                                      right_on=["arc_id", "date", "slot"], how="left")
    frame[["departures", "arrivals"]] = frame[["departures", "arrivals"]].fillna(0)
    frame = frame.drop(columns=["arc_id"]).merge(
        arcs.assign(unit=arcs["arc_id"]), on="unit", how="left")
    if frame.arc_id.isna().any():
        raise ValueError("an Arc in the grid has no row in the arc table")
    frame["structural_zero"] = ~frame.arc_id.isin(has_patch)
    frame["entity"] = frame.from_gp + "->" + frame.to_gp
    return frame[["unit", "arc_id", "entity", "distance_m", "structural_zero",
                  "date", "slot", "departures", "arrivals"]]
