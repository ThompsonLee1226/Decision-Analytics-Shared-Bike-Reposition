"""Build a ``sim_cfa`` dataset for the new 2026-05-25..2026-06-29 operating period.

The upstream forecast package provides:

* ``gp_predictions.csv``: 30 GP x 8 half-hour slots, with rolling OOF
  ``pred_departures / pred_arrivals`` and (for 24 of 25 days) observed
  ``departures / arrivals``;
* ``arc_predictions.csv``: 173 arc-level *net* arrivals, also forecast by the
  rolling model.

The original entry uses a scaled training template for Paths. The real-replay
entry can use observed Patch events allocated to Paths by frozen slot weights.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sim_cfa.config import SimulationConfig
from sim_cfa.data import Dataset
from sim_cfa.environment import ExogenousRealization

N_SLOTS = 8
SLOT_MINUTES = 30.0


# ---------------------------------------------------------------------------
# GP forecast / actual panel
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPForecast:
    """Pivoted GP predictions and actuals for a set of dates."""

    dates: list[str]
    date_to_idx: dict[str, int]
    gp_ids: tuple[str, ...]
    pred_dep: np.ndarray       # (N_DATE, 8, N_GP)
    pred_arr: np.ndarray       # (N_DATE, 8, N_GP)
    act_dep: np.ndarray        # (N_DATE, 8, N_GP), int-like floats
    act_arr: np.ndarray        # (N_DATE, 8, N_GP), int-like floats
    observed: np.ndarray       # (N_DATE,), bool
    source: str = ""

    def select(self, dates: list[str]) -> "GPForecast":
        idx = [self.date_to_idx[d] for d in dates]
        return replace(
            self,
            dates=list(dates),
            date_to_idx={d: i for i, d in enumerate(dates)},
            pred_dep=self.pred_dep[idx],
            pred_arr=self.pred_arr[idx],
            act_dep=self.act_dep[idx],
            act_arr=self.act_arr[idx],
            observed=self.observed[idx],
        )

    @property
    def unobserved_dates(self) -> list[str]:
        return [d for d, ok in zip(self.dates, self.observed) if not ok]


def _pivot_panel(
    df: pd.DataFrame,
    dates: list[str],
    unit_ids: tuple[str, ...],
    id_col: str,
    value_col: str,
) -> np.ndarray:
    out = np.full((len(dates), N_SLOTS, len(unit_ids)), np.nan, dtype=np.float64)
    d_map = {d: i for i, d in enumerate(dates)}
    u_map = {u: i for i, u in enumerate(unit_ids)}
    d_idx = df["date"].astype(str).map(d_map)
    u_idx = df[id_col].astype(str).map(u_map)
    s_idx = df["slot"].astype(int)
    if d_idx.isna().any() or u_idx.isna().any():
        raise ValueError(f"{value_col}: unknown date or {id_col}")
    if ((s_idx < 0) | (s_idx >= N_SLOTS)).any():
        raise ValueError(f"{value_col}: slot outside [0, {N_SLOTS - 1}]")
    out[d_idx.to_numpy(np.int64), s_idx.to_numpy(np.int64), u_idx.to_numpy(np.int64)] = (
        df[value_col].to_numpy(np.float64)
    )
    return out


def load_gp_forecast(path: str | Path, include_unobserved: bool = False) -> GPForecast:
    """Load ``gp_predictions.csv`` and pivot it into (date, slot, GP) arrays."""
    path = Path(path)
    df = pd.read_csv(path)
    required = {
        "gp_id",
        "date",
        "slot",
        "pred_departures",
        "pred_arrivals",
        "departures",
        "arrivals",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if df.duplicated(["date", "slot", "gp_id"]).any():
        raise ValueError(f"{path.name}: duplicate (date, slot, gp_id) rows")

    df = df.copy()
    df["date"] = df["date"].astype(str)
    dates = sorted(df["date"].unique().tolist())
    gp_ids = tuple(sorted(df["gp_id"].astype(str).unique().tolist()))
    if len(gp_ids) != 30:
        raise ValueError(f"{path.name}: expected 30 GPs, got {len(gp_ids)}")

    pred_dep = _pivot_panel(df, dates, gp_ids, "gp_id", "pred_departures")
    pred_arr = _pivot_panel(df, dates, gp_ids, "gp_id", "pred_arrivals")
    act_dep = _pivot_panel(df, dates, gp_ids, "gp_id", "departures")
    act_arr = _pivot_panel(df, dates, gp_ids, "gp_id", "arrivals")

    if np.isnan(pred_dep).any() or np.isnan(pred_arr).any():
        raise ValueError(f"{path.name}: predictions contain missing values")
    if (pred_dep < 0).any() or (pred_arr < 0).any():
        raise ValueError(f"{path.name}: predictions contain negative values")

    # Missing actuals are allowed only for whole dates (e.g. 2026-06-29).
    dep_missing = np.isnan(act_dep)
    arr_missing = np.isnan(act_arr)
    if (dep_missing ^ arr_missing).any():
        raise ValueError(f"{path.name}: departure/arrival actuals are partially missing")
    observed = ~dep_missing.all(axis=(1, 2))
    if (dep_missing.any(axis=(1, 2)) & observed).any():
        raise ValueError(f"{path.name}: some observed dates have missing actual cells")

    if include_unobserved:
        # Forecast-only fallback: use predictions as if they were realisations.
        # Results are labelled as unobserved in the report.
        for i, ok in enumerate(observed):
            if not ok:
                act_dep[i] = np.rint(pred_dep[i])
                act_arr[i] = np.rint(pred_arr[i])

    if (act_dep[observed] < 0).any() or (act_arr[observed] < 0).any():
        raise ValueError(f"{path.name}: actuals contain negative values")

    return GPForecast(
        dates=dates,
        date_to_idx={d: i for i, d in enumerate(dates)},
        gp_ids=gp_ids,
        pred_dep=pred_dep,
        pred_arr=pred_arr,
        act_dep=act_dep,
        act_arr=act_arr,
        observed=observed,
        source=str(path),
    )


# ---------------------------------------------------------------------------
# Arc forecast / path-layer reconstruction
# ---------------------------------------------------------------------------
def load_arc_forecast(
    path: str | Path,
    dates: list[str],
    path_ids: tuple[str, ...],
) -> np.ndarray:
    """Pivot ``arc_predictions.csv`` into (date, slot, arc) net arrivals."""
    path = Path(path)
    df = pd.read_csv(path)
    required = {"arc_id", "date", "slot", "pred_net_arrivals"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df = df[df["date"].astype(str).isin(set(dates))].copy()
    if df.duplicated(["date", "slot", "arc_id"]).any():
        raise ValueError(f"{path.name}: duplicate (date, slot, arc_id) rows")

    net = _pivot_panel(df, dates, path_ids, "arc_id", "pred_net_arrivals")
    if np.isnan(net).any():
        raise ValueError(f"{path.name}: arc forecast is incomplete for the selected dates")
    return net


def build_path_flows(
    base_ds: Dataset,
    arc_net: np.ndarray,
    gp_act_dep: np.ndarray,
    path_source: str = "forecast",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (path_demand, path_supply) for the new dates.

    ``forecast``
        Keep the training-period *gross* path flow shape, scale it to each new
        day's GP departure total, then split it into arrivals/departures so that
        ``supply - demand`` equals the model's predicted arc net arrivals.
    ``zero``
        No path-layer exogenous flow (en-route collection only sees initial
        path inventory).
    """
    n_dates = arc_net.shape[0]
    n_slots = arc_net.shape[1]
    n_path = arc_net.shape[2]
    if path_source == "zero":
        return np.zeros((n_dates, n_slots, n_path)), np.zeros((n_dates, n_slots, n_path))
    if path_source != "forecast":
        raise ValueError(f"Unknown path_source {path_source!r}")

    # Training-period means: (n_slots, n_path) gross flow and (n_slots,) GP departures.
    old_gross = base_ds.path_act_dep.mean(axis=0) + base_ds.path_act_arr.mean(axis=0)
    old_gp_dep = base_ds.gp_act_dep.mean(axis=0).sum(axis=1)  # (n_slots,)
    new_gp_dep = gp_act_dep.sum(axis=2)                       # (n_dates, n_slots)

    safe_old = np.where(old_gp_dep > 0.0, old_gp_dep, 1.0)
    scale = new_gp_dep / safe_old[None, :]                    # (n_dates, n_slots)
    gross = old_gross[None, :, :] * scale[:, :, None]         # (n_dates, n_slots, n_path)

    # Split gross into arrival/departure so that arrival - departure == net.
    path_arr = np.maximum(0.5 * (gross + arc_net), 0.0)
    path_dep = np.maximum(0.5 * (gross - arc_net), 0.0)
    # If the template gross flow is zero but the forecast has a one-sided net,
    # keep that one side instead of losing the signal.
    zero_gross = gross <= 1e-12
    path_arr = np.where(zero_gross, np.maximum(arc_net, 0.0), path_arr)
    path_dep = np.where(zero_gross, np.maximum(-arc_net, 0.0), path_dep)
    return path_dep, path_arr


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def build_eval_dataset(
    base_ds: Dataset,
    gp: GPForecast,
    arc_net: np.ndarray,
    path_source: str = "forecast",
) -> Dataset:
    """Return a ``Dataset`` whose date-dependent arrays are for the new period.

    Topology, capacities and the 06:30 initial snapshot are inherited from the
    training-period dataset.  Initial inventory can be overridden per date by
    the runner (see ``load_initial_inventory_csv``).
    """
    if tuple(gp.gp_ids) != tuple(base_ds.gp_ids):
        raise ValueError("GP order does not match the base dataset")
    if arc_net.shape[2] != base_ds.n_path:
        raise ValueError("Arc forecast width does not match the base dataset")

    n_dates = len(gp.dates)
    n_patch = len(base_ds.patch_ids)
    path_dep, path_arr = build_path_flows(base_ds, arc_net, gp.act_dep, path_source)

    return replace(
        base_ds,
        dates=tuple(gp.dates),
        date_to_idx=dict(gp.date_to_idx),
        gp_pred_dep=gp.pred_dep.astype(np.float64),
        gp_pred_arr=gp.pred_arr.astype(np.float64),
        gp_act_dep=np.rint(gp.act_dep).astype(np.int64),
        gp_act_arr=np.rint(gp.act_arr).astype(np.int64),
        path_act_dep=path_dep.astype(np.float64),
        path_act_arr=path_arr.astype(np.float64),
        # Patch-level replay is not used: the new period has no Patch actuals.
        patch_act_dep=np.zeros((n_dates, base_ds.n_slots, n_patch), dtype=np.int64),
        patch_act_arr=np.zeros((n_dates, base_ds.n_slots, n_patch), dtype=np.int64),
        link_weights=np.zeros(
            (n_dates, base_ds.n_slots, len(base_ds.link_path_idx)), dtype=np.float64
        ),
    )


# ---------------------------------------------------------------------------
# CRN realisation generation (GP actuals + reconstructed path flows)
# ---------------------------------------------------------------------------
def _stochastic_round(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    floor = np.floor(values).astype(np.int64)
    return floor + (rng.random(values.shape) < (values - floor)).astype(np.int64)


def _replay_integer_counts(
    counts: np.ndarray,
    rng: np.random.Generator,
    bins_per_slot: int,
) -> np.ndarray:
    """Split one slot's integer unit counts uniformly over its 5-min bins."""
    out = np.zeros((bins_per_slot, counts.shape[0]), dtype=np.int64)
    probs = np.full(bins_per_slot, 1.0 / bins_per_slot, dtype=np.float64)
    for u in np.flatnonzero(counts):
        c = int(counts[u])
        if c > 0:
            out[:, u] = rng.multinomial(c, probs)
    return out


@dataclass(frozen=True)
class RealReplayDataset(Dataset):
    """Observed date -> (48 five-minute bins, GP or Path, departures/arrivals)."""

    gp_actuals_5min: dict[str, np.ndarray]
    path_actuals_5min: dict[str, np.ndarray] | None = None


def build_realization(
    dataset: Dataset,
    date_idx: int,
    replication: int,
    cfg: SimulationConfig,
    mode: str,
) -> ExogenousRealization:
    """Generate one CRN realisation for a new-period ``(date, rep)``.

    GP demand/supply come from the observed (or, optionally, forecast-only)
    panel. Paths use allocated five-minute counts or the original reconstruction.  The
    random seed mirrors ``sim_cfa.environment.generate_realization``.
    """
    ops = cfg.operations
    n_slots = ops.n_slots
    bins_per_slot = ops.bins_per_slot
    n_bins = ops.n_bins
    if n_bins != n_slots * bins_per_slot:
        raise ValueError("operations.n_bins is inconsistent")

    # Both panels have integer counts already. No time splitting or re-rounding.
    date = dataset.dates[date_idx]
    if (mode == "historical_replay" and isinstance(dataset, RealReplayDataset)
            and dataset.path_actuals_5min is not None and date in dataset.gp_actuals_5min):
        gp = dataset.gp_actuals_5min[date]
        path = dataset.path_actuals_5min[date]
        if gp.shape != (n_bins, dataset.n_gp, 2) or path.shape != (n_bins, dataset.n_path, 2):
            raise ValueError(f"{date}: unexpected GP/Path replay shape")
        return ExogenousRealization(
            date=date, replication=replication, tau_u=ops.tau_u,
            gp_demand=gp[:, :, 0].copy(), gp_supply=gp[:, :, 1].copy(),
            path_demand=path[:, :, 0].copy(), path_supply=path[:, :, 1].copy(),
        )

    rng = np.random.default_rng(
        np.random.SeedSequence([cfg.environment.seed, date_idx, replication])
    )

    gp_dep = np.maximum(dataset.gp_act_dep[date_idx].astype(np.float64), 0.0)
    gp_arr = np.maximum(dataset.gp_act_arr[date_idx].astype(np.float64), 0.0)
    path_dep = np.maximum(dataset.path_act_dep[date_idx].astype(np.float64), 0.0)
    path_arr = np.maximum(dataset.path_act_arr[date_idx].astype(np.float64), 0.0)

    gp_demand = np.zeros((n_bins, dataset.n_gp), dtype=np.int64)
    gp_supply = np.zeros((n_bins, dataset.n_gp), dtype=np.int64)
    path_demand = np.zeros((n_bins, dataset.n_path), dtype=np.int64)
    path_supply = np.zeros((n_bins, dataset.n_path), dtype=np.int64)

    if mode == "poisson_mc":
        scale = ops.tau_u / ops.slot_duration_min
        gp_demand = rng.poisson(
            np.repeat(gp_dep * scale, bins_per_slot, axis=0)
        ).astype(np.int64)
        gp_supply = rng.poisson(
            np.repeat(gp_arr * scale, bins_per_slot, axis=0)
        ).astype(np.int64)
        path_demand = rng.poisson(
            np.repeat(path_dep * scale, bins_per_slot, axis=0)
        ).astype(np.int64)
        path_supply = rng.poisson(
            np.repeat(path_arr * scale, bins_per_slot, axis=0)
        ).astype(np.int64)
    elif mode == "historical_replay":
        for s in range(n_slots):
            b0 = s * bins_per_slot
            b1 = b0 + bins_per_slot
            gp_demand[b0:b1] = _replay_integer_counts(
                np.rint(gp_dep[s]).astype(np.int64), rng, bins_per_slot
            )
            gp_supply[b0:b1] = _replay_integer_counts(
                np.rint(gp_arr[s]).astype(np.int64), rng, bins_per_slot
            )
            path_demand[b0:b1] = _replay_integer_counts(
                _stochastic_round(path_dep[s], rng), rng, bins_per_slot
            )
            path_supply[b0:b1] = _replay_integer_counts(
                _stochastic_round(path_arr[s], rng), rng, bins_per_slot
            )
        # Keep the original draws above so the Path RNG stream is unchanged.
        if isinstance(dataset, RealReplayDataset):
            actual = dataset.gp_actuals_5min.get(dataset.dates[date_idx])
            if actual is not None:  # Forecast-only dates keep the original split.
                gp_demand[:] = actual[:, :, 0]
                gp_supply[:] = actual[:, :, 1]
    else:
        raise ValueError(f"Unsupported mode {mode!r}")

    return ExogenousRealization(
        date=dataset.dates[date_idx],
        replication=replication,
        tau_u=ops.tau_u,
        gp_demand=gp_demand,
        gp_supply=gp_supply,
        path_demand=path_demand,
        path_supply=path_supply,
    )


# ---------------------------------------------------------------------------
# Optional per-date initial inventory
# ---------------------------------------------------------------------------
def load_initial_inventory_csv(
    path: str | Path,
    dates: list[str],
    gp_ids: tuple[str, ...],
    path_ids: tuple[str, ...],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load ``date,unit_id,inventory`` rows for per-date 06:30 stock.

    Units may be GP ids (``GP01``) or Path ids (``A0001``).  For each date the
    returned GP/Path vectors contain the supplied values where available and
    ``-1`` elsewhere (the runner fills ``-1`` from the static base snapshot).
    """
    path = Path(path)
    df = pd.read_csv(path)
    unit_col = next((c for c in ("unit_id", "gp_id", "path_id") if c in df.columns), None)
    if unit_col is None or "date" not in df.columns or "inventory" not in df.columns:
        raise ValueError(
            f"{path.name}: expected columns include date, inventory and unit_id/gp_id/path_id"
        )
    df = df.copy()
    df["date"] = df["date"].astype(str)
    if df.duplicated(["date", unit_col]).any():
        raise ValueError(f"{path.name}: duplicate (date, {unit_col}) rows")
    gp_map = {g: i for i, g in enumerate(gp_ids)}
    path_map = {p: i for i, p in enumerate(path_ids)}

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for date, sub in df[df["date"].isin(set(dates))].groupby("date", sort=True):
        gp = np.full(len(gp_ids), -1, dtype=np.int64)
        pp = np.full(len(path_ids), -1, dtype=np.int64)
        for unit, inv in zip(sub[unit_col].astype(str), sub["inventory"].astype(float)):
            if not np.isfinite(inv) or inv < 0:
                raise ValueError(f"{path.name}: invalid inventory {inv!r} on {date}")
            value = int(round(inv))
            if unit in gp_map:
                gp[gp_map[unit]] = value
            elif unit in path_map:
                pp[path_map[unit]] = value
            else:
                raise ValueError(f"{path.name}: unknown unit {unit!r} on {date}")
        out[str(date)] = (gp, pp)
    return out


def apply_initial_inventory(
    dataset: Dataset,
    date_idx: int,
    overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None,
) -> Dataset:
    """Return a dataset whose initial inventory is overridden for one date."""
    if not overrides:
        return dataset
    date = dataset.dates[date_idx]
    if date not in overrides:
        return dataset
    gp_override, path_override = overrides[date]
    gp = dataset.gp_initial.copy()
    pp = dataset.path_initial.copy()
    gp[gp_override >= 0] = gp_override[gp_override >= 0]
    pp[path_override >= 0] = path_override[path_override >= 0]
    if (gp > dataset.gp_capacity).any():
        raise ValueError(f"initial GP inventory exceeds capacity on {date}")
    if (pp > dataset.path_capacity).any():
        raise ValueError(f"initial Path inventory exceeds capacity on {date}")
    return replace(dataset, gp_initial=gp, path_initial=pp)


def dataset_summary(dataset: Dataset, gp: GPForecast) -> dict[str, Any]:
    return {
        "n_dates": len(dataset.dates),
        "date_range": [dataset.dates[0], dataset.dates[-1]] if dataset.dates else [],
        "dates": list(dataset.dates),
        "n_gp": dataset.n_gp,
        "n_path": dataset.n_path,
        "n_slots": dataset.n_slots,
        "observed_dates": [
            d for d, ok in zip(gp.dates, gp.observed) if bool(ok)
        ],
        "unobserved_dates": gp.unobserved_dates,
        "initial_gp_bikes": int(dataset.gp_initial.sum()),
        "initial_path_bikes": int(dataset.path_initial.sum()),
        "gp_demand_total": int(np.rint(dataset.gp_act_dep).sum()),
        "gp_supply_total": int(np.rint(dataset.gp_act_arr).sum()),
    }
