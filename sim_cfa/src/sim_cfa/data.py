"""Direct zip archive ingestion, schema validation, and Patch-to-Path allocation."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataPathsConfig

DEPOT_IDX = -1

EXPECTED_N_GP = 30
EXPECTED_N_PATH = 173
EXPECTED_N_ARC = 870


@dataclass(frozen=True)
class Dataset:
    """Validated network topology, initial inventories, and demand tables."""

    gp_ids: tuple[str, ...]
    gp_to_idx: dict[str, int]
    gp_initial: np.ndarray          # int64, (N_GP,)
    gp_capacity: np.ndarray         # int64, (N_GP,)

    path_ids: tuple[str, ...]
    path_to_idx: dict[str, int]
    path_initial: np.ndarray        # int64, (N_PATH,)
    path_capacity: np.ndarray       # int64, (N_PATH,)
    path_travel_time: np.ndarray    # float64, (N_PATH,)

    arc_travel_time: np.ndarray     # float64, (N_GP, N_GP)
    arc_base_paths: tuple[tuple[tuple[int, ...], ...], ...]

    dates: tuple[str, ...]
    date_to_idx: dict[str, int]
    n_slots: int

    gp_pred_dep: np.ndarray         # float64, (N_DATE, N_SLOT, N_GP)
    gp_pred_arr: np.ndarray         # float64, (N_DATE, N_SLOT, N_GP)
    gp_act_dep: np.ndarray          # int64, (N_DATE, N_SLOT, N_GP)
    gp_act_arr: np.ndarray          # int64, (N_DATE, N_SLOT, N_GP)

    path_act_dep: np.ndarray        # float64, (N_DATE, N_SLOT, N_PATH)
    path_act_arr: np.ndarray        # float64, (N_DATE, N_SLOT, N_PATH)

    patch_ids: tuple[str, ...]
    patch_act_dep: np.ndarray       # int64, (N_DATE, N_SLOT, N_PATCH)
    patch_act_arr: np.ndarray       # int64, (N_DATE, N_SLOT, N_PATCH)
    patch_ptr: np.ndarray           # int64, (N_PATCH + 1,)
    link_path_idx: np.ndarray       # int64, (N_LINKS,)
    link_weights: np.ndarray        # float64, (N_DATE, N_SLOT, N_LINKS)

    @property
    def n_gp(self) -> int:
        return len(self.gp_ids)

    @property
    def n_path(self) -> int:
        return len(self.path_ids)

    @property
    def n_dates(self) -> int:
        return len(self.dates)


def decode_zip_name(info: zipfile.ZipInfo) -> str:
    """Decode zip entry name respecting the UTF-8 flag bit (0x800)."""
    if info.flag_bits & 0x800:
        return info.filename
    return info.filename.encode("cp437").decode("gbk")


def _read_zip_csv(zip_path: Path, suffix: str) -> pd.DataFrame:
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [
            info for info in zf.infolist()
            if not info.is_dir() and decode_zip_name(info).endswith(suffix)
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly 1 entry ending with {suffix!r} in {zip_path.name}, "
                f"found {len(matches)}"
            )
        raw = zf.read(matches[0])
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")


def _require_columns(df: pd.DataFrame, cols: tuple[str, ...], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing required columns {missing}")


def _to_nonneg_int(values: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr % 1 != 0).any():
        raise ValueError(f"{label}: expected finite nonnegative integers")
    return arr.astype(np.int64)


def _to_nonneg_float(values: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"{label}: expected finite nonnegative floats")
    return arr


def _pivot_panel(
    df: pd.DataFrame,
    id_col: str,
    id_order: tuple[str, ...],
    dates: tuple[str, ...],
    n_slots: int,
    value_cols: tuple[str, ...],
    label: str,
) -> list[np.ndarray]:
    """Pivot a complete (date, slot, unit) panel into (N_DATE, N_SLOT, N_UNIT) arrays."""
    expected_rows = len(dates) * n_slots * len(id_order)
    if len(df) != expected_rows:
        raise ValueError(f"{label}: expected {expected_rows} rows, got {len(df)}")

    date_to_idx = {d: i for i, d in enumerate(dates)}
    id_to_idx = {u: i for i, u in enumerate(id_order)}

    d_idx = df["date"].astype(str).map(date_to_idx)
    u_idx = df[id_col].astype(str).map(id_to_idx)
    s_idx = df["slot"]
    if d_idx.isna().any() or u_idx.isna().any() or s_idx.isna().any():
        raise ValueError(f"{label}: contains unrecognized date, slot, or {id_col}")

    d_arr = d_idx.to_numpy(dtype=np.int64)
    s_arr = _to_nonneg_int(s_idx.to_numpy(), f"{label}.slot")
    u_arr = u_idx.to_numpy(dtype=np.int64)
    if (s_arr >= n_slots).any():
        raise ValueError(f"{label}: slot index out of range [0, {n_slots - 1}]")

    seen = np.zeros((len(dates), n_slots, len(id_order)), dtype=bool)
    seen[d_arr, s_arr, u_arr] = True
    if not seen.all():
        raise ValueError(f"{label}: missing or duplicate (date, slot, {id_col}) entries")

    outputs: list[np.ndarray] = []
    for col in value_cols:
        out = np.empty((len(dates), n_slots, len(id_order)), dtype=np.float64)
        out[d_arr, s_arr, u_arr] = df[col].to_numpy(dtype=np.float64)
        outputs.append(out)
    return outputs


def _allocate_patches_to_paths(
    base_arcs_df: pd.DataFrame,
    links_df: pd.DataFrame,
    gp_to_idx: dict[str, int],
    path_to_idx: dict[str, int],
    patch_ids: tuple[str, ...],
    gp_act_dep: np.ndarray,
    gp_act_arr: np.ndarray,
    patch_act_dep: np.ndarray,
    patch_act_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replicate HW8 patch_arc.allocate_patches weights on actual GP & Patch counts."""
    n_gp = len(gp_to_idx)
    n_path = len(path_to_idx)
    n_patch = len(patch_ids)
    n_dates, n_slots, _ = gp_act_dep.shape
    patch_to_idx = {p: i for i, p in enumerate(patch_ids)}

    path_from_gp = np.empty(n_path, dtype=np.int64)
    path_to_gp = np.empty(n_path, dtype=np.int64)
    for row in base_arcs_df.itertuples(index=False):
        p_idx = path_to_idx[str(row.arc_id)]
        path_from_gp[p_idx] = gp_to_idx[str(row.from_gp)]
        path_to_gp[p_idx] = gp_to_idx[str(row.to_gp)]

    out_deg = np.bincount(path_from_gp, minlength=n_gp).astype(np.float64)
    in_deg = np.bincount(path_to_gp, minlength=n_gp).astype(np.float64)

    # raw_score = dep_from / out_deg(from) - arr_to / in_deg(to), clipped at >= 0
    dep_share = gp_act_dep[:, :, path_from_gp] / out_deg[path_from_gp]
    arr_share = gp_act_arr[:, :, path_to_gp] / in_deg[path_to_gp]
    arc_scores = np.maximum(dep_share - arr_share, 0.0)  # (N_DATE, N_SLOT, N_PATH)

    if links_df[["arc_id", "patch_id"]].isna().any().any():
        raise ValueError("03_弧_patch对应表.csv contains null arc_id or patch_id")
    if links_df.duplicated(["arc_id", "patch_id"]).any():
        raise ValueError("03_弧_patch对应表.csv contains duplicate (arc_id, patch_id) links")

    link_patch_series = links_df["patch_id"].astype(str).map(patch_to_idx)
    link_path_series = links_df["arc_id"].astype(str).map(path_to_idx)
    if link_patch_series.isna().any() or link_path_series.isna().any():
        raise ValueError("03_弧_patch对应表.csv references unknown patch_id or arc_id")

    order = np.lexsort((link_path_series.to_numpy(np.int64), link_patch_series.to_numpy(np.int64)))
    link_patch_idx = link_patch_series.to_numpy(np.int64)[order]
    link_path_idx = link_path_series.to_numpy(np.int64)[order]

    counts_per_patch = np.bincount(link_patch_idx, minlength=n_patch)
    if (counts_per_patch == 0).any():
        raise ValueError("Every patch in patch_actuals_halfhourly.csv must be covered by >=1 Path")
    patch_ptr = np.zeros(n_patch + 1, dtype=np.int64)
    np.cumsum(counts_per_patch, out=patch_ptr[1:])

    link_scores = arc_scores[:, :, link_path_idx]  # (N_DATE, N_SLOT, N_LINKS)
    patch_mass = np.add.reduceat(link_scores, patch_ptr[:-1], axis=2)  # (N_DATE, N_SLOT, N_PATCH)
    mass_per_link = patch_mass[:, :, link_patch_idx]
    deg_per_link = counts_per_patch[link_patch_idx].astype(np.float64)

    safe_mass = np.where(mass_per_link > 0.0, mass_per_link, 1.0)
    link_weights = np.where(
        mass_per_link > 0.0,
        link_scores / safe_mass,
        1.0 / deg_per_link,
    )

    alloc_dep_links = patch_act_dep[:, :, link_patch_idx] * link_weights
    alloc_arr_links = patch_act_arr[:, :, link_patch_idx] * link_weights

    # Sparse indicator matmul: (N_DATE * N_SLOT, N_LINKS) @ (N_LINKS, N_PATH)
    n_links = len(link_path_idx)
    indicator = np.zeros((n_links, n_path), dtype=np.float64)
    indicator[np.arange(n_links), link_path_idx] = 1.0

    path_act_dep = (alloc_dep_links.reshape(-1, n_links) @ indicator).reshape(
        n_dates, n_slots, n_path
    )
    path_act_arr = (alloc_arr_links.reshape(-1, n_links) @ indicator).reshape(
        n_dates, n_slots, n_path
    )
    return path_act_dep, path_act_arr, patch_ptr, link_path_idx, link_weights


def _apply_gp_pred_override(
    override_csv: Path,
    gp_pred_dep: np.ndarray,
    gp_pred_arr: np.ndarray,
    date_to_idx: dict[str, int],
    gp_to_idx: dict[str, int],
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay validated OOF GP forecasts onto matching dates in (N_DATE, N_SLOT, N_GP)."""
    if not override_csv.exists():
        raise FileNotFoundError(f"gp_pred_override_csv not found: {override_csv}")
    df = pd.read_csv(override_csv)
    _require_columns(df, ("gp_id", "date", "slot", "departure", "arrival"), override_csv.name)
    if df.empty:
        raise ValueError(f"{override_csv.name}: override CSV is empty")

    d_series = df["date"].astype(str).map(date_to_idx)
    g_series = df["gp_id"].astype(str).map(gp_to_idx)
    if d_series.isna().any() or g_series.isna().any() or df["slot"].isna().any():
        raise ValueError(f"{override_csv.name}: contains unrecognized date, slot, or gp_id")

    d_arr = d_series.to_numpy(dtype=np.int64)
    s_arr = _to_nonneg_int(df["slot"].to_numpy(), f"{override_csv.name}.slot")
    g_arr = g_series.to_numpy(dtype=np.int64)
    if (s_arr >= n_slots).any():
        raise ValueError(f"{override_csv.name}: slot out of range [0, {n_slots - 1}]")

    dep_vals = _to_nonneg_float(df["departure"].to_numpy(), f"{override_csv.name}.departure")
    arr_vals = _to_nonneg_float(df["arrival"].to_numpy(), f"{override_csv.name}.arrival")

    uniq_dates = np.unique(d_arr)
    n_gp = len(gp_to_idx)
    expected_rows = len(uniq_dates) * n_slots * n_gp
    if len(df) != expected_rows:
        raise ValueError(
            f"{override_csv.name}: expected {expected_rows} rows across {len(uniq_dates)} dates, "
            f"got {len(df)}"
        )

    out_dep = gp_pred_dep.copy()
    out_arr = gp_pred_arr.copy()
    seen = np.zeros((len(date_to_idx), n_slots, n_gp), dtype=bool)
    seen[d_arr, s_arr, g_arr] = True
    if not seen[uniq_dates].all():
        raise ValueError(
            f"{override_csv.name}: missing or duplicate (date, slot, gp_id) on override dates"
        )

    out_dep[d_arr, s_arr, g_arr] = dep_vals
    out_arr[d_arr, s_arr, g_arr] = arr_vals
    return out_dep, out_arr


def load_dataset(paths: DataPathsConfig) -> Dataset:
    """Load and validate network, initial-stock, and demand tables from archives and overrides."""
    init_csv = paths.initial_stock_override_csv
    if init_csv is not None:
        if not init_csv.exists():
            raise FileNotFoundError(f"initial_stock_override_csv not found: {init_csv}")
        init_df = pd.read_csv(init_csv)
        init_label = init_csv.name
    else:
        init_label = "初始分布与容量上限_30GP_173Path.csv"
        init_df = _read_zip_csv(paths.group3_zip, init_label)
    arcs_870_df = _read_zip_csv(paths.group3_zip, "01_870条有向弧表.csv")

    base_arcs_df = _read_zip_csv(paths.hw8_zip, "network/01_有向弧表.csv")
    links_df = _read_zip_csv(paths.hw8_zip, "network/03_弧_patch对应表.csv")
    gp_act_df = _read_zip_csv(paths.hw8_zip, "forecast/data/derived/gp_actuals_halfhourly.csv")
    gp_pred_df = _read_zip_csv(paths.hw8_zip, "forecast/runs/final_forecast/gp_predictions.csv")
    patch_act_df = _read_zip_csv(
        paths.hw8_zip, "forecast/data/derived/patch_actuals_halfhourly.csv"
    )

    # 1. Initial inventories and capacities (30 GPs + 173 base Paths)
    _require_columns(
        init_df,
        ("单位类型", "单位编号", "06:30初始车数", "容量上限_辆"),
        init_label,
    )
    gp_init_df = init_df[init_df["单位类型"] == "GP"].sort_values("单位编号")
    path_init_df = init_df[init_df["单位类型"] == "Path"].sort_values("单位编号")

    if len(gp_init_df) != EXPECTED_N_GP:
        raise ValueError(f"Expected {EXPECTED_N_GP} GPs in initial table, got {len(gp_init_df)}")
    if len(path_init_df) != EXPECTED_N_PATH:
        raise ValueError(
            f"Expected {EXPECTED_N_PATH} Paths in initial table, got {len(path_init_df)}"
        )

    gp_ids = tuple(gp_init_df["单位编号"].astype(str).tolist())
    gp_to_idx = {g: i for i, g in enumerate(gp_ids)}
    gp_initial = _to_nonneg_int(gp_init_df["06:30初始车数"].to_numpy(), "gp_initial")
    gp_capacity = _to_nonneg_int(gp_init_df["容量上限_辆"].to_numpy(), "gp_capacity")
    if (gp_initial > gp_capacity).any():
        raise ValueError("Initial GP inventory exceeds GP capacity")

    path_ids = tuple(path_init_df["单位编号"].astype(str).tolist())
    path_to_idx = {p: i for i, p in enumerate(path_ids)}
    path_initial = _to_nonneg_int(path_init_df["06:30初始车数"].to_numpy(), "path_initial")
    path_capacity = _to_nonneg_int(path_init_df["容量上限_辆"].to_numpy(), "path_capacity")

    # 2. Base Path travel times (173 base Paths)
    _require_columns(
        base_arcs_df, ("arc_id", "from_gp", "to_gp", "travel_time_min"), "01_有向弧表.csv"
    )
    if len(base_arcs_df) != EXPECTED_N_PATH or set(base_arcs_df["arc_id"].astype(str)) != set(
        path_ids
    ):
        raise ValueError("01_有向弧表.csv arc_id set does not match the 173 base Paths")
    path_travel_time = np.empty(EXPECTED_N_PATH, dtype=np.float64)
    for row in base_arcs_df.itertuples(index=False):
        path_travel_time[path_to_idx[str(row.arc_id)]] = float(row.travel_time_min)
    if not np.isfinite(path_travel_time).all() or (path_travel_time <= 0.0).any():
        raise ValueError("path_travel_time: expected finite strictly positive travel times")

    # 3. 870 directed GP-pair Arcs and their base_arc_sequence decomposition
    _require_columns(
        arcs_870_df,
        ("from_gp", "to_gp", "travel_time_min", "base_arc_sequence"),
        "01_870条有向弧表.csv",
    )
    if len(arcs_870_df) != EXPECTED_N_ARC:
        raise ValueError(f"Expected {EXPECTED_N_ARC} directed arcs, got {len(arcs_870_df)}")

    arc_travel_time = np.zeros((EXPECTED_N_GP, EXPECTED_N_GP), dtype=np.float64)
    arc_seen = np.zeros((EXPECTED_N_GP, EXPECTED_N_GP), dtype=bool)
    arc_base_paths_list: list[list[tuple[int, ...]]] = [
        [() for _ in range(EXPECTED_N_GP)] for _ in range(EXPECTED_N_GP)
    ]

    for row in arcs_870_df.itertuples(index=False):
        u_str, v_str = str(row.from_gp), str(row.to_gp)
        if u_str not in gp_to_idx or v_str not in gp_to_idx or u_str == v_str:
            raise ValueError(f"Invalid directed arc endpoints: ({u_str}, {v_str})")
        u, v = gp_to_idx[u_str], gp_to_idx[v_str]
        if arc_seen[u, v]:
            raise ValueError(f"Duplicate directed arc: ({u_str}, {v_str})")
        arc_seen[u, v] = True

        seq_ids = [s.strip() for s in str(row.base_arc_sequence).split("|") if s.strip()]
        if not seq_ids or len(seq_ids) != len(set(seq_ids)):
            raise ValueError(
                f"Directed arc ({u_str}, {v_str}) has empty or duplicate base_arc_sequence: "
                f"{row.base_arc_sequence!r}"
            )
        seq_idx = tuple(path_to_idx[a] for a in seq_ids)
        t_val = float(row.travel_time_min)
        t_sum = float(path_travel_time[list(seq_idx)].sum())
        if abs(t_val - t_sum) > 1e-4:
            raise ValueError(
                f"Directed arc ({u_str}, {v_str}) travel_time_min ({t_val}) disagrees with "
                f"sum of constituent base Paths ({t_sum})"
            )
        arc_travel_time[u, v] = t_val
        arc_base_paths_list[u][v] = seq_idx

    np.fill_diagonal(arc_seen, True)
    if not arc_seen.all():
        raise ValueError("01_870条有向弧表.csv does not cover all 30*29 ordered GP pairs")
    arc_base_paths = tuple(tuple(row) for row in arc_base_paths_list)

    # 4. Demand tables (57 dates x 8 slots)
    _require_columns(
        gp_act_df, ("gp_id", "date", "slot", "departures", "arrivals"), "gp_actuals_halfhourly.csv"
    )
    _require_columns(
        gp_pred_df, ("gp_id", "date", "slot", "departure", "arrival"), "gp_predictions.csv"
    )
    _require_columns(
        patch_act_df,
        ("patch_id", "date", "slot", "departures", "arrivals"),
        "patch_actuals_halfhourly.csv",
    )

    dates = tuple(sorted(gp_act_df["date"].astype(str).unique().tolist()))
    date_to_idx = {d: i for i, d in enumerate(dates)}
    slots = sorted(gp_act_df["slot"].unique().tolist())
    n_slots = len(slots)
    if slots != list(range(n_slots)):
        raise ValueError(f"Expected contiguous slots 0..{n_slots - 1}, got {slots}")

    gp_act_dep_f, gp_act_arr_f = _pivot_panel(
        gp_act_df, "gp_id", gp_ids, dates, n_slots, ("departures", "arrivals"), "gp_actuals"
    )
    gp_act_dep = _to_nonneg_int(gp_act_dep_f, "gp_actuals.departures")
    gp_act_arr = _to_nonneg_int(gp_act_arr_f, "gp_actuals.arrivals")

    gp_pred_dep_f, gp_pred_arr_f = _pivot_panel(
        gp_pred_df, "gp_id", gp_ids, dates, n_slots, ("departure", "arrival"), "gp_predictions"
    )
    gp_pred_dep = _to_nonneg_float(gp_pred_dep_f, "gp_predictions.departure")
    gp_pred_arr = _to_nonneg_float(gp_pred_arr_f, "gp_predictions.arrival")

    if paths.gp_pred_override_csv is not None:
        gp_pred_dep, gp_pred_arr = _apply_gp_pred_override(
            override_csv=paths.gp_pred_override_csv,
            gp_pred_dep=gp_pred_dep,
            gp_pred_arr=gp_pred_arr,
            date_to_idx=date_to_idx,
            gp_to_idx=gp_to_idx,
            n_slots=n_slots,
        )

    patch_ids = tuple(sorted(patch_act_df["patch_id"].astype(str).unique().tolist()))
    patch_act_dep_f, patch_act_arr_f = _pivot_panel(
        patch_act_df,
        "patch_id",
        patch_ids,
        dates,
        n_slots,
        ("departures", "arrivals"),
        "patch_actuals",
    )
    patch_act_dep = _to_nonneg_int(patch_act_dep_f, "patch_actuals.departures")
    patch_act_arr = _to_nonneg_int(patch_act_arr_f, "patch_actuals.arrivals")

    path_act_dep, path_act_arr, patch_ptr, link_path_idx, link_weights = (
        _allocate_patches_to_paths(
            base_arcs_df=base_arcs_df,
            links_df=links_df,
            gp_to_idx=gp_to_idx,
            path_to_idx=path_to_idx,
            patch_ids=patch_ids,
            gp_act_dep=gp_act_dep,
            gp_act_arr=gp_act_arr,
            patch_act_dep=patch_act_dep,
            patch_act_arr=patch_act_arr,
        )
    )

    return Dataset(
        gp_ids=gp_ids,
        gp_to_idx=gp_to_idx,
        gp_initial=gp_initial,
        gp_capacity=gp_capacity,
        path_ids=path_ids,
        path_to_idx=path_to_idx,
        path_initial=path_initial,
        path_capacity=path_capacity,
        path_travel_time=path_travel_time,
        arc_travel_time=arc_travel_time,
        arc_base_paths=arc_base_paths,
        dates=dates,
        date_to_idx=date_to_idx,
        n_slots=n_slots,
        gp_pred_dep=gp_pred_dep,
        gp_pred_arr=gp_pred_arr,
        gp_act_dep=gp_act_dep,
        gp_act_arr=gp_act_arr,
        path_act_dep=path_act_dep,
        path_act_arr=path_act_arr,
        patch_ids=patch_ids,
        patch_act_dep=patch_act_dep,
        patch_act_arr=patch_act_arr,
        patch_ptr=patch_ptr,
        link_path_idx=link_path_idx,
        link_weights=link_weights,
    )
