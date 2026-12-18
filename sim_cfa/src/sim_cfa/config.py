"""Typed configuration dataclasses and YAML loader with boundary validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_DEPOT_MODES = frozenset({"virtual_zero", "virtual_uniform", "gp_start"})
VALID_ENV_MODES = frozenset({"poisson_mc", "historical_replay"})
VALID_GP_RATE_SOURCES = frozenset({"actuals", "predictions"})
VALID_LOADING_HORIZON_MODES = frozenset({"window", "shift_guarded"})
VALID_GP_WEIGHT_MODES = frozenset({"uniform", "hub_boost", "demand_share"})
_WEIGHT_TOL = 1e-12


@dataclass(frozen=True)
class DataPathsConfig:
    hw8_zip: Path
    group3_zip: Path
    gp_pred_override_csv: Path | None = None
    initial_stock_override_csv: Path | None = None


@dataclass(frozen=True)
class OperationsConfig:
    shift_duration_min: float = 240.0
    slot_duration_min: float = 30.0
    vehicle_capacity: int = 20
    initial_empty_slots: int = 20
    tau_n: float = 0.25
    tau_a: float = 0.5
    tau_w: float = 5.0
    delta_t: float = 5.0
    tau_u: float = 5.0
    enforce_path_capacity: bool = False

    def validate(self) -> None:
        if self.shift_duration_min <= 0 or not math.isfinite(self.shift_duration_min):
            raise ValueError(f"shift_duration_min must be positive, got {self.shift_duration_min}")
        if self.slot_duration_min <= 0 or not math.isfinite(self.slot_duration_min):
            raise ValueError(f"slot_duration_min must be positive, got {self.slot_duration_min}")
        slots_ratio = self.shift_duration_min / self.slot_duration_min
        if abs(slots_ratio - round(slots_ratio)) > 1e-9:
            raise ValueError(
                f"shift_duration_min ({self.shift_duration_min}) must be an integer multiple "
                f"of slot_duration_min ({self.slot_duration_min})"
            )
        if self.tau_u <= 0 or not math.isfinite(self.tau_u):
            raise ValueError(f"tau_u must be positive, got {self.tau_u}")
        bins_ratio = self.slot_duration_min / self.tau_u
        if abs(bins_ratio - round(bins_ratio)) > 1e-9:
            raise ValueError(
                f"slot_duration_min ({self.slot_duration_min}) must be an integer multiple "
                f"of tau_u ({self.tau_u})"
            )
        if self.vehicle_capacity < 1:
            raise ValueError(f"vehicle_capacity must be >= 1, got {self.vehicle_capacity}")
        if not (0 <= self.initial_empty_slots <= self.vehicle_capacity):
            raise ValueError(
                f"initial_empty_slots ({self.initial_empty_slots}) must be in "
                f"[0, {self.vehicle_capacity}]"
            )
        if self.tau_n < 0 or not math.isfinite(self.tau_n):
            raise ValueError(f"tau_n must be >= 0, got {self.tau_n}")
        if self.tau_a <= 0 or not math.isfinite(self.tau_a):
            raise ValueError(f"tau_a must be > 0, got {self.tau_a}")
        if self.tau_w <= 0 or not math.isfinite(self.tau_w):
            raise ValueError(f"tau_w must be > 0, got {self.tau_w}")
        if self.delta_t <= 0 or not math.isfinite(self.delta_t):
            raise ValueError(f"delta_t must be > 0, got {self.delta_t}")

    @property
    def n_slots(self) -> int:
        return int(round(self.shift_duration_min / self.slot_duration_min))

    @property
    def bins_per_slot(self) -> int:
        return int(round(self.slot_duration_min / self.tau_u))

    @property
    def n_bins(self) -> int:
        return self.n_slots * self.bins_per_slot


@dataclass(frozen=True)
class DepotConfig:
    mode: str = "virtual_zero"
    uniform_travel_time_min: float = 0.0
    start_gp: str = "GP01"

    def validate(self) -> None:
        if self.mode not in VALID_DEPOT_MODES:
            raise ValueError(
                f"depot.mode must be one of {sorted(VALID_DEPOT_MODES)}, got {self.mode!r}"
            )
        if self.uniform_travel_time_min < 0 or not math.isfinite(self.uniform_travel_time_min):
            raise ValueError(
                f"depot.uniform_travel_time_min must be >= 0, got {self.uniform_travel_time_min}"
            )
        if self.mode == "gp_start" and not self.start_gp:
            raise ValueError("depot.start_gp must be non-empty when depot.mode == 'gp_start'")


@dataclass(frozen=True)
class EnvironmentConfig:
    mode: str = "poisson_mc"
    gp_rate_source: str = "actuals"
    seed: int = 42
    n_replications: int = 10

    def validate(self) -> None:
        if self.mode not in VALID_ENV_MODES:
            raise ValueError(
                f"environment.mode must be one of {sorted(VALID_ENV_MODES)}, got {self.mode!r}"
            )
        if self.gp_rate_source not in VALID_GP_RATE_SOURCES:
            raise ValueError(
                f"environment.gp_rate_source must be one of {sorted(VALID_GP_RATE_SOURCES)}, "
                f"got {self.gp_rate_source!r}"
            )
        if self.n_replications < 1:
            raise ValueError(f"environment.n_replications must be >= 1, got {self.n_replications}")


@dataclass(frozen=True)
class CFAParams:
    tau_l: float = 60.0
    tau_d: float = 60.0
    phi: float = 0.5
    lam: float = 0.1
    mu: float = 0.5
    eta: float = 0.45
    beta: float = 0.95
    enforce_weight_order: bool = True
    # Optional Core-Hub extensions (defaults recover standard Rolling CFA identically)
    loading_horizon_mode: str = "window"
    gamma_prepos: float = 0.0
    terminal_load_cutoff: bool = False
    gp_weight_mode: str = "uniform"
    hub_weight: float = 1.0
    hub_gp: str = "GP01"

    def validate(self) -> None:
        if self.tau_l <= 0 or not math.isfinite(self.tau_l):
            raise ValueError(f"cfa.tau_l must be > 0, got {self.tau_l}")
        if self.tau_d <= 0 or not math.isfinite(self.tau_d):
            raise ValueError(f"cfa.tau_d must be > 0, got {self.tau_d}")
        for name in ("phi", "lam", "mu", "eta", "beta", "gamma_prepos"):
            val = getattr(self, name)
            if val < 0 or not math.isfinite(val):
                raise ValueError(f"cfa.{name} must be >= 0, got {val}")
        if self.loading_horizon_mode not in VALID_LOADING_HORIZON_MODES:
            raise ValueError(
                f"cfa.loading_horizon_mode must be one of "
                f"{sorted(VALID_LOADING_HORIZON_MODES)}, got {self.loading_horizon_mode!r}"
            )
        if self.gp_weight_mode not in VALID_GP_WEIGHT_MODES:
            raise ValueError(
                f"cfa.gp_weight_mode must be one of {sorted(VALID_GP_WEIGHT_MODES)}, "
                f"got {self.gp_weight_mode!r}"
            )
        if self.hub_weight <= 0 or not math.isfinite(self.hub_weight):
            raise ValueError(f"cfa.hub_weight must be > 0, got {self.hub_weight}")
        if self.gp_weight_mode == "hub_boost" and not self.hub_gp:
            raise ValueError("cfa.hub_gp must be non-empty when gp_weight_mode == 'hub_boost'")


def validate_weight_constraints(
    cfa: CFAParams,
    tau_n: float,
    strict_interior: bool = False,
) -> None:
    """Validate CFA weight ordering relative to unit loading time cost lam * tau_n.

    Closed constraints (strict_interior=False):
        0 <= eta <= mu <= beta <= 1 - lam * tau_n  and  beta >= lam * tau_n
        mu <= gamma_prepos <= beta (when gamma_prepos > 0)
    Non-degenerate interior (strict_interior=True, recommended for parameter tuning):
        0 < eta <= mu < beta <= 1 - lam * tau_n,  beta - eta > lam * tau_n,  beta >= lam * tau_n
        mu < gamma_prepos < beta (when gamma_prepos > 0)
    """
    cfa.validate()
    if tau_n < 0 or not math.isfinite(tau_n):
        raise ValueError(f"tau_n must be >= 0, got {tau_n}")

    unit_time_cost = cfa.lam * tau_n
    beta_upper = 1.0 - unit_time_cost

    if cfa.eta > cfa.mu + _WEIGHT_TOL:
        raise ValueError(f"Weight order violated: eta ({cfa.eta}) must be <= mu ({cfa.mu})")
    if cfa.mu > cfa.beta + _WEIGHT_TOL:
        raise ValueError(f"Weight order violated: mu ({cfa.mu}) must be <= beta ({cfa.beta})")
    if cfa.beta > beta_upper + _WEIGHT_TOL:
        raise ValueError(
            f"Weight order violated: beta ({cfa.beta}) must be <= 1 - lam*tau_n ({beta_upper:.6g})"
        )
    if cfa.beta < unit_time_cost - _WEIGHT_TOL:
        raise ValueError(
            f"Weight order violated: beta ({cfa.beta}) must be >= lam*tau_n ({unit_time_cost:.6g})"
        )
    if cfa.gamma_prepos > 0.0:
        if cfa.gamma_prepos < cfa.mu - _WEIGHT_TOL:
            raise ValueError(
                f"Weight order violated: gamma_prepos ({cfa.gamma_prepos}) "
                f"must be >= mu ({cfa.mu})"
            )
        if cfa.gamma_prepos > cfa.beta + _WEIGHT_TOL:
            raise ValueError(
                f"Weight order violated: gamma_prepos ({cfa.gamma_prepos}) "
                f"must be <= beta ({cfa.beta})"
            )

    if strict_interior:
        if cfa.eta <= _WEIGHT_TOL:
            raise ValueError(f"Interior constraint violated: eta ({cfa.eta}) must be > 0")
        if cfa.mu >= cfa.beta - _WEIGHT_TOL:
            raise ValueError(
                f"Interior constraint violated: mu ({cfa.mu}) must be < beta ({cfa.beta})"
            )
        if cfa.beta - cfa.eta <= unit_time_cost + _WEIGHT_TOL:
            raise ValueError(
                f"Interior constraint violated: beta - eta ({cfa.beta - cfa.eta:.6g}) "
                f"must be > lam*tau_n ({unit_time_cost:.6g})"
            )
        if cfa.gamma_prepos > 0.0:
            if cfa.gamma_prepos <= cfa.mu + _WEIGHT_TOL:
                raise ValueError(
                    f"Interior constraint violated: gamma_prepos ({cfa.gamma_prepos}) "
                    f"must be > mu ({cfa.mu})"
                )
            if cfa.gamma_prepos >= cfa.beta - _WEIGHT_TOL:
                raise ValueError(
                    f"Interior constraint violated: gamma_prepos ({cfa.gamma_prepos}) "
                    f"must be < beta ({cfa.beta})"
                )


@dataclass(frozen=True)
class SimulationConfig:
    paths: DataPathsConfig
    operations: OperationsConfig
    depot: DepotConfig
    environment: EnvironmentConfig
    cfa: CFAParams

    def validate(self) -> None:
        self.operations.validate()
        self.depot.validate()
        self.environment.validate()
        self.cfa.validate()
        if self.cfa.enforce_weight_order:
            validate_weight_constraints(self.cfa, self.operations.tau_n, strict_interior=False)


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected mapping for config section '{section}', got {type(raw).__name__}"
        )
    return raw


def load_config(config_path: str | Path) -> SimulationConfig:
    """Load and validate a YAML simulation configuration file."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    root = _require_mapping(raw, "root")

    paths_raw = _require_mapping(root.get("paths"), "paths")
    if "hw8_zip" not in paths_raw or "group3_zip" not in paths_raw:
        raise ValueError("Config section 'paths' must define 'hw8_zip' and 'group3_zip'")
    override_raw = paths_raw.get("gp_pred_override_csv")
    stock_override_raw = paths_raw.get("initial_stock_override_csv")
    paths = DataPathsConfig(
        hw8_zip=_resolve_path(paths_raw["hw8_zip"], path.parent),
        group3_zip=_resolve_path(paths_raw["group3_zip"], path.parent),
        gp_pred_override_csv=(
            _resolve_path(override_raw, path.parent) if override_raw else None
        ),
        initial_stock_override_csv=(
            _resolve_path(stock_override_raw, path.parent) if stock_override_raw else None
        ),
    )

    ops_raw = _require_mapping(root.get("operations", {}), "operations")
    veh_cap = int(ops_raw.get("vehicle_capacity", 20))
    ops = OperationsConfig(
        shift_duration_min=float(ops_raw.get("shift_duration_min", 240.0)),
        slot_duration_min=float(ops_raw.get("slot_duration_min", 30.0)),
        vehicle_capacity=veh_cap,
        initial_empty_slots=int(ops_raw.get("initial_empty_slots", veh_cap)),
        tau_n=float(ops_raw.get("tau_n", 0.25)),
        tau_a=float(ops_raw.get("tau_a", 0.5)),
        tau_w=float(ops_raw.get("tau_w", 5.0)),
        delta_t=float(ops_raw.get("delta_t", 5.0)),
        tau_u=float(ops_raw.get("tau_u", 5.0)),
        enforce_path_capacity=bool(ops_raw.get("enforce_path_capacity", False)),
    )

    depot_raw = _require_mapping(root.get("depot", {}), "depot")
    depot = DepotConfig(
        mode=str(depot_raw.get("mode", "virtual_zero")),
        uniform_travel_time_min=float(depot_raw.get("uniform_travel_time_min", 0.0)),
        start_gp=str(depot_raw.get("start_gp", "GP01")),
    )

    env_raw = _require_mapping(root.get("environment", {}), "environment")
    env = EnvironmentConfig(
        mode=str(env_raw.get("mode", "poisson_mc")),
        gp_rate_source=str(env_raw.get("gp_rate_source", "actuals")),
        seed=int(env_raw.get("seed", 42)),
        n_replications=int(env_raw.get("n_replications", 10)),
    )

    cfa_raw = _require_mapping(root.get("cfa", {}), "cfa")
    cfa = CFAParams(
        tau_l=float(cfa_raw.get("tau_l", 60.0)),
        tau_d=float(cfa_raw.get("tau_d", 60.0)),
        phi=float(cfa_raw.get("phi", 0.5)),
        lam=float(cfa_raw.get("lam", 0.1)),
        mu=float(cfa_raw.get("mu", 0.5)),
        eta=float(cfa_raw.get("eta", 0.45)),
        beta=float(cfa_raw.get("beta", 0.95)),
        enforce_weight_order=bool(cfa_raw.get("enforce_weight_order", True)),
        loading_horizon_mode=str(cfa_raw.get("loading_horizon_mode", "window")),
        gamma_prepos=float(cfa_raw.get("gamma_prepos", 0.0)),
        terminal_load_cutoff=bool(cfa_raw.get("terminal_load_cutoff", False)),
        gp_weight_mode=str(cfa_raw.get("gp_weight_mode", "uniform")),
        hub_weight=float(cfa_raw.get("hub_weight", 1.0)),
        hub_gp=str(cfa_raw.get("hub_gp", "GP01")),
    )

    config = SimulationConfig(
        paths=paths,
        operations=ops,
        depot=depot,
        environment=env,
        cfa=cfa,
    )
    config.validate()
    return config
