"""Rolling CFA dynamic bike-repositioning simulation framework."""

from .config import (
    CFAParams,
    DataPathsConfig,
    DepotConfig,
    EnvironmentConfig,
    OperationsConfig,
    SimulationConfig,
    load_config,
    validate_weight_constraints,
)
from .data import DEPOT_IDX, Dataset, load_dataset
from .diagnostics import (
    REGIME_BALANCED,
    REGIME_CRITICAL,
    REGIME_LABELS_ZH,
    REGIME_NAMES,
    REGIME_STOCKOUT,
    REGIME_SURPLUS,
    REGIME_WATCH_HUB,
    GPStatePanel,
    SystemStateSummary,
    compute_gp_state_panel,
)
from .environment import Environment, ExogenousRealization, generate_realization
from .policy import Action, NoRepositioningPolicy, RollingCFAPolicy, State
from .rates import DailyDemandRates
from .simulator import (
    EpisodeBinTrace,
    EpisodeMetrics,
    StepRecord,
    run_comparison,
    run_episode,
    run_episode_detailed,
)

__all__ = [
    "Action",
    "CFAParams",
    "DEPOT_IDX",
    "DailyDemandRates",
    "DataPathsConfig",
    "Dataset",
    "DepotConfig",
    "Environment",
    "EnvironmentConfig",
    "EpisodeBinTrace",
    "EpisodeMetrics",
    "ExogenousRealization",
    "GPStatePanel",
    "NoRepositioningPolicy",
    "OperationsConfig",
    "REGIME_BALANCED",
    "REGIME_CRITICAL",
    "REGIME_LABELS_ZH",
    "REGIME_NAMES",
    "REGIME_STOCKOUT",
    "REGIME_SURPLUS",
    "REGIME_WATCH_HUB",
    "RollingCFAPolicy",
    "SimulationConfig",
    "State",
    "StepRecord",
    "SystemStateSummary",
    "compute_gp_state_panel",
    "generate_realization",
    "load_config",
    "load_dataset",
    "run_comparison",
    "run_episode",
    "run_episode_detailed",
    "validate_weight_constraints",
]
