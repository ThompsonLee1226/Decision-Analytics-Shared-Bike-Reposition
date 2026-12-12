"""Repo layout and import plumbing for the policy-evaluation package.

The evaluation reuses ``sim_cfa`` (simulator / policy / environment) and
``cfa_rl`` helpers.  Both live in sibling ``src`` directories, so we add them to
``sys.path`` before importing anything from them.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_CFA_SRC = REPO_ROOT / "sim_cfa" / "src"
SIM_CFA_RL_SRC = REPO_ROOT / "sim_cfa_rl" / "src"

FORECAST_DIR = (
    REPO_ROOT
    / "xgb_prediction_1211"
    / "共享单车早高峰需求预测_20260525-20260629"
)
DEFAULT_GP_FORECAST_CSV = FORECAST_DIR / "gp_predictions.csv"
DEFAULT_ARC_FORECAST_CSV = FORECAST_DIR / "arc_predictions.csv"
DEFAULT_TRIPS_CSV = (
    REPO_ROOT
    / "xgb_bikeflow_prediction"
    / "data"
    / "validation"
    / "dataset_test_20260921_lsz.csv"
)

DEFAULT_BASE_CONFIG = REPO_ROOT / "sim_cfa" / "configs" / "default.yaml"
DEFAULT_POLICY_YAML = REPO_ROOT / "sim_cfa_rl" / "outputs" / "tuned_rl_rl_7d_deep.yaml"
DEFAULT_COMPARE_YAMLS = (
    REPO_ROOT / "sim_cfa" / "configs" / "tuned_7d.yaml",
    REPO_ROOT / "sim_cfa" / "configs" / "tuned_7d_deep.yaml",
)
DEFAULT_OUT_DIR = REPO_ROOT / "policy_evaluation" / "outputs"


def ensure_paths() -> None:
    """Make ``sim_cfa`` and ``cfa_rl`` importable (idempotent)."""
    for p in (SIM_CFA_SRC, SIM_CFA_RL_SRC):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


ensure_paths()
