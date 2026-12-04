"""Locate the repository and make the sibling ``sim_cfa`` package importable.

Layout assumed::

    <repo>/
      sim_cfa/src/sim_cfa/          <- simulator package (import target)
      sim_cfa_rl/src/cfa_rl/        <- this package
      sim_cfa_rl/scripts/...        <- entry scripts

After ``ensure_sim_cfa_on_path()`` runs, ``import sim_cfa`` works from anywhere.
Because ``multiprocessing`` (spawn) copies ``sys.path`` into child processes on
Windows, calling this once in the parent also makes worker processes able to
``import sim_cfa`` and ``import cfa_rl`` without extra setup.
"""

from __future__ import annotations

import sys
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root (the folder that contains ``sim_cfa/``)."""
    # .../sim_cfa_rl/src/cfa_rl/_paths.py -> [0]=cfa_rl [1]=src [2]=sim_cfa_rl [3]=repo
    return Path(__file__).resolve().parents[3]


def sim_cfa_src() -> Path:
    return repo_root() / "sim_cfa" / "src"


def rl_src() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_sim_cfa_on_path() -> Path:
    """Insert ``sim_cfa/src`` on ``sys.path`` (idempotent) and return that path."""
    src = sim_cfa_src()
    if (src / "sim_cfa").is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src
