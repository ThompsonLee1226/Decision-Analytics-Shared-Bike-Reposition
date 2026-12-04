"""Entry script: train an RL agent to search CFA parameters.

    python -B sim_cfa_rl/scripts/train.py --config sim_cfa_rl/configs/rl_default.yaml

Edit ``sim_cfa_rl/configs/rl_default.yaml`` to change the track, reward, agent
and episode budget. To plug in your own algorithm, implement the
``cfa_rl.agents.base.Agent`` protocol and register it in ``cfa_rl.train.build_agent``.
"""

import os
import sys
from pathlib import Path

# Set thread caps before numpy/BLAS import to avoid oversubscription with workers.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cfa_rl.train import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
