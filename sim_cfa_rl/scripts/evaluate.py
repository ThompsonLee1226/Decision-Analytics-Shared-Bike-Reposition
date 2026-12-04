"""Entry script: locked test-fold evaluation of a trained policy.

    python -B sim_cfa_rl/scripts/evaluate.py --config sim_cfa_rl/configs/rl_default.yaml

Reads ``outputs/rl_best_<tag>.json`` by default. Use ``--params-yaml`` to score
any ``sim_cfa`` YAML (e.g. ``tuned_hub.yaml``) on the same locked fold.
"""

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cfa_rl.evaluate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
