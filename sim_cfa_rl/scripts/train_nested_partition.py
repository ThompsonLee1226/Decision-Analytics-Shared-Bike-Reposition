"""Entry script: train the Nested Partition (Shi & Olafsson, 2000) optimiser.

    python -B sim_cfa_rl/scripts/train_nested_partition.py
    python -B sim_cfa_rl/scripts/train_nested_partition.py --episodes 600 --tag np_demo

Everything except the parameter-selection method is identical to
``scripts/train.py``: the generic loop, evaluator, reward, artifacts and the
Fold-3 locked evaluation are shared. The config defaults to
``configs/rl_nested_partition.yaml`` (agent.name: nested_partition); after
training, score the result with the usual command:

    python -B sim_cfa_rl/scripts/evaluate.py --config sim_cfa_rl/configs/rl_nested_partition.yaml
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

from cfa_rl.train import main as _train_main  # noqa: E402

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rl_nested_partition.yaml"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" not in argv:
        argv = ["--config", str(_DEFAULT_CONFIG), *argv]
    return _train_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
