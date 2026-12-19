"""``Flowsheet_recycle.py`` on ``Flowsheet_dae.py`` (Sundials IDA).

The CR01H recycle is iterated inside each residual by default; with
``--tear algebraic`` it is carried as algebraic tear states instead
(``state_type='alg'``), which makes ConcurrentVessel solve densely.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_recycle_dae.py --no-show
    python Flowsheet_recycle_dae.py --no-show --tear algebraic

Results go to ``results_recycle_dae/`` (``results_recycle_dae_alg/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Flowsheet_recycle  # noqa: E402

if __name__ == "__main__":
    Flowsheet_recycle.main(dae=True)
