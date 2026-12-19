"""``Flowsheet_recycle.py`` on IDA: the Filtrate 1 recycle carried as
algebraic tear states (``state_type='alg'``), solved with the vessels as one
DAE (dense linear solver, ``full/Coupled/Flowsheet_dae.DAEBackend``).

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_recycle_dae.py
    python Flowsheet_recycle_dae.py --no-recycle   # must match Flowsheet.py

Results go to ``results_recycle_dae/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Flowsheet_recycle  # noqa: E402

if __name__ == "__main__":
    Flowsheet_recycle.main(dae=True)
