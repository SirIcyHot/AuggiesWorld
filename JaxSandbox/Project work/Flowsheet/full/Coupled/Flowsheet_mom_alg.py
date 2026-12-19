"""The method-of-moments flowsheet as one ConcurrentVessel whose links are
algebraic states (``state_type='alg'``), solved as a DAE by IDA.

``Flowsheet_mom_dae.py`` hands IDA an ODE: each link is evaluated inside
every residual, upstream vessel first, so IDA only ever sees differential
states. Here every link's stream is a solver state of its own, and IDA
solves the link equations together with the vessels. See
``algebraic_links.py`` for how, and for what it took for IDA to get through;
``Flowsheet_mom.py`` for the moments.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_mom_alg.py --no-show
    python Flowsheet_mom_alg.py --runtime 600   # a short run

Results go to ``results_mom_alg/``.
"""

from __future__ import annotations

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

import Flowsheet_dae as base
from algebraic_links import apply_algebraic_links, report_solver
from Flowsheet_mom import apply_moments, main

# Scale of each link moment [um**k per m3], so mu_k / scale is O(1): a slurry
# of ~5 vol% crystals (kv ~ 0.5) of ~200 um gives mu_3 ~ 1e17 and
# mu_k ~ mu_3 * 200**(k - 3).
MOMENT_SCALES = np.array([1e10, 1e12, 1e14, 1e17])

apply_moments(base, base.HERE / "results_mom_alg",
              lambda: base.DAEBackend(options=dict(base.SOLVER_OPTIONS)))
apply_algebraic_links(base, "mu_n", lambda vol_weights: MOMENT_SCALES.copy())

if __name__ == "__main__":
    flowsheet = main(base, "Flowsheet_mom_alg (IDA, algebraic links)")
    report_solver(flowsheet, base)
