"""The FULL tier's traced d(alg)/dx: is the tear coupled to the flowsheet?

The exact Jacobian only -- 1148 states makes a finite-difference check
expensive, and the structural question (zero block or not) is answered by
the exact one. d(alg)/dx zero means the tear residual is z - constant.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FS = HERE / 'Project work' / 'Flowsheet'
sys.path.insert(0, str(FS))
sys.path.insert(0, str(FS / 'full' / 'Coupled'))

from flowsheet_tiers import load                   # noqa: E402
from PharmaPy.TracedBackends import CasadiBackend  # noqa: E402

base = load('full', 'Coupled', 'Flowsheet_dae')
rec = load('full', 'Coupled', 'Flowsheet_recycle')

cv = rec.build_flowsheet(base, 'algebraic')
cv.integrator = CasadiBackend(
    options={k: v for k, v in base.SOLVER_OPTIONS.items() if k != 'maxkrylov'})
cv.compile_structure()
state = cv.integrator.compile_integrator(cv, verbose=False)

alg = np.asarray(cv.solver_state_collection.algebraic_mask, dtype=bool)
dif = ~alg

exact = np.asarray(cv.integrator.model.jac(0.0, state), dtype=float)
blocks = {
    'd(ode)/dx': exact[np.ix_(dif, dif)],
    'd(ode)/dz': exact[np.ix_(dif, alg)],
    'd(alg)/dx': exact[np.ix_(alg, dif)],
    'd(alg)/dz': exact[np.ix_(alg, alg)],
}
print("exact traced Jacobian, %d states (%d differential + %d algebraic)"
      % (alg.size, dif.sum(), alg.sum()))
for name, block in blocks.items():
    nz = int(np.count_nonzero(block))
    print("  %-11s shape %-12s max |.| %.4e   nonzero %d of %d"
          % (name, str(block.shape), np.abs(block).max(), nz, block.size))

dz = blocks['d(alg)/dz']
print()
print("  d(alg)/dz rank %d of %d" % (np.linalg.matrix_rank(dz), dz.shape[0]))
empty_rows = [i for i in range(dz.shape[0])
              if not np.count_nonzero(exact[np.ix_(alg, np.ones_like(alg))][i])]
alg_rows = exact[alg]
dead = [i for i in range(alg_rows.shape[0])
        if not np.count_nonzero(alg_rows[i])]
print("  algebraic rows that are entirely zero: %s" % (dead or "none"))
ode_rows = exact[dif]
dead_ode = int(sum(1 for i in range(ode_rows.shape[0])
                   if not np.count_nonzero(ode_rows[i])))
print("  differential rows that are entirely zero: %d of %d"
      % (dead_ode, ode_rows.shape[0]))
print("  any non-finite in the Jacobian: %s" % (not np.all(np.isfinite(exact))))

coupled = np.count_nonzero(blocks['d(alg)/dx']) > 0
print()
print("COUPLED: the tear follows the vessel states" if coupled
      else "DECOUPLED: d(alg)/dx is exactly zero")
