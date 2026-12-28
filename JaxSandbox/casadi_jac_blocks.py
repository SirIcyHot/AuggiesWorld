"""The exact Jacobian blocks CasadiBackend hands IDAS, against finite
differences of the same right-hand side.

IDAS builds its Newton matrix for the algebraic part from d(alg)/dz. If
that block is wrong - zero above all - the correction to z can come out
zero at every iteration, which is exactly the frozen tear states observed.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet'))
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'lite' / 'Coupled'))
import Flowsheet_recycle as rec
from flowsheet_tiers import load
from PharmaPy.TracedBackends import CasadiBackend

dae = load("full", "Coupled", "Flowsheet_dae")

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = CasadiBackend(options=dict(dae.SOLVER_OPTIONS), n_points=5)
cv.compile_structure()
state = np.asarray(cv.integrator.compile_integrator(cv, verbose=False),
                   dtype=float)
mask = np.asarray(cv.solver_state_collection.algebraic_mask, dtype=bool)
diff = ~mask
model = cv.integrator.model
t = 1800.0

# Away from the guess, where the residual is not identically zero.
state = state.copy()
state[mask] = state[mask] * 1.5 + 0.01

exact = np.asarray(model.jac(t, state), dtype=float)


def finite_difference(fn, s, step=1e-7):
    # COPY every result: ConcurrentVessel.unit_model hands back its own
    # reused rate buffer, so holding a reference to it as the baseline means
    # the next call overwrites the baseline and every difference comes out
    # zero.
    base = np.array(fn(t, s), dtype=float, copy=True)
    out = np.empty((base.size, s.size))
    for j in range(s.size):
        h = step * max(abs(s[j]), 1.0)
        bumped = s.copy()
        bumped[j] += h
        got = np.array(fn(t, bumped), dtype=float, copy=True)
        out[:, j] = (got - base) / h
    return out


fd = finite_difference(model.rhs, state)

for name, rows, cols in (("d(ode)/dx", diff, diff),
                         ("d(ode)/dz", diff, mask),
                         ("d(alg)/dx", mask, diff),
                         ("d(alg)/dz", mask, mask)):
    e = exact[np.ix_(rows, cols)]
    f = fd[np.ix_(rows, cols)]
    scale = max(np.abs(f).max(), 1e-30)
    print("  %-12s shape %-10s exact max |.| %10.4e   fd max |.| %10.4e"
          "   worst gap %10.4e" % (name, str(e.shape), np.abs(e).max(),
                                   np.abs(f).max(),
                                   np.abs(e - f).max() / scale))

# d(alg)/dx came out zero, meaning the tear equations do not depend on the
# vessels at all. That is checked against the STOCK numpy right-hand side,
# which is the one the IDA leg solved and which has no trace in it.
print("\nd(alg)/dx by finite differences, traced against stock numpy:")
fd_stock = finite_difference(cv.unit_model, state)
for name, fn_fd in (("traced", fd), ("stock numpy", fd_stock)):
    block = fn_fd[np.ix_(mask, diff)]
    print("  %-12s max |d(alg)/dx| %10.4e   nonzero entries %d of %d"
          % (name, np.abs(block).max(), np.count_nonzero(block), block.size))
    zblock = fn_fd[np.ix_(mask, mask)]
    print("  %-12s max |d(alg)/dz| %10.4e   rank %d of %d"
          % ("", np.abs(zblock).max(),
             np.linalg.matrix_rank(zblock), zblock.shape[0]))

alg_alg = exact[np.ix_(mask, mask)]
print("\nd(alg)/dz: %d of %d entries nonzero, rank %d of %d"
      % (np.count_nonzero(alg_alg), alg_alg.size,
         np.linalg.matrix_rank(alg_alg), alg_alg.shape[0]))
print("diagonal " + np.array2string(np.diag(alg_alg), precision=3,
                                    max_line_width=200))
