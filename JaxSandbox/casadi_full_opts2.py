"""Can the FULL recycle DAE avoid the dense linear solve?

CasadiBackend.translate_options only switches to GMRES on the non-algebraic
path ("The DAE path (IDAS) stays direct"), so with algebraic tears a
1148-state system pays a dense LU at every linear setup. The reference run
needed a 25-vector Krylov subspace to be feasible at all, so this tries
GMRES on the DAE path -- and measures stock IDA on the SAME formulation,
which is the only like-for-like baseline.
"""
import sys
import time as clock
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

RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
BASE = {k: v for k, v in base.SOLVER_OPTIONS.items() if k != 'maxkrylov'}
GRID = np.linspace(0.0, RUNTIME, 3)


def run(label, make):
    print(f"--- {label}")
    sys.stdout.flush()
    try:
        cv = rec.build_flowsheet(base, 'algebraic')
        cv.integrator = make()
        cv.compile_structure()
        t0 = clock.time()
        cv.solve_unit(time_grid=GRID, verbose=False)
        wall = clock.time() - t0
        print(f"    OK in {wall:.1f} s   ({RUNTIME/wall:.2f} s simulated per s)")
    except Exception as error:
        last = next((l for l in reversed(str(error).splitlines()) if l.strip()),
                    '?')
        print(f"    FAILED: {last[-150:]}")
    sys.stdout.flush()


run("stock IDA, algebraic tears (the like-for-like baseline)",
    lambda: base.DAEBackend(options=dict(base.SOLVER_OPTIONS)))

for label, extra in [
    ("CasADi gmres, no preconditioner, maxh kept",
     dict(linear_solver='lapacklu', newton_scheme='gmres',
          use_preconditioner=False, maxsteps=100000)),
    ("CasADi gmres, no maxh",
     dict(linear_solver='lapacklu', newton_scheme='gmres',
          use_preconditioner=False, maxsteps=100000, maxh=None)),
    ("CasADi csparse, no maxh",
     dict(linear_solver='csparse', maxsteps=100000, maxh=None)),
]:
    options = dict(BASE, **{k: v for k, v in extra.items() if v is not None})
    if extra.get('maxh', 1) is None:
        options.pop('maxh', None)
    run(f"{label}\n    {options}",
        lambda o=options: CasadiBackend(options=o, n_points=3))
