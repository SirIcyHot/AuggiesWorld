"""Find solver options that get the FULL recycle DAE off the ground.

csparse fails IDA_LSETUP_FAIL at t=3e-4; dense LU gets past setup but Newton
fails (IDA_CONV_FAIL). This tries a few option sets over a short span.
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

TRIALS = [
    ("lapacklu + tiny first step",
     dict(BASE, linear_solver='lapacklu', inith=1e-10, maxsteps=100000)),
    ("lapacklu + calc_ic off",
     dict(BASE, linear_solver='lapacklu', calc_ic=False, maxsteps=100000)),
    ("lapacklu + no max step cap",
     {k: v for k, v in BASE.items() if k != 'maxh'}
     | dict(linear_solver='lapacklu', maxsteps=100000)),
    ("lapacklu + looser atol 1e-6",
     dict(BASE, linear_solver='lapacklu', atol=1e-6, maxsteps=100000)),
    ("qr (CasADi sparse QR)",
     dict(BASE, linear_solver='qr', maxsteps=100000)),
]

for label, options in TRIALS:
    print(f"--- {label}")
    print(f"    {options}")
    sys.stdout.flush()
    try:
        cv = rec.build_flowsheet(base, 'algebraic')
        cv.integrator = CasadiBackend(options=options, n_points=3)
        cv.compile_structure()
        t0 = clock.time()
        cv.solve_unit(time_grid=np.linspace(0.0, RUNTIME, 3), verbose=False)
        print(f"    OK in {clock.time() - t0:.1f} s")
    except Exception as error:
        text = str(error).strip().splitlines()
        last = next((line for line in reversed(text) if line.strip()), '?')
        print(f"    FAILED: {last[-160:]}")
    sys.stdout.flush()
