"""Trace the lite recycle with algebraic tears WITHOUT integrating it.

compile_integrator builds the JAX trace and the casadi.Callback and stops,
so this finds trace blockers in seconds instead of solving the flowsheet.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet'))
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'lite' / 'Coupled'))
import Flowsheet_recycle as rec
from flowsheet_tiers import load
from PharmaPy.TracedBackends import CasadiBackend

opts = dict(load("full", "Coupled", "Flowsheet_dae").SOLVER_OPTIONS)
opts = {("max_krylov" if k == "maxkrylov" else k): v for k, v in opts.items()}

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = CasadiBackend(options=opts, n_points=5)
cv.compile_structure()   # builds the evaluation order compile_integrator needs
print(f"{len(cv.tears)} tears ({cv.active_tear_mode})", flush=True)
t0 = time.time()
cv.integrator.compile_integrator(cv, verbose=False)
print("TRACE OK in %.1f s" % (time.time() - t0))
