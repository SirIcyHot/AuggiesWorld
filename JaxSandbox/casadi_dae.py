"""The lite recycle flowsheet with its tears carried as ALGEBRAIC states,
on IDA and on CasADi's IDAS over the JAX-compiled right-hand side.

This is the case no other traced backend can take: JaxBackend and
JaxAssimuloBackend are ODE-only, while CasadiBackend declares
supports_algebraic and hands the system to IDAS as a semi-explicit DAE.

    python casadi_dae.py [runtime_seconds] [points]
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

RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0
POINTS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
DAE_OPTIONS = dict(load("full", "Coupled", "Flowsheet_dae").SOLVER_OPTIONS)
GRID = np.linspace(0.0, RUNTIME, POINTS)


def run(make_backend, label):
    cv = rec.build_flowsheet(recycle=True, dae=True)   # algebraic tears
    if make_backend is not None:
        cv.integrator = make_backend()
    print(f"{label}: {cv.solver_state_collection.dim} states, "
          f"{len(cv.tears)} tears ({cv.active_tear_mode})", flush=True)
    t0 = time.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    wall = time.time() - t0
    states = np.ravel(np.asarray(cv.solver_state_collection.values
                                 if hasattr(cv.solver_state_collection,
                                            "values")
                                 else cv.result.y[-1], dtype=float))
    print(f"{label}: {wall:7.1f} s wall, linear solver "
          f"{getattr(cv.integrator, 'linear_solver', '-')}", flush=True)
    return wall, states


ida_wall, ida_states = run(None, "IDA       ")
ca_wall, ca_states = run(
    lambda: CasadiBackend(options=dict(DAE_OPTIONS), n_points=POINTS),
    "CasADi+IDAS")

n = min(ida_states.size, ca_states.size)
scale = np.maximum(np.abs(ida_states[:n]), 1e-12)
print(f"\nspeed-up over IDA: {ida_wall / ca_wall:.2f}x")
print("max relative difference in the final states: %.3e"
      % np.max(np.abs(ca_states[:n] - ida_states[:n]) / scale))
