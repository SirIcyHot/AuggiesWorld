"""Same 10 min of the sandbox full base flowsheet on three backends:
CVode (finite-difference Jacobian), CVode on the JAX-compiled right-hand
side (exact Jacobian-vector products), and CasADi's CVODES on the same
compiled right-hand side through a casadi.Callback."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'full' / 'Coupled'))
import Flowsheet as base
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.TracedBackends import JaxAssimuloBackend, CasadiBackend

RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
POINTS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GRID = np.linspace(0.0, RUNTIME, POINTS)


def run(make_backend, label):
    cv = base.build_flowsheet()
    cv.integrator = make_backend()
    t0 = time.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    wall = time.time() - t0
    table = base.stream_table(cv)
    rows = {}
    for name, entry in table.items():
        rows[name + " liquid"] = np.asarray(entry.liquid, dtype=float)
        rows[name + " solid"] = np.asarray(
            [v for _, v in sorted(entry.solids.items())], dtype=float)
    states = np.concatenate([np.ravel(v) for _, v in sorted(rows.items())])
    print(f"{label}: {wall:7.1f} s wall, linear solver "
          f"{getattr(cv.integrator, 'linear_solver', '-')}, "
          f"{states.size} stream numbers", flush=True)
    return wall, states


opts = dict(base.SOLVER_OPTIONS)
results = {}
results["CVode     "] = run(
    lambda: AssimuloBackend(options=dict(opts)), "CVode     ")
results["JAX+CVode "] = run(
    lambda: JaxAssimuloBackend(options=dict(opts)), "JAX+CVode ")
# CasadiBackend aliases atol/rtol/maxh/maxsteps but not maxkrylov, so
# translate that one here (CasADi spells it max_krylov).
ca_opts = {("max_krylov" if k == "maxkrylov" else k): v
           for k, v in opts.items()}
results["CasADi    "] = run(
    lambda: CasadiBackend(options=dict(ca_opts), n_points=POINTS),
    "CasADi    ")

base_wall, base_states = results["CVode     "]
scale = np.maximum(np.abs(base_states), 1e-12)
print()
for label, (wall, states) in results.items():
    rel = np.max(np.abs(states - base_states) / scale)
    print(f"{label}: {base_wall / wall:5.2f}x CVode, "
          f"max relative difference from CVode {rel:.3e}")
