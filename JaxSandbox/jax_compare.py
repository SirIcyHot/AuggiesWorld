"""Same 10 min of the sandbox full base flowsheet on CVode and JAX+CVode."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'full' / 'Coupled'))
import Flowsheet as base
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.TracedBackends import JaxAssimuloBackend

GRID = np.linspace(0.0, 600.0, 5)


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
    print(f"{label}: {wall:.1f} s wall, linear solver "
          f"{cv.integrator.linear_solver}, {states.size} stream numbers",
          flush=True)
    return wall, states


opts = dict(base.SOLVER_OPTIONS)
plain_wall, plain = run(lambda: AssimuloBackend(options=dict(opts)), "CVode   ")
jax_wall, jaxed = run(lambda: JaxAssimuloBackend(options=dict(opts)), "JAX+CVode")
scale = np.maximum(np.abs(plain), 1e-12)
print("max relative difference in the final states: %.3e"
      % np.max(np.abs(jaxed - plain) / scale))
print("speed-up: %.2fx" % (plain_wall / jax_wall))
