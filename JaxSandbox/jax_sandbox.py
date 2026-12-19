"""Trace the sandbox copy of the full base flowsheet with JaxAssimuloBackend."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'full' / 'Coupled'))
import Flowsheet as base
from PharmaPy.TracedBackends import JaxAssimuloBackend

cv = base.build_flowsheet()
cv.integrator = JaxAssimuloBackend(options={"maxh": 120.0, "rtol": 1e-6,
                                            "atol": 1e-8})
t0 = time.time()
cv.solve_unit(time_grid=np.linspace(0.0, 600.0, 5), verbose=False)
print("FULL base, JAX+CVode, 10 min simulated: %.1f s" % (time.time() - t0))
print("linear solver:", cv.integrator.linear_solver)
