"""Does the traced model's `alg` block depend on the algebraic states?

CasADi leaves the tear states exactly at their guess, which is what IDAS
does when the algebraic equations are satisfied for ANY z. So the residual
block is evaluated here at the initial state and again with the tear states
perturbed, on both the stock numpy path and the traced one.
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
# compile_integrator hands back the initial state vector it built.
state = np.asarray(cv.integrator.compile_integrator(cv, verbose=False),
                   dtype=float)

mask = np.asarray(cv.solver_state_collection.algebraic_mask, dtype=bool)

print(f"{mask.sum()} algebraic of {mask.size} states")

model = cv.integrator.model
t = 1800.0


def alg_of(fn, z):
    s = state.copy()
    s[mask] = z
    return np.asarray(fn(t, s), dtype=float)[mask]


z0 = state[mask].copy()
z1 = z0.copy()
z1[z1 == 0.0] = 0.01           # wake the entries sitting at zero
z1 = z1 * 1.5 + 0.01           # and move every one of them

for label, fn in (("stock numpy  (cv.unit_model)", cv.unit_model),
                  ("traced model (model.rhs)   ", model.rhs)):
    a0, a1 = alg_of(fn, z0), alg_of(fn, z1)
    print(f"\n{label}")
    print("  alg at the guess      max |.| %.4e" % np.abs(a0).max())
    print("  alg at perturbed z    max |.| %.4e" % np.abs(a1).max())
    print("  change in alg         max |.| %.4e" % np.abs(a1 - a0).max())
    print("  does alg move with z? %s"
          % ("YES" if np.abs(a1 - a0).max() > 1e-12 else "NO - any z solves it"))
