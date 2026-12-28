"""Does each leg actually satisfy the tear equations?

ConcurrentVessel carries an algebraic tear as the residual
``states[tear_block] - computed`` (ConcurrentVessel.unit_model), so the
constraint is satisfied where that is zero. Both legs' final states are
evaluated through the SAME numpy right-hand side here, which is what makes
them comparable: if one leg's residual is zero and the other's is not, that
leg is not solving the constrained problem.

    python casadi_tear_residual.py [runtime_seconds] [points]
"""
import sys
import time as clock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet'))
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'lite' / 'Coupled'))
import Flowsheet_recycle as rec
from flowsheet_tiers import load
from PharmaPy.TracedBackends import CasadiBackend

dae = load("full", "Coupled", "Flowsheet_dae")
RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0
POINTS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GRID = np.linspace(0.0, RUNTIME, POINTS)
OPTIONS = dict(dae.SOLVER_OPTIONS)


def run(make_backend, label):
    cv = rec.build_flowsheet(recycle=True, dae=True)
    cv.integrator = make_backend()
    held = {}
    original = cv.retrieve_results

    def capture(time, solver_states):
        held['time'] = np.asarray(time, dtype=float).reshape(-1)
        held['states'] = np.asarray(solver_states, dtype=float).reshape(
            held['time'].size, -1)
        return original(time, solver_states)

    cv.retrieve_results = capture
    t0 = clock.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    print(f"{label}: {clock.time() - t0:7.1f} s wall, states "
          f"{held['states'].shape}", flush=True)
    return cv, held['time'], held['states']


ida_cv, ida_t, ida = run(
    lambda: dae.DAEBackend(options=dict(OPTIONS)), "IDA       ")
ca_cv, ca_t, ca = run(
    lambda: CasadiBackend(options=dict(OPTIONS), n_points=POINTS),
    "CasADi+IDAS")

# The tear scales are built during the solve (from an iteration at t=0), so
# a fresh vessel has none. The IDA run's own vessel is the judge: it is on
# the stock numpy path, and using ONE vessel for both answers is what makes
# the two residuals comparable.
judge = ida_cv
blocks = judge._tear_blocks

# If the two legs scaled their tears differently, their solver vectors are
# not even in the same units, so that is checked before anything else.
print("\ntear scales, IDA against CasADi:")
for label in blocks:
    same = all(
        np.allclose(ida_cv._tear_scales[label][f], ca_cv._tear_scales[label][f])
        for f, _ in ida_cv._tear_layouts[label])
    print(f"  {label:28s} {'identical' if same else 'DIFFERENT'}"
          f"  {ida_cv._tear_scales[label]}")


def residual(t, state):
    judge.unit_model(float(t), np.asarray(state, dtype=float))
    out = {}
    for label, block in blocks.items():
        res = np.asarray(judge._tear_residuals[label], dtype=float)
        scale = max(np.abs(np.asarray(state)[block]).max(), 1e-30)
        out[label] = (np.abs(res).max(), np.abs(res).max() / scale)
    return out


print("\ntear residual at each leg's own final state, through the stock"
      " right-hand side")
print("  %-10s %-28s %12s %12s" % ("leg", "tear", "max abs", "relative"))
for label_leg, t, arr in (("IDA", ida_t, ida), ("CasADi", ca_t, ca)):
    for label, (absolute, relative) in residual(t[-1], arr[-1]).items():
        print("  %-10s %-28s %12.4e %12.4e"
              % (label_leg, label, absolute, relative))

n = min(ida.shape[1], ca.shape[1])
gap = np.abs(ca[-1, :n] - ida[-1, :n])
scale = np.maximum(np.abs(ida[-1, :n]), 1e-30)
print("\nfinal solver state vectors: %d entries, max abs gap %.4e,"
      " max relative gap %.4e" % (n, gap.max(), (gap / scale).max()))

tear_idx = np.concatenate([np.arange(len(ida[-1]))[b] for b in blocks.values()])
print("of which the tear entries: max abs gap %.4e, max relative gap %.4e"
      % (gap[tear_idx].max(), (gap / scale)[tear_idx].max()))
