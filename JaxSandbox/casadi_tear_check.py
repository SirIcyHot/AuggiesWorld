"""Where and how badly CasADi's IDAS leaves the tear constraints unmet.

The residual probe said IDA satisfies them to ~1e-11 and CasADi to ~3e-01.
Three things are checked here before that is believed:
  - the tear blocks themselves, side by side, in scaled units;
  - the residual at EVERY output time, not just the last, which separates
    "never enforced" from "drifted";
  - both answers judged by BOTH vessels, so the verdict does not rest on
    one stateful judge.

    python casadi_tear_check.py [runtime_seconds] [points]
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
CACHE = HERE / 'results' / f'tear_check_{int(RUNTIME)}_{POINTS}.npz'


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
    print(f"{label}: {clock.time() - t0:7.1f} s wall", flush=True)
    return cv, held['time'], held['states']


ida_cv, ida_t, ida = run(
    lambda: dae.DAEBackend(options=dict(OPTIONS)), "IDA       ")
ca_cv, ca_t, ca = run(
    lambda: CasadiBackend(options=dict(OPTIONS), n_points=POINTS),
    "CasADi+IDAS")
CACHE.parent.mkdir(exist_ok=True)
np.savez(CACHE, ida_t=ida_t, ida=ida, ca_t=ca_t, ca=ca)

blocks = ida_cv._tear_blocks


def residual(cv, t, state):
    cv.unit_model(float(t), np.asarray(state, dtype=float))
    return {label: np.abs(np.asarray(cv._tear_residuals[label],
                                     dtype=float)).max()
            for label in blocks}


print("\nresidual at every output time (judge: the IDA run's vessel)")
print("  %-8s %-28s %s" % ("t [s]", "tear", "max abs residual"))
for k, t in enumerate(ida_t):
    for label in blocks:
        print("  %-8.0f %-28s IDA %10.3e   CasADi %10.3e"
              % (t, label, residual(ida_cv, t, ida[k])[label],
                 residual(ida_cv, t, ca[k])[label]))

print("\nthe same final states judged by the CasADi run's vessel, as a"
      " cross-check on the judge")
for label in blocks:
    print("  %-28s IDA %10.3e   CasADi %10.3e"
          % (label, residual(ca_cv, ida_t[-1], ida[-1])[label],
             residual(ca_cv, ca_t[-1], ca[-1])[label]))

print("\ntear blocks at the final time, scaled units")
for label, block in blocks.items():
    idx = np.arange(ida.shape[1])[block]
    print(f"  {label}")
    print("    IDA    " + np.array2string(ida[-1][idx], precision=5,
                                          max_line_width=200))
    print("    CasADi " + np.array2string(ca[-1][idx], precision=5,
                                          max_line_width=200))
