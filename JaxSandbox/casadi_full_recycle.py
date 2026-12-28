"""The FULL recycle flowsheet on CasADi, with algebraic tears.

The 646-minute reference run used iterated tears on CVode with a Krylov
solver. A trace cannot follow iteration (how many sweeps it takes depends on
the values), so CasADi needs tear_mode='algebraic', which ConcurrentVessel
solves densely as a semi-explicit DAE.

    python casadi_full_recycle.py --trace-only      # just build the trace
    python casadi_full_recycle.py                   # the whole 16 h solve
    python casadi_full_recycle.py --runtime 3600 --points 5
"""
import argparse
import sys
import time as clock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FS = HERE / 'Project work' / 'Flowsheet'
sys.path.insert(0, str(FS))
sys.path.insert(0, str(FS / 'full' / 'Coupled'))

from flowsheet_tiers import load                       # noqa: E402
from PharmaPy.TracedBackends import CasadiBackend      # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--trace-only', action='store_true')
parser.add_argument('--runtime', type=float, default=None)
parser.add_argument('--points', type=int, default=None)
parser.add_argument('--linear-solver', default=None,
                    help="CasADi plugin: csparse (the backend's "
                         "default), lapacklu, qr, ldl")
args = parser.parse_args()

base = load('full', 'Coupled', 'Flowsheet_dae')
rec = load('full', 'Coupled', 'Flowsheet_recycle')

runtime = args.runtime if args.runtime is not None else base.RUNTIME
points = args.points if args.points is not None else base.REPORT_POINTS

# CasadiBackend translates atol/rtol/maxh/maxsteps/inith/maxord from
# Assimulo's names but not maxkrylov, which CasADi spells max_krylov; the
# DAE base carries no maxkrylov, and algebraic tears force a dense solver
# anyway, so the option is simply dropped if present.
options = {k: v for k, v in base.SOLVER_OPTIONS.items()
           if k != 'maxkrylov'}
if args.linear_solver:
    # csparse's LU failed IDA_LSETUP_FAIL at t = 3e-4 on the 1148-state
    # system; a dense LU gets through it.
    options['linear_solver'] = args.linear_solver

print(f"full/Coupled recycle flowsheet on CasADi+IDAS, algebraic tears")
print(f"  {runtime/3600:.3g} h simulated, {points} saved points, "
      f"options {options}")

cv = rec.build_flowsheet(base, 'algebraic')
cv.integrator = CasadiBackend(options=options)
cv.compile_structure()

t0 = clock.time()
states_init = cv.integrator.compile_integrator(cv, verbose=False)
trace_wall = clock.time() - t0

mask = np.asarray(cv.solver_state_collection.algebraic_mask, dtype=bool)
print(f"  TRACE OK in {trace_wall:.1f} s: {mask.size} states "
      f"({(~mask).sum()} differential + {mask.sum()} algebraic), "
      f"{len(cv.tears)} tears ({cv.active_tear_mode})")
sys.stdout.flush()

if args.trace_only:
    raise SystemExit(0)

start = clock.time()
cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
wall = clock.time() - start
print(f"\nSOLVE FINISHED in {wall:.1f} s ({wall/60:.1f} min)")
sys.stdout.flush()

out_dir = HERE / 'results' / 'full_recycle_casadi'
out_dir.mkdir(parents=True, exist_ok=True)
table, coupling, split, holdup = rec.print_report(base, cv, wall, True)
path = rec.save_streams(table, list(base.species_names()), wall, out_dir,
                        split, holdup)
print(f"\nStreams saved to {path}")
print(f"TOTAL trace {trace_wall:.1f} s + solve {wall:.1f} s "
      f"= {(trace_wall + wall)/60:.1f} min")
