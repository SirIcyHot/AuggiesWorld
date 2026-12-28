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
    t0 = time.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    wall = time.time() - t0
    # The state collection only exists once the solve has built it, so the
    # shape of the problem is reported here rather than before the run.
    rows = {}
    for name, vessel in sorted(cv.members.items()):
        out = rec.lite.LiteOutlet(vessel)
        rows[name + " liquid"] = np.asarray(out.liquid[-1], dtype=float)
        rows[name + " solid"] = np.asarray(out.solid[-1], dtype=float)
    labels, values = [], []
    for key, vec in sorted(rows.items()):
        flat = np.ravel(vec)
        labels.extend(f"{key}[{i}]" for i in range(flat.size))
        values.append(flat)
    states = np.concatenate(values)
    print(f"{label}: {wall:7.1f} s wall, "
          f"{cv.solver_state_collection.dim} states, "
          f"{len(cv.tears)} tears ({cv.active_tear_mode}), linear solver "
          f"{getattr(cv.integrator, 'linear_solver', '-')}, "
          f"{states.size} outlet numbers", flush=True)
    return wall, states, labels


# The IDA leg costs ~6 minutes, so it is cached: pass --fresh to redo it.
CACHE = HERE / 'results' / 'casadi_dae_ida.npz'
if '--fresh' not in sys.argv and CACHE.exists():
    held = np.load(CACHE, allow_pickle=False)
    if float(held['runtime']) == RUNTIME and int(held['points']) == POINTS:
        ida_wall = float(held['wall'])
        ida_states = held['states']
        labels = [str(x) for x in held['labels']]
        print(f"IDA       : {ida_wall:7.1f} s wall (cached {CACHE.name})",
              flush=True)
    else:
        CACHE.unlink()

if 'ida_states' not in dir():
    ida_wall, ida_states, labels = run(None, "IDA       ")
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, wall=ida_wall, states=ida_states,
             labels=np.array(labels), runtime=RUNTIME, points=POINTS)

ca_wall, ca_states, _ = run(
    lambda: CasadiBackend(options=dict(DAE_OPTIONS), n_points=POINTS),
    "CasADi+IDAS")

n = min(ida_states.size, ca_states.size)
scale = np.maximum(np.abs(ida_states[:n]), 1e-12)
rel = np.abs(ca_states[:n] - ida_states[:n]) / scale
print(f"\nspeed-up over IDA: {ida_wall / ca_wall:.2f}x")
print("max relative difference in the final states: %.3e" % rel.max())

# Where the two disagree, worst first, so a real split is told apart from
# noise on a number that is nearly zero in both.
order = np.argsort(rel)[::-1]
big = [i for i in order if rel[i] > 1e-3]
print(f"{len(big)} of {n} numbers differ by more than 1e-3"
      f" ({np.count_nonzero(rel > 1e-6)} by more than 1e-6)")
for i in big[:25]:
    print("  %-34s IDA %13.6g  CasADi %13.6g  rel %9.3e"
          % (labels[i], ida_states[i], ca_states[i], rel[i]))

# A per-entry relative error is meaningless on a trace species ten orders
# below the stream it sits in: atol, not rtol, is what the solver held it
# to. So the same differences are also measured against the largest number
# in the entry's OWN group (one vessel, one phase), which is the scale the
# stream is actually read at.
groups = {}
for i, name in enumerate(labels[:n]):
    groups.setdefault(name.rsplit("[", 1)[0], []).append(i)

print("\nper-stream, against the largest number in the same vessel"
      " and phase:")
print("  %-24s %11s %11s %11s" % ("group", "scale", "max abs", "max rel"))
worst = 0.0
for key, idx in sorted(groups.items()):
    idx = np.array(idx)
    scale_g = np.abs(ida_states[idx]).max()
    gap = np.abs(ca_states[idx] - ida_states[idx]).max()
    share = gap / scale_g if scale_g > 0 else 0.0
    worst = max(worst, share)
    print("  %-24s %11.4g %11.4g %11.3e" % (key, scale_g, gap, share))
print("\nworst stream-scale difference: %.3e" % worst)
print("largest absolute difference anywhere: %.3e"
      % np.abs(ca_states[:n] - ida_states[:n]).max())
