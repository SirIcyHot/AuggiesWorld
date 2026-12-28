"""Whole trajectories from both legs of the algebraic-tear recycle, so a
disagreement in the final states can be told apart from a shifted grid.

    python casadi_dae_grid.py [runtime_seconds] [points]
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
CACHE = HERE / 'results' / f'dae_grid_{int(RUNTIME)}_{POINTS}.npz'


def run(make_backend, label):
    cv = rec.build_flowsheet(recycle=True, dae=True)
    if make_backend is not None:
        cv.integrator = make_backend()
    t0 = time.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    wall = time.time() - t0
    stamps, blocks, labels = None, [], []
    for name, vessel in sorted(cv.members.items()):
        out = rec.lite.LiteOutlet(vessel)
        if stamps is None:
            stamps = out.time
        for phase in ("liquid", "solid"):
            arr = np.atleast_2d(getattr(out, phase))
            blocks.append(arr)
            labels.extend(f"{name} {phase}[{i}]" for i in range(arr.shape[1]))
    traj = np.concatenate(blocks, axis=1)   # time x numbers
    print(f"{label}: {wall:7.1f} s wall, grid {np.array2string(stamps, precision=1)}"
          f", trajectory {traj.shape}", flush=True)
    return wall, stamps, traj, labels


if '--fresh' not in sys.argv and CACHE.exists():
    held = np.load(CACHE, allow_pickle=False)
    ida_t, ida = held['ida_t'], held['ida']
    ca_t, ca = held['ca_t'], held['ca']
    labels = [str(x) for x in held['labels']]
    print(f"both legs from the cache {CACHE.name}: IDA grid "
          f"{np.array2string(ida_t, precision=1)}, CasADi grid "
          f"{np.array2string(ca_t, precision=1)}", flush=True)
else:
    _, ida_t, ida, labels = run(None, "IDA       ")
    _, ca_t, ca, _ = run(
        lambda: CasadiBackend(options=dict(DAE_OPTIONS), n_points=POINTS),
        "CasADi+IDAS")
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, ida_t=ida_t, ida=ida, ca_t=ca_t, ca=ca,
             labels=np.array(labels))

# Is CasADi's endpoint simply IDA at an earlier time? Compare its last row
# against EVERY row IDA reported, on the stream scale that matters: the
# largest number in the same vessel and phase.
groups = {}
for i, name in enumerate(labels):
    groups.setdefault(name.rsplit("[", 1)[0], []).append(i)


def stream_scale_gap(a, b):
    worst = 0.0
    for idx in groups.values():
        idx = np.array(idx)
        scale = np.abs(b[idx]).max()
        if scale > 0:
            worst = max(worst, np.abs(a[idx] - b[idx]).max() / scale)
    return worst


print("\nCasADi's final row against each IDA row:")
for k, t in enumerate(ida_t):
    print("  IDA t = %8.1f s   worst stream-scale gap %9.3e"
          % (t, stream_scale_gap(ca[-1], ida[k])))

print("\nrow for row on the shared grid:")
for k in range(min(len(ida_t), len(ca_t))):
    print("  t = %8.1f / %8.1f   worst stream-scale gap %9.3e"
          % (ida_t[k], ca_t[k], stream_scale_gap(ca[k], ida[k])))
