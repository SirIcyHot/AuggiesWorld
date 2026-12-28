"""Does the IDA / CasADi split in the SOLID phases survive a tighter
tolerance? Both legs get the same options here, including the IDA leg,
which casadi_dae.py left on the flowsheet's own defaults.

    python casadi_dae_tol.py atol rtol [runtime_seconds] [points]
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

dae = load("full", "Coupled", "Flowsheet_dae")

ATOL = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-8
RTOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6
RUNTIME = float(sys.argv[3]) if len(sys.argv) > 3 else 7200.0
POINTS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
GRID = np.linspace(0.0, RUNTIME, POINTS)
OPTIONS = dict(dae.SOLVER_OPTIONS, atol=ATOL, rtol=RTOL)


def run(make_backend, label):
    cv = rec.build_flowsheet(recycle=True, dae=True)
    cv.integrator = make_backend()
    t0 = time.time()
    cv.solve_unit(time_grid=GRID, verbose=False)
    wall = time.time() - t0
    blocks, labels = [], []
    for name, vessel in sorted(cv.members.items()):
        out = rec.lite.LiteOutlet(vessel)
        for phase in ("liquid", "solid"):
            arr = np.atleast_2d(getattr(out, phase))[-1]
            blocks.append(arr)
            labels.extend(f"{name} {phase}[{i}]" for i in range(arr.size))
    print(f"{label}: {wall:7.1f} s wall", flush=True)
    return wall, np.concatenate(blocks), labels


print(f"atol {ATOL:g}, rtol {RTOL:g}, {RUNTIME:g} s on {POINTS} points",
      flush=True)
ida_wall, ida, labels = run(
    lambda: dae.DAEBackend(options=dict(OPTIONS)), "IDA       ")
ca_wall, ca, _ = run(
    lambda: CasadiBackend(options=dict(OPTIONS), n_points=POINTS),
    "CasADi+IDAS")

# Kept so one tolerance can be held against another afterwards for free:
# IDA at two tolerances is the control that says whether the solids were
# converged at all.
OUT = HERE / 'results' / f'dae_tol_{ATOL:g}_{RTOL:g}_{int(RUNTIME)}.npz'
OUT.parent.mkdir(exist_ok=True)
np.savez(OUT, ida=ida, ca=ca, labels=np.array(labels),
         ida_wall=ida_wall, ca_wall=ca_wall)

groups = {}
for i, name in enumerate(labels):
    groups.setdefault(name.rsplit("[", 1)[0], []).append(i)

print(f"\nspeed-up over IDA: {ida_wall / ca_wall:.2f}x")
print("  %-24s %11s %11s %11s" % ("group", "scale", "max abs", "max rel"))
worst_liq = worst_sol = 0.0
for key, idx in sorted(groups.items()):
    idx = np.array(idx)
    scale = np.abs(ida[idx]).max()
    gap = np.abs(ca[idx] - ida[idx]).max()
    share = gap / scale if scale > 0 else 0.0
    if key.endswith("solid"):
        worst_sol = max(worst_sol, share)
    else:
        worst_liq = max(worst_liq, share)
    print("  %-24s %11.4g %11.4g %11.3e" % (key, scale, gap, share))
print("\nworst stream-scale gap: liquid %.3e, solid %.3e"
      % (worst_liq, worst_sol))
