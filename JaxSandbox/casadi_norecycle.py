"""The control for the solid-phase split: the SAME lite vessels with no
recycle, so there are no tears and no algebraic states. If CasADi and the
stock backend agree on the solids here, the split belongs to the
algebraic-tear path; if they disagree here too, it is in the traced
right-hand side itself.

    python casadi_norecycle.py [runtime_seconds] [points]
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet'))
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'lite' / 'Coupled'))
import Flowsheet_recycle as rec
from PharmaPy.TracedBackends import CasadiBackend

RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0
POINTS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GRID = np.linspace(0.0, RUNTIME, POINTS)


def run(make_backend, label):
    cv = rec.build_flowsheet(recycle=False, dae=False)   # no tears at all
    if make_backend is not None:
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
    print(f"{label}: {wall:7.1f} s wall, {len(cv.tears)} tears, "
          f"algebraic balance {cv.has_algebraic_balance}", flush=True)
    return wall, np.concatenate(blocks), labels


base_wall, base, labels = run(None, "stock     ")
ca_wall, ca, _ = run(lambda: CasadiBackend(n_points=POINTS), "CasADi    ")

groups = {}
for i, name in enumerate(labels):
    groups.setdefault(name.rsplit("[", 1)[0], []).append(i)

print(f"\nspeed-up: {base_wall / ca_wall:.2f}x")
print("  %-24s %11s %11s %11s" % ("group", "scale", "max abs", "max rel"))
worst_liq = worst_sol = 0.0
for key, idx in sorted(groups.items()):
    idx = np.array(idx)
    scale = np.abs(base[idx]).max()
    gap = np.abs(ca[idx] - base[idx]).max()
    share = gap / scale if scale > 0 else 0.0
    if key.endswith("solid"):
        worst_sol = max(worst_sol, share)
    else:
        worst_liq = max(worst_liq, share)
    print("  %-24s %11.4g %11.4g %11.3e" % (key, scale, gap, share))
print("\nworst stream-scale gap: liquid %.3e, solid %.3e"
      % (worst_liq, worst_sol))
