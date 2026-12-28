"""What CasADi's IDAS actually returns for the algebraic states.

The tear states come back bit-for-bit equal to the initial guess at every
output time, so this dumps the raw ``zf`` and the integrator's own
statistics. CasADi only is run; the IDA leg is already known.

    python casadi_zf_probe.py [runtime_seconds] [points]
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
import PharmaPy.TracedBackends as tb

dae = load("full", "Coupled", "Flowsheet_dae")
RUNTIME = float(sys.argv[1]) if len(sys.argv) > 1 else 7200.0
POINTS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GRID = np.linspace(0.0, RUNTIME, POINTS)

import casadi as ca

real_integrator = ca.integrator
seen = {}


def spy(name, plugin, dae_dict, *args, **kwargs):
    """Wrap casadi.integrator so the call and its result can be inspected."""
    print(f"  ca.integrator({name!r}, {plugin!r}) positional {args!r}",
          flush=True)
    print("    dae keys: %s" % sorted(dae_dict), flush=True)
    for key in ("x", "z", "ode", "alg"):
        if key in dae_dict:
            print(f"    {key}: shape {dae_dict[key].shape}", flush=True)
    built = real_integrator(name, plugin, dae_dict, *args, **kwargs)
    seen['f'] = built

    def wrapped(*call_args, **call_kwargs):
        out = built(*call_args, **call_kwargs)
        for key in ("z0",):
            if key in call_kwargs:
                print(f"    called with {key} shape "
                      f"{np.asarray(call_kwargs[key]).shape}", flush=True)
        for key in sorted(out):
            try:
                print(f"    out {key}: shape {out[key].shape}", flush=True)
            except Exception:
                pass
        seen['out'] = out
        return out

    return wrapped


ca.integrator = spy
tb.ca = getattr(tb, 'ca', None)

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = tb.CasadiBackend(options=dict(dae.SOLVER_OPTIONS),
                                 n_points=POINTS)
print("building and solving:", flush=True)
t0 = clock.time()
cv.solve_unit(time_grid=GRID, verbose=False)
print(f"  {clock.time() - t0:.1f} s wall", flush=True)

print("\nintegrator statistics:")
for key, value in sorted(cv.integrator.statistics.items()):
    print(f"  {key}: {value}")

out = seen.get('out')
if out is not None and 'zf' in out:
    zf = np.asarray(out['zf'].full())
    print(f"\nraw zf: shape {zf.shape}")
    print("  column-to-column change: %.4e"
          % (np.abs(zf - zf[:, :1]).max() if zf.shape[1] else 0.0))
    print("  first column " + np.array2string(zf[:, 0], precision=5,
                                              max_line_width=200))
    if zf.shape[1] > 1:
        print("  last column  " + np.array2string(zf[:, -1], precision=5,
                                                  max_line_width=200))
