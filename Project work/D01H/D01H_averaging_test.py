"""The averaging controller at cyclic steady state, not in its fill transient.

The 1800 s run gave D01H 3.55x -> 1.12x, but its mean fell 15.8 % and the
level was still ramping (0.9527 -> 1.0526 L), so part of that flattening
could be "still filling" rather than damping. pulse_stats measures the last
600 s cycle, so running six cycles and reading the last one separates them:
at steady state the mean MUST come back to the base rate or mass is not
conserved.
"""
import sys, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/AuggiesWorld/Project work/Flowsheet")
sys.path.insert(0, "/home/user/AuggiesWorld/Project work/D01H")
import numpy as np
from flowsheet_tiers import load
from PharmaPy.TracedBackends import CasadiBackend
import D01H_control as ctrl

NUT = load("full", "Coupled", "Flowsheet_nutsche")
base = NUT.BASE
T_F, TAU, RUNTIME = 600.0, 1200.0, 3600.0

cv = NUT.build_flowsheet(base)
d01h = cv.members["D01H"]
ctrl.average_outlet(d01h, averaging_time=T_F, tau=TAU)
o = dict(base.SOLVER_OPTIONS); o["max_krylov"] = o.pop("maxkrylov", 25)
o["maxh"] = min(cv.members[n].max_step
                for n in ("N01HA", "N01HB", "N01RA", "N01RB"))
o["max_num_steps"] = 200000
cv.integrator = CasadiBackend(options=o)

t0 = time.time()
cv.solve_unit(time_grid=np.arange(0.0, RUNTIME + 1e-9, 15.0), verbose=False)
print(f"solved {RUNTIME:.0f} s in {time.time()-t0:.0f} s", flush=True)

t = np.ravel(np.asarray(d01h.result.time, dtype=float))
v = np.ravel(np.asarray(d01h.result.vessel_vol, dtype=float))
q = np.ravel(np.asarray(d01h.result.outlet_vol_flow, dtype=float))
print("\nper cycle, to separate the ramp from the swing:")
print(f"{'cycle':>6s} {'level end L':>12s} {'swing %':>9s} "
      f"{'outlet mean':>12s} {'min':>8s} {'max':>8s}")
for k in range(int(RUNTIME // 600.0)):
    m = (t >= k * 600.0) & (t <= (k + 1) * 600.0)
    vv, qq = v[m], q[m] * 1e6
    print(f"{k+1:6d} {vv[-1]*1e3:12.4f} "
          f"{(vv.max()-vv.min())/vv.mean()*100:9.2f} "
          f"{qq.mean():12.4f} {qq.min():8.4f} {qq.max():8.4f}")

BASELINE = {"D01H": (3.55, 0.6523), "CR02R": (1.42, 3.8681),
            "D01R": (1.20, 7.5255), "D03R": (1.09, 1.5328)}
stats = NUT.pulse_stats(cv)
print(f"\nlast cycle ({RUNTIME-600:.0f}-{RUNTIME:.0f} s) vs baseline:")
print(f"{'unit':8s} {'peak/mean':>10s} {'base':>7s} {'change':>9s}"
      f" {'mean g/s':>10s} {'base':>9s} {'vs base':>9s}")
for unit, (r0, m0) in BASELINE.items():
    s = stats.get(unit)
    if s is None:
        continue
    r, m = s["peak_over_mean"], s["mean"] * 1e3
    print(f"{unit:8s} {r:10.2f} {r0:7.2f} {(r-r0)/r0*100:+8.1f} %"
          f" {m:10.4f} {m0:9.4f} {(m-m0)/m0*100:+8.1f} %")
