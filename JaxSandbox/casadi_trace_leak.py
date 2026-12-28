"""Where the tear's dependence on the vessels is lost during a trace.

d(alg)/dx is 125 nonzero entries on the stock path and exactly zero on the
traced one, so the recycle's `computed` value becomes a constant somewhere
inside RecycleFeed.live_values. This reports, for each piece of it, whether
the value is still a tracer.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet'))
sys.path.insert(0, str(HERE / 'Project work' / 'Flowsheet' / 'lite' / 'Coupled'))
import Flowsheet_recycle as rec
import recycles
from flowsheet_tiers import load
from PharmaPy import xp
from PharmaPy.TracedBackends import CasadiBackend

dae = load("full", "Coupled", "Flowsheet_dae")

seen = {}
# Flowsheet_recycle loads its modules through flowsheet_tiers.load, so the
# class objects are NOT the ones a plain `import Flowsheet` would give; the
# patch has to go on the module it actually holds.
lc = rec.lc                                        # lite/Coupled/Flowsheet.py

original_live = recycles.RecycleFeed.live_values
original_at = lc.LiveOutlet.at
original_share = recycles.recycle_share


def note(stage, **values):
    """Count traced against plain calls. Keeping only the last call is
    misleading: of_time's host evaluations and the probe call run on plain
    numbers, and can come after the trace."""
    row = seen.setdefault(stage, {})
    for key, value in values.items():
        tally = row.setdefault(key, [0, 0])
        tally[0 if xp.is_traced(value) else 1] += 1


def reporting_live(self):
    # The original is called once and only once: calling filtrate() here as
    # well breaks priming, where the source has not been evaluated yet.
    out = original_live(self)
    note("RecycleFeed.live_values out",
         temp=out["temp"], recycle=out["recycle"])
    return out


def reporting_at(self, time):
    got = original_at(self, time)
    note("LiveOutlet.at out",
         temp=got[0], liquid=got[1], solid=got[2])
    return got


def reporting_share(filtrate_j, target_j, fraction=1.0):
    got = original_share(filtrate_j, target_j, fraction)
    note("recycle_share", filtrate_in=filtrate_j, share_out=got)
    return got


recycles.RecycleFeed.live_values = reporting_live
lc.LiveOutlet.at = reporting_at
recycles.recycle_share = reporting_share

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = CasadiBackend(options=dict(dae.SOLVER_OPTIONS), n_points=5)
cv.compile_structure()
cv.integrator.compile_integrator(cv, verbose=False)

print("during the trace, is each value still a tracer?")
for stage, values in seen.items():
    print(f"  {stage}")
    for key, (traced, plain) in values.items():
        print("    %-12s %4d traced, %4d plain   %s"
              % (key, traced, plain,
                 "" if traced else "<- NEVER a tracer"))
if not seen:
    print("  nothing was recorded")
