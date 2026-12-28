"""Pin the exact point where the tear's `computed` stops being a tracer.

The chain is
    _evaluate -> RecycleFeed.live_values -> filtrate() -> LiveOutlet.at
                                                       -> cake_split
                                         -> recycle_share
Each hop reports whether its values are tracers, and only calls made INSIDE
the trace are counted (a flag set around compile_integrator).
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
from PharmaPy.ConcurrentVessel import ConcurrentVessel
from PharmaPy.TracedBackends import CasadiBackend

dae = load("full", "Coupled", "Flowsheet_dae")
lc = rec.lc
lite = rec.lite

tally = {}
inside = [False]
in_filtrate = [False]


def note(stage, **values):
    if not inside[0]:
        return
    row = tally.setdefault(stage, {})
    for key, value in values.items():
        counts = row.setdefault(key, [0, 0])
        counts[0 if xp.is_traced(value) else 1] += 1


# --- LiveOutlet.at, with the internal state values it reads
original_at = lc.LiveOutlet.at
original_value_at = None


def reporting_at(self, time):
    got = original_at(self, time)
    if in_filtrate[0]:
        point = self.vessel._last_evaluation
        completed = point['completed_state'] if point else {}
        note("  from filtrate: completed_state",
             **{str(k): v for k, v in list(completed.items())})
        note("  from filtrate: at() out",
             temp=got[0], liquid=got[1], solid=got[2])
    tag = getattr(self.vessel, 'name', None) or getattr(self.vessel, 'id_unit', None) or type(self.vessel).__name__
    note("LiveOutlet.at [%s]" % tag,
         temp=got[0], liquid=got[1], solid=got[2])
    note("LiveOutlet.at [%s]" % tag,
         _last_eval_is_none=(self.vessel._last_evaluation is None))
    return got


# --- cake_split
original_cake = lite.cake_split


def reporting_cake(separator, liquid, solid):
    note("cake_split in", liquid=liquid, solid=solid)
    cl, cs = original_cake(separator, liquid, solid)
    note("cake_split out", cake_liquid=cl, cake_solid=cs)
    return cl, cs


# --- recycle_share
original_share = recycles.recycle_share


def reporting_share(filtrate_j, target_j, fraction=1.0):
    note("recycle_share in", filtrate=filtrate_j)
    got = original_share(filtrate_j, target_j, fraction)
    note("recycle_share out", share=got)
    return got


# --- RecycleFeed.live_values, and the filtrate() it calls
original_live = recycles.RecycleFeed.live_values


def reporting_live(self):
    probe = self.filtrate
    label = getattr(getattr(self, 'source', None), 'name', None) or getattr(getattr(self, 'source', None), 'id_unit', '?')

    def watched():
        in_filtrate[0] = True
        try:
            got = probe()
        finally:
            in_filtrate[0] = False
        note("filtrate() out [%s]" % label,
             temp=got[0], **{("field%d" % i): v
                             for i, v in enumerate(got[1:])})
        return got

    self.filtrate = watched
    try:
        out = original_live(self)
    finally:
        self.filtrate = probe
    note("RecycleFeed.live_values out [%s]" % label,
         temp=out["temp"], recycle=out["recycle"])
    return out


lc.LiveOutlet.at = reporting_at
lite.cake_split = reporting_cake
recycles.recycle_share = reporting_share
recycles.RecycleFeed.live_values = reporting_live

# cake_split is also referenced inside Flowsheet_recycle's closures through
# `lite.cake_split`, which the patch above covers, and inside
# lite/Sequential by its module global, which it also covers.

original_pack = ConcurrentVessel._pack_tear


def reporting_pack(self, link, values):
    note("_pack_tear in [%s]" % link.label,
         **{k: v for k, v in values.items()})
    return original_pack(self, link, values)


ConcurrentVessel._pack_tear = reporting_pack

original_evaluate = ConcurrentVessel._evaluate


def reporting_evaluate(self, time, states):
    original_evaluate(self, time, states)
    for link in getattr(self, 'tears', ()) or ():
        residual = self._tear_residuals.get(link.label)
        if residual is not None:
            note("tear residual", **{link.label: residual})


ConcurrentVessel._evaluate = reporting_evaluate

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = CasadiBackend(options=dict(dae.SOLVER_OPTIONS), n_points=5)
cv.compile_structure()

inside[0] = True
cv.integrator.compile_integrator(cv, verbose=False)
inside[0] = False

print("calls made during the trace: traced vs plain")
for stage in tally:
    print("  " + stage)
    for key, (traced, plain) in sorted(tally[stage].items()):
        flag = "   <- NEVER traced" if traced == 0 else ""
        print("    %-26s %3d traced %3d plain%s" % (key, traced, plain, flag))
if not tally:
    print("  nothing recorded")
