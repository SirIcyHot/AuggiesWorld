"""The order of events, rather than a tally: when _evaluate runs traced, is
the source vessel's _last_evaluation traced at the moment the tear reads it?"""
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
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.TracedBackends import CasadiBackend

dae = load("full", "Coupled", "Flowsheet_dae")

log = []
inside = [False]


def say(text):
    if inside[0]:
        log.append(text)


def mark(value):
    return "TRACED" if xp.is_traced(value) else "plain "


original_mb = MultiPhaseVessel.material_balances


def reporting_mb(self, time, completed_state, limiter_dt=1.0):
    out = original_mb(self, time, completed_state, limiter_dt=limiter_dt)
    say("    material_balances %-34s completed_state %s"
        % (getattr(self, 'name', '?'), mark(list(completed_state.values()))))
    return out


original_live = recycles.RecycleFeed.live_values


def reporting_live(self):
    src = self.source
    point = getattr(src, '_last_evaluation', None)
    state = list(point['completed_state'].values()) if point else None
    say("  live_values on %-34s sees _last_evaluation %s"
        % (getattr(src, 'name', '?'),
           "None" if state is None else mark(state)))
    if point is not None and inside[0]:
        for key, value in point['completed_state'].items():
            say("      key %-58s %s" % (key, mark(value)))
    outlet = getattr(self.filtrate, '__self__', None)
    if inside[0]:
        import inspect
        cells = self.filtrate.__closure__ or ()
        names = self.filtrate.__code__.co_freevars
        bag = dict(zip(names, (c.cell_contents for c in cells)))
        lo = bag.get('outlet')
        say('      closure freevars: %s' % (names,))
        if lo is not None and lo.vessel._last_evaluation is not None:
            pt = lo.vessel._last_evaluation
            say("      link=%s  outlet.vessel=%s id=%d  |  source=%s id=%d  same=%s"
                % (getattr(self, 'label', '?'),
                   type(lo.vessel).__name__, id(lo.vessel),
                   type(src).__name__, id(src), lo.vessel is src))
            for key in ('OUTLET_FLOW', 'VOLUME', 'LIQUID_MASS',
                        'SOLID_MASS', 'TEMP'):
                k = getattr(rec.lc, key, None)
                if k is None:
                    say("      %-12s (name not in module)" % key)
                    continue
                v = lo.vessel._state_value_at(k, pt)
                cs = pt['completed_state']
                where = ("SOLVER" if k in lo.vessel.solver_state_collection.states
                         else ("OUTPUT" if k in lo.vessel.output_state_collection.states
                               else "fallback"))
                raw = cs.get(k, "<absent>")
                say("      %-12s via %-8s -> %s | completed_state holds %s"
                    % (key, where, mark(v),
                       "<absent>" if isinstance(raw, str) else mark(raw)))
    out = original_live(self)
    say("      -> live_values out  temp %s  recycle %s"
        % (mark(out['temp']), mark(out['recycle'])))
    return out


original_evaluate = ConcurrentVessel._evaluate


def reporting_evaluate(self, time, states):
    say("_evaluate ENTER  states %s" % mark(states))
    original_evaluate(self, time, states)
    say("_evaluate LEAVE")


MultiPhaseVessel.material_balances = reporting_mb
recycles.RecycleFeed.live_values = reporting_live
ConcurrentVessel._evaluate = reporting_evaluate

cv = rec.build_flowsheet(recycle=True, dae=True)
cv.integrator = CasadiBackend(options=dict(dae.SOLVER_OPTIONS), n_points=5)
cv.compile_structure()

inside[0] = True
cv.integrator.compile_integrator(cv, verbose=False)
inside[0] = False

for line in log:
    print(line)
