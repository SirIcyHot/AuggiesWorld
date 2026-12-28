"""Does the FULL tier's tear keep its dependence on the vessels under trace?

The same check that caught the decoupled recycle on the lite tier: inside a
traced evaluation, are the values _pack_tear receives tracers?
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FS = HERE / 'Project work' / 'Flowsheet'
sys.path.insert(0, str(FS))
sys.path.insert(0, str(FS / 'full' / 'Coupled'))

import recycles                                        # noqa: E402
from flowsheet_tiers import load                       # noqa: E402
from PharmaPy import xp                                # noqa: E402
from PharmaPy.ConcurrentVessel import ConcurrentVessel  # noqa: E402
from PharmaPy.TracedBackends import CasadiBackend      # noqa: E402

base = load('full', 'Coupled', 'Flowsheet_dae')
rec = load('full', 'Coupled', 'Flowsheet_recycle')

tally = {}
inside = [False]
original_pack = ConcurrentVessel._pack_tear


def reporting_pack(self, link, values):
    if inside[0]:
        row = tally.setdefault(link.label, {})
        for key, value in values.items():
            counts = row.setdefault(key, [0, 0])
            counts[0 if xp.is_traced(value) else 1] += 1
    return original_pack(self, link, values)


ConcurrentVessel._pack_tear = reporting_pack

cv = rec.build_flowsheet(base, 'algebraic')
cv.integrator = CasadiBackend(
    options={k: v for k, v in base.SOLVER_OPTIONS.items() if k != 'maxkrylov'})
cv.compile_structure()

inside[0] = True
cv.integrator.compile_integrator(cv, verbose=False)
inside[0] = False

print("values _pack_tear receives: traced vs plain")
bad = False
for label, values in tally.items():
    print("  " + label)
    for key, (traced, plain) in sorted(values.items()):
        flag = ""
        if traced == 0:
            flag = "   <- NEVER traced: the tear is DECOUPLED"
            bad = True
        print("    %-12s %3d traced %3d plain%s" % (key, traced, plain, flag))
print()
print("DECOUPLED" if bad or not tally else "COUPLED: the tear follows the states")
