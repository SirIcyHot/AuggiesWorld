"""The method-of-moments flowsheet (``Flowsheet_mom.py``) on PharmaPy's DAE
solver.

``Flowsheet_dae.py`` with every population balance swapped for moments by
``Flowsheet_mom.apply_moments``: the same vessels, links, kinetics and
report, integrated by ``Flowsheet_dae.DAEBackend`` (Sundials IDA through
AssimuloDAEBackend, residual form, with its recoverable-error guard and
``LINEAR_SOLVER``). See ``Flowsheet_mom.py`` for the moments and the
self-similar dissolution closure, and ``Flowsheet_dae.py`` for the solver.

State events are off here (``EVENTS = False``). Each population balance
registers a supersaturation-sign event so the integrator stops at the
corner between growth and dissolution. With moments, IDA crosses one (F, at
t = 416 s) and then the supersaturation sits at ~0, so IDA's root-finding
keeps locating a near-root and holds the step at milliseconds: 600 s of
plant took over 15 min and never finished, against 52 s with the events off.
CVode (Flowsheet_mom.py) handles the same event without trouble and keeps
it. The kinetics are continuous through zero supersaturation (growth
~ S**g, dissolution ~ S), so the event only marks a kink in the right-hand
side; dropping it costs IDA a few shorter steps there, not accuracy.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_mom_dae.py --no-show
    python Flowsheet_mom_dae.py --runtime 600   # a short run

Results go to ``results_mom_dae/``.
"""

from __future__ import annotations

import Flowsheet_dae as base
from Flowsheet_mom import apply_moments, main

EVENTS = False  # see the module docstring

apply_moments(base, base.HERE / "results_mom_dae",
              lambda: base.DAEBackend(options=dict(base.SOLVER_OPTIONS)))

_build_with_events = base.build_flowsheet


def build_flowsheet():
    cv = _build_with_events()
    if not EVENTS:
        cv.__class__ = type(type(cv).__name__, (type(cv),),
                            {"compiled_events": property(lambda self: [])})
    return cv


base.build_flowsheet = build_flowsheet

if __name__ == "__main__":
    flowsheet = main(base, "Flowsheet_mom_dae (IDA)")
    print(f"IDA residuals rejected and retried: {base.DAEBackend.rejected}")
