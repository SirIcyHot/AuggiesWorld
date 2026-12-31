"""Phase 1 of ``NUTSCHE_STARTUP_PLAN.md``: a holdup drum after D01H.

The nutsche flowsheet unchanged, with one vessel inserted between D01H and
CR02R, and that vessel's level loop OFF. The drum's outlet is a fixed
number, so D01H's discharge pulse cannot reach CR02R through the
feedforward path that defeated every value of ``tau``:
``DefaultContinuousVesselVolume`` requests ``inlet + K (V - V_target)``,
which passes the instantaneous inlet straight through by construction.

Phase 1 is the drum ONLY. The fill-then-open gate is phase 2 and the
downstream hold-off is phase 3, so here the outlet runs from t = 0 and the
drum starts already at its 5 L target. What phase 1 is for is proving the
vessel solves, closes mass, reports its level, and actually flattens the
pulse into CR02R.

Numbers, all measured rather than assumed
-----------------------------------------
``OUTLET_VOL_FLOW`` is the base flowsheet's own D01H outlet, 0.9196 g/s =
0.86486 mL/s = 3.1135 L/h, off a balance that closes to 1.7e-6. That is
"whatever D01H's outlet flowrate was before nutsche addition".

It is 1.2 % BELOW the nutsche's own throughput (0.9196 against 0.9309 g/s,
the latter forced by conservation since D01H's holdup is identical at 10 h
and 16 h). So the level does not sit still: it ramps about +0.038 L/h,
roughly 0.6 L over a 16 h run. That is within a 5 L drum but it is real,
and ``drum_report`` prints it so it is never mistaken for a leak.

PharmaPy units: ``Phases.vol`` and ``vol_flow`` are m3 and m3/s. A 1 kg
charge of H in D01H reads 9.5329e-4 m3, which is how that was pinned.

Phase 1's first attempt did not hold its level
----------------------------------------------
Kept because the diagnosis matters. Instrumented over 300 s with the
outlet at the old 0.86486 mL/s setpoint and an F-bearing charge:

    D01H outlet   0.4766 mL/s      (in)
    V01H outlet   0.8649 mL/s      (out, the fixed setpoint, applied exactly)
    drum dV/dt   +1.3719 mL/s
    in - out     -0.3882 mL/s
    unexplained  +1.7601 mL/s

So the volume grows while the flows say it should drain: there is a volume
SOURCE inside the vessel of about 1.76 mL/s, and the level ran 5.0 to
6.23 L in 900 s (+4.9 L/h), heading for overflow.

**TWO hypotheses tested, both refuted, cause still unknown.**

1. *The population handover.* A population crosses between units as a
   number density per m3 of slurry, so a density sized for D01H's 0.95 L
   applied to a 5 L drum should deposit several times the crystals sent.
   Refuted: over the first 300 s D01H discharges **0.0000 g** of solid --
   the first N01H discharge is AT 300 s -- yet the drum discharged 1.4375 g
   and built its population from zero. Nothing was handed over.
2. *Dissolved F in the charge.* The first charge carried 0.0887 % dissolved
   F, and the drum does reach a positive supersaturation where D01H sits at
   -1. Refuted: charging pure H leaves the source at **+1.7616 mL/s**
   against +1.7601 with F. It changed nothing.

With the outlet set to D01H's measured 0.4766 mL/s, in and out are now
EXACTLY equal and the level still climbs 5.0 to 6.06 L in 600 s. A vessel
whose net volumetric flow is zero cannot gain volume physically, and
1.76 mL/s of real crystallization would be ~2.5 g/s of solids -- nearly
three times the entire plant's throughput.

**The third test identified it: the population.** A LIQUID-ONLY drum, same
size, same fixed outlet, same everything but carrying no population
balance, conserves volume *exactly*:

    slurry drum, live kinetics   +1.7616 mL/s
    liquid-only drum             +0.0000 mL/s

So ``vessel_vol`` is being computed inconsistently for a holdup vessel
whose population grows. Not a physical effect, and not the handover.

The liquid-only drum is not the answer either, for two measured reasons.
It dissolves **100 %** of the crystals reaching it -- ``SlurryInlet``
documents that a source solid the sink has no phase for dissolves into the
liquid, so mass is conserved but F leaves as solution instead of crystals,
which is a different process, not a simplification. And D01H's outlet is
38.7 % solids, so even working perfectly a liquid-only drum could damp at
most **61.3 %** of the stream; the solid 38.7 % would bypass it undamped.

The obvious middle path -- keep the population, zero the kinetics, an inert
holdup that only convects its crystals -- **cannot be built this way.**
Reassigning ``CrystKinetics`` after the fact raises "phase_connections
already defined", because that setter is also what wires the population to
the liquid; and zeroing the rate constants before ``build_dissolver`` runs
leaves the solid ``distrib`` 0-dimensional, which fails in
``SlurryShape.absolute``.

**Phase 1 is NOT validated. Do not build phase 2 on it.**
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

from PharmaPy.DataClasses import OperatingKey, PhaseRef
from PharmaPy.Mechanisms import (OneDFVMMechanism,
                                 PopulationBalanceMechanism)
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import Controller

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(PROJECT.parent / "CustomUnitOps"))

from flowsheet_tiers import load  # noqa: E402

NUT = load("full", "Coupled", "Flowsheet_nutsche")
BASE = NUT.BASE

#: Drum target [m3]. 5 L, as asked. Note this is 125x the 0.040 L that
#: flattening the discharge actually needs, and costs 1.61 h of fill in
#: phase 2 -- see the plan's closing section.
DRUM_VOLUME = 5.0e-3

#: Outlet [m3/s]. CORRECTED: 8.6486e-7 was wrong IN KIND. That came from
#: the UI reference's `volume_Ls`, which `record_volume` DERIVES from mass
#: and densities -- a reporting construct, not the vessel's own discharge.
#: The model's own `outlet_vol_flow` for D01H, measured over 900 s of the
#: nutsche flowsheet, is 0.4766 mL/s. The two are not the same quantity and
#: differ by 1.82x.
OUTLET_VOL_FLOW = 4.766e-7

#: Drum geometry [m]. Only used for heat transfer area, and h_conv is 0.
DRUM_DIAMETER = 0.2

#: Liquid composition of the charge. EMPTY, i.e. pure H, exactly as D01H is
#: charged (``D01H.INITIAL_COMPOSITION = {}``).
#:
#: It was first set to the base's own `D01H out` liquid composition, to save
#: the drum ~2 turnovers of washing itself in. Pure H is kept because it
#: matches D01H and needs no defending -- but NOT because it fixed anything:
#: with a pure-H charge the drum's volume source is unchanged at
#: +1.7616 mL/s against +1.7601 before, so the dissolved F was not the cause.
#: See the note below.
CHARGE_COMPOSITION = {}

RUNTIME = NUT.RUNTIME
REPORT_STEP = NUT.REPORT_STEP
REPORT_POINTS = NUT.REPORT_POINTS
SOLVER_OPTIONS = BASE.SOLVER_OPTIONS


class FixedOutletFlow(Controller):
    """Request a constant outlet flow, ignoring the level entirely.

    This IS "the level controller off": there is no feedback term, so the
    vessel's volume is free to float and the outlet never reflects the
    inlet. ``solver_states`` stays empty (as
    ``DefaultContinuousVesselVolume``'s does), so this controller can be
    assigned to a built vessel without the re-laying that an integral term
    would need.
    """

    def __init__(self, vol_flow: float):
        super().__init__()
        self.vol_flow = float(vol_flow)

    def actuate(self, time, completed_state, unit,
                resolved_inlets=None, resolved_outlets=None):
        # Published on EVERY pass, unlike the default controller, which
        # returns early when resolved_inlets is None because its law needs
        # the inlet. A fixed flow does not, and the early return is not
        # harmless: a downstream unit resolving its own inlets reads this
        # vessel's outlet_values(), and on the state-only pass vol_flow was
        # then absent -- a bare KeyError inside live_outlet.
        self.operating_conditions[
            OperatingKey("vol_flow", connection=0, port='outlet')
        ] = self.vol_flow


def build_drum(base, names):
    """V01H: a second D01H, charged to ``DRUM_VOLUME`` and fixed-outlet.

    Built by ``D01H.build_dissolver`` rather than as a bare
    ``MultiPhaseVessel``. A plain vessel is the obvious thing and does not
    work: the crystallizer path is what registers the population balance's
    ``owning_phase_ref``, binds it to the live liquid, and gives the solid a
    grid-shaped ``distrib`` state. Hand-wiring those reproduced the
    crystallizer's setter one unregistered state at a time, so this reuses
    the builder D01H itself is proven on.

    The cost is honest and worth stating: **the drum carries D01H's
    dissolution kinetics rather than being perfectly inert.** D01H dissolves
    only 0.14 % of its F, and the drum holds the same slurry in the same
    solvent at the same temperature, so the same physics apply to it -- a
    holdup that allows some dissolution is arguably more realistic than a
    magically inert tank. But it is not nothing: the drum adds about 1.6 h
    of residence against D01H's own 0.3 h, so rather more F dissolves in it
    than in D01H. Phase 5 should measure that rather than assume it small.

    ``INITIAL_MASS`` and ``INITIAL_COMPOSITION`` are set around the call
    because ``build_dissolver`` takes neither as an argument. They are
    restored in a finally, so an exception cannot leave D01H's own module
    recharged for every later build in the session.
    """
    d01h = base.D01H
    cake = base.cake_template_f01h(names)
    mass, composition = d01h.INITIAL_MASS, d01h.INITIAL_COMPOSITION

    def build(charge_kg, charge_composition):
        d01h.INITIAL_MASS = charge_kg
        d01h.INITIAL_COMPOSITION = charge_composition
        try:
            return d01h.build_dissolver(cake)
        finally:
            d01h.INITIAL_MASS = mass
            d01h.INITIAL_COMPOSITION = composition

    # Volume scales with mass, so one trial build fixes the charge without
    # hard-coding a density the thermo database owns.
    trial = build(1.0, CHARGE_COMPOSITION)
    charge = DRUM_VOLUME / trial.Phases.vol

    drum = build(charge, CHARGE_COMPOSITION)
    # The level loop, off. A plain assignment is safe here only because
    # FixedOutletFlow declares no solver states: a controller with an
    # integral assigned after the phases are set silently runs as P-only
    # (see R02R/R02R_control.py install_controller).
    assert not FixedOutletFlow(0.0).solver_states
    drum.controller = FixedOutletFlow(OUTLET_VOL_FLOW)
    drum.charge_kg = charge
    return base.with_true_slurry_feed(drum)


def build_flowsheet(base):
    """The nutsche flowsheet with V01H between D01H and CR02R."""
    return NUT.build_flowsheet(base, drum=build_drum)


def drum_report(cv, elapsed=None) -> dict:
    """Level and its rate of change, which is what phase 1 asks for."""
    drum = cv.members["V01H"]
    volume = np.ravel(np.asarray(drum.result.vessel_vol, dtype=float))
    time = np.ravel(np.asarray(drum.result.time, dtype=float))
    span = time[-1] - time[0]
    return {
        "target_L": DRUM_VOLUME * 1e3,
        "start_L": float(volume[0]) * 1e3,
        "end_L": float(volume[-1]) * 1e3,
        "min_L": float(volume.min()) * 1e3,
        "max_L": float(volume.max()) * 1e3,
        "swing_pct": float((volume.max() - volume.min()) / volume.mean() * 100),
        "drift_L_per_h": (float(volume[-1] - volume[0]) * 1e3 / (span / 3600.0)
                          if span > 0 else None),
        "outlet_mL_per_s": OUTLET_VOL_FLOW * 1e6,
    }
