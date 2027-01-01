"""Averaging level control for D01H: the outlet follows a FILTERED inlet.

Why this exists
---------------
The nutsche filters discharge in a pulse. D01H sits under them, and its
outlet pulses with them: measured on a 5 s grid, 0.50 to 2.40 g/s within
15 s, a peak 3.64x the cycle mean. Tuning ``tau`` cannot damp it, and the
reason is structural rather than a question of tuning. Every stock
vessel-volume controller feeds the INSTANTANEOUS inlet straight through to
the outlet:

    DefaultContinuousVesselVolume   outlet = inlet + K (V - V*)
    PIDContinuousVesselVolume       outlet = inlet + Kc (e + I/Ti + Td dV_f/dt)

``tau`` only scales ``K``; it never touches that feedforward term. So the
pulse arrives at the outlet whatever the level loop is doing, and the tau
sweep measured exactly that -- the trough rose from 0.506 to 0.817 g/s
while the peak did not fall at all (1.826 to 2.131). ``filter_time`` on the
PID loop does not help either: it filters the VOLUME the derivative reads,
not the inlet.

What this controller does
-------------------------
Keep an exponentially-weighted average of the inlet and feed THAT forward:

    dq/dt = (q_in(t) - q) / T_f                    the averaging state
    q_out = q + Kc (e + I/Ti),   e = V - V*         the law
    dI/dt = e + Ti/(Kc Tt) (q_applied - q_out)      inherited anti-windup

with ``q`` written ``inlet_filtered`` in the code. One new solver state and
one new parameter; everything else -- the integral, the anti-windup, the C1
no-backflow floor and the outlet-sign event -- is inherited unchanged from
PIDContinuousVesselVolume.

Two notes on the form.

A first-order lag IS "the average of all previous inlet flowrates", with
recent ones weighted more heavily. A true cumulative mean from t = 0 would
be the wrong instrument: it never forgets the startup transient, so it
decays as 1/t forever. That is not hypothetical here -- it is exactly the
artifact found in N01H's reported balance, which fits 0.551 x 10/t across
six points from 2 h to 16 h.

Measured
--------
1800 s at a 15 s grid, the last 600 s cycle, against the identical
baseline window with the stock controller (T_f = 600 s, tau = 1200 s):

    unit     peak/mean   baseline   change
    D01H        1.12       3.55     -68.4 %
    CR02R       1.03       1.42     -27.8 %
    D01R        1.01       1.20     -15.6 %
    D03R        1.09       1.09      -0.4 %

So the pulse is flattened nearly out of existence at D01H and the relief
propagates downstream. Extending to 3600 s (six cycles) puts D01H at 1.11x,
so this is the controller working and not a startup artifact.

THE LEVEL DOES SETTLE -- Ti was not the problem, the run was too short.
The default ``integral_time = 4/Kc`` is exactly critical damping: the level
is an integrating process, so with the bias filtered the error obeys
e'' + Kc e' + (Kc/Ti) e = 0, and Ti = 4/Kc puts a double root at -Kc/2.
Settling is then about 8/Kc = 8 tau, which at tau = 1200 s is 9600 s =
2.67 h. The run that "failed to settle" was 1 h, i.e. 0.37 of a settling
time. Measured over 4 h (24 cycles), level against target:

    cycle     1      4      8     13     18     24
    vs target -0.06 +18.64 +33.50 +23.83 +13.82 +8.25 %

It overshoots to +33.50 % at cycle 8 and then recovers monotonically, still
falling 5.5 mL/cycle at cycle 24 -- a critically damped integrating loop
doing exactly what the algebra says, not a runaway. The damping also keeps
improving as it settles: D01H reaches **1.07x** at the last cycle, against
1.12x at 1800 s. And the outlet mean converges to 0.884 mL/s against the
base flowsheet's 0.865, which is an independent check that the controller
is not throttling throughput.

tau is the real trade-off, not Ti. Shortening tau settles the level faster
in principle (8 tau) but feeds the pulse back through the Kc(V - V*) trim,
since V swings with the pulse, and costs a great deal of integration: at
tau = 600 s the same 4 h run took over 2.8x the wall time of tau = 1200 s.

ONE COMPARISON IS NOT YET VALID. In the 4 h run D03R reads 1.71x against a
1.09x baseline, which looks like a regression but probably is not: that
baseline was measured at 1200-1800 s and this figure at 13800-14400 s, and
the R side is barely running in the first window and fully established in
the second. It is the same trap as the cycle-mean comparison below. A stock
controller run at the SAME horizon is what settles it; until that is in
hand, do not claim either that D03R regressed or that it did not.

Superseded note, kept so the reasoning is visible: the level has not come
back to target. Per cycle it
runs 0.9527, 0.9828, 1.0526, 1.1310, 1.1972, 1.2426 L -- still climbing at
+0.045 L/cycle after six cycles, ~30 % above the target the controller
adopted at its first evaluation. The integral should remove that, but
``integral_time`` defaults to 4/Kc, which at tau = 1200 s is 4800 s, so six
cycles is under one integral time and nothing has had a chance to come
back. A long run, or a shorter Ti, is needed before calling the level
controlled. The swing itself is steady at 9.65-10.10 % against the 4.08 %
of headroom the pulse strictly needs.

Also from the startup: in cycle 2 the outlet closed completely
(0.0000 mL/s) for part of the cycle, the C1 floor doing its job while the
filter still lagged the rising inlet. Harmless here but worth knowing.

Do NOT compare the cycle MEAN across runs of different length. At 1800 s
D01H's mean sat 15.8 % below the baseline and at 3600 s 21.6 % above it, and
neither is a property of the controller: both runs are still in plant
startup, at different points in it, and the true steady rate is 0.9309 g/s
by conservation. The dimensionless peak/mean within one cycle is the
comparable quantity; the mean is not.

The integral is not optional. With the bias filtered, a pure proportional
trim would stand off target by (q_out - q_in)/Kc whenever the outflow has
to differ from the inflow at steady state -- which is D01H's case, since
its slurry carries solid out. Averaging control wants a SMALL Kc, so that
offset would be large. The integral removes it, which is why this subclasses
the PID controller rather than the proportional one.
"""

from __future__ import annotations

from PharmaPy.DataClasses import StateCollection, StateKey, StateVariable
from PharmaPy.ProcessControl_Refactored import PIDContinuousVesselVolume

#: Name of the averaging state, and so of the attribute holding its initial
#: value (see Controller.solver_states).
INLET_STATE = "inlet_filtered"

#: s. One nutsche cycle. The pulse repeats every CYCLE_TIME = 600 s and is
#: above twice the mean for only ~50 s of it, so a filter of one whole cycle
#: averages over a complete pulse-and-recovery rather than part of one.
AVERAGING_TIME = 600.0


class AveragingVesselVolume(PIDContinuousVesselVolume):
    """Hold volume with the outlet tracking a filtered inlet.

        dq/dt = (q_in - q) / T_f
        q_out = q + Kc (e + I/Ti),   e = V - V*

    Parameters
    ----------
    averaging_time : float, optional
        T_f, in s: the time constant of the filter on the INLET. None (the
        default) leaves the bias unfiltered, which is PIDContinuousVesselVolume
        exactly -- so this class changes nothing unless asked.
        Deliberately NOT called ``filter_time``: that name is taken by the
        inherited filter on the volume the derivative reads, and the two are
        different filters on different signals.
    target_volume, tau, K, integral_time, derivative_time, filter_time,
    tracking_time :
        As in PIDContinuousVesselVolume.
    """

    def __init__(self, averaging_time=None, **kwargs):
        super().__init__(**kwargs)
        self.averaging_time = averaging_time
        # Initial value of the averaging state. None means "seed it from the
        # inlet the vessel actually has", resolved in initial_solver_state.
        setattr(self, INLET_STATE, None)

    @property
    def inlet_key(self):
        return StateKey(INLET_STATE)

    @property
    def solver_states(self):
        states = tuple(super().solver_states)

        if self.averaging_time is None:
            return states

        return states + (
            StateVariable(name=INLET_STATE, dim=1, units="m3/s",
                          state_type="diff", limit_negative_inventory=False),
        )

    def initial_solver_state(self, state_key, unit=None):
        if state_key == self.inlet_key:
            seeded = getattr(self, INLET_STATE)

            # Seed at the inlet the vessel is configured with, so the filter
            # starts where the process is. Seeding at zero would shut the
            # outlet and fill the vessel for several T_f before recovering --
            # a startup transient invented by the controller.
            if seeded is None and unit is not None:
                return float(self.total_inlet_flow(unit))

            return seeded

        return super().initial_solver_state(state_key, unit)

    def filtered_inlet(self, unit, resolved_inlets=None, completed_state=None):
        """The bias: the filtered inlet, or the live one when not averaging."""

        if self.averaging_time is None:
            return self.total_inlet_flow(unit, resolved_inlets)

        if completed_state and self.inlet_key in completed_state:
            return completed_state[self.inlet_key]

        seeded = getattr(self, INLET_STATE)

        if seeded is None:
            return self.total_inlet_flow(unit, resolved_inlets)

        return seeded

    def requested_outlet_flow(self, unit, resolved_inlets=None,
                              completed_state=None):
        """PIDContinuousVesselVolume's law with the bias filtered.

        Mirrors the parent rather than calling it: the parent passes
        ``bias=inlet_flow`` into level_loop.law, and the bias is the one
        thing being changed. The tuning still comes from the live inlet, so
        a derived gain means the same as it does on the parent.
        """

        if self.averaging_time is None:
            return super().requested_outlet_flow(unit, resolved_inlets,
                                                 completed_state)

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)

        target = self.target_volume

        if target is None:
            target = unit.Phases.vol

        if completed_state is None:
            completed_state = {}

        gain, integral_time, derivative_time, filter_time = (
            self.level_tuning(inlet_flow))

        state = dict(completed_state)
        state.setdefault(self.level_loop.integral_key, self.level_integral)

        if self.level_loop.filtered_key is not None:
            state.setdefault(self.level_loop.filtered_key,
                             unit.Phases.vol if self.level_filtered is None
                             else self.level_filtered)

        return self.level_loop.law(
            state, target, unit.Phases.vol, gain, integral_time,
            derivative_time, filter_time,
            bias=self.filtered_inlet(unit, resolved_inlets, completed_state))

    def get_solver_state_rates(self, time, completed_state, unit,
                               resolved_inlets=None, resolved_outlets=None,
                               operating_conditions=None):
        rates = dict(super().get_solver_state_rates(
            time, completed_state, unit, resolved_inlets, resolved_outlets,
            operating_conditions))

        if self.averaging_time is None:
            return rates

        # The TRUE inlet drives the filter. total_inlet_flow must not be
        # overridden to return the filtered value: this rate would then read
        # its own state and the filter would never move.
        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)
        filtered = self.filtered_inlet(unit, resolved_inlets, completed_state)

        rates[self.inlet_key] = (inlet_flow - filtered) / self.averaging_time

        return rates


def install_controller(vessel, controller):
    """Give an already-built vessel a new controller and re-lay its states.

    The same helper as R02R_control.install_controller, and needed for the
    same reason: a controller's solver states are registered when the
    vessel's phases are set, so assigning ``vessel.controller`` afterwards
    silently drops them. This controller's averaging state is exactly such a
    state, and without this the filter would not be integrated at all.
    """

    vessel.controller = controller
    vessel.solver_state_collection = StateCollection()
    vessel.output_state_collection = StateCollection()
    vessel.nomenclature()
    return vessel


def average_outlet(vessel, averaging_time=AVERAGING_TIME, **kwargs):
    """Fit ``vessel`` with averaging level control and return it."""

    return install_controller(
        vessel, AveragingVesselVolume(averaging_time=averaging_time, **kwargs))
