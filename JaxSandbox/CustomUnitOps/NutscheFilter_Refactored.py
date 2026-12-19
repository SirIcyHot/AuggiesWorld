# -*- coding: utf-8 -*-
"""
Nutsche filter on the MultiPhaseVessel architecture.

One stationary chamber works through a repeating schedule of steps (fill,
filter, wash, deliquor, dry, resuspend, discharge, clean). It takes the
settings of the carousel (``CarouselFilter_Refactored``) and uses the same
cake physics for its one chamber: cake law, deliquoring, drying, cloth
fouling, filtrate receivers and the optional depth-resolved cake. What
differs:

- The cake is a solver state. Crystals build up while the feed valve is open
  and leave during a discharge step, so a whole run is one integration with
  no state jumps. The unit therefore works as a ConcurrentVessel member,
  where the carousel (which indexes in its own ``solve_unit``) cannot.
- The time axis is a ``StepSchedule``, not a set of stations.

Model, per m2 of filter (see the carousel module for the cake law q):

    dn_k/dt = feed_k + G dn_k/dx  - k_d n_k          crystals [#/(um m2)]
    dm_j/dt = feed_j + wash_j + soak_j + diss_j
                      - rho_L q x_j - r_j           - k_d m_j  liquid [kg/m2]
    df/dt   = q                   - k_d f            filtrate [m3/m2]
    dV/dt   = feed volume         - k_d V            liquid fed [m3/m2]

Cake formation (Ruth) uses w_cake = min(w, c f), c = w / (V - V_pores), so
filtration may run while the chamber fills. alpha, S_inf and p_th follow the
crystals now in the chamber (unless given).

Discharge step. The chamber empties through the ``'cake'`` outlet over the
step, with k_d = 2 / (t_end - t + d), d = DISCHARGE_TAIL * duration. The
contents fall as the square of the time left and end at about
DISCHARGE_TAIL**2 = 1e-8 of their starting value: an emptying that takes the
step's time, finite throughout. The crystals leave with the liquid they still
hold, so the outlet is a slurry: nearly dry after a drying step, wet after
filtration, a wash or a deliquor, and a suspension after a resuspend step. A
discharge step may follow any step, and it does not touch the cloth. The
filtrate volume, the liquid fed and the chamber temperature reset with it.

Resuspend step. Liquid from ``ResuspendInlet`` runs onto the cake and nothing
drains (deltaP is 0). The crystals dissolve by shrinking at
``dissolution_rate`` [um/s] (Delta-L, as ``continuous_dissolver``), which on
the size grid is upwind advection toward smaller sizes; crystals below the
first node leave it. The mass they lose joins the liquid with the crystals'
composition, computed from the number rates themselves, so the balance closes
whatever the grid. With ``solubility`` (kg of crystal species per kg of
solvent) dissolution slows smoothly to zero as the liquid approaches it.

Clean step. The cloth only: its fouling is rinsed off, and fully cleaned every
``fouling.clean_every``-th cycle. It leaves the chamber contents alone, so put
it after a discharge step. Without ``fouling`` it does nothing.

Valves. Feed, wash and pressure move smoothly from one step's setting to the
next over ``valve_time`` at the start of the step. A feed valve that closes
while the other filter's opens therefore always sums to one.

Two filters on one feed. ``switch_feed`` links one upstream member of a
ConcurrentVessel to several nutsches and sends the flow to whichever is
filling.

    cv = ConcurrentVessel({'CR01': crystallizer, 'F01A': a, 'F01B': b},
                          integrator=ScipyBackend(options={'maxh': 10}))
    switch_feed(cv, 'CR01', ['F01A', 'F01B'])
    cv.integrator.options['jac_sparsity'] = concurrent_sparsity(cv)  # faster
    cv.solve_unit(runtime=3600)

Assumptions: those of the carousel, plus
- crystals spread evenly over the filter as they arrive;
- the chamber has no height limit (``cake_height`` is reported);
- the solver step must stay below the shortest step, or it can jump over one
  (``max_step``). Standalone solves set this; a ConcurrentVessel's integrator
  needs ``maxh`` set by hand.

Units: length [m], size [um], pressure [Pa], mass [kg], time [s].
"""

import copy
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import matplotlib.pyplot as plt
from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
from matplotlib.ticker import AutoMinorLocator
from scipy.sparse import csr_matrix

from PharmaPy.CakePhysics import get_alpha, get_sat_inf
from PharmaPy.Commons import trapezoidal_rule
from PharmaPy.ConcurrentVessel import CoupledInlet, StreamLink
from PharmaPy.DataClasses import (IntraPhaseProcess, StateEvent, StateKey,
                                  StateVariable, TransferResult)
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Plotting import plot_function
from PharmaPy.ProcessControl_Refactored import Controller

try:                                    # once both live in the PharmaPy repo
    from PharmaPy.CarouselFilter_Refactored import (
        LIQUID_REF, SOLID_REF, CarouselCakeMechanism, CarouselFilter,
        Fouling, _mechanism_of, _smooth_step)
except ImportError:
    from CarouselFilter_Refactored import (
        LIQUID_REF, SOLID_REF, CarouselCakeMechanism, CarouselFilter,
        Fouling, _mechanism_of, _smooth_step)


# ----------------------------------------------------------------------
# The schedule
# ----------------------------------------------------------------------

@dataclass
class Step:
    """One step of the filter's cycle.

    Parameters
    ----------
    name : str
    duration : float
        [s].
    deltaP : float
        Pressure drop across cake and cloth [Pa].
    fill, wash, drying : bool
        Feed valve open; wash valve open; gas blown through at ``gas_temp``
        (driven by ``deltaP``). A step with none of these and no ``discharge``,
        ``resuspend`` or ``clean`` filters, deliquors or just waits.
    discharge : bool
        The chamber empties into the ``'cake'`` outlet over the step: the
        crystals leave with the liquid they still hold, so what comes out is
        a slurry (dry after a drying step, wet after filtration, a wash or a
        deliquor, a suspension after a ``resuspend`` step). A discharge step
        may follow any step and does NOT touch the cloth.
    resuspend : bool
        Liquid from ``ResuspendInlet`` runs onto the cake, and the crystals
        dissolve at ``dissolution_rate``. Nothing drains (deltaP must be 0),
        so the chamber fills with a suspension for the next discharge step.
    clean : bool
        The cloth only: its fouling is rinsed off (and fully cleaned every
        ``fouling.clean_every``-th cycle). The chamber contents are untouched,
        so put this step after a discharge step.
    dissolution_rate : float, optional
        ``resuspend``: how fast every crystal shrinks [um/s] (a Delta-L law,
        as in ``continuous_dissolver``). The dissolved mass joins the liquid
        with the crystals' composition.
    solubility : float, optional
        ``resuspend``: how much the liquid holds, in kg of crystal species
        per kg of solvent. Dissolution slows to zero as the liquid in the
        chamber reaches it. Without it the crystals dissolve whatever the
        liquid already carries.
    gas_temp : float, optional
        Drying gas inlet temperature [K].
    receiver : str, optional
        Filtrate receiver, as for a carousel ``Station``.
    """

    name: str
    duration: float
    deltaP: float = 0.0
    fill: bool = False
    wash: bool = False
    drying: bool = False
    discharge: bool = False
    resuspend: bool = False
    clean: bool = False
    dissolution_rate: float = None
    solubility: float = None
    gas_temp: float = None
    receiver: str = None

    def __post_init__(self):
        if not self.duration > 0:
            raise ValueError(f'Step {self.name!r} needs a duration > 0.')
        if self.drying and self.gas_temp is None:
            raise ValueError(f'Drying step {self.name!r} needs gas_temp.')
        if self.discharge and (self.fill or self.wash or self.drying
                               or self.resuspend or self.clean):
            raise ValueError(f'Discharge step {self.name!r} only empties the '
                             'chamber: give the cloth its own clean step.')
        if self.resuspend and (self.fill or self.wash or self.drying
                               or self.clean or self.deltaP):
            raise ValueError(f'Resuspend step {self.name!r} only adds liquid '
                             'and dissolves: no fill, wash, drying or deltaP.')
        if self.clean and (self.fill or self.wash or self.drying
                           or self.deltaP):
            raise ValueError(f'Clean step {self.name!r} only cleans the '
                             'cloth: no fill, wash, drying or deltaP.')
        if not self.resuspend and (self.dissolution_rate is not None
                                   or self.solubility is not None):
            raise ValueError(f'Step {self.name!r} is not a resuspend step, '
                             'so dissolution_rate and solubility mean '
                             'nothing there.')
        for name in ('dissolution_rate', 'solubility'):
            value = getattr(self, name)
            if value is not None and float(value) < 0:
                raise ValueError(f'{name} of step {self.name!r} must be >= 0.')


class StepSchedule:
    """Steps repeated from ``start_time`` on; the filter is idle before."""

    def __init__(self, steps, start_time=0.0, valve_time=1.0):
        self.steps = [s if isinstance(s, Step) else
                      Step(**s) if isinstance(s, dict) else Step(*s)
                      for s in steps]
        if not any(s.fill for s in self.steps):
            raise ValueError('The schedule needs a fill step.')
        if not any(s.discharge for s in self.steps):
            raise ValueError('The schedule needs a discharge step: without '
                             'one the cake never leaves.')
        self.start_time = float(start_time)
        self.valve_time = float(valve_time)
        if self.start_time < 0:
            raise ValueError('start_time must be >= 0.')
        self.durations = np.array([float(s.duration) for s in self.steps])
        if not 0 < self.valve_time < self.durations.min():
            raise ValueError('valve_time must be positive and shorter than '
                             'every step.')
        self.ends = np.cumsum(self.durations)
        self.cycle_time = float(self.ends[-1])

    def locate(self, time):
        """(cycle, step index, time into the step); step -1 while idle."""
        t = float(time) - self.start_time
        if t < 0:
            return 0, -1, float(time)
        cycle = int(np.floor(t / self.cycle_time))
        tau = t - cycle * self.cycle_time
        index = min(int(np.searchsorted(self.ends, tau, side='right')),
                    len(self.steps) - 1)
        return cycle, index, tau - (self.ends[index] - self.durations[index])

    def at(self, time):
        """Every setting at ``time``, as a namespace."""
        cycle, i, tau = self.locate(time)
        if i < 0:
            return SimpleNamespace(cycle=0, index=-1, step=None, tau=tau,
                                   deltaP=0.0, feed=0.0, wash=0.0)
        step = self.steps[i]
        if cycle == 0 and i == 0:
            before = None                        # from idle
        else:
            before = self.steps[i - 1]
        # A run that starts in its first step starts with its valves open.
        x = (1.0 if before is None and self.start_time == 0
             else float(_smooth_step(tau / self.valve_time)))

        def moving(name):
            old = 0.0 if before is None else float(getattr(before, name))
            return old + x * (float(getattr(step, name)) - old)

        return SimpleNamespace(cycle=cycle, index=i, step=step, tau=tau,
                               deltaP=moving('deltaP'), feed=moving('fill'),
                               wash=moving('wash'))

    def feed_opening(self, time):
        """How far the feed valve is open, 0 to 1."""
        return self.at(time).feed

    def boundary_function(self, time):
        """Smooth, and zero exactly at every step change."""
        cycle, i, tau = self.locate(time)
        if i < 0:
            return float(np.sin(np.pi * tau / self.start_time))
        count = cycle * len(self.steps) + i + (self.start_time > 0)
        sign = -1.0 if count % 2 else 1.0
        return float(sign * np.sin(np.pi * tau / self.durations[i]))

    def windows(self, end, kind='discharge'):
        """(cycle, start, end) of every ``kind`` step finished by ``end``."""
        out = []
        cycle = 0
        while self.start_time + cycle * self.cycle_time < end:
            base = self.start_time + cycle * self.cycle_time
            for step, stop in zip(self.steps, self.ends):
                if getattr(step, kind) and base + stop <= end + 1e-9:
                    out.append((cycle, base + stop - step.duration,
                                base + stop))
            cycle += 1
        return out


# ----------------------------------------------------------------------
# The chamber
# ----------------------------------------------------------------------

class NutscheCakeMechanism(CarouselCakeMechanism):
    """The carousel's chamber physics for one chamber whose crystals are a
    state and whose settings follow a schedule."""

    LIQUID = 'chamber_liquid'
    CRYSTALS = 'chamber_crystals'
    FILTRATE = 'chamber_filtrate'
    LIQUID_FED = 'chamber_liquid_fed'         # [m3/m2], resets with the cake
    # Run totals.
    COLLECTED = 'collected'                   # receivers, then the cake [kg]
    FED = 'total_fed'                         # slurry liquid [kg]
    RESUSPEND_USED = 'total_resuspend_used'   # [kg]
    SOLIDS_FED = 'total_solids_fed'           # [kg]
    SOLIDS_OUT = 'total_solids_out'           # [kg]
    DISSOLVED = 'total_dissolved'             # crystals redissolved [kg]

    MIN_SOLIDS = 1e-3       # [kg/m2] below this the chamber counts as empty
    MIN_SOLIDS_AXIAL = 0.05 # same, 1D: layers thinner than this (~0.1 mm of
                            # cake in all) are too stiff to resolve, so the
                            # slurry just stands until they are there
    DISCHARGE_TAIL = 1e-4
    CLEAN_TAIL = 1e-4
    MAX_CSOLIDS = 1e3       # cap on c, in units of the crystal density
    SOLUBILITY_BAND = 0.02  # dissolution stops over this band below c_sat

    def __init__(self, owning_phase, x_grid, num_species, schedule,
                 step_receivers, num_receivers, constants, **cake_options):
        super().__init__(owning_phase, 1, x_grid, num_species,
                         **cake_options)
        self.schedule = schedule
        self.step_receivers = list(step_receivers)  # row of each step
        self.num_receivers = int(num_receivers)
        self.constants = constants                  # crystals -> constants
        self.now = 0.0
        self.solid_frac = None       # the crystals' composition, by mass
        self.solvent_index = 0       # for the resuspension solubility

        ns, nb, nc = self.num_species, self.num_bins, self.num_cells
        layout = (
            (self.LIQUID, nc * ns, 'kg/m2'),
            (self.POOL, ns, 'kg/m2'),
            (self.CRYSTALS, nb, '#/(um m2)'),
            (self.FILTRATE, 1, 'm3/m2'),
            (self.LIQUID_FED, 1, 'm3/m2'),
            (self.TEMP, 1, 'K'),
            (self.CLOTH, 1, '1/m'),
            (self.COLLECTED, (self.num_receivers + 1) * ns, 'kg'),
            (self.FED, ns, 'kg'),
            (self.WASH_USED, ns, 'kg'),
            (self.RESUSPEND_USED, ns, 'kg'),
            (self.SOLIDS_FED, 1, 'kg'),
            (self.SOLIDS_OUT, 1, 'kg'),
            (self.DISSOLVED, 1, 'kg'),
        )
        for name, dim, _ in layout:
            setattr(self, name, np.zeros(dim))
        self.solver_states = tuple(
            StateVariable(name=name, dim=dim, units=units, state_type='diff',
                          limit_negative_inventory=False)
            for name, dim, units in layout)
        self._update_exposed_attributes()

    @staticmethod
    def empty_boundary(num_bins, num_species):
        boundary = CarouselCakeMechanism.empty_boundary(num_bins, num_species)
        boundary['resuspend_flow'] = np.zeros(num_species)
        return boundary

    def set_empty(self):
        for state in self.solver_states:
            setattr(self, state.name, np.zeros(state.dim))
        setattr(self, self.TEMP, np.full(1, float(self.feed_temp)))
        setattr(self, self.CLOTH, np.full(1, float(self.r_medium)))
        self.crystals = np.zeros((1, self.num_bins))
        self._cache = (None, None)

    @property
    def occupied(self):
        least = self.MIN_SOLIDS_AXIAL if self.axial else self.MIN_SOLIDS
        return self.solids_per_area(self.crystals) > least

    def unpack(self, completed_state, phaseref):
        return {s.name: np.atleast_1d(np.asarray(
            completed_state[StateKey(s.name, phaseref)], dtype=float))
            for s in self.solver_states}

    def discharge_rate(self, now):
        """k_d [1/s] emptying the chamber at schedule point ``now``."""
        if now.step is None or not now.step.discharge:
            return 0.0
        length = now.step.duration
        return 2.0 / (max(length - now.tau, 0.0)
                      + self.DISCHARGE_TAIL * length)

    def dissolution(self, now, crystals, m):
        """
        Crystals dissolving in a resuspend step.

        Every crystal shrinks at ``dissolution_rate`` [um/s] (Delta-L, as
        ``continuous_dissolver``), which on the size grid is advection toward
        smaller sizes; crystals below the first node leave it. Returns the
        number rate [#/(um m2 s)] and the mass that joins the liquid
        [kg/(m2 s)], which is exactly what the crystals lost.
        """
        step = now.step
        none = (np.zeros(self.num_bins), np.zeros(self.num_species))
        if (step is None or not step.resuspend or not step.dissolution_rate
                or self.solid_frac is None):
            return none
        rate = float(step.dissolution_rate)

        if step.solubility is not None:
            # Solvent, and the crystal species already in solution [kg/m2].
            solute = float((np.maximum(m, 0.0) * self.solid_frac).sum())
            solvent = float(np.maximum(m[self.solvent_index], 0.0))
            room = step.solubility * solvent - solute
            rate *= _smooth_step(room / (self.SOLUBILITY_BAND
                                         * max(step.solubility * solvent,
                                               1e-30)))
        if rate <= 0:
            return none

        n = np.maximum(crystals, 0.0)
        # Finite volume, upwind from the larger size: the face above cell k
        # carries rate * n[k + 1] down into it, and the bottom face carries
        # rate * n[0] off the grid.
        flux = rate * n                                   # [#/(m2 s)]
        # dx is one number on a uniform grid, one per bin otherwise.
        dx = np.broadcast_to(np.atleast_1d(self.dx), n.shape)
        dn = np.empty_like(n)
        dn[:-1] = (flux[1:] - flux[:-1]) / dx[:-1]
        dn[-1] = -flux[-1] / dx[-1]
        # What the crystals lost, so the balance closes whatever the grid.
        dissolved = -float(self.solids_per_area(dn))
        return dn, dissolved * self.solid_frac

    def cloth_rate(self, now):
        """Rate [1/s] at which the clean step takes the fouling off: exactly
        the rinse (or, every ``clean_every``-th cycle, all of it)."""
        foul = self.fouling
        if foul is None or now.step is None or not now.step.clean:
            return 0.0
        full = (foul.clean_every is not None
                and (now.cycle + 1) % int(foul.clean_every) == 0)
        left = 0.0 if full else 1.0 - foul.rinse_recovery
        return -np.log(max(left, self.CLEAN_TAIL ** 2)) / now.step.duration

    def profiles(self, completed_state, phaseref):
        cached_state, cached = self._cache
        if cached_state is completed_state and cached['time'] == self.now:
            return cached

        y = self.unpack(completed_state, phaseref)
        now = self.schedule.at(self.now)
        step = now.step
        crystals = np.maximum(y[self.CRYSTALS], 0.0)

        self.crystals = crystals[None, :]
        w = float(self.solids_per_area(crystals))
        for name, value in zip(('alpha', 'sat_inf', 'p_thresh'),
                               self.constants(crystals * self.area)):
            setattr(self, name, np.array([value]))
        pores = self.porosity * w / (self.rho_solid * (1 - self.porosity))
        # c = w / (expressible liquid fed), as the carousel's charge_csolids.
        c_max = self.MAX_CSOLIDS * self.rho_solid
        free = float(y[self.LIQUID_FED][0]) - pores
        self.csolids = np.array([w / free if free * c_max > w else
                                 (c_max if w > 0 else 0.0)])
        self.deltaP = np.array([now.deltaP])
        drying = step is not None and step.drying
        self.drying_mask = np.array([drying])
        self.gas_temp = np.array([float(step.gas_temp) if drying else 0.0])

        m3 = y[self.LIQUID].reshape(1, self.num_cells, self.num_species)
        pool = y[self.POOL][None, :]
        prof = self.local_physics(m3, y[self.FILTRATE], y[self.TEMP], pool,
                                  y[self.CLOTH])

        k = self.discharge_rate(now)
        m = (m3.sum(axis=1) + pool)[0]
        flows = np.zeros((self.num_receivers, self.num_species))
        if step is not None:
            flows[self.step_receivers[now.index]] = (
                self.area * prof['filtrate_mass_flux'][0])
        if self.vapour_index is not None:
            flows[self.vapour_index] += self.area * prof['evaporation'][0]

        prof.update(
            time=self.now, now=now, state=y, m=m, discharge=k,
            receiver_liquid_flow=flows,
            gas_flow=self.area * float(prof['gas_mass_flux'][0]),
            cake_liquid_flow=self.area * k * np.maximum(m, 0.0),
            cake_crystal_flow=self.area * k * crystals,
            cake_solid_mass_flow=self.area * k * w,
            temp=float(y[self.TEMP][0]), cloth=float(y[self.CLOTH][0]))
        self.cake_temp = prof['temp']
        self._cache = (completed_state, prof)
        return prof

    def growth_flux(self, feed_liquid, solids_rate):
        """1D: pore liquid [kg/(m2 s)] through the top face of each layer
        that keeps the layers' saturation as the cake thickens."""
        eps = self.porosity
        need = self.rho_liquid * eps * solids_rate / (
            self.rho_solid * (1 - eps))
        below = np.cumsum(self.layer_frac[::-1])[::-1]
        return min(need, float(feed_liquid.sum())) * below

    def feed_drawn(self, now):
        """(liquid [kg/s], crystals [#/(um s)]) entering the chamber."""
        valve = now.feed if self.gate_feed else 1.0
        return (valve * np.asarray(self.boundary['liquid_flow'], float),
                valve * np.asarray(self.boundary['crystal_flow'], float))

    def wash_drawn(self, now):
        """Wash entering [kg/s]; none on an empty chamber if gated."""
        if self.gate_wash and not self.occupied[0]:
            return np.zeros(self.num_species)
        return now.wash * np.asarray(self.boundary['wash_flow'], float)

    def resuspend_drawn(self, now):
        """Resuspension liquid entering [kg/s]."""
        if now.step is None or not now.step.resuspend:
            return np.zeros(self.num_species)
        return np.asarray(self.boundary['resuspend_flow'], float)

    def get_solver_state_rates(self, process, phase, time, completed_state):
        ref = process.phaseref
        self.now = float(time)
        prof = self.profiles(completed_state, ref)
        y, now, A = prof['state'], prof['now'], self.area
        k = prof['discharge']

        feed_l, feed_n = self.feed_drawn(now)
        wash = self.wash_drawn(now)
        soak = self.resuspend_drawn(now)
        solids_in = float(self.solids_per_area(feed_n))
        # Crystals redissolving, and the mass that joins the liquid where the
        # resuspension liquid lands.
        d_crystals, d_liquid = self.dissolution(now, y[self.CRYSTALS],
                                                prof['m'])
        added = wash + soak + d_liquid * A

        m3 = y[self.LIQUID].reshape(self.num_cells, self.num_species)
        pool = y[self.POOL]
        dm = (prof['cell_rate'] - prof['cell_evaporation'])[0] - k * m3
        dpool = (prof['pool_rate'] - prof['pool_evaporation'])[0] - k * pool

        if self.axial:
            dpool = dpool + (feed_l + added) / A
            total = feed_l.sum()
            if total > 0:
                into = self.growth_flux(feed_l / A, solids_in / A)
                held = np.maximum(m3, 0.0)
                frac = held / np.maximum(held.sum(axis=1), 1e-30)[:, None]
                carried = into[:, None] * np.vstack([feed_l / total,
                                                     frac[:-1]])
                # A layer still empty passes nothing: take feed instead.
                dry = np.flatnonzero(held.sum(axis=1)[:-1] <= 1e-30) + 1
                carried[dry] = into[dry, None] * feed_l / total
                dpool = dpool - carried.sum(axis=0) + carried[1:].sum(axis=0)
                dm = dm + carried
                dm[:-1] -= carried[1:]
        else:
            dm[0] += (feed_l + added) / A

        collected = np.concatenate([prof['receiver_liquid_flow'],
                                    prof['cake_liquid_flow'][None, :]])
        rates = {
            self.LIQUID: dm.reshape(-1),
            self.POOL: dpool,
            self.CRYSTALS: (feed_n / A - k * y[self.CRYSTALS]
                            + d_crystals),
            self.FILTRATE: prof['flux'] - k * y[self.FILTRATE],
            self.LIQUID_FED: (feed_l.sum() / A / self.rho_liquid
                              - k * y[self.LIQUID_FED]),
            self.TEMP: (prof['temp_rate']
                        - k * (y[self.TEMP] - self.feed_temp)),
            self.CLOTH: (prof['cloth_rate'] - self.cloth_rate(now)
                         * (y[self.CLOTH] - self.r_medium)),
            self.COLLECTED: collected.reshape(-1),
            self.FED: feed_l,
            self.WASH_USED: wash,
            self.RESUSPEND_USED: soak,
            self.SOLIDS_FED: np.array([solids_in]),
            self.SOLIDS_OUT: np.array([prof['cake_solid_mass_flow']]),
            self.DISSOLVED: np.array([float(d_liquid.sum()) * A]),
        }
        return TransferResult(
            state_rates={StateKey(n, ref): v for n, v in rates.items()},
            aux={'phase': phase, 'process': process}, net_mass_rate=0.0)

    def get_events(self, unit):
        """The step changes, so the solver restarts at each one."""
        schedule = self.schedule
        return [StateEvent(
            name='step change',
            function=lambda time, state, vessel:
                schedule.boundary_function(time))]


# ----------------------------------------------------------------------
# The filter
# ----------------------------------------------------------------------

class NutscheFilter(MultiPhaseVessel):
    """
    Nutsche filter working through a repeating schedule of steps.

    Parameters
    ----------
    steps : list of Step (or dict / tuple)
        One cycle, in order. Needs a fill step and a discharge step; a clean
        step (the cloth) and a resuspend step are optional.
    chamber_diam : float
        Filter diameter [m].
    start_time : float, optional
        When the first cycle starts [s]; idle and empty before. Offset
        parallel filters with it.
    valve_time : float, optional
        Time the valves and the pressure take to move at a step change [s].
    gate_feed : bool, optional
        True (default): the filter takes its ``Inlet`` only while its feed
        valve is open. ``switch_feed`` turns it off, because the switch then
        does the metering.
    alpha, resist_medium, porosity, sat_inf, p_thresh, \
separate_wash_filtrate, gate_wash, hm_a, lod_critical, lod_equilibrium, \
drying_gas, axial_cells, deliquoring_pressure, axial_stretch, fouling
        As for ``CarouselFilter``. The wash stream goes to this one chamber
        whenever a wash step is running. ``fouling``: a clean step rinses the
        cloth, and cleans it fully every ``clean_every``-th cycle; nothing
        else touches it, discharging the cake included.
    **kwargs
        Passed to ``MultiPhaseVessel``.

    Feeds: ``Inlet`` (the slurry), ``WashInlet`` and ``ResuspendInlet``.

    Outlets: ``Outlet`` is a dict of ``'cake'``, one stream per filtrate
    receiver and, when a step dries, ``'vapour'``. The ``'cake'`` stream is a
    slurry: the crystals with the liquid they still held. ``cycle_log`` lists
    every discharge.
    """

    oper_mode = 'Continuous'
    default_output = 'cake'
    CAKE = 0
    MOTHER_LIQUOR = CarouselFilter.MOTHER_LIQUOR
    WASH_FILTRATE = CarouselFilter.WASH_FILTRATE
    VAPOUR = CarouselFilter.VAPOUR
    DRYING_GAS = CarouselFilter.DRYING_GAS

    _Phases = None

    def __init__(self, steps, chamber_diam, start_time=0.0, valve_time=1.0,
                 gate_feed=True, alpha=None, resist_medium=1e10,
                 porosity=0.4, sat_inf=None, p_thresh=None,
                 separate_wash_filtrate=True, gate_wash=True, hm_a=None,
                 lod_critical=0.02, lod_equilibrium=0.0, drying_gas=None,
                 axial_cells=None, deliquoring_pressure='full',
                 axial_stretch=1.2, fouling=None, **kwargs):

        self.schedule = StepSchedule(steps, start_time, valve_time)
        self.steps = self.schedule.steps
        self.step_names = [s.name for s in self.steps]
        self.step_receivers = CarouselFilter._assign_receivers(
            self.steps, separate_wash_filtrate)
        self.receiver_names = list(dict.fromkeys(self.step_receivers))
        if any(s.drying for s in self.steps):
            self.receiver_names.append(self.VAPOUR)

        self.hm_a = hm_a
        self.lod_critical = float(lod_critical)
        self.lod_equilibrium = float(lod_equilibrium)
        if not 0 <= self.lod_equilibrium < self.lod_critical < 1:
            raise ValueError('Need 0 <= lod_equilibrium < lod_critical < 1.')
        self.drying_gas = {**self.DRYING_GAS, **(drying_gas or {})}
        self.axial_cells = axial_cells
        self.deliquoring_pressure = deliquoring_pressure
        self.axial_stretch = axial_stretch
        if isinstance(fouling, dict):
            fouling = Fouling(**fouling)
        if fouling is not None and not isinstance(fouling, Fouling):
            raise TypeError('fouling is None, a Fouling or a dict.')
        self.fouling = fouling

        self.chamber_diam = float(chamber_diam)
        self.area = np.pi / 4 * self.chamber_diam ** 2
        self.gate_feed = bool(gate_feed)
        self.gate_wash = bool(gate_wash)
        self.alpha_spec = alpha
        self.r_medium = resist_medium
        self.porosity = float(porosity)
        if not 0 < self.porosity < 1:
            raise ValueError('porosity must lie in (0, 1).')
        self.sat_inf_spec = sat_inf
        self.p_thresh_spec = p_thresh
        self.dP_ref = max(s.deltaP for s in self.steps) or 1.0

        self._feed_streams = []
        self._wash_stream = None
        self._wash_index = None
        self._resuspend_stream = None
        self._resuspend_index = None
        self._feed_temp = None
        self._cake = None
        self._initialised = False
        self._cake_stream = None
        self._filtrate_streams = None
        self._reference = None
        self.cycle_log = []

        kwargs.setdefault('isothermal', True)
        if kwargs.get('controller') is None:
            kwargs['controller'] = Controller()
        phases = kwargs.pop('Phases', None)
        super().__init__(**kwargs)
        if self.basis != 'mass_j':
            raise ValueError("NutscheFilter works on basis='mass_j'.")
        if phases is not None:
            self.Phases = phases

    # Plumbing that does not depend on the carousel's stations: phases and
    # outlet connections, stream building, the two inlets, the drying
    # constants and the outlet resolution.
    default_diff_states_from_phases = (
        CarouselFilter.default_diff_states_from_phases)
    configure_default_connections = (
        CarouselFilter.configure_default_connections)
    Inlet = CarouselFilter.Inlet
    WashInlet = CarouselFilter.WashInlet
    Outlet = CarouselFilter.Outlet
    cake = CarouselFilter.cake
    vapour_index = CarouselFilter.vapour_index
    fstates_di = CarouselFilter.fstates_di
    @property
    def ResuspendInlet(self):
        return self._resuspend_stream

    @ResuspendInlet.setter
    def ResuspendInlet(self, stream):
        """The liquid a ``resuspend`` step runs onto the cake."""
        self._resuspend_stream = stream
        self._rebuild_inlets()

    def _rebuild_inlets(self):
        """The slurry feeds, then the wash and the resuspension liquid."""
        streams = list(self._feed_streams)
        self._wash_index = self._resuspend_index = None

        for name in ('_wash_stream', '_resuspend_stream'):
            stream = getattr(self, name)
            if stream is not None:
                setattr(self, name.replace('_stream', '_index'),
                        len(streams))
                streams.append(stream)

        self._create_default_connections('inlet_connections', streams)

        for stream in self._feed_streams:
            phases = (stream.Phases if isinstance(stream, MixedStream)
                      else [stream])
            for phase in phases:
                if phase.phase_family == 'liquid':
                    self._feed_temp = float(phase.temp)
                    return

    def _set_boundary(self, resolved):
        """Sort the resolved inlets into slurry feed, wash and resuspension.

        Anything that is not the wash or the resuspension connection is a
        slurry feed, so a ConcurrentVessel link that adds its own connection
        feeds the chamber.
        """
        cake = self._cake
        bnd = cake.empty_boundary(cake.num_bins, cake.num_species)
        liquid_only = {self._wash_index: 'wash_flow',
                       self._resuspend_index: 'resuspend_flow'}
        liquid_only.pop(None, None)

        for index, connection in enumerate(resolved):

            key = liquid_only.get(index)
            if key is not None:
                for transfer in connection:
                    if transfer.mapping.sink_phaseref.phase_type != 'liquid':
                        raise ValueError(f'The {key.split("_")[0]} stream '
                                         'must be liquid.')
                    bnd[key] = bnd[key] + np.asarray(transfer.species_flow,
                                                     dtype=float)
                continue

            # Crystal density is per m3 of the whole slurry.
            slurry_vol_flow = sum(float(t.vol_flow or 0.0)
                                  for t in connection)

            for transfer in connection:
                kind = transfer.mapping.sink_phaseref.phase_type
                if kind == 'liquid':
                    bnd['liquid_flow'] = bnd['liquid_flow'] + np.asarray(
                        transfer.species_flow, dtype=float)
                elif kind == 'solid':
                    mechanism = _mechanism_of(transfer.stream_phase)
                    if mechanism is not None:
                        bnd['crystal_flow'] = (
                            bnd['crystal_flow'] + slurry_vol_flow
                            * np.asarray(mechanism.distrib, dtype=float))

        cake.boundary = bnd
    add_inlet_terms = CarouselFilter.add_inlet_terms
    add_outlet_terms = CarouselFilter.add_outlet_terms
    _resolve_outlets = CarouselFilter._resolve_outlets
    _outlet_fields = CarouselFilter._outlet_fields
    _slurry_flow = CarouselFilter._slurry_flow
    _drying_constants = CarouselFilter._drying_constants

    def _post_set_phases(self):
        liquids = [p for p in self.Phases if p.phase_family == 'liquid']
        solids = [p for p in self.Phases if p.phase_family == 'solid']
        if len(liquids) != 1 or len(solids) != 1:
            raise ValueError('NutscheFilter needs exactly one liquid and one '
                             'solid phase: they set the species list and the '
                             'size grid.')
        if _mechanism_of(solids[0]) is None:
            raise ValueError('The solid phase needs a OneDFVMMechanism: the '
                             'filter carries the crystal size distribution '
                             'on its grid.')
        super()._post_set_phases()

        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        self._cake = NutscheCakeMechanism(
            owning_phase=liquid, x_grid=_mechanism_of(solid).x_grid,
            num_species=liquid.num_species, schedule=self.schedule,
            step_receivers=[self.receiver_names.index(r)
                            for r in self.step_receivers],
            num_receivers=len(self.receiver_names),
            constants=self.charge_constants, axial_cells=self.axial_cells,
            deliquoring_pressure=self.deliquoring_pressure,
            axial_stretch=self.axial_stretch)
        self._initialised = False
        self.intraphase_processes = [
            IntraPhaseProcess(phaseref=LIQUID_REF, mechanism=self._cake)]

    # ---------------- feeds and constants ----------------

    def _slurry_connections(self):
        """Every inlet but the wash and the resuspension, linked ones
        included."""
        added = {self._wash_index, self._resuspend_index}
        return [c for i, c in enumerate(self.inlet_connections)
                if i not in added]

    def _feed_phases(self):
        return [p for c in self._slurry_connections() for p in c.stream]

    def get_default_temperature(self):
        for phase in self._feed_phases():
            if phase.phase_family == 'liquid':
                return float(phase.temp)
        return super().get_default_temperature()

    def feed_opening(self, time):
        return self.schedule.feed_opening(time)

    def compile_structure(self):
        if self._cake is None:
            raise ValueError('Set Phases before solving.')
        if not self._slurry_connections():
            raise ValueError('The filter has no feed; set Inlet or use '
                             'switch_feed.')
        if self._wash_stream is not None and not any(
                s.wash for s in self.steps):
            raise ValueError('A WashInlet was given but no step has '
                             'wash=True.')
        if self._resuspend_stream is None and any(
                s.resuspend and not s.dissolution_rate for s in self.steps):
            raise ValueError('A resuspend step adds no liquid and dissolves '
                             'nothing: set ResuspendInlet, or give the step '
                             'a dissolution_rate.')

        self._set_constants()
        if not self._initialised:
            self._cake.set_empty()
            self.cycle_log = []
            self._initialised = True
        super().compile_structure()

    def reset_filter(self):
        """Start empty at t = 0 on the next solve."""
        self._initialised = False
        self.elapsed_time = 0

    def _set_constants(self):
        cake = self._cake
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        pbm = _mechanism_of(solid)
        liquid = next((p for p in self._feed_phases()
                       if p.phase_family == 'liquid'),
                      self.Phases.get_phase_from_ref(LIQUID_REF))

        cake.area = self.area
        cake.rho_solid = float(pbm.getDensity())
        cake.kv = float(pbm.kv)
        cake.rho_liquid = float(np.mean(liquid.getDensity()))
        cake.visc = float(np.mean(liquid.getViscosityMix()))
        cake.r_medium = float(self.r_medium)
        cake.fouling = self.fouling
        cake.porosity = self.porosity
        cake.gate_wash = self.gate_wash
        cake.gate_feed = self.gate_feed
        cake.feed_temp = float(self.get_default_temperature())
        cake.vapour_index = self.vapour_index
        cake.drying = (self._drying_constants(liquid, solid)
                       if self.vapour_index is not None else None)
        # Redissolution: what the crystals are made of, and which species a
        # resuspend step's solubility is per kg of.
        cake.solid_frac = np.asarray(solid.mass_frac, dtype=float)
        names = list(liquid.name_species)
        solvent = (self._resuspend_stream.name_solv
                   if self._resuspend_stream is not None else liquid.name_solv)
        cake.solvent_index = (names.index(solvent) if solvent in names else
                              int(np.argmax(liquid.mass_frac)))
        self.surf_tens = float(np.mean(liquid.getSurfTension()))

        # For an empty chamber; only has to be finite.
        template = np.exp(-0.5 * ((cake.x_grid - cake.x_grid.mean())
                                  / np.ptp(cake.x_grid) * 6) ** 2)
        self._reference = None
        self._reference = self.charge_constants(
            template * 1.0 / float(cake.solids_per_area(template)))

    def charge_constants(self, crystals):
        """(alpha, sat_inf, p_thresh) of ``crystals`` [#/um]."""
        specs = (self.alpha_spec, self.sat_inf_spec, self.p_thresh_spec)
        specs = [float(s(self.dP_ref)) if callable(s) else s for s in specs]
        if all(s is not None for s in specs):
            return tuple(float(s) for s in specs)

        cake = self._cake
        eps, x_grid = self.porosity, cake.x_grid
        per_area = float(cake.solids_per_area(crystals)) / self.area
        if per_area < cake.MIN_SOLIDS and self._reference is not None:
            return self._reference

        alpha, sat_inf, p_thresh = specs
        x_m = x_grid * 1e-6
        if alpha is None:
            alpha = get_alpha(
                SimpleNamespace(distrib=crystals, x_distrib=x_grid,
                                getDensity=lambda: cake.rho_solid),
                porosity=eps, sphericity=1, rho_sol=cake.rho_solid)
        number = trapezoidal_rule(x_m, crystals)
        if sat_inf is None:
            height = per_area / (cake.rho_solid * (1 - eps))
            sat_inf = get_sat_inf(x_m, crystals, self.dP_ref, eps, height,
                                  number, (self.surf_tens, cake.rho_liquid))
        if p_thresh is None:
            p_local = 4.6 * (1 - eps) * self.surf_tens / eps / x_m
            p_thresh = trapezoidal_rule(x_m, p_local * crystals) / number
        if not 0 <= sat_inf < 1:
            raise ValueError('sat_inf must lie in [0, 1).')
        return float(alpha), float(sat_inf), float(p_thresh)

    # ---------------- solving ----------------

    @property
    def max_step(self):
        """Largest solver step that cannot jump over a step [s]."""
        shortest = float(self.schedule.durations.min())
        if self.schedule.start_time > 0:
            shortest = min(shortest, self.schedule.start_time)
        return 0.5 * shortest

    def configure_solver(self):
        if isinstance(self.integrator, ScipyBackend):
            if 'max_step' not in self.integrator.options:
                self.integrator.options.setdefault('maxh', self.max_step)
            self.integrator.options.setdefault(
                'jac_sparsity', csr_matrix(self.jacobian_pattern()))
        else:
            limit = self.integrator.options.get('maxh')
            if limit is None or limit > self.max_step:
                self.integrator.options['maxh'] = self.max_step
        self.integrator.set_linear_solver('dense')

    def jacobian_pattern(self):
        """0/1 pattern of d(rates)/d(states): the chamber is dense, and
        nothing depends on the run totals."""
        dim = self.solver_state_collection.dim
        pattern = np.ones((dim, dim), dtype=np.int8)
        cake = self._cake
        unused = [cake.COLLECTED, cake.FED, cake.WASH_USED, cake.SOLIDS_FED,
                  cake.SOLIDS_OUT, cake.RESUSPEND_USED, cake.DISSOLVED]
        for name in unused:
            pattern[:, self.solver_state_collection.slices[
                StateKey(name, LIQUID_REF)]] = 0
        return pattern

    def resolve_inlets(self, completed_state, operating_conditions,
                       inlet_inputs=None):
        resolved = super().resolve_inlets(completed_state,
                                          operating_conditions, inlet_inputs)
        self._set_boundary(resolved)
        return resolved

    def complete_state(self, state, time):
        if self._cake is not None:
            self._cake.now = float(time)      # _resolve_outlets gets no time
        return super().complete_state(state, time)

    def update_final_state(self, solver_history):
        final_state = super().update_final_state(solver_history)
        self._cake.update_state(final_state)
        return final_state

    def update_final_conditions(self, completed_state, time, solver_history,
                                output_history):
        super().update_final_conditions(completed_state, time,
                                        solver_history, output_history)
        self._cake.now = float(np.asarray(time).reshape(-1)[-1])
        self._build_outlet_streams(completed_state)

    def build_dynamic_result(self, time, solver_history, output_history,
                             *args, **kwargs):
        self._log_cakes(np.asarray(time, float).reshape(-1), solver_history)
        return super().build_dynamic_result(time, solver_history,
                                            output_history, *args, **kwargs)

    _build_outlet_streams = CarouselFilter._build_outlet_streams

    def _log_cakes(self, time, states):
        """What each discharge step in this solve sent out, from the run
        totals (so independent of the output grid up to its spacing), and
        what each clean step did to the cloth."""
        cake = self._cake

        def history(name):
            return np.asarray(states[StateKey(name, LIQUID_REF)],
                              dtype=float).reshape(time.size, -1)

        def span(start, end):
            """Indices just before the step and at its end."""
            return (max(int(np.searchsorted(time, start + 1e-9, 'right')) - 1,
                        0),
                    min(int(np.searchsorted(time, end - 1e-9)), time.size - 1))

        ns = cake.num_species
        liquid = history(cake.COLLECTED)[:, -ns:]
        solids = history(cake.SOLIDS_OUT)[:, 0]
        dissolved = history(cake.DISSOLVED)[:, 0]
        cloth = history(cake.CLOTH)[:, 0]

        # Each cycle's clean step, so a discharge can report the cloth it
        # left behind and the cleaning that followed.
        cleans = {cycle: span(start, end) for cycle, start, end
                  in self.schedule.windows(time[-1], 'clean')}

        previous_end = max(float(self.schedule.start_time), float(time[0]))

        for cycle, start, end in self.schedule.windows(time[-1], 'discharge'):
            # First cycles of a continued solve are already logged.
            if start < time[0] - 1e-9:
                continue
            a, b = span(start, end)
            # Dissolution happens in the resuspend step, so it is counted
            # over everything since the last discharge, not over this step.
            since = span(previous_end, end)[0]
            previous_end = end
            out_l, out_s = liquid[b] - liquid[a], solids[b] - solids[a]
            total = out_l.sum() + out_s
            clean = cleans.get(cycle)
            self.cycle_log.append({
                'cycle': cycle, 'time': end,
                'discharged_liquid': out_l, 'discharged_solids': out_s,
                'lod': out_l.sum() / total if total > 0 else 0.0,
                'dissolved': float(dissolved[b] - dissolved[since]),
                'discharged_temp': float(history(cake.TEMP)[a, 0]),
                'cloth_at_discharge': float(cloth[a]),
                # Unchanged by the discharge itself: only a clean step moves
                # it, and None when this cycle has no clean step.
                'cloth_after_discharge': float(cloth[b]),
                'cloth_after_clean': (None if clean is None
                                      else float(cloth[clean[1]]))})

    # ---------------- results ----------------

    OUTPUTS = (
        ('step', 1, '-'),                    # index in steps, -1 idle
        ('feed_valve', 1, '-'),
        ('pressure_drop', 1, 'Pa'),
        ('cake_solids', 1, 'kg/m2'),
        ('cake_height', 1, 'm'),
        ('liquid_per_area', 1, 'kg/m2'),
        ('saturation', 1, '-'),
        ('chamber_lod', 1, '-'),
        ('filtrate_flux', 1, 'm3/(m2 s)'),
        ('cloth_resistance', 1, '1/m'),
        ('drying_gas_flow', 1, 'kg/s'),
        ('cake_vol_flow', 1, 'm3/s'),
        ('cake_mole_conc', 'species', 'kmol/m3'),
        ('cake_distrib', 'bins', '#/(um m3 slurry)'),
        ('cake_solid_mass_flow', 1, 'kg/s'),
        ('cake_liquid_mass_flow', 1, 'kg/s'),
        ('cake_temp', 1, 'K'),
    )

    def define_output_states(self, overwrite=False):
        super().define_output_states(overwrite)
        states = self.output_state_collection.states
        for key in [k for k in states if k.name in (
                'mole_conc', 'vessel_vol', 'Total_m_in_vessel',
                'outlet_vol_flow')]:
            states.pop(key)
        if self._cake is None:
            return

        specs = list(self.OUTPUTS)
        if self._cake.axial:
            specs.append(('layer_saturation', self._cake.num_cells, '-'))
        for name in self.receiver_names:
            specs += [(name + '_mass_flow', 1, 'kg/s'),
                      (name + '_mass_frac', 'species', '-')]
        dims = {'species': self._cake.num_species,
                'bins': self._cake.num_bins}
        index = {'species': list(self.Phases.name_species),
                 'bins': list(self._cake.x_grid)}

        for name, dim, units in specs:
            def compute(state_var, time, completed_state, context,
                        resolved_inlets=None, resolved_outlets=None,
                        operating_conditions=None, _name=name):
                context._cake.now = float(time)
                return context.output_value(_name, completed_state)

            self.output_state_collection.add(StateVariable(
                name=name, dim=dims.get(dim, dim), units=units,
                state_type='post', index=index.get(dim),
                compute_value=compute), overwrite=True)

    def output_value(self, name, completed_state):
        cake = self._cake
        prof = cake.profiles(completed_state, LIQUID_REF)
        now = prof['now']
        w, held = float(prof['w'][0]), float(prof['liquid_mass'][0])
        empty = w <= cake.MIN_SOLIDS

        for r, receiver in enumerate(self.receiver_names):
            flow = prof['receiver_liquid_flow'][r]
            if name == receiver + '_mass_flow':
                return float(flow.sum())
            if name == receiver + '_mass_frac':
                return flow / flow.sum() if flow.sum() > 0 else 0.0 * flow

        liquid_flow = prof['cake_liquid_flow']
        vol_liquid = float(liquid_flow.sum()) / cake.rho_liquid
        vol_slurry = vol_liquid + prof['cake_solid_mass_flow'] / cake.rho_solid
        mw = np.asarray(self.Phases.get_phase_from_ref(LIQUID_REF).mw)
        values = {
            'step': lambda: float(now.index),
            'feed_valve': lambda: now.feed,
            'pressure_drop': lambda: now.deltaP,
            'cake_solids': lambda: w,
            'cake_height': lambda: w / (cake.rho_solid * (1 - cake.porosity)),
            'liquid_per_area': lambda: held,
            # Meaningless without a cake, so 0 there.
            'saturation': lambda: (0.0 if empty
                                   else float(prof['saturation'][0])),
            'chamber_lod': lambda: 0.0 if empty else held / (held + w),
            'filtrate_flux': lambda: float(prof['flux'][0]),
            'cloth_resistance': lambda: prof['cloth'],
            'drying_gas_flow': lambda: prof['gas_flow'],
            'cake_vol_flow': lambda: vol_slurry,
            'cake_mole_conc': lambda: (liquid_flow / mw / vol_liquid
                                       if vol_liquid > 0
                                       else np.zeros(cake.num_species)),
            'cake_distrib': lambda: (prof['cake_crystal_flow'] / vol_slurry
                                     if vol_slurry > 0
                                     else np.zeros(cake.num_bins)),
            'cake_solid_mass_flow': lambda: prof['cake_solid_mass_flow'],
            'cake_liquid_mass_flow': lambda: float(liquid_flow.sum()),
            'cake_temp': lambda: prof['temp'],
            'layer_saturation': lambda: prof['cell_saturation'][0],
        }
        return values[name]()

    def plot_profiles(self, mark_steps=True, **fig_kwargs):
        """
        Plot representative profiles for the nutsche filter. For a more
        flexible plotting interface, see plot_function in the
        PharmaPy.Plotting module.

        Parameters
        ----------
        mark_steps : bool (optional, default = True)
            Shade every discharge step and mark every clean step, so the
            cycle can be read off the time axis.
        **fig_kwargs : keyword arguments to plt.subplots()
            named arguments passed to the plotting functions. A typical field
            is 'figsize', passed as a (width, height) tuple.

        Returns
        -------
        fig : TYPE
            fig object.
        ax : numpy array or array
            ax object or array of objects.

        """
        receivers = self.receiver_names

        states_plot = (receivers[0] + '_mass_flow', 'cake_solids',
                       'chamber_lod', 'saturation', 'cloth_resistance')
        figmap = (0, 1, 1, 2, 3)
        ylabels = ('m_filtrate', 'w_cake', 'LOD', 'S', 'R_m')
        titles = ['Filtrate', 'Cake', 'Cake saturation', 'Cloth resistance']

        if self.vapour_index is not None:
            states_plot += ('cake_temp',)
            figmap += (len(titles),)
            ylabels += ('T',)
            titles.append('Chamber temperature')

        states_plot += ('feed_valve',)
        figmap += (len(titles),)
        ylabels += ('x_feed',)
        titles.append('Feed valve')

        ncols = fig_kwargs.pop('ncols', 3)
        nrows = fig_kwargs.pop('nrows', -(-len(titles) // ncols))

        fig, ax = plot_function(self, states_plot, fig_map=figmap,
                                nrows=nrows, ncols=ncols, ylabels=ylabels,
                                **fig_kwargs)
        ax = np.atleast_1d(ax)
        flat = ax.flatten()

        # One line per filtrate receiver, as the carousel does.
        time = self.result.time
        for k, name in enumerate(receivers[1:], start=1):
            flat[0].plot(time, getattr(self.result, name + '_mass_flow'),
                         '--', color=plt.cm.tab10(k))
        if len(receivers) > 1:
            flat[0].legend(receivers, loc='best')

        # S > 1 is liquid standing on the cake, not a saturated cake.
        sat = flat[figmap[states_plot.index('saturation')]]
        if np.max(self.result.saturation) > 1.0:
            sat.axhline(1.0, color='k', lw=0.8, alpha=0.4, zorder=0)

        for axis, title in zip(flat, titles):
            axis.set_title(title)
            axis.set_xlabel('time (s)')
            axis.xaxis.set_minor_locator(AutoMinorLocator(2))
            if mark_steps:
                self._mark_steps(axis, float(time[-1]))

        for axis in flat[len(titles):]:      # leftover of the subplot grid
            axis.remove()

        fig.tight_layout()

        return fig, ax

    def _mark_steps(self, axis, end):
        """Shade the discharge steps and mark the clean steps."""
        for _, start, stop in self.schedule.windows(end, 'discharge'):
            axis.axvspan(start, stop, color='0.5', alpha=0.15, lw=0,
                         zorder=0)
        for _, start, stop in self.schedule.windows(end, 'clean'):
            axis.axvline(0.5 * (start + stop), color='0.4', lw=1.0, ls=':',
                         zorder=0)

    def inventory(self):
        """Run totals and what the chamber holds now [kg]."""
        cake = self._cake

        def get(name):
            return np.atleast_1d(np.asarray(getattr(cake, name), float))

        ns = cake.num_species
        collected = get(cake.COLLECTED).reshape(-1, ns)
        chamber = self.area * (get(cake.LIQUID).reshape(-1, ns).sum(axis=0)
                               + get(cake.POOL))
        dissolved = float(get(cake.DISSOLVED)[0])
        return {
            'liquid_fed': get(cake.FED), 'wash_used': get(cake.WASH_USED),
            'resuspend_used': get(cake.RESUSPEND_USED),
            'chamber_liquid': chamber,
            'receiver_liquid': dict(zip(self.receiver_names, collected)),
            'discharged_liquid': collected[-1],
            'solids_fed': float(get(cake.SOLIDS_FED)[0]),
            'chamber_solids': self.area * float(
                cake.solids_per_area(get(cake.CRYSTALS))),
            'discharged_solids': float(get(cake.SOLIDS_OUT)[0]),
            # Crystals redissolved into the liquid by the resuspend steps.
            'dissolved': dissolved,
            'dissolved_liquid': dissolved * cake.solid_frac,
        }

    def balance_errors(self):
        """Relative closure of (liquid, solids) over the run.

        Redissolved crystals leave the solids and join the liquid, so they
        are a source on one side and a sink on the other.
        """
        inv = self.inventory()
        fed = (inv['liquid_fed'] + inv['wash_used'] + inv['resuspend_used']
               + inv['dissolved_liquid'])
        held = (inv['chamber_liquid'] + inv['discharged_liquid']
                + sum(inv['receiver_liquid'].values()))
        solids = (inv['chamber_solids'] + inv['discharged_solids']
                  + inv['dissolved'])
        return (float(np.abs(held - fed).max() / max(fed.sum(), 1e-300)),
                abs(solids - inv['solids_fed'])
                / max(inv['solids_fed'], 1e-300))


# ----------------------------------------------------------------------
# One feed, several filters
# ----------------------------------------------------------------------

class SwitchedInlet(CoupledInlet):
    """A coupled inlet whose share of the source's flow is its filter's feed
    valve opening."""

    def __init__(self, source, schedule, fraction):
        super().__init__(source, fraction)
        self.schedule = schedule

    def evaluate_inputs(self, time):
        if self.frozen is None:
            values = self.source.outlet_values()
            values['vol_flow'] = (values['vol_flow']
                                  * self.schedule.feed_opening(time))
            self.last_served = self.physical(values)
        else:
            self.last_served = self.frozen
        return {name: value.copy() if isinstance(value, np.ndarray) else value
                for name, value in self.last_served.items()}

    def __deepcopy__(self, memo):
        # As CoupledInlet: the source only ever follows into a joint copy.
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            copied.__dict__[name] = (
                memo.get(id(value)) if name == 'source'
                else copy.deepcopy(value, memo))
        return copied


def switch_feed(vessel, source, filters):
    """
    Send ``source``'s outlet to whichever of ``filters`` is filling.

    ``vessel`` is a ConcurrentVessel holding the members named. The filters'
    feed valves must add up to one at all times, or slurry would be lost or
    made up: the schedules are checked here. N filters with equal cycles
    need a fill of cycle / N and start times 0, cycle / N, 2 cycle / N, ...
    Returns the links.
    """
    units = [vessel.members[name] for name in filters]
    schedules = [u.schedule for u in units]
    check_switching(schedules, filters)

    links = []
    for name, unit in zip(filters, units):
        link = vessel.add_link(StreamLink(source, name,
                                          fraction=1.0 / len(units)))
        coupling = SwitchedInlet(vessel.members[source], unit.schedule,
                                 link.fraction)
        for phase in unit.inlet_connections[link.inlet_index].stream:
            phase.DynamicInlet = coupling
        link.coupling = coupling
        unit.gate_feed = False
        links.append(link)
    return links


def concurrent_sparsity(vessel):
    """
    Jacobian sparsity of a ConcurrentVessel, for ScipyBackend.

    A member's rates depend on its own states and on those of the members
    upstream of it, so parallel filters share finite-difference columns. Not
    valid when a controller reads a member that does not feed its own.

        vessel.integrator.options['jac_sparsity'] = concurrent_sparsity(vessel)
    """
    vessel.compile_structure()
    upstream = {name: {name} for name in vessel.members}
    for _ in vessel.members:
        for link in vessel.links:
            upstream[link.sink] |= upstream[link.source]

    dim = vessel.solver_state_collection.dim
    pattern = np.zeros((dim, dim), dtype=np.int8)
    for sink, sources in upstream.items():
        for source in sources:
            unit = vessel.members[source]
            rows, cols = (vessel._member_slices[n] for n in (sink, source))
            block = np.ones((rows.stop - rows.start, cols.stop - cols.start),
                            dtype=np.int8)
            if source == sink and isinstance(unit, NutscheFilter):
                block = unit.jacobian_pattern()
            pattern[rows, cols] = block
    return csr_matrix(pattern)


def check_switching(schedules, names=None):
    """Raise unless exactly one filter's worth of feed valve is always open."""
    cycles = {round(s.cycle_time, 9) for s in schedules}
    if len(cycles) > 1:
        raise ValueError(f'The filters need equal cycle times, got '
                         f'{sorted(cycles)} s.')
    if len({s.valve_time for s in schedules}) > 1:
        raise ValueError('The filters need the same valve_time.')
    horizon = max(s.start_time for s in schedules) + 2 * max(cycles)
    edges = {0.0}
    for s in schedules:
        for c in range(int(horizon / s.cycle_time) + 1):
            edges.update(s.start_time + c * s.cycle_time
                         + np.concatenate([[0.0], s.ends]))
    v = schedules[0].valve_time
    for edge in sorted(edges):
        for t in edge + v * np.array([1e-6, 0.25, 0.5, 0.75, 1.0]):
            total = sum(s.feed_opening(t) for s in schedules)
            if abs(total - 1.0) > 1e-5:
                raise ValueError(
                    f'At t = {t:.6g} s the feed valves of '
                    f'{names or "the filters"} add up to {total:.3g}, not 1. '
                    'Each filter must start filling exactly when another '
                    'stops.')
