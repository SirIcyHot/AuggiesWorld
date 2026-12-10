# -*- coding: utf-8 -*-
"""
Indexing carousel filter on the MultiPhaseVessel architecture.

A carousel has N chambers sitting at N fixed stations. Every cycle time T the
carousel indexes: each chamber moves one station on, the chamber at the last
station discharges its cake, and the chamber arriving at the first station is
charged with fresh slurry. A station is configured by its pressure drop and
whether it receives wash liquid, so the usual sequences (charge and filter,
wash, deliquor, discharge) are all expressed the same way.

This module is self-contained: it depends on PharmaPy only. The cake physics
is a lumped (depth-averaged) model.

Model
-----
Each chamber stands still during a cycle and moves one whole station at each
index. Every station s carries, per m2 of chamber area A:

    n_s,k  crystal number density    [#/(um m2)]   (constant within a cycle)
    m_s,j  liquid mass               [kg/m2]       (solver state)
    f_s    cumulative filtrate        [m3/m2]       (solver state)
    c_s    solids per m3 of expressible filtrate of its charge [kg/m3]
           (constant within a cycle)

and within a cycle

    dm_s,j/dt = -rho_L q_s x_s,j + wash_s,j
    df_s/dt   =  q_s

with the filtrate flux q_s from the cake law (two regimes blended at S = 1):

    formation    q = dP_s / (mu (alpha_s w_cake + R_m)),  w_cake = min(w, c f)
    deliquoring  q = S*^3.4 (dP_s - p_th,s)+ / (mu (alpha_s w + R_m))

Feed buffer. The continuous feed is collected over each cycle in a buffer
(two more solver states, the buffer's liquid per species [kg] and crystal
number [#/um]): d(buffer)/dt = feed flow. At the index the buffer becomes the
charge of station 1 and empties. This keeps the inlet continuous, so the unit
takes an upstream trajectory like any other, and it conserves mass exactly.

Rotation. MultiPhaseVessel events can stop a run but not make the state jump,
so `solve_unit` integrates one cycle at a time and applies the index between
cycles:

    cake      <- station N            (spread over the next cycle as a flow)
    station s <- station s - 1        for s = N .. 2
    station 1 <- buffer / A,  f = 0
    buffer    <- 0

Cake discharge. The cake leaves once per cycle; it is published as that mass
spread evenly over the following cycle (a discharge hopper), so the cake
outlet is a continuous trajectory and is exact per cycle.

Wash. The wash stream (``WashInlet``) is split evenly over the wash stations
by area; the liquid in a chamber is well mixed, so this is dilution washing.
The wash is gated on occupancy (``gate_wash``): a wash station whose chamber
is still empty at start-up gets none, and while no wash station holds a cake
the wash is not drawn at all; the ``wash_used`` state records what was.

Filtrate receivers. Each station drains into a named receiver, and each
receiver is its own liquid outlet. By default the stations before the first
wash station feed ``'filtrate'`` (the mother liquor) and the first wash
station and those after it feed ``'wash_filtrate'``; ``Station(receiver=...)``
overrides this per station, and ``separate_wash_filtrate=False`` sends every
unassigned station to ``'filtrate'``.

Constants. alpha, S_inf and p_th are computed per charge from that charge's
own crystal size distribution (unless given), and travel with the chamber.

Assumptions worth knowing
-------------------------
- Isothermal; temperature is the feed's.
- Liquid density, viscosity and surface tension are constants taken from the
  feed liquid at compile time.
- Incompressible cake, uniform porosity; no crystals pass the cloth.
- Depth-lumped cake: deliquoring is not depth-resolved and the wash dilutes
  rather than displaces.

Units
-----
Length [m], size [um], pressure [Pa], mass [kg], time [s].
"""

import copy
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from scipy.sparse import lil_matrix

from PharmaPy.CakePhysics import get_alpha, get_sat_inf
from PharmaPy.Commons import trapezoidal_rule
from PharmaPy.DataClasses import (IntraPhaseProcess, PhaseMapping, PhaseRef,
                                  ResolvedPhaseTransfer,
                                  ResolvedStreamConnection, StateKey,
                                  StateVariable, StreamConditions,
                                  StreamConnection, TransferResult)
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Mechanisms import Mechanism, OneDFVMMechanism
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import SolidPhase
from PharmaPy.Plotting import plot_function
from PharmaPy.ProcessControl_Refactored import Controller
from PharmaPy.Results import DynamicResult
from PharmaPy.Streams_Refactored import LiquidStream

# A micron-based third moment times this is m**3.
VOLUME_UNIT_FACTOR = 1e-18

LIQUID_REF = PhaseRef('liquid', 0)
SOLID_REF = PhaseRef('solid', 0)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _mechanism_of(phase):
    for mechanism in getattr(phase, 'mechanisms', None) or ():
        if isinstance(mechanism, OneDFVMMechanism):
            return mechanism
    return None


def _smooth_min(a, b, width):
    """C1 stand-in for min(a, b); below the true minimum by at most width/2."""
    return 0.5 * (a + b - np.sqrt((a - b) ** 2 + width ** 2))


def _smooth_step(s):
    """0 for s <= 0, 1 for s >= 1, cubic (C1) in between."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@dataclass
class Station:
    """One carousel station.

    Parameters
    ----------
    name : str
        A label, used in the results.
    deltaP : float
        Pressure drop across cake and cloth at this station [Pa]. Zero for a
        station that only holds the chamber (e.g. the discharge station).
    wash : bool
        Whether the station receives a share of the wash stream.
    receiver : str, optional
        The filtrate receiver this station drains into; every distinct
        receiver is its own outlet stream. When omitted, stations before the
        first wash station drain into ``'filtrate'`` (mother liquor) and the
        first wash station and every station after it into
        ``'wash_filtrate'`` (see `CarouselFilter`).
    """

    name: str
    deltaP: float = 0.0
    wash: bool = False
    receiver: str = None


@dataclass
class SlurryFlow:
    """A slurry as absolute flows, used to build the outlet streams."""

    path_thermo: str
    name_species: list
    temp: float
    liquid_mass_j: np.ndarray
    name_solv: str = None
    x_grid: np.ndarray = None
    crystal_flow: np.ndarray = None
    solid_mass_frac: np.ndarray = None
    solid_density: float = None
    kv: float = 1.0
    target_components: object = None
    solvent_name: str = None
    dx: object = field(default=None, repr=False)

    def __post_init__(self):
        self.liquid_mass_j = np.asarray(self.liquid_mass_j, dtype=float)

        if self.x_grid is not None:
            self.x_grid = np.asarray(self.x_grid, dtype=float)
            self.crystal_flow = np.asarray(self.crystal_flow, dtype=float)
            if self.dx is None:
                self.dx = OneDFVMMechanism._cell_widths(self.x_grid)

    @property
    def has_solids(self):
        return self.x_grid is not None

    @property
    def liquid_mass_flow(self):
        return float(np.sum(self.liquid_mass_j))

    @property
    def solid_mass_flow(self):
        if not self.has_solids:
            return 0.0
        mu_3 = np.sum(self.crystal_flow * self.x_grid ** 3 * self.dx)
        return float(self.solid_density * self.kv * mu_3
                     * VOLUME_UNIT_FACTOR)


def stream_from_flow(flow, include_solid=None):
    """A `SlurryFlow` as a PharmaPy `MixedStream`.

    Each phase's ``vol_flow`` is its own share and the crystal density is per
    m3 of the whole stream, the convention `MultiPhaseVessel` reads a static
    slurry feed with, so a vessel fed this stream reads back exactly this
    crystal flow.
    """
    if include_solid is None:
        include_solid = flow.has_solids and flow.solid_mass_flow > 0

    liquid_mass = flow.liquid_mass_flow
    num_species = len(flow.name_species)

    if liquid_mass > 0:
        mass_frac = flow.liquid_mass_j / liquid_mass
    else:
        mass_frac = np.zeros(num_species)
        solv = (flow.name_species.index(flow.name_solv)
                if flow.name_solv in flow.name_species else -1)
        mass_frac[solv] = 1.0

    liquid = LiquidStream(flow.path_thermo, mass_flow=liquid_mass,
                          mass_frac=mass_frac, temp=flow.temp,
                          name_solv=flow.name_solv, verbose=False)

    if not include_solid:
        return MixedStream([liquid])

    solid_vol_flow = flow.solid_mass_flow / flow.solid_density
    slurry_vol_flow = float(liquid.vol_flow) + solid_vol_flow

    density = (flow.crystal_flow / slurry_vol_flow if slurry_vol_flow > 0
               else np.zeros_like(flow.crystal_flow))

    solid_phase = SolidPhase(flow.path_thermo, mass=0,
                             mass_frac=flow.solid_mass_frac, temp=flow.temp,
                             verbose=False)

    target = flow.target_components
    if target is None:
        target = [name for name, frac
                  in zip(flow.name_species, flow.solid_mass_frac) if frac > 0]

    solvent = flow.solvent_name or flow.name_solv
    if solvent is None:
        raise ValueError('The crystal stream needs a solvent name.')

    mechanism = OneDFVMMechanism(
        solid_phase, target_components=target, solvent_name=solvent,
        x_grid=flow.x_grid, distrib_init=density,
        density=flow.solid_density, kv=flow.kv)

    mechanism.slurry_volume = slurry_vol_flow
    solid_phase.mechanisms = mechanism

    return MixedStream([liquid, solid_phase.to_stream()])


# ----------------------------------------------------------------------
# The chambers as a mechanism
# ----------------------------------------------------------------------

class CarouselCakeMechanism(Mechanism):
    """
    The chambers at the stations, plus the feed buffer.

    Solver states are the liquid and cumulative filtrate of every station,
    the filtrate collected so far in each receiver, and the feed buffer. The
    crystals and the per-charge constants of each station are fixed within a
    cycle and are held as attributes; `rotate` moves everything one station
    on.

    ``receiver_matrix`` (receivers x stations, 0/1) says which receiver each
    station drains into; by default all stations drain into one.
    """

    LIQUID = 'station_liquid'
    FILTRATE = 'station_filtrate'
    COLLECTED = 'filtrate_collected'
    BUFFER_LIQUID = 'buffer_liquid'
    BUFFER_CRYSTALS = 'buffer_crystals'
    WASH_USED = 'wash_used'

    PERMEABILITY_EXPONENT = 3.4

    def __init__(self, owning_phase, num_stations, x_grid, num_species,
                 receiver_matrix=None):

        super().__init__()

        self.owning_phase = owning_phase
        self.num_stations = int(num_stations)
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.num_bins = len(self.x_grid)
        self.num_species = int(num_species)

        if receiver_matrix is None:
            receiver_matrix = np.ones((1, self.num_stations))
        self.receiver_matrix = np.asarray(receiver_matrix, dtype=float)
        if (self.receiver_matrix.shape[1] != self.num_stations
                or not np.all(self.receiver_matrix.sum(axis=0) == 1)):
            raise ValueError('Each station must drain into exactly one '
                             'receiver.')
        self.num_receivers = self.receiver_matrix.shape[0]

        self.dx = OneDFVMMechanism._cell_widths(self.x_grid)
        self.x_cubed_dx = self.x_grid ** 3 * self.dx

        ns, nb, nst = self.num_species, self.num_bins, self.num_stations
        nr = self.num_receivers

        setattr(self, self.LIQUID, np.zeros(nst * ns))
        setattr(self, self.FILTRATE, np.zeros(nst))
        setattr(self, self.COLLECTED, np.zeros(nr * ns))
        setattr(self, self.BUFFER_LIQUID, np.zeros(ns))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(nb))
        setattr(self, self.WASH_USED, np.zeros(ns))

        def state(name, dim, units):
            return StateVariable(name=name, dim=dim, units=units,
                                 state_type='diff',
                                 limit_negative_inventory=False)

        self.solver_states = (
            state(self.LIQUID, nst * ns, 'kg/m2'),
            state(self.FILTRATE, nst, 'm3/m2'),
            state(self.COLLECTED, nr * ns, 'kg'),
            state(self.BUFFER_LIQUID, ns, 'kg'),
            state(self.BUFFER_CRYSTALS, nb, '#/um'),
            state(self.WASH_USED, ns, 'kg'),
        )

        self._update_exposed_attributes()

        # Per-station contents fixed within a cycle.
        self.crystals = np.zeros((nst, nb))       # [#/(um m2)]
        self.csolids = np.zeros(nst)              # [kg/m3]
        self.alpha = np.zeros(nst)
        self.sat_inf = np.zeros(nst)
        self.p_thresh = np.zeros(nst)

        # Station settings and constants, filled in by the unit.
        self.deltaP = np.zeros(nst)
        self.wash_mask = np.zeros(nst, dtype=bool)
        self.gate_wash = True
        self.area = None
        self.rho_solid = None
        self.kv = None
        self.rho_liquid = None
        self.visc = None
        self.r_medium = None
        self.porosity = None

        self.switch_width = 0.02
        self.void_floor = 1e-7
        self.cake_min_width = 1e-4

        # Cake discharged at the last index, as a flow over this cycle.
        self.cake_liquid_flow = np.zeros(ns)      # [kg/s]
        self.cake_crystal_flow = np.zeros(nb)     # [#/(um s)]

        self.boundary = self.empty_boundary(nb, ns)

        self._cache = (None, None)

    @staticmethod
    def empty_boundary(num_bins, num_species):
        return {
            'crystal_flow': np.zeros(num_bins),   # into the buffer [#/(um s)]
            'liquid_flow': np.zeros(num_species),  # into the buffer [kg/s]
            'wash_flow': np.zeros(num_species),    # [kg/s]
        }

    def get_overrides(self):
        return {}

    # ---------------- physics ----------------

    def solids_per_area(self, n):
        """Crystal mass [kg/m2] from number densities per m2 (or [kg] from
        absolute numbers): rho_s kv mu_3."""
        return (self.rho_solid * self.kv * VOLUME_UNIT_FACTOR
                * (np.asarray(n) * self.x_cubed_dx).sum(axis=-1))

    def local_physics(self, m, f):
        """Saturation and filtrate flux of every station."""
        eps = self.porosity

        w = self.solids_per_area(self.crystals)
        liquid_mass = m.sum(axis=-1)
        vol_liquid = liquid_mass / self.rho_liquid
        vol_pores = eps * w / (self.rho_solid * (1.0 - eps))

        saturation = vol_liquid / (vol_pores + self.void_floor)

        w_cake = np.maximum(
            _smooth_min(w, self.csolids * f, self.cake_min_width), 0.0)

        q_formation = self.deltaP / (
            self.visc * (self.alpha * w_cake + self.r_medium))

        s_red = np.clip((saturation - self.sat_inf) / (1.0 - self.sat_inf),
                        0.0, 1.0)
        drive = np.maximum(self.deltaP - self.p_thresh, 0.0)
        q_deliquoring = (s_red ** self.PERMEABILITY_EXPONENT * drive
                         / (self.visc * (self.alpha * w + self.r_medium)))

        width = self.switch_width
        blend = _smooth_step((saturation - (1.0 - width)) / (2.0 * width))

        flux = blend * q_formation + (1.0 - blend) * q_deliquoring

        mass_frac = m / np.maximum(liquid_mass, 1e-30)[:, None]

        return {
            'w': w,
            'liquid_mass': liquid_mass,
            'saturation': saturation,
            'flux': flux,
            'filtrate_mass_flux': (self.rho_liquid * flux)[:, None]
            * mass_frac,
        }

    def unpack(self, completed_state, phaseref):

        def get(name):
            return np.asarray(completed_state[StateKey(name, phaseref)],
                              dtype=float)

        return (get(self.LIQUID).reshape(self.num_stations, self.num_species),
                get(self.FILTRATE).reshape(self.num_stations),
                get(self.BUFFER_LIQUID),
                get(self.BUFFER_CRYSTALS))

    def profiles(self, completed_state, phaseref):
        """States, physics and outlet flows, cached per state dict."""
        cached_state, cached = self._cache
        if cached_state is completed_state:
            return cached

        m, f, buf_l, buf_n = self.unpack(completed_state, phaseref)
        prof = self.local_physics(m, f)
        prof.update(m=m, f=f, buffer_liquid=buf_l, buffer_crystals=buf_n)

        # Per receiver [kg/s], (receivers x species), and their total.
        prof['receiver_liquid_flow'] = self.area * (
            self.receiver_matrix @ prof['filtrate_mass_flux'])
        prof['filtrate_liquid_flow'] = prof['receiver_liquid_flow'].sum(
            axis=0)
        prof['cake_liquid_flow'] = self.cake_liquid_flow
        prof['cake_crystal_flow'] = self.cake_crystal_flow
        prof['cake_solid_mass_flow'] = float(
            self.solids_per_area(self.cake_crystal_flow))

        self._cache = (completed_state, prof)
        return prof

    @property
    def occupied(self):
        """Stations whose chamber holds a cake (fixed within a cycle)."""
        return self.crystals.sum(axis=1) > 0

    @property
    def active_wash_mask(self):
        """Wash stations that receive wash this cycle.

        With ``gate_wash`` the wash valve is shut on a station whose chamber
        is empty (the start-up cycles), so the stream is split over the
        occupied wash stations only, and is not drawn at all while none is
        occupied.
        """
        if self.gate_wash:
            return self.wash_mask & self.occupied
        return self.wash_mask

    def wash_per_area(self):
        """Wash [kg/(m2 s)] on each active wash station: split evenly."""
        num_wash = int(self.active_wash_mask.sum())
        if num_wash == 0:
            return np.zeros(self.num_species)
        return self.boundary['wash_flow'] / (num_wash * self.area)

    def wash_drawn(self):
        """Wash taken from the WashInlet now [kg/s]."""
        if not self.active_wash_mask.any():
            return np.zeros(self.num_species)
        return np.asarray(self.boundary['wash_flow'], dtype=float)

    def get_solver_state_rates(self, process, phase, time, completed_state):

        prof = self.profiles(completed_state, process.phaseref)

        dm = -prof['filtrate_mass_flux']
        active = self.active_wash_mask
        if active.any():
            dm = dm.copy()
            dm[active] += self.wash_per_area()

        ref = process.phaseref

        return TransferResult(
            state_rates={
                StateKey(self.LIQUID, ref): dm.reshape(-1),
                StateKey(self.FILTRATE, ref): prof['flux'],
                StateKey(self.COLLECTED, ref):
                    prof['receiver_liquid_flow'].reshape(-1),
                StateKey(self.WASH_USED, ref): self.wash_drawn(),
                StateKey(self.BUFFER_LIQUID, ref):
                    np.asarray(self.boundary['liquid_flow'], dtype=float),
                StateKey(self.BUFFER_CRYSTALS, ref):
                    np.asarray(self.boundary['crystal_flow'], dtype=float),
            },
            aux={'phase': phase, 'process': process},
            net_mass_rate=0.0,
        )

    # ---------------- indexing ----------------

    def set_empty(self, alpha, sat_inf, p_thresh):
        nst, ns, nb = self.num_stations, self.num_species, self.num_bins
        setattr(self, self.LIQUID, np.zeros(nst * ns))
        setattr(self, self.FILTRATE, np.zeros(nst))
        setattr(self, self.COLLECTED, np.zeros(self.num_receivers * ns))
        setattr(self, self.BUFFER_LIQUID, np.zeros(ns))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(nb))
        setattr(self, self.WASH_USED, np.zeros(ns))
        self.crystals = np.zeros((nst, nb))
        self.csolids = np.zeros(nst)
        self.alpha = np.full(nst, float(alpha))
        self.sat_inf = np.full(nst, float(sat_inf))
        self.p_thresh = np.full(nst, float(p_thresh))
        self.cake_liquid_flow = np.zeros(ns)
        self.cake_crystal_flow = np.zeros(nb)
        self._cache = (None, None)

    def charge_csolids(self, liquid_kg, crystals):
        """Solids per m3 of expressible filtrate of a charge [kg/m3]."""
        eps = self.porosity
        solids = float(self.solids_per_area(crystals))
        if solids <= 0:
            return 0.0
        vol_liquid = float(np.sum(liquid_kg)) / self.rho_liquid
        vol_pores = eps / (1 - eps) * solids / self.rho_solid
        expressible = vol_liquid - vol_pores
        c_max = 1e3 * self.rho_solid
        if expressible <= solids / c_max:
            return c_max
        return solids / expressible

    def rotate(self, cycle_time, constants):
        """
        Index the carousel one station on.

        Returns what was charged and what was discharged, in absolute amounts
        (kg of liquid per species, crystal number per um). ``constants`` maps
        a charge's crystal numbers to its (alpha, sat_inf, p_thresh).
        """
        A = self.area
        m = np.asarray(getattr(self, self.LIQUID), dtype=float).reshape(
            self.num_stations, self.num_species).copy()
        f = np.asarray(getattr(self, self.FILTRATE), dtype=float).copy()
        buf_l = np.asarray(getattr(self, self.BUFFER_LIQUID),
                           dtype=float).copy()
        buf_n = np.asarray(getattr(self, self.BUFFER_CRYSTALS),
                           dtype=float).copy()

        out_liquid = m[-1] * A
        out_crystals = self.crystals[-1] * A

        def shift(arr):
            arr = np.array(arr, copy=True)
            arr[1:] = arr[:-1]
            return arr

        m, f = shift(m), shift(f)
        self.crystals = shift(self.crystals)
        self.csolids = shift(self.csolids)
        self.alpha = shift(self.alpha)
        self.sat_inf = shift(self.sat_inf)
        self.p_thresh = shift(self.p_thresh)

        m[0] = buf_l / A
        f[0] = 0.0
        self.crystals[0] = buf_n / A
        self.csolids[0] = self.charge_csolids(buf_l, buf_n)
        self.alpha[0], self.sat_inf[0], self.p_thresh[0] = constants(buf_n)

        setattr(self, self.LIQUID, m.reshape(-1))
        setattr(self, self.FILTRATE, f)
        setattr(self, self.BUFFER_LIQUID, np.zeros(self.num_species))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(self.num_bins))

        self.cake_liquid_flow = out_liquid / cycle_time
        self.cake_crystal_flow = out_crystals / cycle_time
        self._cache = (None, None)

        return {
            'charged_liquid': buf_l,
            'charged_crystals': buf_n,
            'discharged_liquid': out_liquid,
            'discharged_crystals': out_crystals,
            'charge_constants': (float(self.alpha[0]),
                                 float(self.sat_inf[0]),
                                 float(self.p_thresh[0])),
        }


# ----------------------------------------------------------------------
# The filter
# ----------------------------------------------------------------------

class CarouselFilter(MultiPhaseVessel):
    """
    Indexing carousel filter.

    Parameters
    ----------
    stations : list of Station (or dict / tuple)
        The stations in indexing order. The first is charged with the feed
        collected over the previous cycle; the last discharges its chamber
        at the end of each cycle.
    chamber_diam : float
        Chamber (filter plate) diameter [m].
    cycle_time : float
        Time a chamber spends at each station [s].
    alpha : float or callable, optional
        Specific cake resistance [m/kg]. Computed per charge from its CSD
        when omitted; a callable is evaluated at each station's deltaP
        maximum.
    resist_medium : float, optional
        Cloth resistance [1/m].
    porosity : float, optional
        Cake porosity [-].
    sat_inf, p_thresh : float, optional
        Irreducible saturation [-] and threshold pressure [Pa]. Computed per
        charge from its CSD when omitted.
    separate_wash_filtrate : bool, optional
        Default receivers for stations that name none. True (default): the
        stations before the first wash station drain into ``'filtrate'``
        and the rest into ``'wash_filtrate'``, two outlet streams. False:
        every such station drains into ``'filtrate'``. A station's own
        ``receiver`` always wins, so any grouping (one receiver per station,
        say) is possible.
    gate_wash : bool, optional
        True (default): a wash station whose chamber is empty gets no wash,
        so during start-up the stream is split over the occupied wash
        stations only and is not drawn while none is occupied (what was
        drawn is ``inventory()['wash_used']``). False: the wash is split
        over every wash station from t = 0, empty or not.
    **kwargs
        Passed to `MultiPhaseVessel`.

    Outlets
    -------
    ``Outlet`` is a dict: ``'cake'`` plus one liquid stream per filtrate
    receiver, by receiver name (``receiver_names``, in station order).

    Examples
    --------
    >>> carousel = CarouselFilter(
    ...     stations=[Station('filter', 5e4), Station('wash', 5e4, wash=True),
    ...               Station('deliquor', 8e4), Station('discharge')],
    ...     chamber_diam=0.1, cycle_time=120)
    >>> carousel.Phases = [liquid_template, solid_template]
    >>> carousel.Inlet = msmpr.Outlet
    >>> carousel.WashInlet = wash_stream
    >>> carousel.solve_unit(runtime=1800)
    >>> carousel.Outlet['cake']
    >>> carousel.Outlet['filtrate'], carousel.Outlet['wash_filtrate']
    """

    oper_mode = 'Continuous'
    default_output = 'cake'

    CAKE = 0

    MOTHER_LIQUOR = 'filtrate'
    WASH_FILTRATE = 'wash_filtrate'

    _Phases = None

    def __init__(self, stations, chamber_diam, cycle_time, alpha=None,
                 resist_medium=1e10, porosity=0.4, sat_inf=None,
                 p_thresh=None, separate_wash_filtrate=True, gate_wash=True,
                 **kwargs):

        self.stations = [self._as_station(s) for s in stations]
        if not self.stations:
            raise ValueError('A carousel needs at least one station.')

        self.num_stations = len(self.stations)
        self.station_receivers = self._assign_receivers(
            self.stations, separate_wash_filtrate)
        self.receiver_names = list(dict.fromkeys(self.station_receivers))
        self.chamber_diam = float(chamber_diam)
        self.area = np.pi / 4 * self.chamber_diam ** 2
        self.cycle_time = float(cycle_time)
        if self.cycle_time <= 0:
            raise ValueError('cycle_time must be positive.')

        self.alpha_spec = alpha
        self.r_medium = resist_medium
        self.porosity = porosity
        self.gate_wash = bool(gate_wash)
        self.sat_inf_spec = sat_inf
        self.p_thresh_spec = p_thresh

        self._feed_streams = []
        self._wash_stream = None
        self._wash_index = None
        self._feed_temp = None
        self._cake = None
        self._initialised = False
        self._rotations_done = 0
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
            raise ValueError("CarouselFilter works on basis='mass_j'.")

        if phases is not None:
            self.Phases = phases

    @staticmethod
    def _as_station(spec):
        if isinstance(spec, Station):
            return spec
        if isinstance(spec, dict):
            return Station(**spec)
        return Station(*spec)

    @classmethod
    def _assign_receivers(cls, stations, separate_wash_filtrate):
        """The filtrate receiver of every station, in station order."""
        washes = [i for i, s in enumerate(stations) if s.wash]
        first_wash = washes[0] if washes else len(stations)

        receivers = []
        for i, station in enumerate(stations):
            name = station.receiver
            if name is None:
                name = (cls.WASH_FILTRATE
                        if separate_wash_filtrate and i >= first_wash
                        else cls.MOTHER_LIQUOR)
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f'Receiver {name!r} of station '
                                 f'{station.name!r} must be an identifier.')
            if name == 'cake':
                raise ValueError("'cake' is the cake outlet; pick another "
                                 'receiver name.')
            receivers.append(name)
        return receivers

    @property
    def station_names(self):
        return [s.name for s in self.stations]

    @property
    def receiver_matrix(self):
        """(receivers x stations) 0/1: which receiver each station feeds."""
        return np.array([[float(r == name) for r in self.station_receivers]
                         for name in self.receiver_names])

    # ------------------------------------------------------------------
    # Phases and wiring
    # ------------------------------------------------------------------

    def default_diff_states_from_phases(self):
        """No phase inventory: the chambers and the buffer are the state."""
        return

    def _post_set_phases(self):

        liquids = [p for p in self.Phases if p.phase_family == 'liquid']
        solids = [p for p in self.Phases if p.phase_family == 'solid']

        if len(liquids) != 1 or len(solids) != 1:
            raise ValueError(
                'CarouselFilter needs exactly one liquid and one solid '
                'phase: they set the species list and the size grid.')

        if _mechanism_of(solids[0]) is None:
            raise ValueError(
                'The solid phase needs a OneDFVMMechanism: the carousel '
                'carries the crystal size distribution on its grid.')

        super()._post_set_phases()

        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        solid = self.Phases.get_phase_from_ref(SOLID_REF)

        self._cake = CarouselCakeMechanism(
            owning_phase=liquid,
            num_stations=self.num_stations,
            x_grid=_mechanism_of(solid).x_grid,
            num_species=liquid.num_species,
            receiver_matrix=self.receiver_matrix,
        )
        self._initialised = False

        self.intraphase_processes = [
            IntraPhaseProcess(phaseref=LIQUID_REF, mechanism=self._cake)
        ]

    @property
    def cake(self):
        """The chambers' mechanism (states, per-station contents)."""
        return self._cake

    def configure_default_connections(self):
        """The cake (liquid + solid), then one liquid outlet per receiver."""

        if len(self.outlet_connections) > 0:
            return

        both = [PhaseMapping(LIQUID_REF, LIQUID_REF),
                PhaseMapping(SOLID_REF, SOLID_REF)]

        cake = StreamConnection(stream=self.Phases.to_stream(),
                                phase_mappings=both)

        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        filtrates = [
            StreamConnection(
                stream=MixedStream([liquid.to_stream()]),
                phase_mappings=[PhaseMapping(LIQUID_REF, LIQUID_REF)])
            for _ in self.receiver_names]

        self.outlet_connections = [cake] + filtrates

    # ---------------- feeds ----------------

    @property
    def Inlet(self):
        raise AttributeError(
            'Inlet is a convenience API for setting inlet_connections')

    @Inlet.setter
    def Inlet(self, inlet):
        """The slurry feed: one stream, or several that are mixed."""
        self._feed_streams = (list(inlet) if isinstance(inlet, (list, tuple))
                              else [inlet])
        self._rebuild_inlets()

    @property
    def WashInlet(self):
        return self._wash_stream

    @WashInlet.setter
    def WashInlet(self, stream):
        """The wash liquid, split evenly over the wash stations."""
        self._wash_stream = stream
        self._rebuild_inlets()

    def _rebuild_inlets(self):
        streams = list(self._feed_streams)

        if self._wash_stream is not None:
            self._wash_index = len(streams)
            streams.append(self._wash_stream)
        else:
            self._wash_index = None

        self._create_default_connections('inlet_connections', streams)

        for stream in self._feed_streams:
            phases = (stream.Phases if isinstance(stream, MixedStream)
                      else [stream])
            for phase in phases:
                if phase.phase_family == 'liquid':
                    self._feed_temp = float(phase.temp)
                    break
            if self._feed_temp is not None:
                break

    def get_default_temperature(self):
        if self._feed_temp is not None:
            return self._feed_temp
        return super().get_default_temperature()

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------

    def compile_structure(self):

        if self._cake is None:
            raise ValueError('Set Phases before solving.')

        if not self._feed_streams:
            raise ValueError('The carousel has no feed; set Inlet.')

        super().compile_structure()

        inputs = self._evaluate_inlet_trajectories(self.elapsed_time)
        self.resolve_inlets({}, {}, inputs)

        self.compute_filter_constants()

        if not self._initialised:
            self._cake.set_empty(*self._reference)
            self._rotations_done = int(np.floor(
                self.elapsed_time / self.cycle_time + 1e-9))
            self.cycle_log = []
            self._initialised = True

    def reset_carousel(self):
        """Start from an empty carousel at t = 0 on the next solve."""
        self._initialised = False
        self.elapsed_time = 0

    def compute_filter_constants(self):

        cake = self._cake
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        pbm = _mechanism_of(solid)

        liquid = self._feed_liquid_phase() or \
            self.Phases.get_phase_from_ref(LIQUID_REF)

        eps = float(self.porosity)
        if not 0 < eps < 1:
            raise ValueError('porosity must lie in (0, 1).')

        cake.area = self.area
        cake.rho_solid = float(pbm.getDensity())
        cake.kv = float(pbm.kv)
        cake.rho_liquid = float(np.mean(liquid.getDensity()))
        cake.visc = float(np.mean(liquid.getViscosityMix()))
        cake.r_medium = float(self.r_medium)
        cake.porosity = eps
        cake.deltaP = np.array([float(s.deltaP) for s in self.stations])
        cake.wash_mask = np.array([bool(s.wash) for s in self.stations])
        cake.gate_wash = self.gate_wash

        self.surf_tens = float(np.mean(liquid.getSurfTension()))

        if self._wash_stream is not None and not cake.wash_mask.any():
            raise ValueError('A WashInlet was given but no station has '
                             'wash=True.')

        # Reference CSD, for charges that carry no crystals of their own:
        # the feed now, else the connection's template, else the solid's.
        csd = np.asarray(cake.boundary['crystal_flow'], dtype=float)
        if not np.any(csd > 0):
            csd = self._template_crystal_flow()
        if not np.any(csd > 0):
            csd = np.asarray(pbm.distrib, dtype=float)

        if not np.any(csd > 0):
            missing = [name for name, spec in
                       (('alpha', self.alpha_spec),
                        ('sat_inf', self.sat_inf_spec),
                        ('p_thresh', self.p_thresh_spec)) if spec is None]
            if missing:
                raise ValueError(
                    'No crystal size distribution in the feed, its template '
                    'or the solid phase; pass ' + ', '.join(missing) + '.')

        # Scaled as one cycle's charge, for the cake height in S_inf.
        self._reference = self.charge_constants(csd * self.cycle_time)

        self.alpha, self.sat_inf, self.p_thresh = self._reference

    def charge_constants(self, crystals):
        """(alpha, sat_inf, p_thresh) of a charge of ``crystals`` [#/um]."""
        cake = self._cake
        crystals = np.asarray(crystals, dtype=float)
        has_csd = bool(np.any(crystals > 0))

        if not has_csd and self._reference is not None:
            ref = self._reference
            return (self._fixed('alpha', ref[0]), self._fixed('sat_inf',
                    ref[1]), self._fixed('p_thresh', ref[2]))

        eps = cake.porosity
        x_grid = cake.x_grid

        alpha = self.alpha_spec
        if alpha is None:
            shim = SimpleNamespace(distrib=crystals, x_distrib=x_grid,
                                   getDensity=lambda: cake.rho_solid)
            alpha = get_alpha(shim, porosity=eps, sphericity=1,
                              rho_sol=cake.rho_solid)
        elif callable(alpha):
            alpha = alpha(float(np.max(cake.deltaP)))

        solids = float(cake.solids_per_area(crystals))
        height = solids / self.area / (cake.rho_solid * (1 - eps))
        if height <= 0:
            height = 1e-3

        sat_inf, p_thresh = self.sat_inf_spec, self.p_thresh_spec

        if sat_inf is None or p_thresh is None:
            x_m = x_grid * 1e-6
            mom_zero = trapezoidal_rule(x_m, crystals)
            dP_ref = float(np.max(cake.deltaP)) or 1.0

            if sat_inf is None:
                sat_inf = get_sat_inf(x_m, crystals, dP_ref, eps, height,
                                      mom_zero,
                                      (self.surf_tens, cake.rho_liquid))
            if p_thresh is None:
                p_local = 4.6 * (1 - eps) * self.surf_tens / eps / x_m
                p_thresh = trapezoidal_rule(x_m, p_local * crystals) / mom_zero

        if not 0 <= sat_inf < 1:
            raise ValueError('sat_inf must lie in [0, 1).')

        return float(alpha), float(sat_inf), float(p_thresh)

    def _fixed(self, name, fallback):
        spec = getattr(self, name + '_spec')
        if spec is None:
            return fallback
        if callable(spec):
            return float(spec(float(np.max(self._cake.deltaP))))
        return float(spec)

    def _template_crystal_flow(self):
        cake = self._cake
        total = np.zeros(cake.num_bins)

        for connection in self.inlet_connections[:len(self._feed_streams)]:
            phases = list(connection.stream)
            vol_flow = sum(float(getattr(p, 'vol_flow', 0.0) or 0.0)
                           for p in phases)
            for phase in phases:
                mechanism = _mechanism_of(phase)
                if mechanism is not None:
                    total = total + vol_flow * np.asarray(mechanism.distrib,
                                                          dtype=float)
        return total

    def _feed_liquid_phase(self):
        for connection in self.inlet_connections[:len(self._feed_streams)]:
            for phase in connection.stream:
                if phase.phase_family == 'liquid':
                    return phase
        return None

    # ------------------------------------------------------------------
    # Inlets: into the feed buffer and the wash stations
    # ------------------------------------------------------------------

    def resolve_inlets(self, completed_state, operating_conditions,
                       inlet_inputs=None):

        resolved = super().resolve_inlets(completed_state,
                                          operating_conditions, inlet_inputs)
        self._set_boundary(resolved)
        return resolved

    def _set_boundary(self, resolved):
        cake = self._cake
        bnd = cake.empty_boundary(cake.num_bins, cake.num_species)

        for index, connection in enumerate(resolved):

            if index == self._wash_index:
                for transfer in connection:
                    if transfer.mapping.sink_phaseref.phase_type != 'liquid':
                        raise ValueError('The wash stream must be liquid.')
                    bnd['wash_flow'] = bnd['wash_flow'] + np.asarray(
                        transfer.species_flow, dtype=float)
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

    def add_inlet_terms(self, buffer, time, completed_state, resolved_inlets):
        """The feed enters the buffer state, not a phase."""
        for connection in resolved_inlets:
            for transfer in connection:
                buffer.aux[buffer.INLET].append(transfer)

    # ------------------------------------------------------------------
    # Outlets
    # ------------------------------------------------------------------

    def add_outlet_terms(self, buffer, time, completed_state,
                         resolved_outlets):
        """The outflows are already in the station and buffer rates."""
        for connection in resolved_outlets:
            for transfer in connection:
                buffer.aux[buffer.OUTLET].append(transfer)

    def _resolve_outlets(self, completed_state, operating_conditions):
        cake = self._cake
        prof = cake.profiles(completed_state, LIQUID_REF)

        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        solid_frac = np.asarray(solid.mass_frac, dtype=float)

        flows = {
            (self.CAKE, 'liquid'): prof['cake_liquid_flow'],
            (self.CAKE, 'solid'): prof['cake_solid_mass_flow'] * solid_frac,
        }
        for r in range(len(self.receiver_names)):
            flows[(1 + r, 'liquid')] = prof['receiver_liquid_flow'][r]

        resolved = []

        for number, connection in enumerate(self.outlet_connections):
            workspace = self._get_outlet_workspace(number, connection)
            transfers = []

            for mapping in connection.phase_mappings:
                kind = mapping.sink_phaseref.phase_type
                species_flow = np.asarray(flows[(number, kind)], dtype=float)
                density = (cake.rho_liquid if kind == 'liquid'
                           else cake.rho_solid)

                transfers.append(ResolvedPhaseTransfer(
                    connection=connection,
                    mapping=mapping,
                    vessel_phase=self.phase_states.get_phase(
                        mapping.sink_phaseref),
                    stream_phase=workspace.get_phase_from_ref(
                        mapping.source_phaseref),
                    vol_flow=float(species_flow.sum() / density),
                    species_flow=species_flow,
                    direction='outlet',
                ))

            resolved.append(ResolvedStreamConnection(
                connection=connection, transfers=transfers,
                stream=workspace))

        return StreamConditions(resolved)

    @property
    def Outlet(self):
        """{'cake': stream, <receiver>: stream, ...}; the cake is the default.
        """
        if self._cake_stream is not None:
            return {'cake': self._cake_stream, **self._filtrate_streams}

        if len(self.outlet_connections) == 1 + len(self.receiver_names):
            out = {'cake': self.outlet_connections[self.CAKE].stream}
            for r, name in enumerate(self.receiver_names):
                out[name] = self.outlet_connections[1 + r].stream
            return out

        raise AttributeError('Set Phases before asking for the outlets.')

    @Outlet.setter
    def Outlet(self, outlet):
        raise AttributeError(
            "CarouselFilter builds its own outlets: 'cake' and one per "
            'filtrate receiver.')

    # ------------------------------------------------------------------
    # The cycle loop
    # ------------------------------------------------------------------

    def _apply_due_rotations(self, time):
        """Index for every cycle boundary at or before ``time``."""
        T = self.cycle_time
        while (self._rotations_done + 1) * T <= time + 1e-9 * T:
            self._rotations_done += 1
            record = self._cake.rotate(T, self.charge_constants)
            record['time'] = self._rotations_done * T
            record['cycle'] = self._rotations_done
            self.cycle_log.append(record)

    def solve_unit(self, runtime=None, time_grid=None, **kwargs):
        """
        Integrate cycle by cycle, indexing the carousel in between.

        Each cycle is one integration (the state jumps at an index, which an
        integrator cannot do inside a run); the per-cycle results are
        stitched into one ``result``. At an index the result keeps the state
        after it, so time stays strictly increasing.
        """
        if self._cake is None:
            raise ValueError('Set Phases before solving.')

        if not self._initialised:
            # Compile once to build the states and the empty carousel.
            self.compile_structure()

        start = float(self.elapsed_time)
        T = self.cycle_time
        tol = 1e-9 * T

        if time_grid is not None:
            grid = np.asarray(time_grid, dtype=float).reshape(-1)
            end = float(grid[-1])
        elif runtime is not None:
            grid = None
            end = start + float(runtime)
        else:
            raise ValueError('Give runtime or time_grid.')

        if end <= start + tol:
            raise ValueError('Nothing to integrate: the end time is not '
                             'after the current time.')

        results = []
        a = start

        while a < end - tol:
            self._apply_due_rotations(a)

            b = min((self._rotations_done + 1) * T, end)

            if grid is not None:
                inner = grid[(grid > a + tol) & (grid < b - tol)]
                seg = np.concatenate([[a], inner, [b]])
                super().solve_unit(time_grid=seg, **kwargs)
            else:
                super().solve_unit(runtime=b - a, **kwargs)

            results.append(self.result)
            a = float(self.elapsed_time)

        self.result = self._stitch(results)
        return self.result.time, None

    @staticmethod
    def _stitch(results):
        """One result from per-cycle ones, the pre-index samples dropped."""
        if len(results) == 1:
            return results[0]

        first = results[0]
        data = {}

        for key, value in vars(first).items():
            if key in ('di_states', 'di_fstates'):
                continue

            arrays = [getattr(r, key, None) for r in results]
            if any(a is None for a in arrays):
                continue

            try:
                arrays = [np.asarray(a) for a in arrays]
            except Exception:
                continue

            n0 = len(np.asarray(first.time))
            if arrays[0].ndim == 0 or arrays[0].shape[0] != n0:
                data[key] = getattr(results[-1], key)
                continue

            pieces = [a[:-1] for a in arrays[:-1]] + [arrays[-1]]
            data[key] = np.concatenate(pieces, axis=0)

        return DynamicResult(first.di_states, first.di_fstates, **data)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    OUTPUTS = (
        ('cake_vol_flow', 1, 'm3/s'),
        ('cake_mole_conc', 'species', 'kmol/m3'),
        ('cake_distrib', 'bins', '#/(um m3 slurry)'),
        ('cake_solid_mass_flow', 1, 'kg/s'),
        ('cake_liquid_mass_flow', 1, 'kg/s'),
        ('cake_lod', 1, '-'),
        ('saturation', 'stations', '-'),
        ('filtrate_flux', 'stations', 'm3/(m2 s)'),
        ('cake_solids', 'stations', 'kg/m2'),
        ('liquid_per_area', 'stations', 'kg/m2'),
        ('buffer_solid', 1, 'kg'),
        ('buffer_liquid_mass', 1, 'kg'),
        ('holdup_solid', 1, 'kg'),
        ('holdup_liquid', 1, 'kg'),
    )

    # One set per filtrate receiver, as '<receiver>_mass_flow' etc.
    RECEIVER_OUTPUTS = (
        ('mass_flow', 1, 'kg/s'),
        ('mass_frac', 'species', '-'),
        ('vol_flow', 1, 'm3/s'),
    )

    def output_specs(self):
        """(name, dim, units) of every output, receivers included."""
        specs = list(self.OUTPUTS)
        self._receiver_outputs = {}
        for r, receiver in enumerate(self.receiver_names):
            for suffix, dim, units in self.RECEIVER_OUTPUTS:
                name = f'{receiver}_{suffix}'
                self._receiver_outputs[name] = (r, suffix)
                specs.append((name, dim, units))
        return specs

    def define_output_states(self, overwrite=False):
        """The carousel's own outputs, replacing the holdup ones."""
        super().define_output_states(overwrite)

        states = self.output_state_collection.states
        drop = ('mole_conc', 'vessel_vol', 'Total_m_in_vessel',
                'outlet_vol_flow')

        for key in [k for k in states if k.name in drop]:
            states.pop(key)

        if self._cake is None:
            return

        dims = {'species': self._cake.num_species,
                'bins': self._cake.num_bins,
                'stations': self.num_stations}

        index = {'species': list(self.Phases.name_species),
                 'bins': list(self._cake.x_grid),
                 'stations': self.station_names}

        for name, dim, units in self.output_specs():

            def compute(state_var, time, completed_state, context,
                        resolved_inlets=None, resolved_outlets=None,
                        operating_conditions=None, _name=name):
                return context.output_value(_name, completed_state)

            self.output_state_collection.add(
                StateVariable(
                    name=name,
                    dim=dims.get(dim, dim),
                    units=units,
                    state_type='post',
                    index=index.get(dim),
                    compute_value=compute,
                ),
                overwrite=True,
            )

    def output_value(self, name, completed_state):
        """One output of the carousel at a completed state."""
        cake = self._cake
        prof = cake.profiles(completed_state, LIQUID_REF)
        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)

        cake_liquid = prof['cake_liquid_flow']
        cake_liquid_total = float(cake_liquid.sum())
        cake_solid = float(prof['cake_solid_mass_flow'])

        vol_liquid_cake = cake_liquid_total / cake.rho_liquid
        vol_slurry_cake = vol_liquid_cake + cake_solid / cake.rho_solid

        receiver = getattr(self, '_receiver_outputs', {}).get(name)
        if receiver is not None:
            r, suffix = receiver
            filtrate = prof['receiver_liquid_flow'][r]
            filtrate_total = float(filtrate.sum())
            if suffix == 'mass_flow':
                return filtrate_total
            if suffix == 'mass_frac':
                if filtrate_total <= 0:
                    return np.zeros(cake.num_species)
                return filtrate / filtrate_total
            return filtrate_total / cake.rho_liquid

        if name == 'cake_vol_flow':
            return vol_slurry_cake
        if name == 'cake_mole_conc':
            if vol_liquid_cake <= 0:
                return np.zeros(cake.num_species)
            return cake_liquid / np.asarray(liquid.mw) / vol_liquid_cake
        if name == 'cake_distrib':
            if vol_slurry_cake <= 0:
                return np.zeros(cake.num_bins)
            return prof['cake_crystal_flow'] / vol_slurry_cake
        if name == 'cake_solid_mass_flow':
            return cake_solid
        if name == 'cake_liquid_mass_flow':
            return cake_liquid_total
        if name == 'cake_lod':
            total = cake_solid + cake_liquid_total
            return cake_liquid_total / total if total > 0 else 0.0
        if name == 'saturation':
            return prof['saturation']
        if name == 'filtrate_flux':
            return prof['flux']
        if name == 'cake_solids':
            return prof['w']
        if name == 'liquid_per_area':
            return prof['liquid_mass']
        if name == 'buffer_solid':
            return float(cake.solids_per_area(prof['buffer_crystals']))
        if name == 'buffer_liquid_mass':
            return float(prof['buffer_liquid'].sum())
        if name == 'holdup_solid':
            return float(prof['w'].sum() * self.area)
        if name == 'holdup_liquid':
            return float(prof['liquid_mass'].sum() * self.area)

        raise KeyError(name)

    @property
    def fstates_di(self):
        """Output state description, under the name the old units use.

        PharmaPy.Plotting.plot_function reads units and indexes from
        ``uo.states_di`` and ``uo.fstates_di``; MultiPhaseVessel provides the
        first, and the outputs are described in the result.
        """
        result = getattr(self, 'result', None)
        if result is None or result.di_fstates is None:
            return {}
        return dict(result.di_fstates)

    def plot_profiles(self, **fig_kwargs):
        """
        Plot representative profiles for the carousel filter. For a more
        flexible plotting interface, see plot_function in the
        PharmaPy.Plotting module.

        Parameters
        ----------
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

        states_plot = (receivers[0] + '_mass_flow', 'saturation',
                       'cake_solid_mass_flow', 'cake_lod')

        figmap = (0, 1, 2, 2)
        ylabels = ('m_filtrate', 'S', 'm_cake', 'LOD')

        ncols = max(figmap) + 1

        fig, ax = plot_function(self, states_plot, fig_map=figmap,
                                ncols=ncols, ylabels=ylabels, **fig_kwargs)

        # One line per filtrate receiver.
        time = self.result.time
        for k, name in enumerate(receivers[1:], start=1):
            ax[0].plot(time, getattr(self.result, name + '_mass_flow'), '--',
                       color=plt.cm.tab10(k))

        ax[0].legend(receivers, loc='best')

        titles = ('Filtrate', 'Stations', 'Cake')
        for axis, title in zip(ax, titles):
            axis.set_title(title)
            axis.set_xlabel('time (s)')
            axis.xaxis.set_minor_locator(AutoMinorLocator(2))

        fig.tight_layout()

        return fig, ax

    def _outlet_fields(self):
        """What a downstream unit receives: the cake."""
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        population = _mechanism_of(solid).flow_state_name

        return {
            'mole_conc': StateKey('cake_mole_conc'),
            population: StateKey('cake_distrib'),
            'temp': StateKey('global_temp'),
            'vol_flow': StateKey('cake_vol_flow'),
        }

    def update_final_state(self, solver_history):
        """Carry the chamber and buffer states forward to the next cycle."""
        final_state = super().update_final_state(solver_history)
        self._cake.update_state(final_state)
        return final_state

    def retrieve_results(self, time, solver_states):

        result = super().retrieve_results(time, solver_states)

        final = self.solver_state_collection.unpack(
            np.asarray(solver_states)[-1])
        self._build_outlet_streams(final)

        return result

    def _slurry_flow(self, liquid_flow, crystal_flow):
        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        pbm = _mechanism_of(solid)

        return SlurryFlow(
            path_thermo=liquid.path_thermo,
            name_species=list(liquid.name_species),
            temp=float(self.get_default_temperature()),
            liquid_mass_j=np.asarray(liquid_flow, dtype=float),
            name_solv=liquid.name_solv,
            x_grid=self._cake.x_grid,
            crystal_flow=np.asarray(crystal_flow, dtype=float),
            solid_mass_frac=np.asarray(solid.mass_frac, dtype=float),
            solid_density=self._cake.rho_solid,
            kv=self._cake.kv,
            target_components=pbm.target_components,
            solvent_name=pbm.solvent_name,
            dx=self._cake.dx,
        )

    def _build_outlet_streams(self, completed_state):
        prof = self._cake.profiles(completed_state, LIQUID_REF)

        self.cake_flow = self._slurry_flow(prof['cake_liquid_flow'],
                                           prof['cake_crystal_flow'])
        no_crystals = np.zeros(self._cake.num_bins)
        self.filtrate_flows = {
            name: self._slurry_flow(prof['receiver_liquid_flow'][r],
                                    no_crystals)
            for r, name in enumerate(self.receiver_names)}

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self._cake_stream = stream_from_flow(self.cake_flow,
                                                 include_solid=True)
            self._filtrate_streams = {
                name: stream_from_flow(flow, include_solid=False)
                for name, flow in self.filtrate_flows.items()}

    # ------------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------------

    def configure_solver(self):
        """Hand the solver the Jacobian's sparsity, which only we know."""
        if isinstance(self.integrator, ScipyBackend):
            self.integrator.options.setdefault('jac_sparsity',
                                               self.jacobian_sparsity())
        else:
            self.integrator.set_linear_solver('krylov')

    def jacobian_sparsity(self):
        """
        Structural nonzeros of d(rates)/d(states).

        Stations do not interact within a cycle: each station's liquid and
        filtrate rates depend only on that station's liquid and filtrate.
        A receiver's collected filtrate depends on the stations draining into
        it; the buffer on none.
        """
        cake = self._cake
        nst, ns = cake.num_stations, cake.num_species
        slices = self.solver_state_collection.slices

        def start(name):
            return slices[StateKey(name, LIQUID_REF)].start

        m0, f0, k0 = (start(cake.LIQUID), start(cake.FILTRATE),
                      start(cake.COLLECTED))

        dim = self.solver_state_collection.dim
        pattern = lil_matrix((dim, dim), dtype=np.int8)

        for s in range(nst):
            m_s = np.arange(m0 + s * ns, m0 + (s + 1) * ns)
            block = np.concatenate([m_s, [f0 + s]])

            r = int(np.argmax(cake.receiver_matrix[:, s]))
            collected = np.arange(k0 + r * ns, k0 + (r + 1) * ns)

            for row in block:
                pattern[row, block] = 1
            for row in collected:
                pattern[row, block] = 1

        return pattern.tocsr()

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def inventory(self):
        """Mass now held or already sent out, for balance checks [kg].

        Returns liquid per species and crystal number per bin: in the
        buffer, in the chambers, discharged as cake so far and collected as
        filtrate so far, and the wash drawn so far (``wash_used``, which
        is less than the WashInlet delivered when the wash was gated off
        during start-up). ``filtrate_liquid`` is all receivers together;
        ``receiver_liquid`` is per receiver (rows in ``receiver_names``
        order).
        """
        cake = self._cake
        A = self.area

        m = np.asarray(getattr(cake, cake.LIQUID)).reshape(
            cake.num_stations, cake.num_species)
        collected = np.asarray(getattr(cake, cake.COLLECTED)).reshape(
            cake.num_receivers, cake.num_species)

        discharged_liquid = sum((r['discharged_liquid']
                                 for r in self.cycle_log),
                                np.zeros(cake.num_species))
        discharged_crystals = sum((r['discharged_crystals']
                                   for r in self.cycle_log),
                                  np.zeros(cake.num_bins))

        return {
            'buffer_liquid': np.asarray(getattr(cake, cake.BUFFER_LIQUID)),
            'buffer_crystals': np.asarray(getattr(cake,
                                                  cake.BUFFER_CRYSTALS)),
            'chamber_liquid': m.sum(axis=0) * A,
            'chamber_crystals': cake.crystals.sum(axis=0) * A,
            'discharged_liquid': discharged_liquid,
            'discharged_crystals': discharged_crystals,
            'wash_used': np.asarray(getattr(cake, cake.WASH_USED)),
            'filtrate_liquid': collected.sum(axis=0),
            'receiver_liquid': collected,
        }
