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

Drying. A station with ``drying=True`` blows gas at ``gas_temp`` through
its chamber, driven by its deltaP (lumped, after Destro et al., Chem. Eng.
Sci. 244 (2021) 116803, Eqs. 31-35):

    gas flux     u_g = k_rg dP / (mu_g (alpha w + R_m)),
                 k_rg = (1 - S*)^2 (1 - S*^1.4)            (Brooks-Corey)
    evaporation  r_i = p_i / (1 / (hM_i a H eta) + P / (M_i n_g)),
                 p_i = x_i p_sat,i(T)                      (Raoult, Antoine)
    energy       C dT/dt = m_g cp_g (T_gas - T) - sum r_i dH_vap,i(T)

so each species evaporates at the lower of a gas-side mass-transfer limit
and what the gas can carry, the cake cools towards its wet-bulb
temperature and then heats towards the gas, and eta falls linearly from 1
at ``lod_critical`` to 0 at ``lod_equilibrium`` (the falling-rate period).
hM a comes from a packed-bed correlation on the charge's Sauter diameter
unless ``hm_a`` is given; dH_vap from the Antoine constants
(Clausius-Clapeyron). Every chamber carries a temperature that travels
with it. The evaporated liquid leaves as its own outlet, ``'vapour'``
(condensed, at the feed temperature).

Cloth fouling (``fouling=Fouling(...)``, off by default). Each chamber's
cloth resistance R_m is a state that travels with the chamber: it grows
with the filtrate through the cloth, dR_m/dt = k_f q, is partly restored
by a rinse at every discharge and fully by a cleaning every
``clean_every``-th discharge of that chamber (its downtime is reported as
``availability``, not simulated). Off, R_m stays ``resist_medium``.

Depth-resolved cake (``axial_cells=N``). Each chamber's cake is split into
N layers (thinnest at the cloth, ``axial_stretch``), each with its own liquid per
species, after Destro et al. (2021), Eqs. 19-24. Filtration (cake
formation) stays Ruth's law as above, applied to every layer face (plug
flow down a saturated cake). The supernatant - the charge's liquid
beyond the pores, and the wash - is its own state per chamber, standing on
the cake: while it lasts it feeds the top layer at the formation flux; as
it runs out the layers hand over to Darcy flow.
Deliquoring is two-phase Darcy flow between layers:

    u_l  = k k_rl / mu (P_l,k - P_l,k+1) / dz,   k = 1 / (alpha rho_s (1-eps))
    P_l  = P_g(z) - p_c(S),     p_c = p_b S_R^(-1/lambda)       (Brooks-Corey)
    k_rl = S_R^((2 + 3 lambda) / lambda),  lambda = 5,  upwind

with the gas pressure falling linearly through the cake, by the whole
station dP (``deliquoring_pressure='full'``) or by the cake's share of it,
dP alpha w / (alpha w + R_m) (``'cake_share'``, Destro's Eq. 15). Liquid
leaves the bottom layer through half a layer and the cloth to the filtrate
side at zero gauge pressure, so a wet zone stays at the bottom where the
gas pressure is below p_b (the capillary end effect). Above saturation
(S > 1) the liquid is taken as nearly incompressible (p_c falls steeply),
so a layer cannot overfill. Species move with the liquid (upwind). The
wash lands on the supernatant; drying takes each species from the layers and supernatant in
proportion to what they hold. With ``axial_cells=None`` (default) the cake
is the lumped model above.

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
- Isothermal except in drying stations, whose chamber temperature is a
  state; liquid properties stay those of the feed at its temperature.
- Drying: the gas leaves at the cake temperature (local thermal
  equilibrium), carries no solvent in, and its pressure drop is lumped;
  the vapour pressure follows ideal (Raoult) mixing; the gas-capacity
  limit is the dilute form (p_i << P).
- Liquid density, viscosity and surface tension are constants taken from the
  feed liquid at compile time.
- Incompressible cake, uniform porosity; no crystals pass the cloth.
- Lumped cake (default): deliquoring is not depth-resolved and the wash
  dilutes rather than displaces. With ``axial_cells``: deliquoring is
  depth-resolved; the wash lands on the cake and moves down with the
  liquid (no axial dispersion yet); drying and the chamber temperature
  stay lumped per chamber; gravity is neglected; above saturation the
  liquid may over-fill a layer by up to ~2 % (the near-incompressible
  regularisation) in the wet zone at the cloth.
- Importing this module caps the relative step of scipy's finite-
  difference Jacobian (BDF, Radau) at 1e-2; see
  ``_cap_scipy_jacobian_steps``.

Units
-----
Length [m], size [um], pressure [Pa], mass [kg], time [s].
"""

import copy
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
# numpy, until a trace is being built, when it forwards to jax.numpy;
# every PharmaPy module on the right-hand side imports it this way.
import PharmaPy.xp as np
import PharmaPy.xp as xp
from scipy.sparse import csc_matrix, lil_matrix

from PharmaPy.CakePhysics import get_alpha, get_sat_inf
from PharmaPy.Commons import trapezoidal_rule
from PharmaPy.DataClasses import (IntraPhaseProcess, PhaseMapping, PhaseRef,
                                  ResolvedPhaseTransfer,
                                  ResolvedStreamConnection, StateKey,
                                  StateVariable, StreamConditions,
                                  StreamConnection, TransferResult)
from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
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


def _cap_scipy_jacobian_steps(max_factor=1e-2):
    """Cap the relative step of scipy's finite-difference Jacobian.

    scipy's ``num_jac`` multiplies a column's step by 10 at every Jacobian
    evaluation while that column has no visible effect (an empty chamber,
    the filtrate volume once a cake has formed, a temperature that does
    not change), with no upper limit. Over a long run the step overflows
    to inf / NaN and the Newton matrix fails ("Factor is exactly
    singular"). Capping it changes nothing for columns that do matter.
    Applied once, in-process, to the BDF and Radau solvers.
    """
    from scipy.integrate._ivp import bdf, radau

    # Another module may apply the same patch; whichever is imported first
    # should be the one that wraps, so the marker is checked before wrapping.
    if getattr(bdf.num_jac, '_step_capped', False):
        return
    original = bdf.num_jac

    def num_jac(fun, t, y, f, threshold, factor, sparsity=None):
        if factor is not None:
            factor = np.minimum(factor, max_factor)
        return original(fun, t, y, f, threshold, factor, sparsity)

    num_jac._step_capped = True
    bdf.num_jac = num_jac
    radau.num_jac = num_jac


_cap_scipy_jacobian_steps()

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


def _softplus(x):
    """log(1 + exp(x)) without overflow; also takes complex-step input."""
    positive = np.real(x) > 0
    return np.where(positive, x, 0.0) + np.log(
        1.0 + np.exp(np.where(positive, -x, x)))


class CarouselCVode(AssimuloBackend):
    """CVode given the carousel's exact Jacobian (1D cakes).

    CVode's own finite-difference Jacobian is not accurate enough for a
    finely layered cake: the saturated layers' rates are 1e7 1/s and more,
    so its relative error of ~1e-8 is as large as the slow composition
    dynamics, and the layers' composition drifts away.
    """

    def set_ode_problem(self, unit, states_init):
        super().set_ode_problem(unit, states_init)
        if unit.cake.axial:
            self._problem.jac = (
                lambda time, states, sw=None: unit.jacobian(states))


@dataclass
class Fouling:
    """
    Cloth fouling: each chamber's cloth resistance grows with the filtrate
    that has passed through it, and is partly restored at discharge.

        dR_m/dt = rate * q                 (q: filtrate flux [m3/(m2 s)])

    so R_m = R_m0 + rate * V, V the filtrate per cloth area [m3/m2]; a
    linear (cake-type / intermediate blocking) law. Every chamber has its
    own cloth, which travels with it round the carousel. At discharge the
    cloth is rinsed, removing ``rinse_recovery`` of the fouling (0: none,
    1: all); every ``clean_every``-th discharge of a chamber its cloth is
    cleaned back to R_m0, taking ``clean_downtime`` [s] (reported as lost
    availability, not simulated). Wash passes the cloth too and counts in
    V. ``rate`` [1/m2] needs data (clean-water flux through a cloth before
    and after N cycles); it is a CHECK value until measured.
    """

    rate: float
    rinse_recovery: float = 0.0
    clean_every: Optional[int] = None
    clean_downtime: float = 0.0

    def __post_init__(self):
        if self.rate < 0:
            raise ValueError('Fouling rate must be >= 0.')
        if not 0 <= self.rinse_recovery <= 1:
            raise ValueError('rinse_recovery must lie in [0, 1].')
        if self.clean_every is not None and int(self.clean_every) < 1:
            raise ValueError('clean_every must be at least 1.')
        if self.clean_downtime < 0:
            raise ValueError('clean_downtime must be >= 0.')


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
    drying : bool
        Whether hot gas is blown through the chamber here (``deltaP``
        drives it). Liquid still drains to the receiver as in deliquoring.
    gas_temp : float, optional
        Drying gas inlet temperature [K]; required when ``drying``.
    """

    name: str
    deltaP: float = 0.0
    wash: bool = False
    receiver: str = None
    drying: bool = False
    gas_temp: float = None

    def __post_init__(self):
        if self.drying and self.gas_temp is None:
            raise ValueError(f'Drying station {self.name!r} needs gas_temp.')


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
    POOL = 'supernatant'               # 1D: liquid standing on the cake
    CLOTH = 'chamber_cloth'            # each chamber's cloth R_m [1/m]
    FILTRATE = 'station_filtrate'
    COLLECTED = 'filtrate_collected'   # per station: filtrate, vapour
    BUFFER_LIQUID = 'buffer_liquid'
    BUFFER_CRYSTALS = 'buffer_crystals'
    WASH_USED = 'wash_used'
    TEMP = 'chamber_temp'

    PERMEABILITY_EXPONENT = 3.4          # (2 + 3 lambda) / lambda
    GAS_PERMEABILITY_EXPONENT = 1.4      # (2 + lambda) / lambda, lambda = 5
    PORE_SIZE_LAMBDA = 5.0
    OVERFILL = 0.02        # 1D: p_c falls by p_b per 2 % over saturation
    EXIT_SMOOTHING = 10.0  # 1D: Pa, smooths the no-backflow exit
    OVERFILL_SMOOTHING = 0.5  # 1D: p_c bends into over-fill over 0.5 OVERFILL
    GAS_CONSTANT = 8.314462618           # J/(mol K)

    def __init__(self, owning_phase, num_stations, x_grid, num_species,
                 receiver_matrix=None, axial_cells=None,
                 deliquoring_pressure='full', axial_stretch=1.2):

        super().__init__()

        self.axial = axial_cells is not None
        self.num_cells = int(axial_cells) if self.axial else 1
        if self.num_cells < 1:
            raise ValueError('axial_cells must be at least 1.')
        if deliquoring_pressure not in ('full', 'cake_share'):
            raise ValueError("deliquoring_pressure is 'full' or "
                             "'cake_share'.")
        self.deliquoring_pressure = deliquoring_pressure
        # Layer thicknesses (fractions of the cake), thinnest at the cloth
        # where the capillary end effect sits; each layer is
        # ``axial_stretch`` times the one below it.
        stretch = float(axial_stretch)
        if stretch < 1:
            raise ValueError('axial_stretch must be at least 1.')
        frac = stretch ** np.arange(self.num_cells - 1, -1, -1.0)
        self.layer_frac = frac / frac.sum()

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
        nr, nc = self.num_receivers, self.num_cells

        setattr(self, self.LIQUID, np.zeros(nst * nc * ns))
        setattr(self, self.POOL, np.zeros(nst * ns))
        setattr(self, self.FILTRATE, np.zeros(nst))
        setattr(self, self.COLLECTED, np.zeros(nst * 2 * ns))
        setattr(self, self.BUFFER_LIQUID, np.zeros(ns))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(nb))
        setattr(self, self.WASH_USED, np.zeros(ns))
        setattr(self, self.TEMP, np.zeros(nst))
        setattr(self, self.CLOTH, np.zeros(nst))

        def state(name, dim, units):
            return StateVariable(name=name, dim=dim, units=units,
                                 state_type='diff',
                                 limit_negative_inventory=False)

        self.solver_states = (
            state(self.LIQUID, nst * nc * ns, 'kg/m2'),
            state(self.POOL, nst * ns, 'kg/m2'),
            state(self.FILTRATE, nst, 'm3/m2'),
            state(self.COLLECTED, nst * 2 * ns, 'kg'),
            state(self.BUFFER_LIQUID, ns, 'kg'),
            state(self.BUFFER_CRYSTALS, nb, '#/um'),
            state(self.WASH_USED, ns, 'kg'),
            state(self.TEMP, nst, 'K'),
            state(self.CLOTH, nst, '1/m'),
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
        self.r_medium = None                      # clean cloth [1/m]
        self.porosity = None
        self.fouling = None                       # Fouling or None
        # Discharges of each chamber since its cloth was last cleaned
        # (indexed by station, travels with the chamber).
        self.cloth_uses = np.zeros(nst, dtype=int)
        self.cleanings = 0

        # Drying (filled in by the unit when a station dries).
        self.drying_mask = np.zeros(nst, dtype=bool)
        self.gas_temp = np.zeros(nst)
        self.feed_temp = 298.15
        self.vapour_index = None
        self.drying = None                        # SimpleNamespace of props
        self.cake_temp = 298.15                   # last discharge [K]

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

    def local_physics(self, m3, f, T=None, pool=None, r_m=None):
        """Saturation, filtrate flux, layer rates and (drying stations)
        evaporation. ``m3`` is (stations, layers, species); ``pool`` is the
        supernatant standing on the cake (1D only), (stations, species)."""
        eps = self.porosity
        if pool is None:
            pool = np.zeros((m3.shape[0], m3.shape[2]))
        if r_m is None:
            r_m = np.full(m3.shape[0], float(self.r_medium))
        m = m3.sum(axis=1) + pool

        w = self.solids_per_area(self.crystals)
        liquid_mass = m.sum(axis=-1)
        vol_liquid = liquid_mass / self.rho_liquid
        vol_pores = eps * w / (self.rho_solid * (1.0 - eps))

        saturation = vol_liquid / (vol_pores + self.void_floor)

        q_formation = self.formation_flux(w, f, r_m)

        s_red = np.clip((saturation - self.sat_inf) / (1.0 - self.sat_inf),
                        0.0, 1.0)
        drive = np.maximum(self.deltaP - self.p_thresh, 0.0)
        q_deliquoring = (s_red ** self.PERMEABILITY_EXPONENT * drive
                         / (self.visc * (self.alpha * w + r_m)))

        width = self.switch_width
        blend = _smooth_step((saturation - (1.0 - width)) / (2.0 * width))

        if self.axial:
            prof = self.axial_physics(m3, pool, w, q_formation, r_m)
        else:
            flux = blend * q_formation + (1.0 - blend) * q_deliquoring
            mass_frac = m / np.maximum(liquid_mass, 1e-30)[:, None]
            exit_flux = (self.rho_liquid * flux)[:, None] * mass_frac
            prof = {'flux': flux, 'filtrate_mass_flux': exit_flux,
                    'cell_rate': -exit_flux[:, None, :],
                    'pool_rate': np.zeros_like(m),
                    'cell_saturation': saturation[:, None]}

        prof.update(w=w, liquid_mass=liquid_mass, saturation=saturation)
        prof.update(self.drying_physics(m, w, s_red, T, r_m))
        # Cloth fouling with the filtrate through it.
        rate = 0.0 if self.fouling is None else self.fouling.rate
        prof['cloth_rate'] = np.where(self.occupied,
                                      rate * prof['flux'], 0.0)

        # Evaporation leaves the layers in proportion to what they hold.
        safe = np.maximum(m, 1e-300)
        share = m3 / safe[:, None, :]
        prof['cell_evaporation'] = prof['evaporation'][:, None, :] * share
        prof['pool_evaporation'] = prof['evaporation'] * pool / safe
        return prof

    def formation_flux(self, w, f, r_m):
        """Ruth's filtrate flux [m/s] after ``f`` m3/m2 of filtrate."""
        # f is clipped (far beyond any real filtrate volume) because the
        # finite-difference Jacobian probes insensitive states with huge
        # steps, and c f would overflow to inf - inf in the smooth min.
        w_cake = np.maximum(
            _smooth_min(w, self.csolids * np.clip(f, -1e3, 1e3),
                        self.cake_min_width), 0.0)
        return self.deltaP / (self.visc * (self.alpha * w_cake + r_m))

    def axial_jacobian(self, m3, pool, f, r_m):
        """Exact d(axial_physics)/d(states), by complex step.

        A layer sees only its neighbours, so every third layer is stepped
        at once, in all stations together. Returns one array per output,
        (station, *output shape, state), the states being ordered layers
        (layer, species), supernatant, filtrate volume, cloth resistance.
        """
        nst, nc, ns = m3.shape
        w = self.solids_per_area(self.crystals)
        size = nc * ns + ns + 2
        h = 1e-30
        out = {'cell_rate': np.zeros((nst, nc, ns, size)),
               'pool_rate': np.zeros((nst, ns, size)),
               'filtrate_mass_flux': np.zeros((nst, ns, size)),
               'flux': np.zeros((nst, size))}

        def step(dm=None, dpool=None, df=0.0, dr=0.0):
            x = m3 + (0.0 if dm is None else 1j * h * dm)
            p = pool + (0.0 if dpool is None else 1j * h * dpool)
            r = r_m + 1j * h * dr
            q = self.formation_flux(w, f + 1j * h * df, r)
            prof = self.axial_physics(x, p, w, q, r)
            return {name: np.imag(prof[name]) / h for name in out}

        for colour in range(min(3, nc)):
            layers = np.arange(colour, nc, 3)
            for j in range(ns):
                dm = np.zeros((nc, ns))
                dm[layers, j] = 1.0
                d = step(dm=dm)
                for k in layers:
                    col = k * ns + j
                    near = slice(max(k - 1, 0), min(k + 2, nc))
                    out['cell_rate'][:, near, :, col] = d['cell_rate'][:, near]
                last = layers[-1]
                if last == nc - 1:                  # only it feeds the cloth
                    col = last * ns + j
                    for name in ('filtrate_mass_flux', 'flux'):
                        out[name][..., col] = d[name]
        singles = [(dict(dpool=np.eye(ns)[j]), nc * ns + j)
                   for j in range(ns)]
        singles += [(dict(df=1.0), size - 2), (dict(dr=1.0), size - 1)]
        for kwargs, col in singles:
            d = step(**kwargs)
            for name in out:
                out[name][..., col] = d[name]
        return out

    def drying_jacobian(self, m, T, r_m):
        """Evaporation and temperature rates with their exact derivatives
        to (the chamber's liquid by species, its temperature, its cloth
        resistance), by complex step."""
        nst, ns = m.shape
        h = 1e-30
        w = self.solids_per_area(self.crystals)
        pores = self.porosity * w / (self.rho_solid * (1.0 - self.porosity))

        def rates(m, T, r_m):
            sat = m.sum(axis=1) / self.rho_liquid / (pores + self.void_floor)
            s_red = np.clip((sat - self.sat_inf) / (1.0 - self.sat_inf),
                            0.0, 1.0)
            return self.drying_physics(m, w, s_red, T, r_m)

        d_evap = np.zeros((nst, ns, ns + 2))
        d_temp = np.zeros((nst, ns + 2))
        for col in range(ns + 2):
            e = np.zeros(ns + 2)
            e[col] = h
            prof = rates(m + 1j * e[:ns], T + 1j * e[ns], r_m + 1j * e[-1])
            d_evap[..., col] = np.imag(prof['evaporation']) / h
            d_temp[..., col] = np.imag(prof['temp_rate']) / h
        return rates(m, T, r_m)['evaporation'], d_evap, d_temp

    def axial_physics(self, m3, pool, w, q_formation, r_m):
        """Layer-to-layer liquid flow of a depth-resolved cake (Destro et
        al. 2021, Eqs. 19-24), blended with cake formation (Ruth) while
        supernatant stands on the cake. Each layer's rate depends on its
        neighbours, the supernatant and the filtrate volume only (see
        ``jacobian_sparsity``)."""
        nst, nc, ns = m3.shape
        eps, lam = self.porosity, self.PORE_SIZE_LAMBDA
        occupied = self.occupied & (w > 0)
        w = np.where(occupied, w, 1.0)      # empty chambers: harmless numbers

        frac = self.layer_frac
        w_cell = w[:, None] * frac[None, :]                          # kg/m2
        pores = eps * w_cell / (self.rho_solid * (1.0 - eps))      # m3/m2
        liquid = m3.sum(axis=2)
        sat = liquid / self.rho_liquid / (pores + self.void_floor
                                          * frac[None, :])

        sat_inf = self.sat_inf[:, None]
        # Clipped where only a rejected solver trial gets (a layer far
        # over-full or below empty), so every term stays finite there and
        # the step is retried smaller instead of the Newton matrix failing.
        s_red = np.clip((sat - sat_inf) / (1.0 - sat_inf), -1.0, 2.0)
        p_b = self.p_thresh[:, None]
        # Smooth (C-infinity) across saturation: a saturated layer sits at
        # S_R = 1, and a kink there (p_c's slope jumps from -p_b/lambda to
        # -p_b/OVERFILL, k_rl's from 3.4 to 0) makes Newton chatter.
        width = self.OVERFILL_SMOOTHING * self.OVERFILL
        over = width * _softplus((s_red - 1.0) / width)
        s_eff = s_red - over                         # smooth min(S_R, 1)
        p_cap = (p_b * np.clip(s_eff, 1e-4, None) ** (-1.0 / lam)
                 - p_b * over / self.OVERFILL)

        # Gas pressure at the layer centres, falling linearly to the
        # bottom of the cake.
        if self.deliquoring_pressure == 'cake_share':
            aw = self.alpha * w
            gas_drop = self.deltaP * aw / np.maximum(aw + r_m,
                                                     1e-300)
        else:
            gas_drop = self.deltaP
        z = np.cumsum(frac) - 0.5 * frac
        p_liq = gas_drop[:, None] * (1.0 - z[None, :]) - p_cap

        k_rl = np.clip(s_eff, 0.0, 1.0) ** self.PERMEABILITY_EXPONENT
        # Flow resistances between layer centres, and from the bottom
        # centre to the cloth [Pa s / m].
        aw = self.visc * np.maximum(self.alpha * w, 1e-300)
        res_inner = aw[:, None] * 0.5 * (frac[:-1] + frac[1:])[None, :]
        res_exit = aw * 0.5 * frac[-1]

        drop = p_liq[:, :-1] - p_liq[:, 1:]
        # Upwind k_rl, switched smoothly over a few % of p_b: where
        # capillary suction balances the gas drive (a drained layer over
        # a wetter one) the flow is near zero, and a hard switch between a
        # dry and a wet layer's k_rl makes the Jacobian jump there.
        delta = 0.02 * self.p_thresh[:, None] + 1.0
        up = 0.5 * (1.0 + np.tanh(drop / delta))
        k_up = up * k_rl[:, :-1] + (1.0 - up) * k_rl[:, 1:]
        u_inner = k_up * drop / res_inner

        p_out = p_liq[:, -1]
        p_pos = 0.5 * (p_out + np.sqrt(p_out ** 2 + self.EXIT_SMOOTHING ** 2))
        k_last = k_rl[:, -1]
        u_exit = k_last * p_pos / (
            res_exit + k_last * self.visc * r_m + 1e-300)

        # While supernatant stands on the cake every face carries the
        # formation (Ruth) flux, fed from the supernatant; as it runs out
        # (over a depth of switch_width of the cake's pore volume) the
        # faces hand over to Darcy flow and the inflow stops.
        pool_liquid = pool.sum(axis=1)
        depth = pool_liquid / self.rho_liquid
        scale = self.switch_width * (pores.sum(axis=1) + self.void_floor)
        blend = _smooth_step(depth / scale)
        faces = np.concatenate([u_inner, u_exit[:, None]], axis=1)
        faces = blend[:, None] * q_formation[:, None] + (
            1.0 - blend[:, None]) * faces
        faces = np.where(occupied[:, None], faces, 0.0)
        inflow = np.where(occupied, blend * q_formation, 0.0)

        # Mass fractions, floored so a near-empty layer cannot blow up.
        floor = 1e-6 * self.rho_liquid * pores + 1e-30
        frac = m3 / np.maximum(liquid, floor)[:, :, None]
        frac_up = np.where((faces[:, :-1] >= 0)[:, :, None],
                           frac[:, :-1], frac[:, 1:])
        inner = self.rho_liquid * faces[:, :-1, None] * frac_up
        exit_flux = self.rho_liquid * faces[:, -1, None] * frac[:, -1]

        pool_frac = pool / np.maximum(pool_liquid, 1e-30)[:, None]
        in_flux = self.rho_liquid * inflow[:, None] * pool_frac

        rate = np.zeros(m3.shape, dtype=np.result_type(m3, faces, pool))
        rate[:, 0] += in_flux
        rate[:, :-1] -= inner
        rate[:, 1:] += inner
        rate[:, -1] -= exit_flux

        return {'flux': faces[:, -1], 'filtrate_mass_flux': exit_flux,
                'cell_rate': rate, 'pool_rate': -in_flux,
                'cell_saturation': sat}

    def sauter_diameter(self):
        """Sauter mean size of each station's crystals [m] (0 if empty)."""
        mu3 = (self.crystals * self.x_cubed_dx).sum(axis=-1)
        mu2 = (self.crystals * self.x_grid ** 2 * self.dx).sum(axis=-1)
        return np.where(mu2 > 0, mu3 / np.maximum(mu2, 1e-300), 0.0) * 1e-6

    def drying_physics(self, m, w, s_red, T, r_m):
        """Gas flux, evaporation and heat terms of the drying stations."""
        nst, ns = self.num_stations, self.num_species
        zero = {'evaporation': np.zeros((nst, ns)),
                'gas_mass_flux': np.zeros(nst),
                'temp_rate': np.zeros(nst)}
        mask = self.drying_mask & self.occupied
        if self.drying is None or not mask.any() or T is None:
            return zero

        d = self.drying
        R = self.GAS_CONSTANT
        eps = self.porosity
        T = np.asarray(T)

        # Gas through the drained cake (Darcy, relative permeability).
        k_rg = (1.0 - s_red) ** 2 * (
            1.0 - s_red ** self.GAS_PERMEABILITY_EXPONENT)
        u_g = np.where(mask, k_rg * self.deltaP / (
            d.gas_visc * (self.alpha * w + r_m)), 0.0)
        n_g = u_g * d.gas_pressure / (R * self.gas_temp_safe)   # mol/(m2 s)
        gas_mass = n_g * d.gas_mw                               # kg/(m2 s)

        # Vapour pressure at the cake temperature (Raoult + Antoine).
        a, b, c = d.antoine.T
        p_sat = 10.0 ** (a[None, :] - b[None, :] / (T[:, None] + c[None, :]))
        moles = np.maximum(m, 0.0) / d.mw[None, :]     # none below zero
        x = moles / np.maximum(moles.sum(axis=1), 1e-300)[:, None]
        p_eq = x * p_sat

        # Gas-side mass transfer: hM a [kg/(m3 s Pa)].
        height = w / (self.rho_solid * (1.0 - eps))
        if d.hm_a is not None:
            hm_a = np.full((nst, ns), float(d.hm_a))
        else:
            dp = np.maximum(self.sauter_diameter(), 1e-9)
            rho_g = d.gas_pressure * d.gas_mw / (R * self.gas_temp_safe)
            reynolds = rho_g * u_g * dp / d.gas_visc
            schmidt = d.gas_visc / (rho_g * d.gas_diffusivity)
            sherwood = 2.0 + 1.1 * reynolds ** 0.6 * schmidt ** (1.0 / 3.0)
            k_c = sherwood * d.gas_diffusivity / dp                 # m/s
            spec_area = 6.0 * (1.0 - eps) / dp                      # m2/m3
            hm_a = ((k_c * spec_area)[:, None] * d.mw[None, :]
                    / (R * T[:, None]))

        # Falling-rate factor on the cake's loss on drying.
        liquid = np.maximum(m, 0.0).sum(axis=1)
        lod = liquid / np.maximum(liquid + w, 1e-300)
        eta = _smooth_step((lod - d.lod_equilibrium)
                           / (d.lod_critical - d.lod_equilibrium))

        a1 = hm_a * (height * eta)[:, None]
        a2 = d.mw[None, :] * (n_g / d.gas_pressure)[:, None]
        rate = p_eq * a1 * a2 / (a1 + a2 + 1e-300)
        rate = np.where(mask[:, None], rate, 0.0)               # kg/(m2 s)

        # Energy: gas sensible heat in, latent heat out.
        dh_vap = (R * np.log(10.0) * b[None, :] * T[:, None] ** 2
                  / (T[:, None] + c[None, :]) ** 2 / d.mw[None, :])  # J/kg
        heat_cap = w * d.cp_solid + (m * d.cp_liquid[None, :]).sum(axis=1)
        heat = (gas_mass * d.gas_cp * (self.gas_temp - T)
                - (rate * dh_vap).sum(axis=1))
        temp_rate = np.where(mask, heat / np.maximum(heat_cap, 1e-6), 0.0)

        return {'evaporation': rate, 'gas_mass_flux': gas_mass,
                'temp_rate': temp_rate}

    @property
    def gas_temp_safe(self):
        return np.where(self.gas_temp > 0, self.gas_temp, 298.15)

    def unpack(self, completed_state, phaseref):

        def get(name):
            return np.asarray(completed_state[StateKey(name, phaseref)],
                              dtype=float)

        return (get(self.LIQUID).reshape(self.num_stations, self.num_cells,
                                         self.num_species),
                get(self.POOL).reshape(self.num_stations, self.num_species),
                get(self.FILTRATE).reshape(self.num_stations),
                get(self.BUFFER_LIQUID),
                get(self.BUFFER_CRYSTALS),
                get(self.TEMP).reshape(self.num_stations),
                get(self.CLOTH).reshape(self.num_stations))

    def profiles(self, completed_state, phaseref):
        """States, physics and outlet flows, cached per state dict."""
        cached_state, cached = self._cache
        if cached_state is completed_state:
            return cached

        m3, pool, f, buf_l, buf_n, temp, cloth = self.unpack(
            completed_state, phaseref)
        prof = self.local_physics(m3, f, temp, pool, cloth)
        prof['cloth'] = cloth
        prof.update(m=m3.sum(axis=1) + pool, m3=m3, pool=pool, f=f,
                    buffer_liquid=buf_l,
                    buffer_crystals=buf_n, temp=temp)

        # Per receiver [kg/s], (receivers x species), and their total; the
        # vapour receiver (if any) takes the evaporation.
        prof['receiver_liquid_flow'] = self.area * (
            self.receiver_matrix @ prof['filtrate_mass_flux'])
        if self.vapour_index is not None:
            prof['receiver_liquid_flow'] = xp.add_at(
                prof['receiver_liquid_flow'], self.vapour_index,
                self.area * prof['evaporation'].sum(axis=0))
        prof['filtrate_liquid_flow'] = prof['receiver_liquid_flow'].sum(
            axis=0)
        prof['gas_flow'] = self.area * xp.as_float(
            prof['gas_mass_flux'].sum())
        prof['cake_liquid_flow'] = self.cake_liquid_flow
        prof['cake_crystal_flow'] = self.cake_crystal_flow
        prof['cake_solid_mass_flow'] = xp.as_float(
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

        dm = prof['cell_rate'] - prof['cell_evaporation']
        dpool = prof['pool_rate'] - prof['pool_evaporation']
        # Which stations are washing is fixed within a cycle -- it comes
        # off self.crystals, which rotate sets, not off a solver state --
        # so this stays an ordinary branch; only the write has to change,
        # a traced array being immutable.
        active = self.active_wash_mask
        if active.any():
            if self.axial:
                dpool = xp.add_at(dpool, active,
                                  self.wash_per_area())  # onto the cake
            else:
                dm = xp.add_at(dm, (active, 0), self.wash_per_area())

        ref = process.phaseref

        return TransferResult(
            state_rates={
                StateKey(self.LIQUID, ref): dm.reshape(-1),
                StateKey(self.POOL, ref): dpool.reshape(-1),
                StateKey(self.FILTRATE, ref): prof['flux'],
                StateKey(self.COLLECTED, ref): self.area * np.stack(
                    [prof['filtrate_mass_flux'], prof['evaporation']],
                    axis=1).reshape(-1),
                StateKey(self.WASH_USED, ref): self.wash_drawn(),
                StateKey(self.TEMP, ref): prof['temp_rate'],
                StateKey(self.CLOTH, ref): prof['cloth_rate'],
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
        setattr(self, self.LIQUID, np.zeros(nst * self.num_cells * ns))
        setattr(self, self.POOL, np.zeros(nst * ns))
        setattr(self, self.FILTRATE, np.zeros(nst))
        setattr(self, self.COLLECTED, np.zeros(nst * 2 * ns))
        setattr(self, self.BUFFER_LIQUID, np.zeros(ns))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(nb))
        setattr(self, self.WASH_USED, np.zeros(ns))
        setattr(self, self.TEMP, np.full(nst, float(self.feed_temp)))
        setattr(self, self.CLOTH, np.full(nst, float(self.r_medium)))
        self.cloth_uses = np.zeros(nst, dtype=int)
        self.cleanings = 0
        self.cake_temp = float(self.feed_temp)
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

    def layered_charge(self, liquid_per_area, crystals):
        """A charge's liquid [kg/m2] as (layers, supernatant). 1D: every
        layer saturated with it and the rest standing on the cake, or,
        short of liquid, a share of each layer's pores and no supernatant.
        Lumped: all of it in the one layer."""
        nc = self.num_cells
        liquid_per_area = np.asarray(liquid_per_area, dtype=float)
        out = np.zeros((nc, self.num_species))
        pool = np.zeros(self.num_species)
        total = liquid_per_area.sum()
        if total <= 0:
            return out, pool
        frac = liquid_per_area / total
        eps = self.porosity
        pore_mass = (eps * float(self.solids_per_area(crystals))
                     / (self.rho_solid * (1.0 - eps)) * self.rho_liquid)
        layers = self.layer_frac[:, None]
        if not self.axial or pore_mass <= 0 or total <= pore_mass:
            out[:] = liquid_per_area[None, :] * layers
            return out, pool
        out[:] = frac[None, :] * pore_mass * layers
        return out, frac * (total - pore_mass)

    def rotate(self, cycle_time, constants):
        """
        Index the carousel one station on.

        Returns what was charged and what was discharged, in absolute amounts
        (kg of liquid per species, crystal number per um). ``constants`` maps
        a charge's crystal numbers to its (alpha, sat_inf, p_thresh).
        """
        A = self.area
        m = np.asarray(getattr(self, self.LIQUID), dtype=float).reshape(
            self.num_stations, self.num_cells, self.num_species).copy()
        pool = np.asarray(getattr(self, self.POOL), dtype=float).reshape(
            self.num_stations, self.num_species).copy()
        f = np.asarray(getattr(self, self.FILTRATE), dtype=float).copy()
        buf_l = np.asarray(getattr(self, self.BUFFER_LIQUID),
                           dtype=float).copy()
        buf_n = np.asarray(getattr(self, self.BUFFER_CRYSTALS),
                           dtype=float).copy()
        temp = np.asarray(getattr(self, self.TEMP), dtype=float).copy()
        cloth = np.asarray(getattr(self, self.CLOTH), dtype=float).copy()

        # The chamber at discharge: rinse its cloth, or clean it fully
        # every clean_every-th discharge. Cloths go round with their
        # chambers (a ring), unlike the contents.
        cleaned = False
        cloth_fouled = float(cloth[-1])
        if self.occupied[-1]:
            self.cloth_uses[-1] += 1
            foul = self.fouling
            if foul is not None:
                excess = cloth[-1] - self.r_medium
                due = (foul.clean_every is not None
                       and self.cloth_uses[-1] >= int(foul.clean_every))
                if due:
                    cloth[-1] = self.r_medium
                    self.cloth_uses[-1] = 0
                    self.cleanings += 1
                    cleaned = True
                else:
                    cloth[-1] = self.r_medium + excess * (
                        1.0 - foul.rinse_recovery)
        cloth_after = float(cloth[-1])
        cloth = np.roll(cloth, 1)
        self.cloth_uses = np.roll(self.cloth_uses, 1)

        out_liquid = (m[-1].sum(axis=0) + pool[-1]) * A
        out_crystals = self.crystals[-1] * A
        out_temp = float(temp[-1]) if self.occupied[-1] else self.feed_temp

        def shift(arr):
            arr = np.array(arr, copy=True)
            arr[1:] = arr[:-1]
            return arr

        m, pool, f, temp = shift(m), shift(pool), shift(f), shift(temp)
        temp[0] = self.feed_temp
        self.crystals = shift(self.crystals)
        self.csolids = shift(self.csolids)
        self.alpha = shift(self.alpha)
        self.sat_inf = shift(self.sat_inf)
        self.p_thresh = shift(self.p_thresh)

        m[0], pool[0] = self.layered_charge(buf_l / A, buf_n / A)
        f[0] = 0.0
        self.crystals[0] = buf_n / A
        self.csolids[0] = self.charge_csolids(buf_l, buf_n)
        self.alpha[0], self.sat_inf[0], self.p_thresh[0] = constants(buf_n)

        setattr(self, self.LIQUID, m.reshape(-1))
        setattr(self, self.POOL, pool.reshape(-1))
        setattr(self, self.FILTRATE, f)
        setattr(self, self.TEMP, temp)
        setattr(self, self.CLOTH, cloth)
        setattr(self, self.BUFFER_LIQUID, np.zeros(self.num_species))
        setattr(self, self.BUFFER_CRYSTALS, np.zeros(self.num_bins))

        self.cake_liquid_flow = out_liquid / cycle_time
        self.cake_crystal_flow = out_crystals / cycle_time
        self.cake_temp = out_temp
        self._cache = (None, None)

        return {
            'charged_liquid': buf_l,
            'charged_crystals': buf_n,
            'discharged_liquid': out_liquid,
            'discharged_crystals': out_crystals,
            'discharged_temp': out_temp,
            'cloth_at_discharge': cloth_fouled,     # before the rinse
            'cloth_after_rinse': cloth_after,       # or the cleaning
            'cloth_cleaned': cleaned,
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
    hm_a : float, optional
        Drying: specific gas-side mass-transfer coefficient [kg/(m3 s Pa)]
        for every species. Estimated per station from a packed-bed
        correlation (Wakao-Funazkri) on the charge's Sauter diameter when
        omitted.
    lod_critical, lod_equilibrium : float, optional
        Drying: wet-basis LOD where the falling-rate period starts, and
        where drying stops [-]. Defaults 0.02 and 0.
    drying_gas : dict, optional
        Drying gas properties, overriding ``DRYING_GAS``: ``visc`` [Pa s],
        ``cp`` [J/(kg K)], ``mw`` [kg/mol], ``pressure`` [Pa] (outlet),
        ``diffusivity`` [m2/s] (of the vapours in the gas).
    axial_cells : int, optional
        Number of cake layers for a depth-resolved (1D) cake; None (default)
        keeps the lumped cake.
    deliquoring_pressure : {'full', 'cake_share'}, optional
        1D only: the gas pressure drop through the cake while deliquoring.
        'full' (default) puts the whole station dP across the cake; the
        cloth acts on the liquid leaving. 'cake_share' gives the cake only
        dP alpha w / (alpha w + R_m) (Destro et al. 2021, Eq. 15).
    axial_stretch : float, optional
        1D only: each layer is this many times thicker than the one below
        it (default 1.2), so the layers are thinnest at the cloth, where
        the capillary end effect keeps a thin wet zone.
    fouling : Fouling or dict, optional
        Cloth fouling (see `Fouling`): each chamber's cloth resistance
        grows with the filtrate through it, is rinsed at discharge and
        cleaned every ``clean_every`` discharges. None (default) keeps
        ``resist_medium`` constant.
    **kwargs
        Passed to `MultiPhaseVessel`.

    Outlets
    -------
    ``Outlet`` is a dict: ``'cake'`` plus one liquid stream per filtrate
    receiver, by receiver name (``receiver_names``, in station order), and
    ``'vapour'`` (the condensed evaporation) when a station dries.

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
    VAPOUR = 'vapour'

    # An inert drying gas, typical values.
    DRYING_GAS = {'visc': 1.9e-5, 'cp': 1010.0, 'mw': 0.029,
                  'pressure': 101325.0, 'diffusivity': 1.5e-5}

    _Phases = None

    def __init__(self, stations, chamber_diam, cycle_time, alpha=None,
                 resist_medium=1e10, porosity=0.4, sat_inf=None,
                 p_thresh=None, separate_wash_filtrate=True, gate_wash=True,
                 hm_a=None, lod_critical=0.02, lod_equilibrium=0.0,
                 drying_gas=None, axial_cells=None,
                 deliquoring_pressure='full', axial_stretch=1.2,
                 fouling=None, **kwargs):

        self.stations = [self._as_station(s) for s in stations]
        if not self.stations:
            raise ValueError('A carousel needs at least one station.')

        self.num_stations = len(self.stations)
        self.station_receivers = self._assign_receivers(
            self.stations, separate_wash_filtrate)
        self.receiver_names = list(dict.fromkeys(self.station_receivers))
        if any(s.drying for s in self.stations):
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
            if name in ('cake', cls.VAPOUR):
                raise ValueError(f"{name!r} is a reserved outlet; pick "
                                 'another receiver name.')
            receivers.append(name)
        return receivers

    @property
    def station_names(self):
        return [s.name for s in self.stations]

    @property
    def vapour_index(self):
        """Row of the vapour receiver, or None when no station dries."""
        if self.VAPOUR in self.receiver_names:
            return self.receiver_names.index(self.VAPOUR)
        return None

    @property
    def receiver_matrix(self):
        """(receivers x stations) 0/1: which receiver each station feeds
        (the vapour row is all zero: it takes the evaporation)."""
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
            axial_cells=self.axial_cells,
            deliquoring_pressure=self.deliquoring_pressure,
            axial_stretch=self.axial_stretch,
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
        cake.fouling = self.fouling
        cake.porosity = eps
        cake.deltaP = np.array([float(s.deltaP) for s in self.stations])
        cake.wash_mask = np.array([bool(s.wash) for s in self.stations])
        cake.gate_wash = self.gate_wash
        cake.feed_temp = float(self.get_default_temperature())
        cake.drying_mask = np.array([bool(s.drying) for s in self.stations])
        cake.gas_temp = np.array([float(s.gas_temp or 0.0)
                                  for s in self.stations])
        cake.vapour_index = self.vapour_index
        cake.drying = (self._drying_constants(liquid, solid)
                       if cake.drying_mask.any() else None)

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

    def _drying_constants(self, liquid, solid):
        """Species and gas properties the drying stations use."""
        temp = float(self.get_default_temperature())
        antoine = np.atleast_2d(np.asarray(liquid.p_vap, dtype=float))
        if antoine.shape != (liquid.num_species, 3):
            raise ValueError('Drying needs Antoine constants (p_vap) for '
                             'every species in the database.')
        cp_liquid = np.atleast_1d(liquid.getCpPure(temp)[0]).astype(float)
        cp_solid_j = np.atleast_1d(solid.getCpPure(temp, phase='solid')[0])
        cp_solid = float(np.dot(np.asarray(solid.mass_frac, dtype=float),
                                cp_solid_j))
        gas = self.drying_gas
        return SimpleNamespace(
            antoine=antoine,
            mw=np.asarray(liquid.mw, dtype=float) / 1000.0,      # kg/mol
            cp_liquid=cp_liquid, cp_solid=cp_solid,
            gas_visc=float(gas['visc']), gas_cp=float(gas['cp']),
            gas_mw=float(gas['mw']), gas_pressure=float(gas['pressure']),
            gas_diffusivity=float(gas['diffusivity']),
            hm_a=self.hm_a, lod_critical=self.lod_critical,
            lod_equilibrium=self.lod_equilibrium)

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
                    vol_flow=xp.as_float(species_flow.sum() / density),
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
            self._invalidate_compiled_model()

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

    def _invalidate_compiled_model(self):
        """Make a traced backend trace the new cycle's cake.

        A rotation changes alpha, sat_inf, p_thresh, the crystals and the
        station masks. Those are plain attributes of the mechanism, not
        declared parameters, so a traced backend's own staleness check
        (`check_compiled_model` -> `TracedModel.matches`) cannot see them
        change, and the compiled right-hand side would keep the cake of
        whichever cycle it was built in. Left alone it drains every chamber
        to dryness, because the trace was taken on an empty carousel where
        sat_inf and p_thresh are nothing.

        A numerical backend re-reads the attributes on every call and needs
        none of this.
        """
        integrator = getattr(self, 'integrator', None)
        if integrator is None or not hasattr(integrator, 'retrace'):
            return
        if getattr(integrator, 'model', None) is None:
            return                      # nothing compiled yet to throw away
        integrator.retrace(
            self, float(self.elapsed_time),
            np.asarray(self.create_solver_init_states(), dtype=float))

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
        ('station_temp', 'stations', 'K'),
        ('cake_temp', 1, 'K'),
        ('drying_gas_flow', 1, 'kg/s'),
        ('cloth_resistance', 'stations', '1/m'),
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
        if self._cake is not None and self._cake.axial:
            specs.append(('layer_saturation',
                          self.num_stations * self._cake.num_cells, '-'))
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
        if name == 'station_temp':
            return prof['temp']
        if name == 'layer_saturation':
            return prof['cell_saturation'].reshape(-1)
        if name == 'cake_temp':
            return float(cake.cake_temp)
        if name == 'drying_gas_flow':
            return float(prof['gas_flow'])
        if name == 'cloth_resistance':
            return prof['cloth']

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
        titles = ('Filtrate', 'Stations', 'Cake')
        if self.vapour_index is not None:
            states_plot += ('station_temp',)
            figmap += (3,)
            ylabels += ('T',)
            titles += ('Chamber temperature',)

        ncols = max(figmap) + 1

        fig, ax = plot_function(self, states_plot, fig_map=figmap,
                                ncols=ncols, ylabels=ylabels, **fig_kwargs)

        # One line per filtrate receiver.
        time = self.result.time
        for k, name in enumerate(receivers[1:], start=1):
            ax[0].plot(time, getattr(self.result, name + '_mass_flow'), '--',
                       color=plt.cm.tab10(k))

        ax[0].legend(receivers, loc='best')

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
            'temp': StateKey('cake_temp'),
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

    def _slurry_flow(self, liquid_flow, crystal_flow, temp=None):
        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        pbm = _mechanism_of(solid)

        return SlurryFlow(
            path_thermo=liquid.path_thermo,
            name_species=list(liquid.name_species),
            temp=float(self.get_default_temperature() if temp is None
                       else temp),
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
                                           prof['cake_crystal_flow'],
                                           temp=self._cake.cake_temp)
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
        if (isinstance(self.integrator, ScipyBackend)
                and self._cake is not None and self._cake.axial):
            self.integrator.options.setdefault(
                'jac', lambda time, states: csc_matrix(self.jacobian(states)))
        elif isinstance(self.integrator, ScipyBackend):
            self.integrator.options.setdefault('jac_sparsity',
                                               self.jacobian_sparsity())
        elif self._cake is not None and self._cake.axial:
            # 1D: the saturated zone at the cloth is very stiff (eigen-
            # values ~1e7 1/s); unpreconditioned Krylov struggles there,
            # and the system is small enough for a dense direct solve.
            # Use CarouselCVode, which also hands over the exact Jacobian.
            self.integrator.set_linear_solver('dense')
        else:
            self.integrator.set_linear_solver('krylov')

    @property
    def availability(self):
        """Share of time the carousel indexes, with cloth cleaning
        downtime taken off: one chamber is cleaned every ``clean_every``
        discharges, each taking ``clean_downtime``."""
        foul = self.fouling
        if foul is None or foul.clean_every is None:
            return 1.0
        per_index = foul.clean_downtime / int(foul.clean_every)
        return self.cycle_time / (self.cycle_time + per_index)

    def jacobian(self, states):
        """Exact d(rates)/d(states) of a 1D-cake carousel, dense."""
        cake = self._cake
        nst, nc, ns = cake.num_stations, cake.num_cells, cake.num_species
        nm = nc * ns
        y = np.asarray(states, dtype=float)
        slices = self.solver_state_collection.slices
        at = {name: slices[StateKey(name, LIQUID_REF)]
              for name in (cake.LIQUID, cake.POOL, cake.FILTRATE,
                           cake.COLLECTED, cake.TEMP, cake.CLOTH)}
        m3 = y[at[cake.LIQUID]].reshape(nst, nc, ns)
        pool = y[at[cake.POOL]].reshape(nst, ns)
        f, T, r_m = (y[at[n]] for n in (cake.FILTRATE, cake.TEMP, cake.CLOTH))

        dry = cake.drying is not None and (
            cake.drying_mask & cake.occupied).any()
        # Empty chambers overflow in the complex step (0 / 1e-300); their
        # rates are masked to zero, so the warnings mean nothing.
        with np.errstate(over='ignore', invalid='ignore'):
            axial = cake.axial_jacobian(m3, pool, f, r_m)
            if dry:
                m = m3.sum(axis=1) + pool
                evap, d_evap, d_temp = cake.drying_jacobian(m, T, r_m)
        foul = 0.0 if cake.fouling is None else cake.fouling.rate
        occupied = cake.occupied

        jac = np.zeros((y.size, y.size))
        for s in range(nst):
            m_s = at[cake.LIQUID].start + s * nm + np.arange(nm)
            p_s = at[cake.POOL].start + s * ns + np.arange(ns)
            f_s, t_s, c_s = (at[n].start + s for n in (
                cake.FILTRATE, cake.TEMP, cake.CLOTH))
            filtrate = at[cake.COLLECTED].start + 2 * s * ns + np.arange(ns)
            vapour = filtrate + ns
            cols = np.concatenate([m_s, p_s, [f_s, c_s]])

            jac[np.ix_(m_s, cols)] = axial['cell_rate'][s].reshape(nm, -1)
            jac[np.ix_(p_s, cols)] = axial['pool_rate'][s]
            jac[np.ix_(filtrate, cols)] = (
                cake.area * axial['filtrate_mass_flux'][s])
            jac[f_s, cols] = axial['flux'][s]
            if occupied[s]:
                jac[c_s, cols] = foul * axial['flux'][s]

            if not (dry and cake.drying_mask[s] and occupied[s]):
                continue
            # Evaporation E_i(chamber totals), taken from each layer (and
            # the supernatant) in proportion to what it holds.
            held = np.concatenate([m3[s], pool[s][None]])    # layer, species
            rows = np.concatenate([m_s, p_s])
            total = m[s]
            inverse = np.where(total > 0, 1.0 / np.where(
                total > 0, total, 1.0), 0.0)
            share = held * inverse
            # d/d(total j), T and cloth, then the layer's own content.
            by_total = share[:, :, None] * d_evap[s][None]
            species = np.arange(ns)
            by_total[:, species, species] -= share * evap[s] * inverse
            by_total = by_total.reshape(rows.size, ns + 2)
            for k in range(nc + 1):
                jac[np.ix_(rows, rows[k * ns:(k + 1) * ns])] -= (
                    by_total[:, :ns])
                jac[np.ix_(vapour, rows[k * ns:(k + 1) * ns])] = (
                    cake.area * d_evap[s][:, :ns])
                jac[t_s, rows[k * ns:(k + 1) * ns]] = d_temp[s][:ns]
            jac[rows, rows] -= np.tile(evap[s] * inverse, nc + 1)
            for col, n in ((t_s, ns), (c_s, ns + 1)):
                jac[rows, col] -= by_total[:, n]
                jac[vapour, col] = cake.area * d_evap[s][:, n]
                jac[t_s, col] = d_temp[s][n]
        return jac

    def jacobian_sparsity(self):
        """
        Structural nonzeros of d(rates)/d(states).

        Stations do not interact within a cycle: each station's liquid and
        filtrate rates depend only on that station's liquid and filtrate.
        Filtrate and vapour are collected per station (summed into the
        receivers afterwards), so each station's rows involve that station
        only and the finite-difference Jacobian's columns group per
        station. 1D: a layer involves its neighbours, the supernatant and
        the filtrate. The buffer and the wash drawn depend on no state.
        """
        cake = self._cake
        nst, ns = cake.num_stations, cake.num_species
        nm = cake.num_cells * ns                   # liquid states / station
        slices = self.solver_state_collection.slices

        def start(name):
            return slices[StateKey(name, LIQUID_REF)].start

        m0, f0, k0, t0 = (start(cake.LIQUID), start(cake.FILTRATE),
                          start(cake.COLLECTED), start(cake.TEMP))
        p0, c0 = start(cake.POOL), start(cake.CLOTH)

        dim = self.solver_state_collection.dim
        pattern = lil_matrix((dim, dim), dtype=np.int8)

        nc = cake.num_cells
        for s in range(nst):
            m_s = np.arange(m0 + s * nm, m0 + (s + 1) * nm)
            p_s = np.arange(p0 + s * ns, p0 + (s + 1) * ns)
            block = np.concatenate([m_s, p_s, [f0 + s, t0 + s, c0 + s]])
            filtrate = np.arange(k0 + 2 * s * ns, k0 + (2 * s + 1) * ns)
            vapour = filtrate + ns

            if cake.axial and nc > 2 and not cake.drying_mask[s]:
                # A layer sees its neighbours, the supernatant (the
                # formation switch) and the filtrate (cake formation).
                def cells(*ks):
                    return np.concatenate(
                        [m_s[k * ns:(k + 1) * ns] for k in sorted(set(ks))
                         if 0 <= k < nc] + [p_s, [f0 + s, c0 + s]])
                for k in range(nc):
                    cols = cells(k - 1, k, k + 1)
                    for row in m_s[k * ns:(k + 1) * ns]:
                        pattern[row, cols] = 1
                for row in p_s:
                    pattern[row, np.concatenate([p_s, [f0 + s, c0 + s]])] = 1
                exit_cols = cells(nc - 2, nc - 1)
                for row in np.concatenate([[f0 + s, c0 + s], filtrate]):
                    pattern[row, exit_cols] = 1
                pattern[t0 + s, t0 + s] = 1
            else:
                for row in np.concatenate([block, filtrate]):
                    pattern[row, block] = 1
                if cake.drying_mask[s]:
                    for row in vapour:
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
        during start-up). ``filtrate_liquid`` is all filtrate receivers
        together, ``evaporated`` what the drying stations evaporated (the
        vapour outlet), and ``receiver_liquid`` is per receiver (rows in
        ``receiver_names`` order, vapour included).
        """
        cake = self._cake
        A = self.area

        m = np.asarray(getattr(cake, cake.LIQUID)).reshape(
            cake.num_stations, cake.num_cells, cake.num_species).sum(axis=1)
        m = m + np.asarray(getattr(cake, cake.POOL)).reshape(
            cake.num_stations, cake.num_species)
        per_station = np.asarray(getattr(cake, cake.COLLECTED)).reshape(
            cake.num_stations, 2, cake.num_species)
        collected = cake.receiver_matrix @ per_station[:, 0]
        if cake.vapour_index is not None:
            collected[cake.vapour_index] += per_station[:, 1].sum(axis=0)

        v = cake.vapour_index
        evaporated = (collected[v].copy() if v is not None
                      else np.zeros(cake.num_species))
        filtrates = (np.delete(collected, v, axis=0) if v is not None
                     else collected)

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
            'filtrate_liquid': filtrates.sum(axis=0),
            'evaporated': evaporated,
            'receiver_liquid': collected,
        }
