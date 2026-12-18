# -*- coding: utf-8 -*-
"""
Nutsche filter on the MultiPhaseVessel architecture.

One stationary chamber works through a repeating schedule of steps (fill,
filter, wash, deliquor, dry, resuspend, discharge, clean), with the cake
law, deliquoring, drying, cloth fouling, filtrate receivers and an optional
depth-resolved cake.

This module is self-contained: it depends on PharmaPy only. The chamber
physics lives in ``FilterCakeMechanism`` below, which declares no solver
states and knows nothing about when anything happens; ``NutscheCakeMechanism``
adds the state layout and the timetable.

The cake is a solver state. Crystals build up while the feed valve is open
and leave during a discharge step, so a whole run is one integration with no
state jumps, and the unit therefore works as a ConcurrentVessel member.

Model, per m2 of filter:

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

Assumptions:
- crystals spread evenly over the filter as they arrive;
- the chamber has no height limit (``cake_height`` is reported);
- the solver step must stay below the shortest step, or it can jump over one
  (``max_step``). Standalone solves set this; a ConcurrentVessel's integrator
  needs ``maxh`` set by hand.

Importing this module caps the relative step of scipy's finite-difference
Jacobian, in process, for the BDF and Radau solvers
(``_cap_scipy_jacobian_steps``). A chamber spends most of a cycle with whole
blocks of its state frozen, which is exactly the case scipy's ``num_jac``
grows its step for without limit.

Units: length [m], size [um], pressure [Pa], mass [kg], time [s].
"""

import copy
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import matplotlib.pyplot as plt
# numpy, until a trace is being built, when it forwards to jax.numpy;
# every PharmaPy module on the right-hand side imports it this way.
import PharmaPy.xp as np
import PharmaPy.xp as xp
from matplotlib.ticker import AutoMinorLocator
from scipy.sparse import csr_matrix

from PharmaPy.Commons import trapezoidal_rule
from PharmaPy.ConcurrentVessel import CoupledInlet, StreamLink
from PharmaPy.DataClasses import (IntraPhaseProcess, PhaseMapping, PhaseRef,
                                  ResolvedPhaseTransfer,
                                  ResolvedStreamConnection, StateEvent,
                                  StateKey, StateVariable, StreamConditions,
                                  StreamConnection, TransferResult)
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Mechanisms import Mechanism, OneDFVMMechanism
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import SolidPhase
from PharmaPy.Plotting import plot_function
from PharmaPy.ProcessControl_Refactored import Controller
from PharmaPy.Streams_Refactored import LiquidStream

# Populations are carried in micron-based units, so a volume needs this.
def _cap_scipy_jacobian_steps(max_factor=1e-2):
    """Cap the relative step of scipy's finite-difference Jacobian.

    scipy's ``num_jac`` multiplies a column's step by 10 at every Jacobian
    evaluation while that column has no visible effect (an empty chamber,
    the filtrate volume once a cake has formed, a temperature that does
    not change), with no upper limit. Over a long run the step overflows
    to inf / NaN and the Newton matrix fails ("Factor is exactly
    singular"), or the solver walks into states that no longer make
    physical sense. Capping it changes nothing for columns that do matter.
    Applied once, in-process, to the BDF and Radau solvers.

    A nutsche chamber spends most of a cycle with whole blocks of its state
    frozen -- an empty chamber before the fill, the crystals while the feed
    valve is shut, the temperature unless a drying step is running -- so
    this is not optional here.
    """
    from scipy.integrate._ivp import bdf, radau

    # Either marker: the carousel module applies the same patch, and
    # whichever is imported first should be the one that wraps.
    if (getattr(bdf.num_jac, '_step_capped', False)
            or getattr(bdf.num_jac, '_carousel_capped', False)):
        return
    original = bdf.num_jac

    def num_jac(fun, t, y, f, threshold, factor, sparsity=None):
        if factor is not None:
            factor = np.minimum(factor, max_factor)
        return original(fun, t, y, f, threshold, factor, sparsity)

    num_jac._step_capped = True
    num_jac._carousel_capped = True
    bdf.num_jac = num_jac
    radau.num_jac = num_jac


_cap_scipy_jacobian_steps()

def _share_of(vol_cry):
    """Volume fraction per bin, finite on an empty cake.

    PharmaPy's own ``vol_cry / np.sum(vol_cry)`` is nan when there are no
    crystals. A select on the total is exact wherever the total is positive
    and merely finite where it is not, which matters because a nan in the
    branch a ``where`` discards still poisons a derivative.
    """
    total = vol_cry.sum()
    return vol_cry / np.where(total > 0.0, total, 1.0)


def _alpha_of(csd, x_m, porosity, rho_solid):
    """Specific cake resistance [m/kg] of ``csd`` on grid ``x_m`` [m].

    PharmaPy.CakePhysics.get_alpha, arithmetic for arithmetic, on the xp
    shim: that module imports plain numpy, which raises on a tracer.
    """
    kv = 0.524              # number-based CSD to volume-based
    del_x_dist = np.diff(x_m)
    node_x_dist = (x_m[:-1] + x_m[1:]) / 2
    node_CSD = (csd[:-1] + csd[1:]) / 2

    vol_cry = node_CSD * del_x_dist * (kv * node_x_dist ** 3)
    vol_frac = _share_of(vol_cry)
    alpha_x = (180 * (1 - porosity) / porosity ** 3
               / node_x_dist ** 2 / rho_solid)
    return (alpha_x * vol_frac).sum()


def _sat_inf_of(x_vec, csd, deltaP, porosity, height, props):
    """Irreducible saturation [-]; PharmaPy.CakePhysics.get_sat_inf on xp.

    Only the float branch of the original is kept: surface tension and
    liquid density are numbers here, never vectors.
    """
    surf_tens, rho_liq = props
    kv = 0.524
    del_x_dist = np.diff(x_vec)
    node_x_dist = (x_vec[:-1] + x_vec[1:]) / 2
    node_CSD = (csd[:-1] + csd[1:]) / 2

    capillary_number = (porosity ** 3 * node_x_dist ** 2
                        * (rho_liq * _GRAV * height + deltaP)
                        / (1 - porosity) ** 2 / height / surf_tens)
    vol_cry = node_CSD * del_x_dist * (kv * node_x_dist ** 3)

    s_inf = 0.155 * (1 + 0.031 * capillary_number ** (-0.49))
    s_inf = np.where(s_inf > 1, 1, s_inf)
    return (_share_of(vol_cry) * s_inf).sum()


_GRAV = 9.8                 # [m/s2], as PharmaPy.CakePhysics has it

VOLUME_UNIT_FACTOR = 1e-18

LIQUID_REF = PhaseRef('liquid', 0)
SOLID_REF = PhaseRef('solid', 0)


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

@dataclass
class Fouling:
    """
    Cloth fouling: each chamber's cloth resistance grows with the filtrate
    that has passed through it, and is partly restored at discharge.

        dR_m/dt = rate * q                 (q: filtrate flux [m3/(m2 s)])

    so R_m = R_m0 + rate * V, V the filtrate per cloth area [m3/m2]; a
    linear (cake-type / intermediate blocking) law. Every chamber has its
    own cloth, which stays with it. At discharge the cloth is rinsed,
    removing ``rinse_recovery`` of the fouling (0: none,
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
# The cake, shared by every chamber of this unit
# ----------------------------------------------------------------------
class FilterCakeMechanism(Mechanism):
    """
    One filter chamber: the cake physics, with no schedule and no states.

    This is the chamber-local half of a filter -- the geometry, the cake and
    cloth resistances, the filtrate flux, the 1D saturation profile and the
    drying front. It declares no solver states and knows nothing about when
    anything happens; a subclass adds a state layout and a timetable. Every
    method here takes the state it works on as an argument, so the same
    physics serves a vessel with one chamber or with several.

    Units are per m2 of chamber area throughout.
    """

    LIQUID = 'chamber_liquid'
    POOL = 'supernatant'               # 1D: liquid standing on the cake
    CLOTH = 'chamber_cloth'            # each chamber's cloth R_m [1/m]
    FILTRATE = 'chamber_filtrate'
    COLLECTED = 'filtrate_collected'   # per receiver, then the vapour
    WASH_USED = 'wash_used'
    TEMP = 'chamber_temp'

    PERMEABILITY_EXPONENT = 3.4          # (2 + 3 lambda) / lambda
    GAS_PERMEABILITY_EXPONENT = 1.4      # (2 + lambda) / lambda, lambda = 5
    PORE_SIZE_LAMBDA = 5.0
    OVERFILL = 0.02        # 1D: p_c falls by p_b per 2 % over saturation
    EXIT_SMOOTHING = 10.0  # 1D: Pa, smooths the no-backflow exit
    OVERFILL_SMOOTHING = 0.5  # 1D: p_c bends into over-fill over 0.5 OVERFILL
    GAS_CONSTANT = 8.314462618           # J/(mol K)


    def __init__(self, owning_phase, x_grid, num_species, axial_cells=None,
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
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.num_bins = len(self.x_grid)
        self.num_species = int(num_species)
        # The physics below is written over an array of chambers so that a
        # vessel holding several can reuse it unchanged; here there is one.
        self.num_chambers = 1

        self.dx = OneDFVMMechanism._cell_widths(self.x_grid)
        self.x_cubed_dx = self.x_grid ** 3 * self.dx

        nb, ns = self.num_bins, self.num_species

        # Chamber contents and charge constants. Kept as length-1 arrays so
        # the physics below is written once, whatever holds it.
        self.crystals = np.zeros((1, nb))         # [#/(um m2)]
        self.csolids = np.zeros(1)                # [kg/m3]
        self.alpha = np.zeros(1)
        self.sat_inf = np.zeros(1)
        self.p_thresh = np.zeros(1)

        # Settings and constants, filled in by the unit.
        self.deltaP = np.zeros(1)
        self.wash_mask = np.zeros(1, dtype=bool)
        self.gate_wash = True
        self.area = None
        self.rho_solid = None
        self.kv = None
        self.rho_liquid = None
        self.visc = None
        self.r_medium = None                      # clean cloth [1/m]
        self.porosity = None
        self.fouling = None                       # Fouling or None
        self.cloth_uses = np.zeros(1, dtype=int)
        self.cleanings = 0

        # Drying (filled in by the unit when the chamber dries).
        self.drying_mask = np.zeros(1, dtype=bool)
        self.gas_temp = np.zeros(1)
        self.feed_temp = 298.15
        self.vapour_index = None
        self.drying = None                        # SimpleNamespace of props
        self.cake_temp = 298.15                   # last discharge [K]

        self.switch_width = 0.02
        self.void_floor = 1e-7
        self.cake_min_width = 1e-4

        # Cake discharged, as a flow.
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

    def solids_per_area(self, n):
        """Crystal mass [kg/m2] from number densities per m2 (or [kg] from
        absolute numbers): rho_s kv mu_3."""
        return (self.rho_solid * self.kv * VOLUME_UNIT_FACTOR
                * (np.asarray(n) * self.x_cubed_dx).sum(axis=-1))

    def local_physics(self, m3, f, T=None, pool=None, r_m=None):
        """Saturation, filtrate flux, layer rates and (while drying)
        evaporation. ``m3`` is (chambers, layers, species); ``pool`` is the
        supernatant standing on the cake (1D only), (chambers, species)."""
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

    def axial_physics(self, m3, pool, w, q_formation, r_m):
        """Layer-to-layer liquid flow of a depth-resolved cake (Destro et
        al. 2021, Eqs. 19-24), blended with cake formation (Ruth) while
        supernatant stands on the cake. Each layer's rate depends on its
        neighbours, the supernatant and the filtrate volume only (see
        ``jacobian_pattern``)."""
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
        """Sauter mean size of the chamber's crystals [m] (0 if empty)."""
        mu3 = (self.crystals * self.x_cubed_dx).sum(axis=-1)
        mu2 = (self.crystals * self.x_grid ** 2 * self.dx).sum(axis=-1)
        return np.where(mu2 > 0, mu3 / np.maximum(mu2, 1e-300), 0.0) * 1e-6

    def drying_physics(self, m, w, s_red, T, r_m):
        """Gas flux, evaporation and heat terms of a drying chamber."""
        nst, ns = self.num_chambers, self.num_species
        zero = {'evaporation': np.zeros((nst, ns)),
                'gas_mass_flux': np.zeros(nst),
                'temp_rate': np.zeros(nst)}
        mask = self.drying_mask & self.occupied
        if self.drying is None or T is None:
            return zero
        # Whether a chamber is drying is a state. Every term below is
        # already gated on mask, so the short cut is an optimisation and
        # not the semantics, and it can simply be skipped while tracing.
        if not xp.is_traced(mask) and not mask.any():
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
        Filtrate receiver this step drains into.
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

    def values_at(self, time):
        """Every setting at ``time`` as plain numbers, for ``xp.of_time``.

        ``at`` returns a ``Step`` object and the rates then branch on it,
        which a trace cannot follow. The schedule depends on time alone,
        though, so a compiled right-hand side can take these numbers as
        inputs and keep its exact derivative with respect to the state.
        Every entry is a float or an array of floats, as ``of_time``
        requires; booleans are 0.0 / 1.0.
        """
        now = self.at(time)
        step = now.step
        def flag(name):
            return 0.0 if step is None else float(bool(getattr(step, name)))

        def given(name, default=0.0):
            value = None if step is None else getattr(step, name)
            return default if value is None else float(value)

        receivers = np.zeros(len(self.steps))
        if now.index >= 0:
            receivers[now.index] = 1.0

        return {
            'deltaP': float(now.deltaP),
            'feed': float(now.feed),
            'wash': float(now.wash),
            'tau': float(now.tau),
            'cycle': float(now.cycle),
            'index': float(now.index),
            'running': 0.0 if step is None else 1.0,
            'duration': 1.0 if step is None else float(step.duration),
            'drying': flag('drying'),
            'discharge': flag('discharge'),
            'resuspend': flag('resuspend'),
            'clean': flag('clean'),
            'gas_temp': given('gas_temp'),
            'dissolution_rate': given('dissolution_rate'),
            # Solubility is optional per step; -1 stands for "not given",
            # since of_time needs a number of the same shape every time.
            'solubility': given('solubility', -1.0),
            'step_onehot': receivers,
        }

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

class NutscheCakeMechanism(FilterCakeMechanism):
    """One chamber whose crystals are a solver state and whose settings
    follow a schedule."""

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
        super().__init__(owning_phase, x_grid, num_species, **cake_options)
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
        boundary = FilterCakeMechanism.empty_boundary(num_bins, num_species)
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

    def schedule_values(self, time):
        """What the rates need from the schedule, as plain numbers.

        A function of time ALONE, which is what lets ``xp.of_time`` hand it
        to a traced right-hand side as an input: the schedule keeps its
        Python, and the derivative with respect to the state is untouched.
        The two rates below belong here rather than in the right-hand side
        because they too depend on nothing but the schedule and the fouling.
        """
        values = self.schedule.values_at(time)
        values['discharge_k'] = self._discharge_k(values)
        values['cloth_k'] = self._cloth_k(values)
        # Which receiver this step drains into, as a vector to multiply by,
        # since a traced step index cannot be used as a subscript.
        picked = np.zeros(self.num_receivers)
        index = int(values['index'])
        if index >= 0:
            picked[self.step_receivers[index]] = 1.0
        values['receiver_onehot'] = picked
        return values

    def _discharge_k(self, v):
        """k_d [1/s] emptying the chamber at schedule point ``v``."""
        if not v['discharge']:
            return 0.0
        length = v['duration']
        return 2.0 / (max(length - v['tau'], 0.0)
                      + self.DISCHARGE_TAIL * length)

    def dissolution(self, v, crystals, m):
        """
        Crystals dissolving in a resuspend step.

        Every crystal shrinks at ``dissolution_rate`` [um/s] (Delta-L, as
        ``continuous_dissolver``), which on the size grid is advection toward
        smaller sizes; crystals below the first node leave it. Returns the
        number rate [#/(um m2 s)] and the mass that joins the liquid
        [kg/(m2 s)], which is exactly what the crystals lost.
        """
        none = (np.zeros(self.num_bins), np.zeros(self.num_species))
        # Static: no solid fractions, no dissolution, whatever the schedule.
        if self.solid_frac is None:
            return none
        rate = v['resuspend'] * v['dissolution_rate']

        # Solvent, and the crystal species already in solution [kg/m2].
        # Both the saturation gate and whether a solubility was given at all
        # are selects rather than branches: the first comes off the state,
        # and the second off the schedule, which a trace takes as an input.
        solute = (np.maximum(m, 0.0) * self.solid_frac).sum()
        solvent = np.maximum(m[self.solvent_index], 0.0)
        capacity = np.maximum(v['solubility'], 0.0) * solvent
        room = capacity - solute
        gate = _smooth_step(
            room / (self.SOLUBILITY_BAND * np.maximum(capacity, 1e-30)))
        # -1 marks a step that named no solubility; nothing limits it.
        rate = rate * np.where(v['solubility'] >= 0.0, gate, 1.0)
        rate = np.maximum(rate, 0.0)

        n = np.maximum(crystals, 0.0)
        # Finite volume, upwind from the larger size: the face above cell k
        # carries rate * n[k + 1] down into it, and the bottom face carries
        # rate * n[0] off the grid.
        flux = rate * n                                   # [#/(m2 s)]
        # dx is one number on a uniform grid, one per bin otherwise.
        dx = np.broadcast_to(np.atleast_1d(self.dx), n.shape)
        # Built by concatenation rather than written into: a traced array is
        # immutable, and the two pieces are the interior faces and the last
        # cell, whose flux leaves the grid.
        dn = np.concatenate([(flux[1:] - flux[:-1]) / dx[:-1],
                             np.atleast_1d(-flux[-1] / dx[-1])])
        # What the crystals lost, so the balance closes whatever the grid.
        dissolved = -xp.as_float(self.solids_per_area(dn))
        return dn, dissolved * self.solid_frac

    def _cloth_k(self, v):
        """Rate [1/s] at which the clean step takes the fouling off: exactly
        the rinse (or, every ``clean_every``-th cycle, all of it)."""
        foul = self.fouling
        if foul is None or not v['clean']:
            return 0.0
        full = (foul.clean_every is not None
                and (int(v['cycle']) + 1) % int(foul.clean_every) == 0)
        left = 0.0 if full else 1.0 - foul.rinse_recovery
        return -float(np.log(max(left, self.CLEAN_TAIL ** 2))) / v['duration']

    def profiles(self, completed_state, phaseref, v=None):
        if v is None:
            # The outlet path, which is handed no time of its own and reads
            # the one complete_state left; under a trace that is a tracer,
            # so it goes through of_time exactly as the rates do.
            v = xp.of_time(self.schedule_values, self.now)
        cached_state, cached = self._cache
        # Guard the operands of the comparison itself: the memo is keyed on
        # a time, and under a trace that is a tracer with no truth value.
        if (cached_state is completed_state
                and not xp.is_traced((self.now, cached['time']))
                and cached['time'] == self.now):
            return cached

        y = self.unpack(completed_state, phaseref)
        crystals = np.maximum(y[self.CRYSTALS], 0.0)

        self.crystals = crystals[None, :]
        w = xp.as_float(self.solids_per_area(crystals))
        for name, value in zip(('alpha', 'sat_inf', 'p_thresh'),
                               self.constants(crystals * self.area)):
            setattr(self, name, np.atleast_1d(value))
        pores = self.porosity * w / (self.rho_solid * (1 - self.porosity))
        # c = w / (expressible liquid fed): the solids per m3 of
        # filtrate this charge can still give up.
        c_max = self.MAX_CSOLIDS * self.rho_solid
        free = y[self.LIQUID_FED][0] - pores
        # The same three cases as before, as a select rather than a branch.
        # The inner guard keeps the division finite on the branch not taken.
        self.csolids = np.atleast_1d(
            np.where(free * c_max > w,
                     w / np.where(free > 0.0, free, 1.0),
                     np.where(w > 0.0, c_max, 0.0)))
        self.deltaP = np.atleast_1d(v['deltaP'])
        self.drying_mask = np.atleast_1d(v['drying'] > 0.0)
        self.gas_temp = np.atleast_1d(v['gas_temp'])

        m3 = y[self.LIQUID].reshape(1, self.num_cells, self.num_species)
        pool = y[self.POOL][None, :]
        prof = self.local_physics(m3, y[self.FILTRATE], y[self.TEMP], pool,
                                  y[self.CLOTH])

        k = v['discharge_k']
        m = (m3.sum(axis=1) + pool)[0]
        # The one-hot picks the receiver, so no subscript is taken with a
        # value that may be traced.
        flows = np.outer(v['receiver_onehot'],
                         self.area * prof['filtrate_mass_flux'][0])
        if self.vapour_index is not None:
            flows = xp.add_at(flows, self.vapour_index,
                              self.area * prof['evaporation'][0])

        prof.update(
            time=self.now, now=v, state=y, m=m, discharge=k,
            receiver_liquid_flow=flows,
            gas_flow=self.area * xp.as_float(prof['gas_mass_flux'][0]),
            cake_liquid_flow=self.area * k * np.maximum(m, 0.0),
            cake_crystal_flow=self.area * k * crystals,
            cake_solid_mass_flow=self.area * k * w,
            temp=xp.as_float(y[self.TEMP][0]),
            cloth=xp.as_float(y[self.CLOTH][0]))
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
        return np.minimum(need, feed_liquid.sum()) * below

    def feed_drawn(self, v):
        """(liquid [kg/s], crystals [#/(um s)]) entering the chamber."""
        valve = v['feed'] if self.gate_feed else 1.0
        return (valve * np.asarray(self.boundary['liquid_flow'], float),
                valve * np.asarray(self.boundary['crystal_flow'], float))

    def wash_drawn(self, v):
        """Wash entering [kg/s]; none on an empty chamber if gated.

        'Empty' is a state, so the gate is a select rather than a branch -
        the same hard threshold ``occupied`` tests, not a smoothed one, so
        the number is exactly what it was.
        """
        flow = v['wash'] * np.asarray(self.boundary['wash_flow'], float)
        if not self.gate_wash:
            return flow
        least = self.MIN_SOLIDS_AXIAL if self.axial else self.MIN_SOLIDS
        held = self.solids_per_area(self.crystals)
        return np.where(held > least, flow, 0.0)

    def resuspend_drawn(self, v):
        """Resuspension liquid entering [kg/s]."""
        return v['resuspend'] * np.asarray(self.boundary['resuspend_flow'],
                                           float)

    def get_solver_state_rates(self, process, phase, time, completed_state):
        ref = process.phaseref
        self.now = xp.as_float(time)
        # The schedule depends on time alone, so a trace takes its numbers as
        # inputs and keeps its exact derivative with respect to the state.
        v = xp.of_time(self.schedule_values, time)
        prof = self.profiles(completed_state, ref, v)
        y, A = prof['state'], self.area
        k = prof['discharge']

        feed_l, feed_n = self.feed_drawn(v)
        wash = self.wash_drawn(v)
        soak = self.resuspend_drawn(v)
        solids_in = xp.as_float(self.solids_per_area(feed_n))
        # Crystals redissolving, and the mass that joins the liquid where the
        # resuspension liquid lands.
        d_crystals, d_liquid = self.dissolution(v, y[self.CRYSTALS],
                                                prof['m'])
        added = wash + soak + d_liquid * A

        m3 = y[self.LIQUID].reshape(self.num_cells, self.num_species)
        pool = y[self.POOL]
        dm = (prof['cell_rate'] - prof['cell_evaporation'])[0] - k * m3
        dpool = (prof['pool_rate'] - prof['pool_evaporation'])[0] - k * pool

        if self.axial:
            dpool = dpool + (feed_l + added) / A
            total = feed_l.sum()
            # The feed is a live inlet, so whether it flows is a state, not a
            # fact known while tracing: guard the division instead of
            # branching, and gate the result.
            safe = np.where(total > 0.0, total, 1.0)
            share = feed_l / safe
            into = self.growth_flux(feed_l / A, solids_in / A)
            held = np.maximum(m3, 0.0)
            load = held.sum(axis=1)
            frac = held / np.maximum(load, 1e-30)[:, None]
            carried = into[:, None] * np.vstack([share, frac[:-1]])
            # A layer still empty passes nothing: take feed instead. As a
            # mask, since which layers are empty is a state and
            # flatnonzero's length cannot be known while tracing.
            empty = np.concatenate([np.zeros(1, dtype=bool),
                                    load[:-1] <= 1e-30])
            carried = np.where(empty[:, None], into[:, None] * share, carried)
            carried = carried * np.where(total > 0.0, 1.0, 0.0)
            dpool = dpool - carried.sum(axis=0) + carried[1:].sum(axis=0)
            # dm[:-1] -= carried[1:], without writing into dm.
            dm = dm + carried - np.concatenate(
                [carried[1:], np.zeros((1, self.num_species))])
        else:
            dm = xp.add_at(dm, 0, (feed_l + added) / A)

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
            self.CLOTH: (prof['cloth_rate'] - v['cloth_k']
                         * (y[self.CLOTH] - self.r_medium)),
            self.COLLECTED: collected.reshape(-1),
            self.FED: feed_l,
            self.WASH_USED: wash,
            self.RESUSPEND_USED: soak,
            self.SOLIDS_FED: np.atleast_1d(solids_in),
            self.SOLIDS_OUT: np.atleast_1d(prof['cake_solid_mass_flow']),
            self.DISSOLVED: np.atleast_1d(d_liquid.sum() * A),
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
        The cake, cloth and drying settings. The wash stream goes to this
        one chamber whenever a wash step is running. ``fouling``: a clean
        step rinses the cloth, and cleans it fully every
        ``clean_every``-th cycle; nothing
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
    MOTHER_LIQUOR = 'filtrate'
    WASH_FILTRATE = 'wash_filtrate'
    VAPOUR = 'vapour'
    DRYING_GAS = {'visc': 1.9e-5, 'cp': 1010.0, 'mw': 0.029,
                  'pressure': 101325.0, 'diffusivity': 1.5e-5}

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
        self.step_receivers = self._assign_receivers(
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
        # Matched on the fields rather than the class: another module may
        # carry its own Fouling, and an identical dataclass from elsewhere
        # should not be refused over its identity.
        if fouling is not None and not all(
                hasattr(fouling, f) for f in ('rate', 'rinse_recovery',
                                              'clean_every',
                                              'clean_downtime')):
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

    # Plumbing that does not depend on the schedule: phases and outlet
    # connections, stream building, the two inlets, the drying constants
    # and the outlet resolution.

    @classmethod
    def _assign_receivers(cls, steps, separate_wash_filtrate):
        """The filtrate receiver of every step, in step order."""
        washes = [i for i, s in enumerate(steps) if s.wash]
        first_wash = washes[0] if washes else len(steps)

        receivers = []
        for i, step in enumerate(steps):
            name = step.receiver
            if name is None:
                name = (cls.WASH_FILTRATE
                        if separate_wash_filtrate and i >= first_wash
                        else cls.MOTHER_LIQUOR)
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f'Receiver {name!r} of step '
                                 f'{step.name!r} must be an identifier.')
            if name in ('cake', cls.VAPOUR):
                raise ValueError(f"{name!r} is a reserved outlet; pick "
                                 'another receiver name.')
            receivers.append(name)
        return receivers

    def default_diff_states_from_phases(self):
        """No phase inventory: the chambers and the buffer are the state."""
        return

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
        """The wash liquid, drawn while a wash step runs."""
        self._wash_stream = stream
        self._rebuild_inlets()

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
            "NutscheFilter builds its own outlets: 'cake' and one per "
            'filtrate receiver.')

    @property
    def cake(self):
        """The chamber's mechanism (states and contents)."""
        return self._cake

    @property
    def vapour_index(self):
        """Row of the vapour receiver, or None when no step dries."""
        if self.VAPOUR in self.receiver_names:
            return self.receiver_names.index(self.VAPOUR)
        return None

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
            # `or 0.0` would ask a traced value for its truth: test it
            # against None instead.
            slurry_vol_flow = sum(
                xp.as_float(0.0 if t.vol_flow is None else t.vol_flow)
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

    def add_outlet_terms(self, buffer, time, completed_state,
                         resolved_outlets):
        """The outflows are already in the chamber's rates."""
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

    def _drying_constants(self, liquid, solid):
        """Species and gas properties a drying step uses."""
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
        per_area = xp.as_float(cake.solids_per_area(crystals)) / self.area

        alpha, sat_inf, p_thresh = specs
        x_m = x_grid * 1e-6
        if alpha is None:
            alpha = _alpha_of(crystals, x_m, eps, cake.rho_solid)
        number = trapezoidal_rule(x_m, crystals)
        if sat_inf is None:
            # Floored at the threshold below which the answer is thrown away
            # anyway: the correlation divides by the height, and an empty
            # cake would put an infinity in the arm of the select not taken.
            height = (np.maximum(per_area, cake.MIN_SOLIDS)
                      / (cake.rho_solid * (1 - eps)))
            sat_inf = _sat_inf_of(x_m, crystals, self.dP_ref, eps, height,
                                  (self.surf_tens, cake.rho_liquid))
        if p_thresh is None:
            p_local = 4.6 * (1 - eps) * self.surf_tens / eps / x_m
            p_thresh = (trapezoidal_rule(x_m, p_local * crystals)
                        / np.where(number > 0.0, number, 1.0))

        out = (alpha, sat_inf, p_thresh)
        if self._reference is not None:
            # Below MIN_SOLIDS there is no cake worth the name and the
            # reference charge stands in. How much is held is a state, so
            # this is a select, not the branch it used to be.
            thin = per_area < cake.MIN_SOLIDS
            out = tuple(np.where(thin, ref, value)
                        for ref, value in zip(self._reference, out))

        if not xp.is_traced(out) and not 0 <= float(out[1]) < 1:
            # Only off the traced path: a trace cannot look at the value,
            # and solve_unit checks the reference charge before it starts.
            raise ValueError('sat_inf must lie in [0, 1).')
        return tuple(xp.as_float(value) for value in out)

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
            # _resolve_outlets is handed no time; a traced value passes
            # through as it is, and nothing branches on it.
            self._cake.now = xp.as_float(time)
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
                context._cake.now = xp.as_float(time)
                return context.output_value(_name, completed_state)

            self.output_state_collection.add(StateVariable(
                name=name, dim=dims.get(dim, dim), units=units,
                state_type='post', index=index.get(dim),
                compute_value=compute), overwrite=True)

    def output_value(self, name, completed_state):
        # A ConcurrentVessel evaluates its members' reported states inside
        # the traced right-hand side, so every 'meaningless here, report 0'
        # case below is a select rather than a branch, and the divisions it
        # guards are floored so the arm that is discarded stays finite.
        cake = self._cake
        prof = cake.profiles(completed_state, LIQUID_REF)
        now = prof['now']
        w = xp.as_float(prof['w'][0])
        held = xp.as_float(prof['liquid_mass'][0])
        full = w > cake.MIN_SOLIDS

        for r, receiver in enumerate(self.receiver_names):
            flow = prof['receiver_liquid_flow'][r]
            if name == receiver + '_mass_flow':
                return xp.as_float(flow.sum())
            if name == receiver + '_mass_frac':
                total = flow.sum()
                return np.where(total > 0, flow / np.where(total > 0,
                                                           total, 1.0),
                                0.0 * flow)

        liquid_flow = prof['cake_liquid_flow']
        vol_liquid = xp.as_float(liquid_flow.sum()) / cake.rho_liquid
        vol_slurry = vol_liquid + prof['cake_solid_mass_flow'] / cake.rho_solid
        safe_liquid = np.where(vol_liquid > 0, vol_liquid, 1.0)
        safe_slurry = np.where(vol_slurry > 0, vol_slurry, 1.0)
        mw = np.asarray(self.Phases.get_phase_from_ref(LIQUID_REF).mw)
        values = {
            'step': lambda: now['index'],
            'feed_valve': lambda: now['feed'],
            'pressure_drop': lambda: now['deltaP'],
            'cake_solids': lambda: w,
            'cake_height': lambda: w / (cake.rho_solid * (1 - cake.porosity)),
            'liquid_per_area': lambda: held,
            # Meaningless without a cake, so 0 there.
            'saturation': lambda: np.where(
                full, xp.as_float(prof['saturation'][0]), 0.0),
            'chamber_lod': lambda: np.where(
                full, held / np.where(full, held + w, 1.0), 0.0),
            'filtrate_flux': lambda: xp.as_float(prof['flux'][0]),
            'cloth_resistance': lambda: prof['cloth'],
            'drying_gas_flow': lambda: prof['gas_flow'],
            'cake_vol_flow': lambda: vol_slurry,
            'cake_mole_conc': lambda: np.where(
                vol_liquid > 0, liquid_flow / mw / safe_liquid, 0.0),
            'cake_distrib': lambda: np.where(
                vol_slurry > 0,
                prof['cake_crystal_flow'] / safe_slurry, 0.0),
            'cake_solid_mass_flow': lambda: prof['cake_solid_mass_flow'],
            'cake_liquid_mass_flow': lambda: xp.as_float(liquid_flow.sum()),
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

        # One line per filtrate receiver.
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
            # The valve is a function of time alone, and in a vessel this
            # runs inside the traced right-hand side, so it goes through
            # of_time like everything else the schedule decides.
            values['vol_flow'] = (
                values['vol_flow']
                * xp.of_time(self.schedule.feed_opening, time))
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
