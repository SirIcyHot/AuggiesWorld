# -*- coding: utf-8 -*-
"""
Continuous vacuum belt filter on the MultiPhaseVessel architecture.

The belt is a moving bed. Slurry lands on it at z = 0, a vacuum pulls the
mother liquor through the forming cake and the cloth, an optional wash zone
sprays fresh liquid on the formed cake, and the cake is discharged at the end
of the belt, z = L. The unit has two outlets: the cake (the default output,
a slurry stream with a crystal size distribution) and the filtrate.

The feed is whatever the upstream unit hands over. A static stream works, and
so does a solved continuous vessel connected through a flowsheet: the vessel
interpolates the upstream trajectory (``y_upstream``) and routes the upstream
crystal size distribution to the inlet stream's population balance, exactly
as it does for a crystallizer. The filter reads that CSD and lays it on the
belt.

Model
-----
The belt is cut into ``num_cells`` finite volumes along z. Every cell carries
amounts per m2 of belt, and the cake is depth-averaged (lumped through its
thickness):

    n_k   crystal number density    [#/(um m2)], one value per size bin k
    m_j   liquid mass               [kg/m2], one value per species j
          (supernatant above the cake plus liquid in its pores)
    f     cumulative filtrate        [m3/m2]
    c     solids per m3 of expressible filtrate in this cell's feed [kg/m3]

All four are carried by the belt at speed u, so each obeys

    d(.)/dt + u d(.)/dz = source

discretised with first-order upwinding. The sources are:

    crystals    none: a filter neither grows nor dissolves crystals.
    liquid      -rho_L q x_j + wash_j
    filtrate    +q
    c           none: c is a property of the slurry a cell was loaded with.

where x_j is the liquid's mass fraction in the cell (each cell is well mixed)
and q is the local filtrate flux [m3/(m2 s)].

Filtrate flux. Two regimes, blended smoothly around a saturation of one:

    cake formation (liquid stands on the cake, S > 1):
        q = dP / (mu (alpha w_cake + R_m)),   w_cake = min(w, c f)

    deliquoring (gas has entered the pores, S < 1):
        q = S*^3.4 (dP - p_b)+ / (mu (alpha w + R_m))
        S* = (S - S_inf) / (1 - S_inf)

with w = rho_s kv mu_3 the solids per m2, the saturation S the liquid volume
over the cake's pore volume eps w / (rho_s (1 - eps)), and p_b the threshold
(entry) pressure. The formation form is classic cake filtration, the same
equation `SolidLiquidSep_Refactored.Filter` integrates in time: cake builds
in proportion to the filtrate passed (w_cake = c f) until all the solids are
in it, which happens exactly when the liquid has drained to the pore volume,
S = 1. The deliquoring form is a lumped Wakeman relative permeability, with
the same exponent and the same S_inf and p_b correlations
`DeliquoringStep` uses, but averaged over the cake depth rather than resolved
through it.

At steady state, belt position is batch time: tau = z / u. A column of cake
travelling along the belt experiences exactly what a batch filter charge
does over time.

Boundary at z = 0. The feed's crystal flow (number density per m3 of slurry
times the slurry's volumetric flow, as `MultiPhaseVessel` reads any slurry
feed) enters cell 1 as an advective flux:

    u n(0, L) = (1 - loss(L)) N_feed(L) / W

``solids_loss`` is the fraction of each size passing the cloth; those
crystals go straight to the filtrate. The feed liquid enters the same way.

Wash zone. ``wash_zone = (z_start, z_end)`` marks the cells whose centres lie
in that range. The wash stream (``WashInlet``) is spread uniformly over that
belt area, so each wash cell receives

    wash_j = m_wash,j / (W * sum of wash-cell lengths)    [kg/(m2 s)]

i.e. the wash flow divided evenly among the wash cells (by area, which is
the same thing on a uniform grid). Each cell's liquid is well mixed, so this
is dilution washing; plug-flow displacement through the cake depth would
need the depth resolved.

Outlets. Cake: the last cell discharged at u W per second. Filtrate: the sum
of rho_L q x_j W dz over the cells, plus the crystals lost through the cloth.

Assumptions worth knowing
-------------------------
- Isothermal; temperature is the feed's.
- The liquid density and viscosity are constants, taken from the feed liquid
  when the unit is compiled. A wash of very different density is therefore
  approximate.
- The cake is incompressible (constant alpha and porosity).
- No liquid travels along the belt except with it.

Units
-----
Length [m], belt speed [m/s], size [um], pressure [Pa], mass [kg], time [s].
"""

import copy
import warnings
from types import SimpleNamespace

# numpy, until a trace is being built, when it forwards to jax.numpy;
# every PharmaPy module on the right-hand side imports it this way.
import PharmaPy.xp as np
import PharmaPy.xp as xp
from scipy.optimize import least_squares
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
from PharmaPy.ProcessControl_Refactored import Controller

try:
    from .continuous_filter import SlurryFlow, stream_from_flow
except ImportError:
    from continuous_filter import SlurryFlow, stream_from_flow

# A micron-based third moment times this is m**3.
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


# ----------------------------------------------------------------------
# The belt as a mechanism
# ----------------------------------------------------------------------

class BeltCakeMechanism(Mechanism):
    """
    The cake on the belt, as a profile-owning mechanism.

    Holds the four belt profiles as solver states, the way the population
    balance holds a crystal distribution and `DeliquoringMechanism` holds a
    saturation profile. The physical constants and the feed boundary are
    given to it by `ContinuousFilter`, the only object that sees the feed.
    """

    DISTRIB = 'belt_distrib'
    LIQUID = 'belt_liquid'
    FILTRATE = 'belt_filtrate'
    CSOLIDS = 'belt_csolids'

    PERMEABILITY_EXPONENT = 3.4

    def __init__(self, owning_phase, num_cells, x_grid, num_species):

        super().__init__()

        self.owning_phase = owning_phase
        self.num_cells = int(num_cells)
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.num_bins = len(self.x_grid)
        self.num_species = int(num_species)

        # Same cell widths as the FVM population balance, so a moment taken
        # here matches the one the upstream and downstream vessels take.
        self.dx = OneDFVMMechanism._cell_widths(self.x_grid)
        self.x_cubed_dx = self.x_grid ** 3 * self.dx

        nz = self.num_cells

        setattr(self, self.DISTRIB, np.zeros(nz * self.num_bins))
        setattr(self, self.LIQUID, np.zeros(nz * self.num_species))
        setattr(self, self.FILTRATE, np.zeros(nz))
        setattr(self, self.CSOLIDS, np.zeros(nz))

        def state(name, dim, units):
            # None of these is an inventory the vessel's positivity limiter
            # can reason about; the flux law itself vanishes as the liquid
            # runs out, which is what keeps the profiles non-negative.
            return StateVariable(name=name, dim=dim, units=units,
                                 state_type='diff',
                                 limit_negative_inventory=False)

        self.solver_states = (
            state(self.DISTRIB, nz * self.num_bins, '#/(um m2)'),
            state(self.LIQUID, nz * self.num_species, 'kg/m2'),
            state(self.FILTRATE, nz, 'm3/m2'),
            state(self.CSOLIDS, nz, 'kg/m3'),
        )

        self._update_exposed_attributes()

        # Constants, filled in by the unit at compile time.
        self.belt_speed = None
        self.belt_width = None
        self.dz = None
        self.rho_solid = None
        self.kv = None
        self.rho_liquid = None
        self.visc = None
        self.alpha = None
        self.r_medium = None
        self.deltaP = None
        self.porosity = None
        self.sat_inf = None
        self.p_thresh = None
        self.wash_mask = np.zeros(nz, dtype=bool)
        self.wash_area = 0.0

        # Regularisations. switch_width is the saturation band over which
        # formation hands over to deliquoring; the void floor is a liquid
        # film [m] that keeps the saturation finite on an empty cell.
        self.switch_width = 0.02
        self.void_floor = 1e-7
        self.cake_min_width = 1e-4    # [kg/m2], for the smooth minimum

        # Feed boundary, refreshed by the unit on every inlet resolution.
        self.boundary = self.empty_boundary(self.num_bins, self.num_species)

        self._cache = (None, None)

    @staticmethod
    def empty_boundary(num_bins, num_species):
        return {
            'crystal_flow': np.zeros(num_bins),   # to the cake [#/(um s)]
            'fines_flow': np.zeros(num_bins),     # through the cloth
            'liquid_flow': np.zeros(num_species),  # [kg/s]
            'wash_flow': np.zeros(num_species),    # [kg/s]
            'csolids': 0.0,                        # [kg/m3]
        }

    def get_overrides(self):
        return {}

    # ---------------- profiles ----------------

    def solids_per_area(self, n):
        """Crystal mass per m2 [kg/m2] from number densities per m2."""
        return (self.rho_solid * self.kv * VOLUME_UNIT_FACTOR
                * (n * self.x_cubed_dx).sum(axis=-1))

    def local_physics(self, n, m, f, c):
        """
        Everything that follows from the cell states, vectorised over cells.

        Takes 2-D n and m (cells by bins, cells by species) and 1-D f and c,
        so the steady-state initialiser can call it one cell at a time.
        """
        eps = self.porosity

        w = self.solids_per_area(n)
        liquid_mass = m.sum(axis=-1)
        vol_liquid = liquid_mass / self.rho_liquid
        vol_pores = eps * w / (self.rho_solid * (1.0 - eps))

        saturation = vol_liquid / (vol_pores + self.void_floor)

        w_cake = _smooth_min(w, c * f, self.cake_min_width)
        w_cake = np.maximum(w_cake, 0.0)

        q_formation = self.deltaP / (
            self.visc * (self.alpha * w_cake + self.r_medium))

        s_red = np.clip((saturation - self.sat_inf) / (1.0 - self.sat_inf),
                        0.0, 1.0)
        drive = max(self.deltaP - self.p_thresh, 0.0)
        q_deliquoring = (s_red ** self.PERMEABILITY_EXPONENT * drive
                         / (self.visc * (self.alpha * w + self.r_medium)))

        width = self.switch_width
        blend = _smooth_step((saturation - (1.0 - width)) / (2.0 * width))

        flux = blend * q_formation + (1.0 - blend) * q_deliquoring

        mass_frac = m / np.maximum(liquid_mass, 1e-30)[..., None]

        return {
            'w': w,
            'liquid_mass': liquid_mass,
            'vol_liquid': vol_liquid,
            'saturation': saturation,
            'flux': flux,
            'filtrate_mass_flux': (self.rho_liquid * flux)[..., None]
            * mass_frac,
        }

    def unpack(self, completed_state, phaseref):
        nz = self.num_cells

        def get(name):
            return np.asarray(completed_state[StateKey(name, phaseref)],
                              dtype=float)

        return (get(self.DISTRIB).reshape(nz, self.num_bins),
                get(self.LIQUID).reshape(nz, self.num_species),
                get(self.FILTRATE).reshape(nz),
                get(self.CSOLIDS).reshape(nz))

    def profiles(self, completed_state, phaseref):
        """States, local physics and outlet flows, cached per state dict."""
        cached_state, cached = self._cache

        if cached_state is completed_state:
            return cached

        n, m, f, c = self.unpack(completed_state, phaseref)
        prof = self.local_physics(n, m, f, c)
        prof.update(n=n, m=m, f=f, c=c)

        uw = self.belt_speed * self.belt_width

        prof['cake_crystal_flow'] = uw * n[-1]                 # [#/(um s)]
        prof['cake_liquid_flow'] = uw * m[-1]                  # [kg/s]
        prof['cake_solid_mass_flow'] = uw * prof['w'][-1]      # [kg/s]
        prof['filtrate_liquid_flow'] = self.belt_width * (
            prof['filtrate_mass_flux'] * self.dz[:, None]).sum(axis=0)

        self._cache = (completed_state, prof)

        return prof

    # ---------------- balances ----------------

    def rates_from(self, n, m, f, c, prof):
        """d/dt of the four profiles, given the states and their physics."""
        u = self.belt_speed
        W = self.belt_width
        dz = self.dz
        bnd = self.boundary

        # Upwind face values; face 0 is the feed boundary.
        n_up = np.vstack([bnd['crystal_flow'] / (u * W), n[:-1]])
        m_up = np.vstack([bnd['liquid_flow'] / (u * W), m[:-1]])
        # atleast_1d on the boundary value, not a bare [x]: numpy takes a
        # nested sequence here, jax.numpy's concatenate wants arrays.
        f_up = np.concatenate([np.zeros(1), f[:-1]])
        c_up = np.concatenate([np.atleast_1d(bnd['csolids']), c[:-1]])

        dn = -u * (n - n_up) / dz[:, None]
        dm = -u * (m - m_up) / dz[:, None] - prof['filtrate_mass_flux']
        df = -u * (f - f_up) / dz + prof['flux']
        dc = -u * (c - c_up) / dz

        if self.wash_area > 0:
            # Which cells are under the wash is belt geometry, fixed for the
            # run, so this stays an ordinary branch.
            wash = bnd['wash_flow'] / self.wash_area           # [kg/(m2 s)]
            dm = xp.add_at(dm, self.wash_mask, wash)

        return dn, dm, df, dc

    def get_solver_state_rates(self, process, phase, time, completed_state):

        prof = self.profiles(completed_state, process.phaseref)
        dn, dm, df, dc = self.rates_from(prof['n'], prof['m'], prof['f'],
                                         prof['c'], prof)

        ref = process.phaseref

        return TransferResult(
            state_rates={
                StateKey(self.DISTRIB, ref): dn.reshape(-1),
                StateKey(self.LIQUID, ref): dm.reshape(-1),
                StateKey(self.FILTRATE, ref): df,
                StateKey(self.CSOLIDS, ref): dc,
            },
            aux={'phase': phase, 'process': process},
            net_mass_rate=0.0,
        )

    # ---------------- initial profiles ----------------

    def set_empty(self, csolids=0.0):
        """An empty belt; c is the current feed's so it is defined everywhere."""
        nz = self.num_cells
        setattr(self, self.DISTRIB, np.zeros(nz * self.num_bins))
        setattr(self, self.LIQUID, np.zeros(nz * self.num_species))
        setattr(self, self.FILTRATE, np.zeros(nz))
        setattr(self, self.CSOLIDS,
                np.full(nz, xp.as_float(csolids)))

    def set_steady_state(self):
        """
        The steady profiles for the current feed, marched cell by cell.

        At steady state the upwind equations of cell i involve only cells i
        and i - 1, so the belt is solved one cell at a time from the feed
        end: the crystals and c just carry over, and the liquid and filtrate
        of each cell satisfy a small nonlinear system, solved with
        non-negativity bounds.
        """
        u, W, dz = self.belt_speed, self.belt_width, self.dz
        bnd = self.boundary
        ns = self.num_species
        nz = self.num_cells

        n_face = bnd['crystal_flow'] / (u * W)
        m_prev = bnd['liquid_flow'] / (u * W)
        f_prev = 0.0
        c_face = bnd['csolids']

        wash = (bnd['wash_flow'] / self.wash_area if self.wash_area > 0
                else np.zeros(ns))

        n_all = np.tile(n_face, (nz, 1))
        m_all = np.zeros((nz, ns))
        f_all = np.zeros(nz)

        for i in range(nz):
            n_i = n_face[None, :]
            c_i = np.array([c_face])
            wash_i = wash if self.wash_mask[i] else 0.0
            a = u / dz[i]

            def residual(x, m_prev=m_prev, f_prev=f_prev):
                m_i = x[:ns][None, :]
                f_i = x[ns:]
                prof = self.local_physics(n_i, m_i, f_i, c_i)
                r_m = (-a * (m_i[0] - m_prev)
                       - prof['filtrate_mass_flux'][0] + wash_i)
                r_f = -a * (f_i - f_prev) + prof['flux']
                # Scaled to one unit of the upwind term, so liquid [kg/m2]
                # and filtrate [m3/m2] residuals weigh alike.
                return np.concatenate([r_m / a, r_f / a * self.rho_liquid])

            x0 = np.concatenate([m_prev, [f_prev]])
            sol = least_squares(residual, x0, bounds=(0.0, np.inf),
                                xtol=1e-15, ftol=1e-15, gtol=1e-15,
                                max_nfev=2000)

            m_all[i] = sol.x[:ns]
            f_all[i] = sol.x[ns]
            m_prev, f_prev = m_all[i], f_all[i]

        setattr(self, self.DISTRIB, n_all.reshape(-1))
        setattr(self, self.LIQUID, m_all.reshape(-1))
        setattr(self, self.FILTRATE, f_all)
        setattr(self, self.CSOLIDS, np.full(nz, float(c_face)))


# ----------------------------------------------------------------------
# The filter
# ----------------------------------------------------------------------

class ContinuousFilter(MultiPhaseVessel):
    """
    Continuous vacuum belt filter.

    Parameters
    ----------
    belt_length : float
        Filtering length of the belt [m].
    belt_width : float
        Belt width [m].
    belt_speed : float
        Belt speed [m/s]. The cake's residence time is belt_length/belt_speed.
    num_cells : int, optional
        Finite volumes along the belt.
    deltaP : float, optional
        Vacuum, i.e. pressure drop across cake and cloth [Pa].
    alpha : float or callable, optional
        Specific cake resistance [m/kg]. Computed from the feed CSD with
        `CakePhysics.get_alpha` when omitted; a callable is evaluated at
        deltaP.
    resist_medium : float, optional
        Cloth resistance [1/m].
    porosity : float, optional
        Cake porosity [-].
    solids_loss : float or array_like, optional
        Fraction of crystals passing the cloth into the filtrate [-]; a
        scalar for every size, or one value per size bin.
    wash_zone : tuple of float, optional
        (z_start, z_end) of the wash zone along the belt [m]. Give the wash
        liquid with `WashInlet`.
    sat_inf : float, optional
        Irreducible saturation [-]. From `CakePhysics.get_sat_inf` and the
        feed CSD when omitted.
    p_thresh : float, optional
        Threshold (entry) pressure of the cake [Pa]. From the feed CSD and
        the liquid's surface tension when omitted.
    initial_belt : {'empty', 'steady'}, optional
        The belt at t = 0: empty, or already at steady state for the feed
        at t = 0 (which avoids simulating the start-up).
    **kwargs
        Passed to `MultiPhaseVessel`.

    Examples
    --------
    >>> filt = ContinuousFilter(belt_length=2.0, belt_width=0.5,
    ...                         belt_speed=0.01, wash_zone=(1.2, 1.6))
    >>> filt.Phases = [liquid_template, solid_template]   # species and grid
    >>> filt.Inlet = msmpr.Outlet      # or a slurry MixedStream
    >>> filt.WashInlet = wash_stream   # a LiquidStream
    >>> filt.solve_unit(runtime=600)
    >>> cake = filt.Outlet['cake']
    """

    oper_mode = 'Continuous'
    default_output = 'cake'

    CAKE = 0
    FILTRATE = 1

    _Phases = None

    def __init__(self, belt_length, belt_width, belt_speed, num_cells=30,
                 deltaP=5e4, alpha=None, resist_medium=1e10, porosity=0.4,
                 solids_loss=0.0, wash_zone=None, sat_inf=None,
                 p_thresh=None, initial_belt='empty', **kwargs):

        # Set before the base constructor, which may build the phases (and
        # so the mechanism) if Phases is passed.
        self.belt_length = float(belt_length)
        self.belt_width = float(belt_width)
        self.belt_speed = float(belt_speed)
        self.num_cells = int(num_cells)
        self.deltaP = deltaP
        self.alpha_spec = alpha
        self.r_medium = resist_medium
        self.porosity = porosity
        self.solids_loss = solids_loss
        self.wash_zone = wash_zone
        self.sat_inf_spec = sat_inf
        self.p_thresh_spec = p_thresh

        if initial_belt not in ('empty', 'steady'):
            raise ValueError("initial_belt must be 'empty' or 'steady'.")
        self.initial_belt = initial_belt

        self._feed_streams = []
        self._wash_stream = None
        self._wash_index = None
        self._feed_temp = None
        self._belt = None
        self._belt_initialised = False
        self._cake_stream = None
        self._filtrate_stream = None

        z_faces = np.linspace(0.0, self.belt_length, self.num_cells + 1)
        self.z_faces = z_faces
        self.z_centers = 0.5 * (z_faces[1:] + z_faces[:-1])
        self.dz = np.diff(z_faces)

        # A filter exchanges no heat, and the base energy balance would want
        # a heat capacity for a cake it does not hold as a phase.
        kwargs.setdefault('isothermal', True)
        if kwargs.get('controller') is None:
            kwargs['controller'] = Controller()

        phases = kwargs.pop('Phases', None)

        super().__init__(**kwargs)

        if self.basis != 'mass_j':
            raise ValueError("ContinuousFilter works on basis='mass_j'.")

        if phases is not None:
            self.Phases = phases

    # ------------------------------------------------------------------
    # Phases and wiring
    # ------------------------------------------------------------------

    def default_diff_states_from_phases(self):
        """No phase inventory: the belt profiles are the whole state."""
        return

    def _post_set_phases(self):

        liquids = [p for p in self.Phases if p.phase_family == 'liquid']
        solids = [p for p in self.Phases if p.phase_family == 'solid']

        if len(liquids) != 1 or len(solids) != 1:
            raise ValueError(
                'ContinuousFilter needs exactly one liquid and one solid '
                'phase: they set the species list and the size grid.')

        if _mechanism_of(solids[0]) is None:
            raise ValueError(
                'The solid phase needs a OneDFVMMechanism: the filter '
                'carries the crystal size distribution on its grid.')

        super()._post_set_phases()

        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
        solid = self.Phases.get_phase_from_ref(SOLID_REF)

        self._belt = BeltCakeMechanism(
            owning_phase=liquid,
            num_cells=self.num_cells,
            x_grid=_mechanism_of(solid).x_grid,
            num_species=liquid.num_species,
        )
        self._belt_initialised = False

        self.intraphase_processes = [
            IntraPhaseProcess(phaseref=LIQUID_REF, mechanism=self._belt)
        ]

    @property
    def belt(self):
        return self._belt

    def _has_fines(self):
        return bool(np.any(np.asarray(self.solids_loss, dtype=float) > 0))

    def configure_default_connections(self):
        """Two outlets: the cake (liquid + solid) and the filtrate."""

        if len(self.outlet_connections) > 0:
            return

        both = [PhaseMapping(LIQUID_REF, LIQUID_REF),
                PhaseMapping(SOLID_REF, SOLID_REF)]

        cake = StreamConnection(stream=self.Phases.to_stream(),
                                phase_mappings=both)

        if self._has_fines():
            filtrate = StreamConnection(stream=self.Phases.to_stream(),
                                        phase_mappings=copy.deepcopy(both))
        else:
            liquid = self.Phases.get_phase_from_ref(LIQUID_REF)
            filtrate = StreamConnection(
                stream=MixedStream([liquid.to_stream()]),
                phase_mappings=[PhaseMapping(LIQUID_REF, LIQUID_REF)])

        self.outlet_connections = [cake, filtrate]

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
        """The wash liquid, spread evenly over the wash zone."""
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

        if self._belt is None:
            raise ValueError('Set Phases before solving.')

        if not self._feed_streams:
            raise ValueError('The filter has no feed; set Inlet.')

        super().compile_structure()

        # The feed at the current time, through the same resolution the
        # right-hand side uses, so an upstream trajectory is honoured.
        inputs = self._evaluate_inlet_trajectories(self.elapsed_time)
        self.resolve_inlets({}, {}, inputs)

        self.compute_filter_constants()

        # Again, now that the densities are known: the solids per m3 of
        # filtrate (csolids) needs them, and the first pass had none.
        self.resolve_inlets({}, {}, inputs)

        if not self._belt_initialised:
            if self.initial_belt == 'steady':
                self._belt.set_steady_state()
            else:
                self._belt.set_empty(self._belt.boundary['csolids'])
            self._belt_initialised = True

    def reset_belt(self):
        """Re-apply initial_belt on the next solve."""
        self._belt_initialised = False
        self.elapsed_time = 0

    def compute_filter_constants(self):

        belt = self._belt
        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        pbm = _mechanism_of(solid)

        liquid = self._feed_liquid_phase() or \
            self.Phases.get_phase_from_ref(LIQUID_REF)

        eps = float(self.porosity)
        if not 0 < eps < 1:
            raise ValueError('porosity must lie in (0, 1).')

        belt.belt_speed = self.belt_speed
        belt.belt_width = self.belt_width
        belt.dz = self.dz
        belt.rho_solid = float(pbm.getDensity())
        belt.kv = float(pbm.kv)
        belt.rho_liquid = float(np.mean(liquid.getDensity()))
        belt.visc = float(np.mean(liquid.getViscosityMix()))
        belt.r_medium = float(self.r_medium)
        belt.deltaP = float(self.deltaP)
        belt.porosity = eps

        # The CSD the cake is made of, used for alpha, S_inf, p_thresh and
        # the cake height those need. The feed's at the start of the solve,
        # when it carries crystals. An upstream crystallizer that starts
        # empty does not at t = 0, so then the connection's template stream
        # (which Connections fills with the upstream unit's final outlet),
        # and failing that the solid template.
        x_grid = belt.x_grid
        csd = np.asarray(belt.boundary['crystal_flow'], dtype=float)
        if not np.any(csd > 0):
            csd = self._template_crystal_flow()
        if not np.any(csd > 0):
            csd = np.asarray(pbm.distrib, dtype=float)

        has_csd = bool(np.any(csd > 0))

        alpha = self.alpha_spec
        if alpha is None:
            if not has_csd:
                raise ValueError(
                    'alpha cannot be computed without a crystal size '
                    'distribution; the feed and the solid template both '
                    'carry none. Pass alpha.')
            shim = SimpleNamespace(distrib=csd, x_distrib=x_grid,
                                   getDensity=lambda: belt.rho_solid)
            alpha = get_alpha(shim, porosity=eps, sphericity=1,
                              rho_sol=belt.rho_solid)
        elif callable(alpha):
            alpha = alpha(self.deltaP)
        belt.alpha = float(alpha)

        # Steady cake height, for the capillary number in S_inf. Only
        # meaningful when csd is a flow; a template density gives a guess.
        solids_flow = belt.solids_per_area(csd)
        w_steady = solids_flow / (self.belt_speed * self.belt_width)
        height = w_steady / (belt.rho_solid * (1 - eps))
        if height <= 0:
            height = 1e-3

        sat_inf, p_thresh = self.sat_inf_spec, self.p_thresh_spec

        if sat_inf is None or p_thresh is None:
            if not has_csd:
                raise ValueError(
                    'sat_inf and p_thresh need a crystal size distribution; '
                    'pass them explicitly.')

            surf_tens = float(np.mean(liquid.getSurfTension()))
            x_m = x_grid * 1e-6
            mom_zero = trapezoidal_rule(x_m, csd)

            if sat_inf is None:
                sat_inf = get_sat_inf(x_m, csd, self.deltaP, eps, height,
                                      mom_zero, (surf_tens, belt.rho_liquid))
            if p_thresh is None:
                p_local = 4.6 * (1 - eps) * surf_tens / eps / x_m
                p_thresh = trapezoidal_rule(x_m, p_local * csd) / mom_zero

        if not 0 <= sat_inf < 1:
            raise ValueError('sat_inf must lie in [0, 1).')

        belt.sat_inf = float(sat_inf)
        belt.p_thresh = float(p_thresh)

        # Wash zone.
        belt.wash_mask = np.zeros(self.num_cells, dtype=bool)
        belt.wash_area = 0.0

        if self.wash_zone is not None:
            z0, z1 = self.wash_zone
            mask = (self.z_centers >= z0) & (self.z_centers <= z1)
            if not mask.any():
                raise ValueError(
                    f'The wash zone {self.wash_zone} contains no cell '
                    'centre; widen it or refine the grid.')
            belt.wash_mask = mask
            belt.wash_area = float(self.belt_width * self.dz[mask].sum())

        if self._wash_stream is not None and self.wash_zone is None:
            raise ValueError('A WashInlet was given but no wash_zone.')

        self.alpha = belt.alpha
        self.sat_inf = belt.sat_inf
        self.p_thresh = belt.p_thresh

    def _template_crystal_flow(self):
        """Crystal flow [#/(um s)] of the feed connections' static streams."""
        belt = self._belt
        total = np.zeros(belt.num_bins)

        for connection in self.inlet_connections[:len(self._feed_streams)]:
            phases = list(connection.stream)
            vol_flow = sum(float(getattr(p, 'vol_flow', 0.0) or 0.0)
                           for p in phases)
            for phase in phases:
                mechanism = _mechanism_of(phase)
                if mechanism is not None:
                    total = total + vol_flow * np.asarray(mechanism.distrib,
                                                          dtype=float)

        return (1.0 - self._loss_by_bin()) * total

    def _feed_liquid_phase(self):
        for connection in self.inlet_connections[:len(self._feed_streams)]:
            for phase in connection.stream:
                if phase.phase_family == 'liquid':
                    return phase
        return None

    # ------------------------------------------------------------------
    # Inlets: the boundary condition at z = 0
    # ------------------------------------------------------------------

    def _loss_by_bin(self):
        loss = np.broadcast_to(np.asarray(self.solids_loss, dtype=float),
                               (self._belt.num_bins,))
        if np.any(loss < 0) or np.any(loss > 1):
            raise ValueError('solids_loss must lie in [0, 1].')
        return loss

    def resolve_inlets(self, completed_state, operating_conditions,
                       inlet_inputs=None):

        resolved = super().resolve_inlets(completed_state,
                                          operating_conditions, inlet_inputs)
        self._set_boundary(resolved)

        return resolved

    def _set_boundary(self, resolved):
        belt = self._belt
        bnd = belt.empty_boundary(belt.num_bins, belt.num_species)

        crystals = np.zeros(belt.num_bins)

        for index, connection in enumerate(resolved):

            if index == self._wash_index:
                for transfer in connection:
                    if transfer.mapping.sink_phaseref.phase_type != 'liquid':
                        raise ValueError('The wash stream must be liquid.')
                    bnd['wash_flow'] = bnd['wash_flow'] + np.asarray(
                        transfer.species_flow, dtype=float)
                continue

            # The crystal density is per m3 of the whole slurry, so the
            # crystal flow is that density times the stream's total flow:
            # the reading MultiPhaseVessel.add_inlet_terms makes.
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
                        crystals = crystals + slurry_vol_flow * np.asarray(
                            mechanism.distrib, dtype=float)

        loss = self._loss_by_bin()
        bnd['crystal_flow'] = (1.0 - loss) * crystals
        bnd['fines_flow'] = loss * crystals

        # Solids per m3 of expressible filtrate: what the cake builds from.
        if belt.rho_solid is not None:
            eps = belt.porosity
            solids = belt.solids_per_area(bnd['crystal_flow'])     # [kg/s]
            vol_liquid = bnd['liquid_flow'].sum() / belt.rho_liquid
            vol_pores = eps / (1 - eps) * solids / belt.rho_solid
            expressible = vol_liquid - vol_pores
            c_max = 1e3 * belt.rho_solid
            # The feed is a live inlet, so how much it carries is a state:
            # the same three cases as a select, with the division guarded so
            # the arm that is discarded stays finite.
            safe = np.where(expressible > 0.0, expressible, 1.0)
            bnd['csolids'] = np.where(
                solids <= 0.0, 0.0,
                np.where(expressible <= solids / c_max, c_max,
                         solids / safe))

        belt.boundary = bnd

    def add_inlet_terms(self, buffer, time, completed_state, resolved_inlets):
        """The feed enters through the belt's boundary, not a phase."""
        for connection in resolved_inlets:
            for transfer in connection:
                buffer.aux[buffer.INLET].append(transfer)

    # ------------------------------------------------------------------
    # Outlets
    # ------------------------------------------------------------------

    def add_outlet_terms(self, buffer, time, completed_state,
                         resolved_outlets):
        """Discharge is already in the belt's upwind flux at z = L."""
        for connection in resolved_outlets:
            for transfer in connection:
                buffer.aux[buffer.OUTLET].append(transfer)

    def _resolve_outlets(self, completed_state, operating_conditions):
        """
        Cake and filtrate as numbers, from the belt profiles.

        The workspace streams are not updated here: this runs on every
        right-hand side evaluation and the transfers carry the flows. Real
        streams are built once, after the solve (see `Outlet`).
        """
        belt = self._belt
        prof = belt.profiles(completed_state, LIQUID_REF)

        solid = self.Phases.get_phase_from_ref(SOLID_REF)
        solid_frac = np.asarray(solid.mass_frac, dtype=float)

        fines_mass = belt.solids_per_area(belt.boundary['fines_flow'])

        flows = {
            (self.CAKE, 'liquid'): prof['cake_liquid_flow'],
            (self.CAKE, 'solid'): prof['cake_solid_mass_flow'] * solid_frac,
            (self.FILTRATE, 'liquid'): prof['filtrate_liquid_flow'],
            (self.FILTRATE, 'solid'): fines_mass * solid_frac,
        }

        resolved = []

        for number, connection in enumerate(self.outlet_connections):
            workspace = self._get_outlet_workspace(number, connection)
            transfers = []

            for mapping in connection.phase_mappings:
                kind = mapping.sink_phaseref.phase_type
                species_flow = np.asarray(flows[(number, kind)], dtype=float)
                density = (belt.rho_liquid if kind == 'liquid'
                           else belt.rho_solid)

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
        """{'cake': stream, 'filtrate': stream}; the cake is the default.

        After a solve these are the streams at the final time. Before one
        they are the connection templates.
        """
        if self._cake_stream is not None:
            return {'cake': self._cake_stream,
                    'filtrate': self._filtrate_stream}

        if len(self.outlet_connections) == 2:
            return {'cake': self.outlet_connections[self.CAKE].stream,
                    'filtrate': self.outlet_connections[self.FILTRATE].stream}

        raise AttributeError('Set Phases before asking for the outlets.')

    @Outlet.setter
    def Outlet(self, outlet):
        raise AttributeError(
            "ContinuousFilter builds its own outlets: 'cake' and 'filtrate'.")

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    OUTPUTS = (
        # name, dimension key, units
        ('cake_vol_flow', 1, 'm3/s'),
        ('cake_mole_conc', 'species', 'kmol/m3'),
        ('cake_distrib', 'bins', '#/(um m3 slurry)'),
        ('cake_solid_mass_flow', 1, 'kg/s'),
        ('cake_liquid_mass_flow', 1, 'kg/s'),
        ('cake_lod', 1, '-'),
        ('filtrate_mass_flow', 1, 'kg/s'),
        ('filtrate_mass_frac', 'species', '-'),
        ('filtrate_vol_flow', 1, 'm3/s'),
        ('filtrate_solid_mass_flow', 1, 'kg/s'),
        ('saturation', 'cells', '-'),
        ('filtrate_flux', 'cells', 'm3/(m2 s)'),
        ('cake_solids', 'cells', 'kg/m2'),
        ('liquid_per_area', 'cells', 'kg/m2'),
        ('holdup_solid', 1, 'kg'),
        ('holdup_liquid', 1, 'kg'),
    )

    def define_output_states(self, overwrite=False):
        """
        The filter's own outputs, replacing the holdup ones.

        The base outputs (``mole_conc``, ``vessel_vol``, the total mass and
        ``outlet_vol_flow``) describe a well-mixed phase inventory this unit
        does not have, and ``mole_conc`` would raise in the replay because it
        reads a ``mass_j`` state nobody declared.
        """
        super().define_output_states(overwrite)

        states = self.output_state_collection.states
        drop = ('mole_conc', 'vessel_vol', 'Total_m_in_vessel',
                'outlet_vol_flow')

        for key in [k for k in states if k.name in drop]:
            states.pop(key)

        if self._belt is None:
            return

        dims = {'species': self._belt.num_species,
                'bins': self._belt.num_bins,
                'cells': self.num_cells}

        index = {'species': list(self.Phases.name_species),
                 'bins': list(self._belt.x_grid),
                 'cells': list(self.z_centers)}

        for name, dim, units in self.OUTPUTS:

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
        """One output of the filter at a completed state."""
        belt = self._belt
        prof = belt.profiles(completed_state, LIQUID_REF)
        liquid = self.Phases.get_phase_from_ref(LIQUID_REF)

        cake_liquid = prof['cake_liquid_flow']
        cake_liquid_total = float(cake_liquid.sum())
        cake_solid = float(prof['cake_solid_mass_flow'])

        vol_liquid_cake = cake_liquid_total / belt.rho_liquid
        vol_slurry_cake = vol_liquid_cake + cake_solid / belt.rho_solid

        filtrate = prof['filtrate_liquid_flow']
        filtrate_total = float(filtrate.sum())

        area = self.belt_width * self.dz

        if name == 'cake_vol_flow':
            return vol_slurry_cake
        if name == 'cake_mole_conc':
            if vol_liquid_cake <= 0:
                return np.zeros(belt.num_species)
            return cake_liquid / np.asarray(liquid.mw) / vol_liquid_cake
        if name == 'cake_distrib':
            if vol_slurry_cake <= 0:
                return np.zeros(belt.num_bins)
            return prof['cake_crystal_flow'] / vol_slurry_cake
        if name == 'cake_solid_mass_flow':
            return cake_solid
        if name == 'cake_liquid_mass_flow':
            return cake_liquid_total
        if name == 'cake_lod':
            total = cake_solid + cake_liquid_total
            return cake_liquid_total / total if total > 0 else 0.0
        if name == 'filtrate_mass_flow':
            return filtrate_total
        if name == 'filtrate_mass_frac':
            if filtrate_total <= 0:
                return np.zeros(belt.num_species)
            return filtrate / filtrate_total
        if name == 'filtrate_vol_flow':
            return filtrate_total / belt.rho_liquid
        if name == 'filtrate_solid_mass_flow':
            return float(belt.solids_per_area(belt.boundary['fines_flow']))
        if name == 'saturation':
            return prof['saturation']
        if name == 'filtrate_flux':
            return prof['flux']
        if name == 'cake_solids':
            return prof['w']
        if name == 'liquid_per_area':
            return prof['liquid_mass']
        if name == 'holdup_solid':
            return float((prof['w'] * area).sum())
        if name == 'holdup_liquid':
            return float((prof['liquid_mass'] * area).sum())

        raise KeyError(name)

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
        """Also carry the belt profiles forward, so a second solve continues.

        The base updates phases and stream workspaces, not intraphase
        mechanisms, so without this a second solve_unit would restart from
        the initial belt.
        """
        final_state = super().update_final_state(solver_history)
        self._belt.update_state(final_state)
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
            x_grid=self._belt.x_grid,
            crystal_flow=np.asarray(crystal_flow, dtype=float),
            solid_mass_frac=np.asarray(solid.mass_frac, dtype=float),
            solid_density=self._belt.rho_solid,
            kv=self._belt.kv,
            target_components=pbm.target_components,
            solvent_name=pbm.solvent_name,
            dx=self._belt.dx,
        )

    def _build_outlet_streams(self, completed_state):
        """Real PharmaPy streams for the final time, cake and filtrate."""
        prof = self._belt.profiles(completed_state, LIQUID_REF)

        self.cake_flow = self._slurry_flow(prof['cake_liquid_flow'],
                                           prof['cake_crystal_flow'])
        self.filtrate_flow = self._slurry_flow(
            prof['filtrate_liquid_flow'], self._belt.boundary['fines_flow'])

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self._cake_stream = stream_from_flow(self.cake_flow,
                                                 include_solid=True)
            self._filtrate_stream = stream_from_flow(self.filtrate_flow)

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

        Cell i's rates depend on cell i and, through the upwind flux, on cell
        i - 1. Within a cell, the crystals move only themselves (no growth),
        while the liquid and filtrate rates depend on every state of the cell
        through the filtrate flux.
        """
        belt = self._belt
        nz, nb, ns = belt.num_cells, belt.num_bins, belt.num_species
        slices = self.solver_state_collection.slices

        def block(name):
            return slices[StateKey(name, LIQUID_REF)].start

        n0, m0 = block(belt.DISTRIB), block(belt.LIQUID)
        f0, c0 = block(belt.FILTRATE), block(belt.CSOLIDS)

        dim = self.solver_state_collection.dim
        pattern = lil_matrix((dim, dim), dtype=np.int8)

        for i in range(nz):
            n_i = np.arange(n0 + i * nb, n0 + (i + 1) * nb)
            m_i = np.arange(m0 + i * ns, m0 + (i + 1) * ns)
            f_i, c_i = f0 + i, c0 + i
            cell = np.concatenate([n_i, m_i, [f_i, c_i]])

            # Crystals and c: own value, and the upstream cell's.
            pattern[n_i, n_i] = 1
            pattern[c_i, c_i] = 1

            # Liquid and filtrate: every state of the cell.
            for row in np.concatenate([m_i, [f_i]]):
                pattern[row, cell] = 1

            if i > 0:
                pattern[n_i, n_i - nb] = 1
                pattern[m_i, m_i - ns] = 1
                pattern[f_i, f_i - 1] = 1
                pattern[c_i, c_i - 1] = 1

        return pattern.tocsr()

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self, time_index=-1):
        """Flows and closures at one time point of the last solve."""
        if self.result is None:
            raise ValueError('Solve the unit first.')

        r = self.result

        def at(name):
            return np.asarray(getattr(r, name))[time_index]

        belt = self._belt
        state = {key: np.asarray(getattr(r, self.solver_state_collection
                                         .format_key(key)))[time_index]
                 for key in self.solver_state_collection.states}

        # The boundary at that time, as the right-hand side saw it.
        completed = self.complete_state(state, float(r.time[time_index]))
        self.update_phases_from_state(completed)
        self.get_operating_conditions(float(r.time[time_index]), completed)
        bnd = belt.boundary

        feed_solid = float(belt.solids_per_area(
            bnd['crystal_flow'] + bnd['fines_flow']))
        feed_liquid = float(bnd['liquid_flow'].sum())
        wash = float(bnd['wash_flow'].sum())

        out = {
            'feed_solid_kg_s': feed_solid,
            'feed_liquid_kg_s': feed_liquid,
            'wash_kg_s': wash,
            'cake_solid_kg_s': float(at('cake_solid_mass_flow')),
            'cake_liquid_kg_s': float(at('cake_liquid_mass_flow')),
            'cake_lod': float(at('cake_lod')),
            'filtrate_liquid_kg_s': float(at('filtrate_mass_flow')),
            'filtrate_solid_kg_s': float(at('filtrate_solid_mass_flow')),
            'holdup_solid_kg': float(at('holdup_solid')),
            'holdup_liquid_kg': float(at('holdup_liquid')),
            'alpha_m_kg': self.alpha,
            'sat_inf': self.sat_inf,
            'p_thresh_Pa': self.p_thresh,
        }

        out['mass_balance_error_kg_s'] = (
            feed_solid + feed_liquid + wash
            - out['cake_solid_kg_s'] - out['cake_liquid_kg_s']
            - out['filtrate_liquid_kg_s'] - out['filtrate_solid_kg_s'])

        return out
