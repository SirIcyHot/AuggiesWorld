"""The whole process as one ConcurrentVessel, simplified: no dissolution
kinetics anywhere.

A copy of ``Flowsheet.py`` with one change of model. Every solid fed to a
vessel (CR02H, D02H, D01H, CR02R, D01R, D03R) turns into liquid
through PharmaPy's native ``DirectTransfer`` mechanism, instead of
dissolving through a population balance:

- each of those vessels gets one extra solid phase with no population
  balance and a ``mass_j`` state (the "feed solid"); the solid of its live
  inlet is mapped onto it, as one stream of crystal mass per species;
- ``DirectTransfer.first_order(DIRECT_TRANSFER_RATE)`` moves that solid into
  the vessel's liquid, so it holds about ``1 / DIRECT_TRANSFER_RATE`` seconds
  of the solid feed. Its outlet was laid out before the phase was added, so
  the feed solid never leaves except as liquid;
- every dissolution rate is zero and the reverse (dissolution) connections
  are removed. Each vessel keeps its own nucleation and growth, so whatever
  the liquid now holds beyond saturation crystallizes again there;
- the solids that only ever dissolved are gone: CR02R's F and D01R's J.

The one exception is D02R, the W02R wash: B does not dissolve D and E (with
D01R's solubility, ~2e-7 mol/L in D02R's nearly pure B), so the F01R cake's
crystals pass into D02R's own D and E population balances unchanged, as in
``Flowsheet.py`` (``SlurryInlet``), and D02R keeps its own zero nucleation,
growth and dissolution. Turning that cake into liquid would either send all
of it out with the W02R filtrate (zero kinetics) or, with D01R's kinetics,
nucleate it straight back out, which stalled CVode within seconds. Giving
D02R D01R's kinetics on top of the pass-through also crawled (see the
settings note) for a ~0.001 % change, so they stay zero.
``CAKE_LIQUID_DESIGN`` is this version's own CR02H mother liquor.

The rest (links, filters, grids, solver, report) is ``Flowsheet.py``'s;
the notes below are kept from it. Results go to ``results_direct/``.

The flowsheet is::

    FEED_A --+              A_PUSH --+           WASH_H --+           FEED_H --+
             +--> CR01H --> CR02H ---+--> [F01H] ---> W02H(D02H -> [F02H]) ---+--> D01H --+
    FEED_C --+                              |                  |                          |
                                            +--> filtrate 1    +--> wash filtrate H       |
                                                                                          |
       +----------------------------------------------------------------------------------+
       |
       +--> CR02R --> D01R --> [F01R] ---> W02R(D02R -> [F02R]) ---> D03R --> product
             ^         ^         |           ^         |             ^
    CR02R makeup   FEED_B        |        WASH_B       |           FEED_L
                                +--> filtrate 2       +--> wash filtrate B

W02H and W02R are reslurry washes, each simulated as two unit ops (a wash
dissolver and a filter) but reported as one block. D02H is identical to D01H
(H, which dissolves very little F); D02R uses B, D01R's antisolvent, with
D01R's solubility. F02H and F02R have the settings of F01H and F01R.

``PharmaPy.ConcurrentVessel`` (pharmapy-org >= 0.3.3) hands every member to one
integrator as one state vector, so all units advance through each time step
together and each reads the live outlet of the unit feeding it. Every vessel
comes from its own script's builder, with that script's settings: this file
only connects them.

All seven links carry solids, so none is a plain link: each is a small
algebraic step, re-evaluated on every right-hand side (``DirectFeedInlet``
below). It reads the source's live outlet and sends the sink its liquid,
plus the crystal mass of every source solid, per species, for the sink's
feed solid. F01R's link into D02R (``SlurryInlet``) instead sends D02R the
crystal populations themselves. ``F01H``, ``F02H``, ``F01R`` and ``F02R`` are the steady-state
filters, with their settings taken from each script's ``build_filter``,
applied to the real crystals of CR02H, D02H, D01R and D02R.

Where this differs from running the scripts one at a time
---------------------------------------------------------
- CR02H receives CR01H's crystals (``CR02H.FEED_SOLIDS`` is False standalone).
- CR01H, CR02H, D02H and D01H share one coarser H-side size grid
  (``H_CRYSTAL_SIZE_GRID``, 100 um cells). The real crystals are mm sized,
  which the 1-401 um grid of D01H cannot hold. CR02R's products, D01R, D02R
  and D03R share a coarser R-side grid (``R_CRYSTAL_SIZE_GRID``, 50 um cells
  over D01R's range; standalone they use 20 um).
- CR02R's F comes only from D01H. Its makeup is R02R's own feed with the F
  taken out, at the same mass flows of everything else
  (``CR02R.makeup_stream``). CR02R and D01R are fed slurries here; standalone
  CR02R is fed a design copy of D01H's discharge, and D01R the all-liquid
  R02R outlet.
- D02H's and D01H's S0 (the same, the vessels being identical) is fixed at the
  CR02H mother liquor given by ``CAKE_LIQUID_DESIGN``, since a kinetics object
  cannot read a stream that starts empty. The report warns if the run ends up
  elsewhere.

Solver
------
CVode (Assimulo) with plain, unpreconditioned GMRES (krylov), as the
crystallizers ask for; ~1000 states rule out a dense Jacobian. The Krylov
subspace is raised to 25 (``SOLVER_OPTIONS``), which with the coarse H grid
made the run 1.7x faster than 5 and 501 H bins. CR02R's four solids took
the plant from 1109 to 1614 states; the 50 um R grid brings it to 1024 and
the 16 h run to ~60 min (was ~110-127 min on 20 um). This simplified
version, without CR02R's F, D01R's J or the reverse connections, has 965
states and runs in ~25-28 min. This relies
on the dissolution kinetics staying mild
(D03R at k_d = 10 um/s on the 50 um R grid): at k_d = 5e5 um/s plain GMRES
stalled. The per-vessel block preconditioner that handled that case is kept
in ``Flowsheet_preconditioned_archive.py``; at the current settings it was
slower than plain GMRES (its finite-difference rebuilds outweigh the calls
saved).
Run from an activated environment, or LAPACK fails to load::

    conda activate PharmaPy
    python Flowsheet_direct.py                 # solve, save figures, show them
    python Flowsheet_direct.py --no-show       # solve and save figures only
    python Flowsheet_direct.py --runtime 600   # a short run, to check the wiring

Figures are written to ``results_direct/`` next to this file:

    Flowsheet_profiles.png  what each vessel discharges vs time
    Flowsheet_streams.png   every stream at the final time
"""

from __future__ import annotations

import argparse
import copy
import sys
import time as clock
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.ConcurrentVessel import ConcurrentVessel, CoupledInlet, StreamLink
from PharmaPy.DataClasses import (PhaseConnection, PhaseMapping, PhaseRef,
                                  StateKey, StreamConnection)
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.Mechanisms import DirectTransfer, PopulationBalanceMechanism
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.Phases_Refactored import SolidPhase
from PharmaPy.Streams_Refactored import SolidStream

# ---------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/full/Coupled
# parents[3] is JaxSandbox, which no longer keeps its own copy of the
# unit ops; they come from the real tree one level above it.
PROJECT = HERE.parents[3].parent / "Project work"
RESULTS_DIR = HERE / "results_direct"

for folder in ("D03R", "F02R", "D02R", "F01R", "D01R", "R02R", "CR02R",
               "F02H", "D02H", "D01H", "F01H", "R01H", "CR02H",
               "CR01H"):
    sys.path.insert(0, str(PROJECT / folder))

sys.path.insert(0, str(HERE.parents[1]))  # Project work/Flowsheet
from stream_volume import (HOLDUP_ROWS, holdup_litres,  # noqa: E402
                           holdup_text, volume_text)
import CR01H  # noqa: E402
import CR02H  # noqa: E402
import CR02R  # noqa: E402
import D01H  # noqa: E402
import D01R  # noqa: E402
import D02H  # noqa: E402
import D02R  # noqa: E402
import D03R  # noqa: E402
import F01H  # noqa: E402
import F01R  # noqa: E402
import F02H  # noqa: E402
import F02R  # noqa: E402
import R02R  # noqa: E402
from continuous_filter import (  # noqa: E402
    SlurryFlow, stream_from_flow)

DB_PATH = F01H.DB_PATH

# Mass-closing reactions. With the database molecular weights the reactions as
# R01H and R02R write them destroy mass (CR01H 2 %, CR02R 1.2 % of what
# enters). CR01H (and CR02H, which takes CR01H's) runs 2 A + C --> F + B, and
# R02R (and CR02R, which takes R02R's) makes the whole number of H that comes
# closest to closing each reaction (D + 5 H, E + 3 H, J + 5 H). Both are the
# unit scripts' defaults; set here so this flowsheet runs them on purpose.
# Pass False to run the reactions as written.
CR01H.set_produce_b(True)
R02R.set_mass_closing_h(True)

# ---------------------------------------------------------------- settings
# 16 h: CR02R and D01R are the slow units (tau ~1.1 h and ~0.7 h, D01R needing
# 12 of them), and D01R only starts settling once CR02R has.
RUNTIME = 16 * 3600.0  # s
REPORT_POINTS = 481  # saved time points; the results replay visits each one
# maxkrylov 25 (CVode's default is 5): with 5 GMRES iterations per linear
# solve the stiff crystal modes failed Newton ~1200 times and held steps to
# 1.5-6.5 s; 25 cuts the steps ~45 % and leaves every stream unchanged.
SOLVER_OPTIONS = {"maxh": 120.0, "rtol": 1e-6, "atol": 1e-8, "maxkrylov": 25}

# H-side size grid: 100 um cells over CR01H's 1-10001 um range (101 bins, was
# 20 um and 501; standalone CR01H keeps 20 um). Only crystal masses go
# downstream; every stream moved by under 0.7 % against 20 um, and the grid
# cut the plant from 2709 to 1109 states. CR02H took CR01H's grid by value
# at import, so it is set here too.
H_CRYSTAL_SIZE_GRID = np.arange(1.0, 10002.0, 100.0)  # um

# The crystal populations travel between these vessels unchanged, so each pair
# shares one grid; see the module docstring.
for _module in (CR01H, CR02H, F01H, D01H, D02H):  # D02H builds through D01H
    _module.CRYSTAL_SIZE_GRID = H_CRYSTAL_SIZE_GRID
CR02R.F_SIZE_GRID = H_CRYSTAL_SIZE_GRID  # D01H's F crystals arrive on it
# R-side size grid: 50 um cells over D01R's 1-2001 um range (41 bins, was
# 20 um and 101; standalone D01R, CR02R, F01R, D02R and D03R keep 20 um).
# With CR02R: 1614 -> 1024 states and 127 -> 59 min; D01R's crystals
# -1.2 % (D -1.4 %), the F01R and W02R cakes -1.2 %, CR02R's crystallized
# shares 19.7 -> 19.5 %, every liquid flow under 0.02 %, D03R's mass gap
# -0.07 %; the R vessels settle to 0.2-0.6 % over the last 10 % (was
# under 0.1 %). Tested before CR02R existed, 100 um undercounted D01R's
# crystals by 4.2 % and opened D03R's gap to -0.90 %: D01R's crystals are
# a few hundred um, unlike the mm-sized H crystals, so 100 um is too coarse.
R_CRYSTAL_SIZE_GRID = np.arange(1.0, 2052.0, 50.0)  # um
for _module in (D01R, F01R, D02R, D03R):
    _module.CRYSTAL_SIZE_GRID = R_CRYSTAL_SIZE_GRID
CR02R.PRODUCT_SIZE_GRID = R_CRYSTAL_SIZE_GRID

# ------------------------------------------------- the simplification
# Fed solids become liquid through DirectTransfer at this first-order rate
# [1/s]: each vessel holds ~10 s of its solid feed. Not faster: PharmaPy's
# positivity limiter looks 1 s ahead (positivity_horizon), and at
# k >= ~1 /s it sees the feed solid emptying on every evaluation, engages
# permanently, and the solver chatters (a 1 /s prototype stalled at 0.4 s).
DIRECT_TRANSFER_RATE = 0.1
NO_DISSOLUTION = (0.0, 0.0, 1.0)
D01H.DISSOLUTION = NO_DISSOLUTION  # D02H builds through D01H
for _module in (CR02R, D01R, D02R, D03R):
    _module.DISSOLUTION = {s: NO_DISSOLUTION for s in _module.DISSOLUTION}
# Solids that only dissolved (no nucleation or growth) have nothing left to do.
CR02R.SOLID_SPECIES = CR02R.CRYSTAL_SPECIES  # drops F
D01R.SOLID_SPECIES = D01R.CRYSTAL_SPECIES  # drops J
# D02R keeps its own zero nucleation and growth. With D01R's, the ~3e-6 g/s of
# D and E dissolved in the cake liquid would crystallize onto 0.32 g/s of cake
# crystals (a ~0.001 % change), but relative supersaturation over D01R's
# ~1e-7 mol/L solubility in nearly pure B is so stiff (ms time constant, sigma
# pinned at the growth corner) that CVode crawled: ~15 min per simulated hour
# for D02R alone, against 2 s with zero kinetics.
# The vessels fed solids, each given a feed solid. D02R is not: B does not
# dissolve D and E, so the F01R cake's crystals pass into its own
# population balances.
DIRECT_FED = ("CR02H", "D02H", "D01H", "CR02R", "D01R", "D03R")

# CR02H's mother liquor at steady state [kg/s liquid], which fixes the S0 of
# D02H and D01H (D01H.solubility_s0 reads the cake liquid's [F]) and their
# temperature.
# This version's own: CR02H dissolves CR01H's crystals and grows them
# again, which leaves 2.3x the F of Flowsheet.py's 2.846e-6 in its liquid.
CAKE_LIQUID_DESIGN = {"A": 1.443e-4, "B": 8.217e-4, "C": 8.597e-8,
                      "F": 6.494e-6}
CAKE_TEMPERATURE_DESIGN = 281.01  # K
CAKE_DESIGN_TOL = 0.05  # relative; the report warns beyond this

# Categorical slots, fixed per species across every panel.
SPECIES_COLORS = {"F": "#2a78d6", "D": "#eb6834", "E": "#1baf7a", "J": "#8a5cd1"}
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"

CR_SOLVENT = "B"  # the CR01H and CR02H feeds are B-based

UNIT_CRYSTALS = {"CR01H": ("F",), "CR02H": ("F",), "D02H": ("F",),
                 "D01H": ("F",), "CR02R": CR02R.SOLID_SPECIES,
                 "D01R": D01R.SOLID_SPECIES,
                 "D02R": D02R.CRYSTAL_SPECIES, "D03R": D03R.CRYSTAL_SPECIES}

# Wash blocks: each is two unit ops, reported as one block.
WASH_BLOCKS = {"W02H": ("D02H", "F02H"), "W02R": ("D02R", "F02R")}
PANEL_TITLES = {"D02H": "W02H (D02H wash)", "D02R": "W02R (D02R wash)"}


# ------------------------------------------------- slurry bookkeeping
class SlurryShape:
    """What is needed to turn a vessel's outlet into absolute flows."""

    def __init__(self, vessel):
        liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        self.mw = np.asarray(liquid.mw, dtype=float)
        self.names = list(liquid.name_species)
        self.mass_weights = []  # [kg/#] x dx per cell, one array per solid
        self.vol_weights = []  # [m3/#] x dx per cell, one array per solid
        self.species = []  # the species each solid is made of

        for phase in vessel.Phases:
            if phase.phase_family != "solid":
                continue
            pbm = phase.get_mechanism(PopulationBalanceMechanism)
            if pbm is None:
                continue  # the feed solid: it is last and never leaves
            self.species.append(self.names[pbm.target_ind[0]])
            vol = pbm.kv * np.asarray(pbm.x_grid)**3 * pbm.dx * 1e-18
            self.vol_weights.append(vol)
            self.mass_weights.append(pbm.density * vol)

    def absolute(self, vol_flow, mole_conc, distribs):
        """Liquid volume flow [m3/s] and crystal number flows [#/(um s)].

        PharmaPy keeps each solid's density per V_liquid / (1 - phi_k), which
        with several solids is not the vessel volume (see D01R.slurry_volumes).
        With one solid this reduces to Q_L = (1 - phi) Q and N = n Q, the same
        as ``continuous_filter.flow_from_vessel``.
        """
        phis = [float(d @ w) for d, w in zip(distribs, self.vol_weights)]
        total = 1.0 + sum(phi / (1.0 - phi) for phi in phis)
        liquid_flow = vol_flow / total
        crystal_flows = [d * vol_flow / ((1.0 - phi) * total)
                         for d, phi in zip(distribs, phis)]
        return liquid_flow, crystal_flows

    def liquid_mass_j(self, liquid_flow, mole_conc):
        return np.asarray(mole_conc, dtype=float) * self.mw * liquid_flow

    def crystal_mass(self, crystal_flows):
        return [float(n @ w) for n, w in zip(crystal_flows, self.mass_weights)]


def live_outlet(vessel, shape):
    """The vessel's outlet at the point last evaluated, as absolute flows."""
    values = vessel.outlet_values()
    point = vessel._last_evaluation
    # outlet_values only publishes solid 0, and CR02R and D01R have several.
    distribs = [
        np.maximum(np.asarray(vessel._state_value_at(
            StateKey("distrib", PhaseRef("solid", k)), point), dtype=float),
            0.0)
        for k in range(len(shape.mass_weights))
    ]
    conc = np.maximum(np.asarray(values["mole_conc"], dtype=float), 0.0)
    vol_flow = max(float(values["vol_flow"]), 0.0)
    liquid_flow, crystal_flows = shape.absolute(vol_flow, conc, distribs)
    return float(values["temp"]), conc, liquid_flow, crystal_flows


def split_cake(separator, shape, conc, liquid_flow, crystal_flows):
    """ContinuousFilter's split, without building any streams.

    Returns (cake liquid flow [m3/s], cake crystal flows). The filter itself
    costs too much to call on every right-hand side, since it constructs
    PharmaPy phases; Flowsheet.py's ``check_filter`` compares the two.
    """
    keep = 1.0 - float(separator.solids_loss)
    cake_crystals = [n * keep for n in crystal_flows]
    retained = (sum(shape.crystal_mass(cake_crystals))
                * separator._liquid_per_solid())
    available = float(shape.liquid_mass_j(liquid_flow, conc).sum())
    held = min(retained / available, 1.0) if available > 0 else 0.0
    return held * liquid_flow, cake_crystals


# ------------------------------------------------- algebraic link steps
class AlgebraicInlet(CoupledInlet):
    """A coupled inlet that keeps its class when copied.

    CoupledInlet.__deepcopy__ builds a plain CoupledInlet, which would silently
    turn a filter back into a straight pipe in the results replay.
    """

    def __deepcopy__(self, memo):
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied

        for name, value in self.__dict__.items():
            if name == "source":
                copied.source = memo.get(id(value))
            else:
                copied.__dict__[name] = copy.deepcopy(value, memo)

        return copied


def as_flow(mass_j, fallback):
    """{mass_flow, mass_frac} for a stream of ``mass_j`` [kg/s] per species.

    A stream with nothing in it keeps ``fallback`` as its composition, since
    a mass fraction must sum to one.
    """
    mass_j = np.maximum(np.asarray(mass_j, dtype=float), 0.0)
    total = float(mass_j.sum())
    frac = mass_j / total if total > 1e-30 else np.asarray(fallback, dtype=float)
    return {"mass_flow": total, "mass_frac": frac}


class DirectFeedInlet(AlgebraicInlet):
    """A link into a vessel with a feed solid: the source's outlet, or with
    ``separator`` the cake of a filter on it (F01H, F02H, F01R, F02R).

    Serves the sink's liquid; ``FeedSolidInlet`` serves its feed solid the
    crystal mass of every source solid, per species, as one stream. Both go as
    mass flows: a ``vol_flow`` would make MultiPhaseVessel._inlet_phase_shares
    split it between the liquid and a solid it cannot measure (no
    distribution), halving the liquid. ``solid`` keeps the last solid
    [kg/s per species].
    """

    def __init__(self, source, liquid_frac, separator=None):
        super().__init__(source)
        self.separator = separator
        self.shape = SlurryShape(source)
        self.crystal_index = [self.shape.names.index(s)
                              for s in self.shape.species]
        self.liquid_frac = np.asarray(liquid_frac, dtype=float)
        self.solid = None

    def live_values(self):
        if self.source is None:
            raise RuntimeError("This inlet was copied without its source; "
                               "solve through the ConcurrentVessel.")

        temp, conc, liquid_flow, crystals = live_outlet(self.source, self.shape)
        if self.separator is not None:
            liquid_flow, crystals = split_cake(
                self.separator, self.shape, conc, liquid_flow, crystals)

        solid = np.zeros(len(self.shape.names))
        for j, mass in zip(self.crystal_index,
                           self.shape.crystal_mass(crystals)):
            solid[j] += mass

        self.solid = np.maximum(solid, 0.0)
        return {"temp": temp,
                **as_flow(self.shape.liquid_mass_j(liquid_flow, conc),
                          self.liquid_frac)}


class FeedSolidInlet:
    """The solid share of a DirectFeedInlet."""

    follows_state = True

    def __init__(self, link, solid_frac):
        self.link = link
        self.solid_frac = np.asarray(solid_frac, dtype=float)
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        # The link evaluates first, or is frozen at what it last served, and
        # either way self.link.solid is the solid that goes with it.
        values = self.link.evaluate_inputs(time)
        solid = (np.zeros_like(self.solid_frac) if self.link.solid is None
                 else self.link.solid)
        # Per species: a vessel drops mass_flow (and vol_flow) on any
        # non-liquid inlet phase (MultiPhaseVessel._apply_mechanism_inlet_states).
        return {"temp": values["temp"], "mass_j_flow": solid.copy()}


def add_feed_solid(vessel) -> PhaseRef:
    """Give ``vessel`` a feed solid that DirectTransfer turns into liquid.

    Appended after the crystal solids, so their indices (and the outlet,
    already laid out) are unchanged. Drops the reverse (dissolution)
    connections, which only did dissolution and now never would.
    """
    liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
    names = list(liquid.name_species)
    inlets = [connection.stream for connection in vessel.inlet_connections]
    n_solids = sum(p.phase_family == "solid" for p in vessel.Phases)
    ref = PhaseRef("solid", n_solids)

    connections = [c for c in vessel.phase_connections
                   if getattr(c.mechanism, "direction", None) != "reverse"]
    feed_solid = SolidPhase(str(DB_PATH), temp=float(liquid.temp), mass=0.0,
                            mass_frac=np.full(len(names), 1.0 / len(names)),
                            name_solv=getattr(liquid, "name_solv", None))
    vessel.Phases = list(vessel.Phases.Phases) + [feed_solid]
    connections.append(PhaseConnection(
        ref, PhaseRef("liquid", 0),
        mechanism=DirectTransfer.first_order(DIRECT_TRANSFER_RATE)))
    vessel.phase_connections = connections

    # Crystallizers integrate only the liquid's mass_j by default.
    for phase_state in vessel.phase_states:
        if phase_state.phaseref == ref and phase_state.state.name == "mass_j":
            phase_state.state.update_variable("state_type", "diff")

    vessel.Inlet = inlets
    vessel.nomenclature(overwrite=True)
    vessel.feed_solid_ref = ref
    return ref


def attach(cv, link, source, stream, separator=None):
    """Add a link into a direct-fed vessel, liquid onto its liquid and the
    stream's one solid onto its feed solid.

    add_link hands the sink a copy of the source's outlet stream and a plain
    coupling; neither fits.
    """
    cv.add_link(link)
    sink = cv.members[link.sink]
    stream = copy.deepcopy(stream)
    liquid, solid = stream.Phases
    coupling = DirectFeedInlet(source, liquid.mass_frac, separator)
    liquid.DynamicInlet = coupling
    solid.DynamicInlet = FeedSolidInlet(coupling, solid.mass_frac)

    connection = StreamConnection(
        stream=stream,
        phase_mappings=[PhaseMapping(PhaseRef("liquid", 0),
                                     PhaseRef("liquid", 0)),
                        PhaseMapping(PhaseRef("solid", 0),
                                     sink.feed_solid_ref)])
    connections = list(sink.inlet_connections)
    connections[link.inlet_index] = connection
    sink.inlet_connections = connections
    link.coupling = coupling


class SlurryInlet(AlgebraicInlet):
    """A link whose crystals pass into the sink's own population balances
    unchanged (D02R): the cake of ``separator`` on the source's outlet.

    Flowsheet.py's, less its dissolving of source solids the sink has no
    phase for (D01R and D02R both hold D and E) and its top-cell fold (D02R
    neither dissolves nor grows). Serves the sink's liquid; ``SolidCakeInlet``
    serves each sink solid its species' crystals. The liquid carries the mean
    of the solid densities so that MultiPhaseVessel._inlet_phase_shares adds
    up the correct total solid volume.
    """

    def __init__(self, source, sink_species, separator=None):
        super().__init__(source)
        self.separator = separator
        self.shape = SlurryShape(source)
        self.picks = [self.shape.species.index(s) for s in sink_species]
        self.solids = None

    def live_values(self):
        if self.source is None:
            raise RuntimeError("This slurry inlet was copied without its "
                               "source; solve through the ConcurrentVessel.")

        temp, conc, liquid_flow, crystals = live_outlet(self.source, self.shape)
        if self.separator is not None:
            liquid_flow, crystals = split_cake(
                self.separator, self.shape, conc, liquid_flow, crystals)

        kept = [np.asarray(crystals[k], dtype=float) for k in self.picks]
        cake_flow = liquid_flow + sum(
            float(n @ self.shape.vol_weights[k])
            for n, k in zip(kept, self.picks))
        self.solids = ([n / cake_flow for n in kept] if cake_flow > 0
                       else [np.zeros_like(n) for n in kept])
        return {"vol_flow": cake_flow, "mole_conc": conc, "temp": temp,
                "distrib": np.mean(self.solids, axis=0)}


class SolidCakeInlet:
    """One solid's share of a SlurryInlet."""

    follows_state = True

    def __init__(self, cake, index):
        self.cake = cake
        self.index = index
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        values = self.cake.evaluate_inputs(time)
        return {"temp": values["temp"],
                "distrib": self.cake.solids[self.index].copy()}


class SlurryFeedMassFlow:
    """Mixin (Flowsheet.py's): report a live solid feed's true mass flow.

    A live solid stream's mass is its density times a slurry volume that
    still holds the source vessel's volume, ~1000x too high. Only the inlet
    enthalpy reads it; it is recomputed from the distribution and the
    stream's slurry flow.
    """

    def resolve_inlets(self, completed_state, operating_conditions,
                       inlet_inputs=None):
        resolved = super().resolve_inlets(
            completed_state, operating_conditions, inlet_inputs)

        for connection in resolved:
            slurry_flow = sum(float(t.vol_flow or 0.0) for t in connection)

            for transfer in connection:
                phase = transfer.stream_phase
                if phase.phase_family != "solid":
                    continue

                pbm = transfer.vessel_phase.get_mechanism(
                    PopulationBalanceMechanism)
                fed = phase.get_mechanism(PopulationBalanceMechanism)
                distrib = np.asarray(getattr(fed, fed.flow_state_name),
                                     dtype=float)
                mass = float(pbm.density * pbm.kv * 1e-18 * slurry_flow
                             * pbm.compute_third_moment(distrib))
                transfer.species_flow = (np.asarray(phase.mass_frac,
                                                    dtype=float) * mass)

        return resolved


def pass_through(vessel):
    """Ready ``vessel`` (D02R) for a SlurryInlet: the true solid feed flow,
    and no reverse connections, which only did dissolution (zero here) and
    evaluated each population balance a second time."""
    cls = type(vessel)
    vessel.__class__ = type(cls.__name__, (SlurryFeedMassFlow, cls), {})
    vessel.phase_connections = [
        c for c in vessel.phase_connections
        if getattr(c.mechanism, "direction", None) != "reverse"]
    vessel.nomenclature(overwrite=True)
    return vessel


def attach_slurry(cv, link, coupling, stream):
    """Add a pass-through link: liquid onto the sink's liquid, each solid onto
    the sink's solid of the same position."""
    cv.add_link(link)
    sink = cv.members[link.sink]
    connection = sink.make_stream_connection(copy.deepcopy(stream))
    solid_index = 0
    for phase in connection.stream:
        if phase.phase_family == "solid":
            phase.DynamicInlet = SolidCakeInlet(coupling, solid_index)
            solid_index += 1
        else:
            phase.DynamicInlet = coupling

    connections = list(sink.inlet_connections)
    connections[link.inlet_index] = connection
    sink.inlet_connections = connections
    link.coupling = coupling


# ---------------------------------------------------------------- builders
def species_names() -> tuple[str, ...]:
    return R02R.database_species(DB_PATH)


def cake_template_f01h(names) -> MixedStream:
    """Inlet template for D01H. Its liquid sets S0 and the tank temperature."""
    liquid = np.array([CAKE_LIQUID_DESIGN.get(n, 0.0) for n in names])
    solid_frac = np.zeros(len(names))
    solid_frac[names.index("F")] = 1.0
    density = F01H.solid_density(DB_PATH)
    flow = SlurryFlow(
        path_thermo=str(DB_PATH), name_species=list(names),
        temp=CAKE_TEMPERATURE_DESIGN, liquid_mass_j=liquid, name_solv="B",
        x_grid=np.asarray(F01H.CRYSTAL_SIZE_GRID, dtype=float),
        crystal_flow=F01H.crystal_number_flow(3.5e-4, density),
        solid_mass_frac=solid_frac, solid_density=density,
        kv=F01H.CRYSTAL_KV, target_components=["F"], solvent_name="B")
    return stream_from_flow(flow, include_solid=True)


def cake_template_r(names, dissolver=D02R) -> MixedStream:
    """Inlet template for D02R or D03R (``dissolver``, the module): a liquid,
    then a D, an E and a J solid, built by that dissolver's ``cake_stream``."""
    liquid = np.zeros(len(names))
    liquid[names.index("H")] = 1.0e-4
    species = dissolver.CRYSTAL_SPECIES
    solid_frac = np.zeros(len(names))
    solid_frac[[names.index(s) for s in species]] = 1.0 / len(species)
    density = F01R.mixed_density({s: 1.0 for s in species},
                                 F01R.solid_densities(DB_PATH, species))
    flow = SlurryFlow(
        path_thermo=str(DB_PATH), name_species=list(names),
        temp=D01R.CRYSTALLIZER_TEMPERATURE, liquid_mass_j=liquid,
        name_solv="H",
        x_grid=np.asarray(dissolver.CRYSTAL_SIZE_GRID, dtype=float),
        crystal_flow=F01R.crystal_number_flow(1.0e-4, density),
        solid_mass_frac=solid_frac, solid_density=density,
        kv=dissolver.CRYSTAL_KV, target_components=list(species),
        solvent_name="H")
    return dissolver.cake_stream(flow)


def product_template(names) -> MixedStream:
    """Inlet template for D01R: a liquid, then a D, an E and a J solid on
    D01R's grid, CR02R's discharge in shape."""
    liquid = np.zeros(len(names))
    liquid[names.index("H")] = 1.0e-3
    densities = F01R.solid_densities(DB_PATH, D01R.SOLID_SPECIES)
    grid = np.asarray(D01R.CRYSTAL_SIZE_GRID, dtype=float)
    solids = [(s, grid, CR02R.gaussian_number_flow(grid, 1.0e-5, densities[s],
                                                   300.0, 100.0))
              for s in D01R.SOLID_SPECIES]
    return CR02R.slurry_stream(names, R02R.INITIAL_TEMPERATURE, liquid,
                               solids)


def liquid_template(names, solvent):
    return MixedStream([R02R.make_feed(DB_PATH, {}, 1.0e-3, names, solvent)])


def direct_template(template, species) -> MixedStream:
    """A direct link's stream: ``template``'s liquid, then one solid of
    ``species`` (equal shares) for the sink's feed solid."""
    liquid = copy.deepcopy(template.Phases[0])
    names = list(liquid.name_species)
    frac = np.zeros(len(names))
    frac[[names.index(s) for s in species]] = 1.0 / len(species)
    solid = SolidStream(str(DB_PATH), temp=float(liquid.temp),
                        mass_flow=1.0e-8, mass_frac=frac)
    return MixedStream([liquid, solid])


def build_flowsheet() -> ConcurrentVessel:
    """Every vessel from its own script, connected as one system."""
    names = species_names()

    # Each builder still gets its usual template: D01H and D02H read their
    # S0 and temperature from it. attach() then replaces the inlet.
    cr01 = CR01H.build_reactor(DB_PATH)
    cr02 = CR02H.build_reactor(DB_PATH, feed=liquid_template(names, "H"))
    d02h = D02H.build_dissolver(cake_template_f01h(names))
    d01h = D01H.build_dissolver(cake_template_f01h(names))
    cr02r = CR02R.build_reactor(feed=cake_template_f01h(names),
                                makeup=CR02R.makeup_stream(names))
    d01r = D01R.build_crystallizer(product_template(names))
    d02r = pass_through(D02R.build_dissolver(cake_template_r(names, D02R)))
    d03r = D03R.build_dissolver(cake_template_r(names, D03R))
    members = {"CR01H": cr01, "CR02H": cr02, "D02H": d02h, "D01H": d01h,
               "CR02R": cr02r, "D01R": d01r, "D02R": d02r, "D03R": d03r}
    for name in DIRECT_FED:
        add_feed_solid(members[name])

    cv = ConcurrentVessel(
        members, integrator=AssimuloBackend(options=dict(SOLVER_OPTIONS)))

    h_cake = direct_template(cake_template_f01h(names), ("F",))
    r_cake = direct_template(cake_template_r(names, D03R), D03R.CRYSTAL_SPECIES)
    attach(cv, StreamLink("CR01H", "CR02H", inlet=0), cr01,
           direct_template(liquid_template(names, CR_SOLVENT), ("F",)))
    attach(cv, StreamLink("CR02H", "D02H", inlet=0, name="F01H"), cr02,
           h_cake, F01H.build_filter())
    attach(cv, StreamLink("D02H", "D01H", inlet=0, name="F02H"), d02h,
           h_cake, F02H.build_filter())
    attach(cv, StreamLink("D01H", "CR02R", inlet=0, name="D01H->CR02R"),
           d01h, h_cake)
    attach(cv, StreamLink("CR02R", "D01R", inlet=0, name="CR02R->D01R"),
           cr02r, direct_template(product_template(names),
                                  CR02R.CRYSTAL_SPECIES))
    attach_slurry(cv, StreamLink("D01R", "D02R", inlet=0, name="F01R"),
                  SlurryInlet(d01r, D02R.CRYSTAL_SPECIES, F01R.build_filter()),
                  cake_template_r(names, D02R))
    attach(cv, StreamLink("D02R", "D03R", inlet=0, name="F02R"), d02r,
           r_cake, F02R.build_filter())
    return cv


def run_flowsheet(runtime: float = RUNTIME,
                  points: int = REPORT_POINTS) -> ConcurrentVessel:
    cv = build_flowsheet()
    cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
    return cv


# ---------------------------------------------------------------- results
def outlet_at(vessel, index=-1) -> SimpleNamespace:
    """A solved vessel's outlet at one saved point, as absolute flows."""
    shape = SlurryShape(vessel)
    out = vessel.outputs
    liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
    vol_flow = float(np.ravel(out["vol_flow"])[index])
    conc = np.maximum(np.atleast_2d(out["mole_conc"])[index], 0.0)
    temp = (float(np.ravel(out["temp"])[index]) if "temp" in out
            else float(liquid.temp))
    distribs = [np.maximum(np.atleast_2d(getattr(vessel.result,
                                                 f"distrib_solid{k}"))[index],
                           0.0)
                for k in range(len(shape.mass_weights))]
    liquid_flow, crystals = shape.absolute(vol_flow, conc, distribs)
    return SimpleNamespace(
        temp=temp, conc=conc, shape=shape, liquid_flow=liquid_flow,
        crystals=crystals,
        liquid_mass_j=shape.liquid_mass_j(liquid_flow, conc),
        solid_mass=shape.crystal_mass(crystals))


def stream(temp, liquid_mass_j, solids=None) -> SimpleNamespace:
    """A stream table entry: dissolved and crystal mass flows [kg/s]."""
    return SimpleNamespace(temp=temp, liquid=np.asarray(liquid_mass_j),
                           solids=dict(solids or {}))


def total(entry) -> float:
    return float(entry.liquid.sum()) + sum(entry.solids.values())


def from_outlet(out, species) -> SimpleNamespace:
    return stream(out.temp, out.liquid_mass_j, zip(species, out.solid_mass))


def filter_streams(out, separator, species):
    """(cake, filtrate) of a filter fed by outlet ``out``."""
    held_flow, cake_crystals = split_cake(separator, out.shape, out.conc,
                                          out.liquid_flow, out.crystals)
    cake_liquid = out.shape.liquid_mass_j(held_flow, out.conc)
    cake_mass = out.shape.crystal_mass(cake_crystals)
    cake = stream(out.temp, cake_liquid, zip(species, cake_mass))
    filtrate = stream(
        out.temp, out.liquid_mass_j - cake_liquid,
        ((s, m - c) for s, m, c in zip(species, out.solid_mass, cake_mass)))
    return cake, filtrate


def fresh_feed(feed) -> SimpleNamespace:
    """A stream table entry for one of the fresh liquid feeds."""
    return stream(float(feed.temp),
                  float(feed.mass_flow) * np.asarray(feed.mass_frac))


def stream_table(cv) -> dict[str, SimpleNamespace]:
    """Every stream at the final time, in process order."""
    names = species_names()
    outlets = {name: outlet_at(unit) for name, unit in cv.members.items()}
    entries = {
        name: from_outlet(outlets[name], UNIT_CRYSTALS[name])
        for name in cv.members
    }
    cake_1, filtrate_1 = filter_streams(outlets["CR02H"], F01H.build_filter(),
                                        UNIT_CRYSTALS["CR02H"])
    wash_h_cake, wash_h_filtrate = filter_streams(
        outlets["D02H"], F02H.build_filter(), UNIT_CRYSTALS["D02H"])
    cake_2, filtrate_2 = filter_streams(outlets["D01R"], F01R.build_filter(),
                                        UNIT_CRYSTALS["D01R"])
    wash_r_cake, wash_r_filtrate = filter_streams(
        outlets["D02R"], F02R.build_filter(), UNIT_CRYSTALS["D02R"])

    return {
        "Feed A": fresh_feed(CR01H.make_feed(
            DB_PATH, CR01H.FEED_A, CR01H.FLOW_A, names, CR_SOLVENT)),
        "Feed C": fresh_feed(CR01H.make_feed(
            DB_PATH, CR01H.FEED_B, CR01H.FLOW_B, names, CR_SOLVENT)),
        "CR01H out": entries["CR01H"],
        "A push": fresh_feed(CR01H.make_feed(
            DB_PATH, CR02H.FEED_A_PUSH, CR02H.FLOW_A_PUSH, names, CR_SOLVENT)),
        "CR02H out": entries["CR02H"],
        "F01H cake": cake_1,
        "Filtrate 1": filtrate_1,
        # W02H, one block: D02H's discharge to F02H stays inside it.
        "W02H wash H": fresh_feed(D02H.h_stream(names)),
        "W02H cake": wash_h_cake,
        "W02H filtrate": wash_h_filtrate,
        "Feed H": fresh_feed(D01H.h_stream(names)),
        "D01H out": entries["D01H"],
        "CR02R makeup": fresh_feed(CR02R.makeup_stream(names)),
        "CR02R out": entries["CR02R"],
        "Feed B": fresh_feed(D01R.antisolvent_stream(names)),
        "D01R out": entries["D01R"],
        "F01R cake": cake_2,
        "Filtrate 2": filtrate_2,
        # W02R, one block: D02R's discharge to F02R stays inside it.
        "W02R wash B": fresh_feed(D02R.b_stream(names)),
        "W02R cake": wash_r_cake,
        "W02R filtrate": wash_r_filtrate,
        "Feed L": fresh_feed(D03R.l_stream(names)),
        "D03R product": entries["D03R"],
    }


def holdups(cv) -> dict[str, float]:
    """Each vessel's holdup at the final time [L], keyed by the stream-table
    row it is shown on (stream_volume.HOLDUP_ROWS)."""
    names = species_names()
    out = {}
    for unit, row in HOLDUP_ROWS.items():
        vessel = cv.members.get(unit)
        if vessel is None:
            continue
        entry = from_outlet(outlet_at(vessel), UNIT_CRYSTALS[unit])
        out[row] = holdup_litres(
            float(np.ravel(vessel.result.vessel_vol)[-1]),
            float(np.ravel(vessel.outputs["vol_flow"])[-1]), entry, names)
    return out


PLANT_IN = ("Feed A", "Feed C", "A push", "W02H wash H", "Feed H",
            "CR02R makeup", "Feed B", "W02R wash B", "Feed L")
PLANT_OUT = ("Filtrate 1", "W02H filtrate", "Filtrate 2", "W02R filtrate",
             "D03R product")
UNIT_BALANCES = {
    "CR01H": (("Feed A", "Feed C"), ("CR01H out",)),
    "CR02H": (("CR01H out", "A push"), ("CR02H out",)),
    "F01H": (("CR02H out",), ("F01H cake", "Filtrate 1")),
    "W02H": (("F01H cake", "W02H wash H"), ("W02H cake", "W02H filtrate")),
    "D01H": (("W02H cake", "Feed H"), ("D01H out",)),
    "CR02R": (("D01H out", "CR02R makeup"), ("CR02R out",)),
    "D01R": (("CR02R out", "Feed B"), ("D01R out",)),
    "F01R": (("D01R out",), ("F01R cake", "Filtrate 2")),
    "W02R": (("F01R cake", "W02R wash B"), ("W02R cake", "W02R filtrate")),
    "D03R": (("W02R cake", "Feed L"), ("D03R product",)),
}


def outlet_history(vessel, species) -> SimpleNamespace:
    """What a vessel discharges vs time [kg/s], per species."""
    time = np.asarray(vessel.result.time, dtype=float)
    names = SlurryShape(vessel).names
    dissolved = {s: np.zeros(time.size) for s in names}
    crystals = {s: np.zeros(time.size) for s in species}

    for i in range(time.size):
        out = outlet_at(vessel, i)
        for j, name in enumerate(names):
            dissolved[name][i] = out.liquid_mass_j[j]
        for name, mass in zip(species, out.solid_mass):
            crystals[name][i] = mass

    return SimpleNamespace(time=time, dissolved=dissolved, crystals=crystals)


def settling(vessel, species) -> float:
    """Largest relative change in a discharge over the last 10 % of the run."""
    history = outlet_history(vessel, species)
    mark = int(0.9 * (history.time.size - 1))
    series = list(history.dissolved.values()) + list(history.crystals.values())
    scale = max(float(s[-1]) for s in series)
    return max(abs(float(s[-1] - s[mark])) / max(abs(float(s[-1])), 1e-3 * scale)
               for s in series if max(abs(s[-1]), abs(s[mark])) > 1e-3 * scale)


def feed_solid_held(vessel) -> float:
    """Mass held in a vessel's feed solid at the final time [kg]."""
    k = vessel.feed_solid_ref.index
    return float(np.atleast_2d(
        getattr(vessel.result, f"mass_j_solid{k}"))[-1].sum())


# ---------------------------------------------------------------- reporting
def print_report(cv, wall: float):
    table = stream_table(cv)
    holdup = holdups(cv)
    names = species_names()
    stats = cv.tear_statistics

    print(f"\nConcurrent solve: {cv.solver_state_collection.dim} states, "
          f"{len(cv.result.time)} saved points, t = "
          f"{cv.result.time[-1] / 3600:.1f} h, {wall / 60:.1f} min wall, "
          f"linear solver {cv.integrator.linear_solver}, tears "
          f"{len(cv.tears)} ({stats['evaluations']} iterated)")

    print("\nStreams at the final time [g/s; L/s at the steady-state "
          "density]:")
    print(f"  {'stream':<14}{'T [K]':>8}{'total':>10}{'crystals':>10}{'L/s':>11}{'holdup L':>10}  "
          "main components")
    for label, entry in table.items():
        main = sorted(zip(entry.liquid, names), reverse=True)[:4]
        text = ", ".join(f"{n} {m * 1e3:.4g}" for m, n in main if m > 1e-9)
        solid = ", ".join(f"{n} {m * 1e3:.4g}" for n, m in entry.solids.items()
                          if m > 1e-9)
        print(f"  {label:<14}{entry.temp:>8.2f}{total(entry) * 1e3:>10.4f}"
              f"{sum(entry.solids.values()) * 1e3:>10.4f}"
              f"{volume_text(label, entry, names):>11}"
              f"{holdup_text(label, holdup):>10}  {text}"
              + (f" | solid {solid}" if solid else ""))

    print("\nMass closure [g/s], (in - out) at the final time:")
    for unit, (ins, outs) in UNIT_BALANCES.items():
        mass_in = sum(total(table[s]) for s in ins)
        mass_out = sum(total(table[s]) for s in outs)
        print(f"  {unit:<8}in {mass_in * 1e3:>9.4f}  out {mass_out * 1e3:>9.4f}"
              f"  gap {(mass_in - mass_out) * 1e3:>9.5f} "
              f"({(mass_in - mass_out) / mass_in:>7.2%})")
    plant_in = sum(total(table[s]) for s in PLANT_IN)
    plant_out = sum(total(table[s]) for s in PLANT_OUT)
    print(f"  {'Plant':<8}in {plant_in * 1e3:>9.4f}  out {plant_out * 1e3:>9.4f}"
          f"  gap {(plant_in - plant_out) * 1e3:>9.5f} "
          f"({(plant_in - plant_out) / plant_in:>7.2%})")

    print("\nSolids fed, turned into liquid by DirectTransfer, and crystals "
          "made again:")
    fed_by = {"CR02H": "CR01H out", "D02H": "F01H cake", "D01H": "W02H cake",
              "CR02R": "D01H out", "D01R": "CR02R out", "D03R": "W02R cake"}
    for unit, inlet in fed_by.items():
        fed = sum(table[inlet].solids.values())
        made = sum(from_outlet(outlet_at(cv.members[unit]),
                               UNIT_CRYSTALS[unit]).solids.values())
        held = feed_solid_held(cv.members[unit])
        print(f"  {unit:<6} crystals fed {fed * 1e3:>9.5f} g/s, to liquid "
              f"{held * DIRECT_TRANSFER_RATE * 1e3:>9.5f} g/s (feed solid "
              f"holds {held * 1e3:.4f} g); crystals out {made * 1e3:>9.5f} g/s")

    print("\nKey results:")
    j_f = names.index("F")
    d01h_out = table["D01H out"]
    cr02r_out = table["CR02R out"]
    total_f = d01h_out.liquid[j_f] + d01h_out.solids.get("F", 0.0)
    standalone_f = (R02R.total_feed_flow() * R02R.molar_to_mass_fraction(
        R02R.FEEDS[0][3], DB_PATH)["F"])
    print(f"  F reaching CR02R {total_f * 1e3:.4f} g/s, against "
          f"{standalone_f * 1e3:.4f} g/s in R02R's standalone feed; "
          f"{1 - cr02r_out.liquid[j_f] / max(total_f, 1e-30):.1%} converted.")
    shares = ", ".join(
        f"{s} {cr02r_out.solids.get(s, 0.0) / max(cr02r_out.solids.get(s, 0.0) + cr02r_out.liquid[names.index(s)], 1e-30):.1%}"
        for s in CR02R.CRYSTAL_SPECIES)
    print(f"  CR02R crystallizes {shares} of the products it makes.")
    for species in D03R.DISSOLVING_SPECIES:
        j = names.index(species)
        out = table["D03R product"]
        solid = out.solids.get(species, 0.0)
        both = out.liquid[j] + solid
        print(f"  D03R {species}: {both * 1e3:.4f} g/s in the product, "
              f"{out.liquid[j] / both if both else 0:.1%} dissolved.")

    design_f = CAKE_LIQUID_DESIGN["F"]
    actual_f = table["CR02H out"].liquid[j_f]
    actual_t = table["CR02H out"].temp
    if (abs(actual_f / design_f - 1.0) > CAKE_DESIGN_TOL
            or abs(actual_t - CAKE_TEMPERATURE_DESIGN) > 1.0):
        print(f"  WARNING: CR02H's liquid F {actual_f:.3e} kg/s at "
              f"{actual_t:.2f} K has moved off CAKE_LIQUID_DESIGN "
              f"({design_f:.3e} kg/s, {CAKE_TEMPERATURE_DESIGN} K), which "
              "sets D02H's and D01H's S0 and temperature. Update it.")

    print("\nChange over the last 10 % of the run (settled below ~1 %):")
    for name, unit in cv.members.items():
        print(f"  {name:<8}{settling(unit, UNIT_CRYSTALS[name]):>9.2%}")


def plot_profiles(cv):
    """What each vessel discharges vs time, one panel per vessel."""
    import matplotlib.pyplot as plt

    show = {"CR01H": ("F",), "CR02H": ("F",), "D02H": ("F",), "D01H": ("F",),
            "CR02R": ("F", "D", "E", "J"), "D01R": ("D", "E", "J"),
            "D02R": ("D", "E", "J"), "D03R": ("D", "E", "J")}
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)

    for ax, (name, species) in zip(axes.flat, show.items()):
        history = outlet_history(cv.members[name], UNIT_CRYSTALS[name])
        hours = history.time / 3600.0
        for s in species:
            ax.plot(hours, history.dissolved[s] * 1e3,
                    color=SPECIES_COLORS[s], lw=2)
            if s in history.crystals:
                ax.plot(hours, history.crystals[s] * 1e3, ls="--",
                        color=SPECIES_COLORS[s], lw=2)
        ax.set_title(PANEL_TITLES.get(name, name), loc="left",
                     color=TEXT_PRIMARY)
        ax.set_ylabel("Discharge [g/s]")
        ax.grid(True, color=GRID_COLOR, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[-1]:
        ax.set_xlabel("Time [h]")

    handles = [plt.Line2D([], [], color=c, lw=2, label=s)
               for s, c in SPECIES_COLORS.items()]
    handles += [plt.Line2D([], [], color=TEXT_MUTED, lw=2, label="dissolved"),
                plt.Line2D([], [], color=TEXT_MUTED, lw=2, ls="--",
                           label="crystals")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_streams(cv):
    """Every stream at the final time, as a table."""
    import matplotlib.pyplot as plt

    table = stream_table(cv)
    names = species_names()
    # Only species that matter somewhere get a column.
    shown = [n for j, n in enumerate(names)
             if any(e.liquid[j] > 1e-7 or e.solids.get(n, 0.0) > 1e-7
                    for e in table.values())]

    def cell(value):
        return "0" if value < 5e-8 else f"{value * 1e3:.4g}"

    holdup = holdups(cv)
    columns = (["Stream", "T [K]", "Total", "L/s", "Holdup [L]"]
               + [f"{n}" for n in shown] + ["Crystals"])
    rows = []
    for label, entry in table.items():
        rows.append([label, f"{entry.temp:.1f}", cell(total(entry)),
                     volume_text(label, entry, names),
                     holdup_text(label, holdup)]
                    + [cell(entry.liquid[names.index(n)]) for n in shown]
                    + [cell(sum(entry.solids.values()))])

    fig, ax = plt.subplots(figsize=(14, 0.32 * len(rows) + 1.2))
    ax.axis("off")
    grid = ax.table(cellText=rows, colLabels=columns, cellLoc="right",
                    loc="center")
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    grid.scale(1, 1.4)
    for (row, col), box in grid.get_celld().items():
        box.set_edgecolor(GRID_COLOR)
        if col == 0:
            box.set_text_props(ha="left")
        if row == 0:
            box.set_text_props(weight="bold")
            box.set_facecolor("#f0efec")
    ax.set_title("Streams at the final time [g/s]; L/s at the "
                 "steady-state density; vessel holdup [L] on the "
                 "row it discharges. Species columns are "
                 "dissolved; crystals are separate.", pad=10, color=TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def save_figures(cv, out_dir: Path = RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {"Flowsheet_profiles": plot_profiles(cv),
               "Flowsheet_streams": plot_streams(cv)}
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    parser.add_argument("--runtime", type=float, default=RUNTIME,
                        help=f"simulated time [s], default {RUNTIME:g}")
    parser.add_argument("--points", type=int, default=REPORT_POINTS,
                        help="saved time points")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    start = clock.time()
    flowsheet = run_flowsheet(args.runtime, args.points)
    print_report(flowsheet, clock.time() - start)
    save_figures(flowsheet)
    print(f"\nFigures saved to {RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
