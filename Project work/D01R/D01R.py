"""D01R: continuous antisolvent crystallizer for D and E, with B.

The unit::

    slurry (D, E, J in an H-based liquor, + D, E, J crystals) --+
                                                                +--> D01R --> slurry
    ANTISOLVENT (pure B) ---------------------------------------+

``D01R`` is a jacketed ``PharmaPy.Reactive_Crystallizers.
ContinuousReactiveCrystallizer`` charged with B and fed two streams: an H-based slurry carrying D, E and J
(dissolved and as crystals) and pure B as antisolvent. B lowers the
solubility of D and E faster than it dilutes them, and each crystallizes as
its own solid phase with its own population balance, nucleation, growth and
dissolution kinetics. J dissolves in B and stays in the liquid, leaving with
the mother liquor apart from what a cake would carry on. J still has a solid
phase, with a fixed solubility (``J_SOLUBILITY``) far above its
concentration and only dissolution kinetics, so fed J crystals dissolve.

One reaction runs in the liquid, G + B --> 2 H, first order in G and in B
and mildly exothermic (-60 kJ/mol); at the 34 min residence time and the
60 C jacket it converts ~96.6 % of the G fed (``temperature_study.py`` maps
conversion against temperature, ``residence_study.py`` against residence
time). The jacket fluid enters at ``CRYSTALLIZER_TEMPERATURE`` (60 C, raised
from 20 C, where only ~77 % converted); it takes the heat of reaction and of
the ~60 C feed, so the tank runs a little above 60 C.

Standalone D01R is fed ``DESIGN_FEED``: a fixed slurry (temperature, liquid
mass flow of each species, and the D, E and J crystals as mass flows with
their real size distributions from ``design_feed_csd.json``; crystals of
any other species are counted as dissolved). ``run_unit(feed)`` runs it
on any other feed.

Solubility of each crystallizing species i (mol/L), with B as antisolvent::

    c_sat,i = S0_i * exp(-K_B * [B])

S0_i is the solubility in B-free liquid. The design feed's liquid is
already supersaturated in D and E against S0. With K_B = 0.2 L/mol and
0.02 kg/s of antisolvent, D01R's steady [B] cuts both solubilities far
enough that ~100 % of the D and E fed crystallizes. Raise K_B or
ANTISOLVENT_FLOW to crystallize more.

The pure-B charge is far richer in B than the steady state, so the first
solute to arrive meets a low solubility and crystallizes; those crystals
redissolve as the feed's liquid displaces the charge, except where that
liquid is itself supersaturated (D and E). That start-up is what the
dissolution kinetics act on.

Crystallization rates (PharmaPy's CrystKinetics), relative supersaturation
sigma_i = (c_i - c_sat,i) / c_sat,i::

    nucleation   B = k_b * exp(-E_b / (R T)) * sigma**b      [#/(s m**3)]
    growth       G = k_g * exp(-E_g / (R T)) * sigma**g      [um/s]
    dissolution  D = k_d * exp(-E_d / (R T)) * sigma*|sigma|**(d-1) [um/s]

Growth and nucleation act when sigma > 0, dissolution when sigma < 0. At
steady state the liquid stays supersaturated, so dissolution only acts on
crystals that meet undersaturated liquid (start-up, or a change in the
feeds).

The residence time comes from the solvent charge::

    tau = INITIAL_MASS / (feed mass flow + ANTISOLVENT_FLOW)

and the run lasts ``NUM_RESIDENCE_TIMES`` of them, enough to reach steady
state.

Run it with::

    python D01R.py                # solve, save figures, show them
    python D01R.py --no-show      # solve and save figures only

Figures are written to ``results/`` next to this file:

    D01R_profiles.png      crystals held, saturation, fraction crystallized
    D01R_csd.png           crystal size distribution of D and E at the end
    D01R_settings.png      the settings and initial conditions used
    D01R_mass_balance.png  inlet vs outlet species balance at the final time
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from PharmaPy.DataClasses import PhaseConnection, PhaseRef
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics
from PharmaPy.Mechanisms import (
    OneDFVMMechanism,
    PopulationBalanceMechanism,
    ReversibleTransferMechanism,
)
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.Reactive_Crystallizers import ContinuousReactiveCrystallizer
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/D01R.py
R02R_DIR = HERE.parent / "R02R"
RESULTS_DIR = HERE / "results"

# R02R is read for its database helpers only; it is not run.
sys.path[:0] = [str(R02R_DIR), str(HERE.parents[1] / "CustomUnitOps")]

import R02R  # noqa: E402
import design_feed  # noqa: E402

DB_PATH = R02R.DEFAULT_DATABASE_PATH

# ---------------------------------------------------------------- settings
# The species that crystallize here. F01R, D02R, F02R and D03R take their
# solid phases from this tuple.
CRYSTAL_SPECIES = ("D", "E")
# J dissolves in B (see the module docstring). It still gets a solid phase,
# last, so that fed J crystals dissolve through PharmaPy's own dissolution
# kinetics.
SOLID_SPECIES = CRYSTAL_SPECIES + ("J",)
SOLVENT_NAME = "B"  # the tank charge (the feed's solvent is H)
ANTISOLVENT_NAME = "B"

# Fresh antisolvent feed, pure ANTISOLVENT_NAME.
# 0.02 kg/s, doubled from 0.01 (when J still crystallized here, to push it
# from 95.8 % to 99.1 %); D and E crystallize ~100 % either way. Raising K_B
# to 0.3 instead made scipy BDF fail in the start-up transient.
# R-side scale (CR02R.R_SIDE_SCALE, 0.191; not imported, CR02R imports
# D01R): the B feed, the charge and the diameter follow CR02R's makeup down,
# keeping the B-to-slurry ratio and the residence time.
R_SIDE_SCALE = 0.191
ANTISOLVENT_FLOW = 2.0e-2 * R_SIDE_SCALE  # kg/s (was 20 g/s)
ANTISOLVENT_TEMPERATURE = 25 + 273.15  # K

# Tank charge: pure B. Its mass sets the residence time (~34 min). The
# G + B --> 2 H reaction (below) converts ~96.6 % of the G fed at this size
# and the 60 C jacket (~77 % at the old 20 C);
# residence_study.py maps conversion against residence time (an MSMPR
# converts k tau / (1 + k tau), k [B] ~1.6e-3 /s here).
INITIAL_MASS = 80.0 * R_SIDE_SCALE  # kg (was 80 kg)
INITIAL_COMPOSITION = {}  # solute mass fractions; solvent is the remainder
# 60 C (was 20 C): k(T) is ~7.6x faster in the ~61.6 C tank than at 25.8 C,
# which takes G's conversion from 77 % to 96.6 % at the same 80 kg charge
# (temperature_study.py). The feed from CR02R arrives at ~60 C, so the
# jacket only takes ~1.2 kW. Solubility here has no temperature term, so
# the model shows no D or E lost to the hotter liquor.
CRYSTALLIZER_TEMPERATURE = 60 + 273.15  # K, the charge and the jacket fluid
CRYSTALLIZER_DIAMETER = 0.2 * R_SIDE_SCALE ** (1.0 / 3.0)  # m (was 0.2);
# the jacket area is 4 V / D

# One reaction in the liquid: G + B --> 2 H, a mild exotherm. The molar
# masses close: G 102.09 + B 18.015 = 2 x H 60.052 g/mol. Rate
# r = k(T) [G] [B] [mol/(L s)], first order in each, with k = 5e-5 L/(mol s)
# at 25 C and Ea = 50 kJ/mol, typical of an anhydride hydrolysing in water.
REACTIONS = ["G + B --> 2 H"]
REACTION_ORDERS = [{"G": 1.0, "B": 1.0}]
RATE_CONSTANTS = np.array([5.0e-5])  # L/(mol s), at KINETICS_TEMP_REF
ACTIVATION_ENERGIES = np.array([5.0e4])  # J/mol
KINETICS_TEMP_REF = 25 + 273.15  # K
HEAT_OF_REACTION = np.array([-6.0e4])  # J/mol, negative = exothermic

# Cooling jacket (as R02R/CR02R): jacket area = 4 V / D. The coolant enters
# at CRYSTALLIZER_TEMPERATURE, so the tank runs a little above it.
REACTOR_H_CONV = 1000.0  # W/m**2/K, vessel side
COOLANT_MASS_FLOW = 0.5  # kg/s
COOLANT_TEMPERATURE = CRYSTALLIZER_TEMPERATURE  # K
COOLANT_H_CONV = 1000.0  # W/m**2/K, jacket side

# Solubility c_sat = S0 * exp(-K_B [B]) [mol/L]. S0 is kept low so D01R
# crystallizes nearly all the D and E fed, even from a dilute feed.
SOLUBILITY_S0 = {"D": 0.0284, "E": 0.01505}  # mol/L
# L/mol: each 1 mol/L of B in the liquid multiplies every solubility by
# exp(-K_B) = 0.82; at 0.01 kg/s of B the tank settled at ~19.4 mol/L B,
# exp(-K_B * 19.4) = 0.021, so ~96 % crystallized; ANTISOLVENT_FLOW now
# doubles that B feed. 0.0364 (0.49 at steady state) crystallizes ~4 %.
ANTISOLVENT_K_B = 0.2
# J's solubility [mol/L], with no antisolvent effect: J dissolves in B. About
# 25x the J the design feed brings in (~0.004 mol/L dissolved plus crystals), so
# J crystals always meet undersaturated liquid (sigma ~ -0.96).
J_SOLUBILITY = 0.1

# Kinetics per species, (k, E_a [J/mol], order). Units: nucleation
# #/(s m**3 slurry), growth and dissolution um/s.
# J only dissolves: its nucleation and growth are off.
NUCL_PRIM = {**{name: (1.0e10, 0.0, 2.0) for name in CRYSTAL_SPECIES},
             "J": (0.0, 0.0, 2.0)}
NUCL_SEC = {name: (0.0, 0.0, 0.0, 0.0) for name in SOLID_SPECIES}
GROWTH = {**{name: (10.0, 0.0, 1.0) for name in CRYSTAL_SPECIES},
          "J": (0.0, 0.0, 1.0)}
# Dissolution kinetics for each species: k_d is the shrink rate [um/s] at
# sigma = -1 (crystals in solute-free liquid). 50 um/s is still fast: a
# 1 mm crystal dissolves in ~20 s at sigma = -1, against a ~0.8 h residence
# time, so the tank still settles in the same number of residence times.
# On the 20 um grid it puts the dissolution eigenvalues near k_d / dx ~2.5 /s;
# the old 5e5 um/s put them near 5e4 /s, which stalls unpreconditioned
# GMRES.
DISSOLUTION = {
    "D": (50.0, 0.0, 1.0),
    "E": (50.0, 0.0, 1.0),
    "J": (50.0, 0.0, 1.0),
}

# um. Crystals that grow past the last cell leave the population balance
# untracked; the report warns if that exceeds 1 % of the crystal mass. At
# these settings 99.99 % of the crystal mass stayed below ~1.4 mm (J, the
# largest, when it still crystallized here); the old 1-601 um grid lost up to 28 % of it. 20 um cells (101
# per species, was 10 um and 201): the coarser grid halves the states and
# doubles the time a crystal takes to cross one cell, which sets the
# solver's step size.
CRYSTAL_SIZE_GRID = np.arange(1.0, 2002.0, 20.0)
CRYSTAL_KV = 1.0

# The liquid settles in ~5 residence times; the crystal populations, which
# follow the liquid's [B], take more than twice that.
NUM_RESIDENCE_TIMES = 12.0

# The slurry fed standalone [kg/s]; crystals as (mass flow [kg/s], mean
# [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json. Crystals of species
# without a solid phase here (F) are counted as dissolved.
DESIGN_FEED = {  # CR02R out, CR02R standalone on its design feed (D01H out), R-side scale 0.191, 10 h (2026-12-09); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 335.55,  # K
    "liquid": {"H": 0.0019234, "G": 0.001375, "A": 0.00059432,
               "E": 0.00013711, "I": 0.00013626, "D": 0.00012362,
               "J": 2.6174e-05, "B": 6.0482e-06, "F": 9.2496e-08,
               "C": 6.0145e-10},
    "crystals": {"F": (1.1479e-06, 2483, 1236), "D": (3.1201e-05, 502, 239), "E": (3.5199e-05, 509, 241), "J": (6.937e-06, 403, 202)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")

DESIGN_FEED_SOLVENT = "H"

# Accumulation / feed mass flow per liquid species, and accumulation / rate
# of formation per crystal species.
STEADY_STATE_TOL = 1.0e-2

# Categorical slots 1-3 (blue, orange, aqua), one per crystallizing species.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"


# ---------------------------------------------------------------- builders
def species_names() -> tuple[str, ...]:
    return R02R.database_species(DB_PATH)


def design_slurry() -> MixedStream:
    """``DESIGN_FEED`` as a steady feed: its liquid, then one solid per
    species of ``SOLID_SPECIES`` on ``CRYSTAL_SIZE_GRID``."""
    return design_feed.slurry_stream(
        DESIGN_FEED, DB_PATH, species_names(), DESIGN_FEED_SOLVENT,
        CRYSTAL_SIZE_GRID, CRYSTAL_KV, SOLID_SPECIES)


def antisolvent_stream(names) -> LiquidStream:
    """Fresh antisolvent feed."""
    return LiquidStream(
        str(DB_PATH), mass_flow=ANTISOLVENT_FLOW,
        temp=ANTISOLVENT_TEMPERATURE,
        mass_frac=R02R.named_mass_fraction({}, names, ANTISOLVENT_NAME),
        name_solv=ANTISOLVENT_NAME, verbose=False)


def make_solubility_function(names, species: str):
    """c_sat of ``species`` [mol/L] from the liquid's antisolvent content
    (J: the constant J_SOLUBILITY)."""
    index_b = names.index(ANTISOLVENT_NAME)

    if species == "J":
        def solubility(temp, conc):
            return np.full(np.shape(conc)[:-1], J_SOLUBILITY)
        return solubility

    s0 = SOLUBILITY_S0[species]

    def solubility(temp, conc):
        conc = np.asarray(conc)
        return s0 * np.exp(-ANTISOLVENT_K_B * conc[..., index_b])

    return solubility


def feed_mass_flow(feed: MixedStream) -> float:
    """Total mass flow into the tank: feed plus antisolvent [kg/s]."""
    slurry = sum(float(np.sum(s.mass_flow)) for s in feed.Streams)
    return slurry + ANTISOLVENT_FLOW


def residence_time(feed: MixedStream) -> float:
    """Nominal residence time [s] from the solvent charge."""
    return INITIAL_MASS / feed_mass_flow(feed)


def reaction_order_matrix(names) -> list[list[float]]:
    """REACTION_ORDERS in PharmaPy's ``params_f`` layout: per reaction, an
    order for each reactant in database order."""
    matrix = []
    for reaction, orders in zip(REACTIONS, REACTION_ORDERS):
        reactants = [term.strip().split()[-1]
                     for term in reaction.split("-->")[0].split("+")]
        matrix.append([orders.get(s, 0.0)
                       for s in sorted(reactants, key=list(names).index)])
    return matrix


def reaction_kinetics() -> RxnKinetics:
    """G + B --> 2 H (see REACTIONS)."""
    return RxnKinetics(
        path=str(DB_PATH), rxn_list=REACTIONS, k_params=RATE_CONSTANTS,
        ea_params=ACTIVATION_ENERGIES,
        params_f=reaction_order_matrix(species_names()),
        temp_ref=KINETICS_TEMP_REF, delta_hrxn=HEAT_OF_REACTION)


def build_crystallizer(feed: MixedStream) -> ContinuousReactiveCrystallizer:
    """D01R: a jacketed reactive crystallizer charged with B, one solid
    per species, and the G + B --> 2 H reaction in the liquid.

    The CrystKinetics convenience setter only links liquid 0 to solid 0, so
    each species' liquid <-> solid connection is built here the same way:
    a forward (nucleation and growth) and a reverse (dissolution) transfer,
    both driven by that species' population balance.
    """
    names = species_names()
    liquid_ref = PhaseRef("liquid", 0)

    tank = ContinuousReactiveCrystallizer(
        integrator=ScipyBackend(), h_conv=REACTOR_H_CONV,
        diam=CRYSTALLIZER_DIAMETER)

    liquid = LiquidPhase(
        str(DB_PATH), temp=CRYSTALLIZER_TEMPERATURE, mass=INITIAL_MASS,
        mass_frac=R02R.named_mass_fraction(INITIAL_COMPOSITION, names,
                                           SOLVENT_NAME),
        name_solv=SOLVENT_NAME)

    solids = []
    for species in SOLID_SPECIES:
        mass_frac = np.zeros(len(names))
        mass_frac[names.index(species)] = 1.0
        solid = SolidPhase(str(DB_PATH), temp=CRYSTALLIZER_TEMPERATURE,
                           mass=0.0, mass_frac=mass_frac,
                           name_solv=SOLVENT_NAME)
        solid.mechanisms = OneDFVMMechanism(
            solid, target_components=species, solvent_name=SOLVENT_NAME,
            x_grid=CRYSTAL_SIZE_GRID,
            distrib_init=np.zeros(len(CRYSTAL_SIZE_GRID)), kv=CRYSTAL_KV)
        solids.append(solid)
    tank.Phases = [liquid] + solids

    connections = []
    for k, species in enumerate(SOLID_SPECIES):
        solid_ref = PhaseRef("solid", k)
        kinetics = CrystKinetics(
            solub_fn=make_solubility_function(names, species),
            nucl_prim=NUCL_PRIM[species], nucl_sec=NUCL_SEC[species],
            growth=GROWTH[species], dissolution=DISSOLUTION[species],
            solubility_basis="mole_per_volume_solution")
        pbm = tank.Phases.get_phase_from_ref(solid_ref) \
            .get_mechanism(PopulationBalanceMechanism)
        pbm.liquid_phase_ref = liquid_ref
        pbm.owning_phase_ref = solid_ref
        pbm.liquid_phase = tank.Phases.get_phase_from_ref(liquid_ref)
        kinetics.target_idx = pbm.target_ind[0]
        pbm.mechanism_kinetics = kinetics
        transfer = ReversibleTransferMechanism(source_mechanism=pbm)
        connections += [
            PhaseConnection(liquid_ref, solid_ref,
                            species_weights=pbm.fraction,
                            mechanism=transfer.forward),
            PhaseConnection(solid_ref, liquid_ref,
                            species_weights=pbm.fraction,
                            mechanism=transfer.reverse),
        ]
    tank.phase_connections = connections
    tank.RxnKinetics = reaction_kinetics()
    tank.Utility = CoolingWater(mass_flow=COOLANT_MASS_FLOW,
                                temp_in=COOLANT_TEMPERATURE,
                                h_conv=COOLANT_H_CONV)
    tank.nomenclature(overwrite=True)
    tank.Inlet = [feed, antisolvent_stream(names)]
    return tank


def run_unit(feed: MixedStream | None = None,
             runtime: float | None = None):
    """Solve D01R on ``feed`` (default: ``DESIGN_FEED``). Returns (feed,
    crystallizer)."""
    feed = design_slurry() if feed is None else feed
    tank = build_crystallizer(feed)

    if runtime is None:
        runtime = NUM_RESIDENCE_TIMES * residence_time(feed)

    tank.solve_unit(runtime=runtime, verbose=False)
    return feed, tank


# ---------------------------------------------------------------- results
def population_balance(tank, k: int):
    return tank.Phases.get_phase_from_ref(PhaseRef("solid", k)) \
        .get_mechanism(PopulationBalanceMechanism)


def crystal_weight(tank, k: int) -> np.ndarray:
    """Number density [#/m**3/um] -> crystal mass per m**3 slurry, per cell."""
    pbm = population_balance(tank, k)
    return (pbm.density * pbm.kv * np.asarray(pbm.x_grid)**3 * pbm.dx
            * 1e-18)


def slurry_volumes(tank, distribs, vessel_vol) -> list[np.ndarray]:
    """The slurry volume [m**3] each population balance's density is per.

    PharmaPy takes it per solid as V_liquid / (1 - phi_k), counting only
    that solid's own crystal volume fraction phi_k. With three solids that
    is not the vessel volume, which holds the liquid and every crystal::

        vessel_vol = V_liquid * (1 + sum_k phi_k / (1 - phi_k))

    ``distribs`` holds one number density (or a time series of them) per
    solid, in solid order; ``vessel_vol`` matches their shape.
    """
    v_liquid = liquid_volume(tank, distribs, vessel_vol)
    return [v_liquid / (1.0 - p) for p in crystal_fractions(tank, distribs)]


def crystal_fractions(tank, distribs) -> list[np.ndarray]:
    """Each solid's own crystal volume fraction phi_k (see
    ``slurry_volumes``)."""
    return [np.asarray(d) @ crystal_weight(tank, k)
            / population_balance(tank, k).density
            for k, d in enumerate(distribs)]


def liquid_volume(tank, distribs, vessel_vol) -> np.ndarray:
    """The liquid volume [m**3] in the vessel (see ``slurry_volumes``)."""
    phis = crystal_fractions(tank, distribs)
    return np.asarray(vessel_vol) / (1.0 + sum(p / (1.0 - p) for p in phis))


def history(tank) -> SimpleNamespace:
    """Time profiles read from the solved tank.

    ``time`` [s]; per species (dicts keyed by name): ``crystal_mass`` held
    [kg], ``crystal_conc`` [mol/L slurry], ``conc`` liquid [mol/L],
    ``solubility`` [mol/L] and ``fraction_crystallized`` [-], the share of
    the species' mass in the tank that is crystals: crystal mass / (crystal
    mass + dissolved mass), both in kg held.
    """
    res = tank.result
    names = species_names()
    time = np.asarray(res.time)
    vessel_vol = np.ravel(res.vessel_vol)
    conc = np.asarray(res.mole_conc_liquid0, dtype=float)
    mw = tank.Phases.Liquids[0].mw

    distribs = [np.asarray(getattr(res, f"distrib_solid{k}"), dtype=float)
                for k in range(len(SOLID_SPECIES))]
    volumes = slurry_volumes(tank, distribs, vessel_vol)
    v_liquid = liquid_volume(tank, distribs, vessel_vol)

    out = SimpleNamespace(time=time, crystal_mass={}, crystal_conc={},
                          conc={}, solubility={}, fraction_crystallized={})
    for k, species in enumerate(SOLID_SPECIES):
        j = names.index(species)
        crystal_kg_m3 = distribs[k] @ crystal_weight(tank, k)
        out.crystal_mass[species] = crystal_kg_m3 * volumes[k]
        out.crystal_conc[species] = crystal_kg_m3 / mw[j]
        out.conc[species] = conc[:, j]
        out.solubility[species] = make_solubility_function(names, species)(
            CRYSTALLIZER_TEMPERATURE, conc)
        # mol/L * g/mol = kg/m**3 of liquid, times the liquid volume.
        dissolved_kg = conc[:, j] * mw[j] * v_liquid
        total = out.crystal_mass[species] + dissolved_kg
        out.fraction_crystallized[species] = np.divide(
            out.crystal_mass[species], total, out=np.zeros_like(total),
            where=total > 0)
    return out


def final_balance(tank) -> SimpleNamespace:
    """PharmaPy's own balance terms at the final time [kg/s].

    The final solver state is set on an independent copy of the vessel and
    its ``material_balances`` called, as the integrator does; each term is
    read from the contribution buffer rather than re-derived.

    ``feeds`` (feed, species) inlet flows, ``feed_phases`` each feed's
    phase (the feed liquid, its D/E/J crystals, the antisolvent); liquid
    ``inlet``, ``reacted`` (formed by the reaction, negative if used up),
    ``to_solid``,
    ``outlet``, ``accumulation`` (species); and per crystallizing species
    ``crystal`` {name: {growth, inlet, outlet, accumulation}}, each weighted
    by that solid's own slurry volume (``slurry_volumes``). ``inlet`` on a
    crystal holds the fed crystals and PharmaPy's dilution term.
    """
    pseudo = tank.create_pseudo()
    pseudo.phase_states.compile(pseudo.Phases)
    collection = tank.solver_state_collection
    res = tank.result
    time = float(np.asarray(res.time)[-1])
    state = {key: np.asarray(getattr(res, collection.format_key(key)))[-1]
             for key in collection.states}
    completed = pseudo.complete_state(state, time)
    pseudo.update_phases_from_state(completed)
    rates, buffer = pseudo.material_balances(
        time, completed, limiter_dt=pseudo.positivity_horizon)

    slices = collection.material_slices
    liquid = next(s for key, s in slices.items() if key.name != "distrib")
    rows = {name: np.asarray(buffer.contributions[getattr(buffer, name)],
                             dtype=float)
            for name in ("INLET", "INTRAPHASE", "CROSSPHASE", "OUTLET")}
    rates = np.asarray(rates, dtype=float)
    volumes = slurry_volumes(
        tank, [np.asarray(getattr(res, f"distrib_solid{k}"))[-1]
               for k in range(len(SOLID_SPECIES))],
        float(np.ravel(res.vessel_vol)[-1]))

    crystal = {}
    for k, species in enumerate(SOLID_SPECIES):
        cells = slices[next(key for key in slices
                            if key.name == "distrib"
                            and key.phaseref == PhaseRef("solid", k))]
        weight = crystal_weight(tank, k) * float(volumes[k])

        def mass_rate(row):
            return float(weight @ row[cells])

        crystal[species] = {
            "growth": mass_rate(rows["CROSSPHASE"]),
            "inlet": mass_rate(rows["INLET"]),
            "outlet": -mass_rate(rows["OUTLET"]),
            "accumulation": mass_rate(rates),
        }

    return SimpleNamespace(
        time=time,
        feeds=np.array([np.array(t.species_flow, dtype=float)
                        for t in buffer.aux[buffer.INLET]]),
        feed_phases=[t.mapping.source_phaseref.phase_type
                     for t in buffer.aux[buffer.INLET]],
        inlet=rows["INLET"][liquid],
        reacted=rows["INTRAPHASE"][liquid],
        to_solid=-rows["CROSSPHASE"][liquid],
        outlet=-rows["OUTLET"][liquid],
        accumulation=rates[liquid],
        crystal=crystal,
    )


def steady_state_gap(balance: SimpleNamespace) -> float:
    """Largest relative accumulation: liquid species against the feed flow,
    crystal species against their rate of formation."""
    liquid = np.abs(balance.accumulation).max() / balance.inlet.sum()
    # J only dissolves what is fed, so its scale is the feed, not growth.
    crystals = [abs(t["accumulation"])
                / max(abs(t["growth"]), abs(t["inlet"]), 1e-30)
                for t in balance.crystal.values()
                if max(abs(v) for v in t.values()) > 1e-15]
    return float(max([liquid] + crystals))


def fraction_out_as_crystals(balance: SimpleNamespace, species: str) -> float:
    """Share of the ``species`` fed (dissolved and as crystals) that leaves
    as crystals [-], by mass: crystal outlet [kg/s] / total feed [kg/s]."""
    fed = balance.feeds[:, species_names().index(species)].sum()
    return balance.crystal[species]["outlet"] / fed if fed > 0 else 0.0


def reaction_summary(tank, balance: SimpleNamespace) -> SimpleNamespace:
    """G + B --> 2 H at the final time: ``conversion`` of the G fed [-]
    (G used up / G fed), ``heat_released`` [W] (moles reacted x -dH),
    ``jacket_duty`` [W] (heat the coolant removes, PharmaPy's q_ht) and the
    tank temperature ``temp_end`` / ``temp_max`` [K]."""
    names = species_names()
    g = names.index("G")
    fed = balance.feeds[:, g].sum()
    used = -balance.reacted[g]
    mw_g = tank.Phases.Liquids[0].mw[g] / 1e3  # kg/mol
    temp = np.ravel(tank.result.global_temp)
    return SimpleNamespace(
        conversion=used / fed if fed > 0 else 0.0,
        heat_released=used / mw_g * -HEAT_OF_REACTION[0],
        jacket_duty=float(np.ravel(tank.result.q_ht)[-1]),
        temp_end=float(temp[-1]), temp_max=float(temp.max()))


def balance_rows(balance: SimpleNamespace) -> list[list]:
    """[component, feed in, antisolvent in, reacted, to crystals, out,
    accumulated] [kg/s]. A dissolved row closes as feed + antisolvent +
    reacted - to crystals - out = accumulated."""
    names = species_names()
    # The feed's liquid comes first and the antisolvent last; the feed's
    # crystals sit between them.
    phases = balance.feed_phases
    r02r = balance.feeds[phases.index("liquid")]
    h = balance.feeds[len(phases) - 1 - phases[::-1].index("liquid")]
    rows = []
    for j, name in enumerate(names):
        values = [r02r[j], h[j], balance.reacted[j], balance.to_solid[j],
                  balance.outlet[j], balance.accumulation[j]]
        if max(abs(v) for v in values) > 1e-12:
            rows.append([f"{name} (dissolved)"] + values)
    for species, terms in balance.crystal.items():
        rows.append([f"{species} (crystals)", terms["inlet"], 0.0, 0.0,
                     terms["growth"], terms["outlet"],
                     terms["accumulation"]])
    liquid_out = balance.outlet.sum()
    crystals_out = sum(t["outlet"] for t in balance.crystal.values())
    crystals_in = sum(t["inlet"] for t in balance.crystal.values())
    rows.append(["Total", r02r.sum() + crystals_in, h.sum(),
                 balance.reacted.sum(), 0.0, liquid_out + crystals_out,
                 balance.accumulation.sum()
                 + sum(t["accumulation"] for t in balance.crystal.values())])
    return rows


# ---------------------------------------------------------------- plotting
def _style(axis):
    axis.grid(True, color=GRID_COLOR, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_profiles(feed, profiles):
    """Crystals held, saturation ratio and fraction crystallized vs time."""
    import matplotlib.pyplot as plt

    t = profiles.time / 60.0
    tau = residence_time(feed) / 60.0
    colors = dict(zip(CRYSTAL_SPECIES, SERIES_COLORS))
    fig, (ax_m, ax_s, ax_f) = plt.subplots(1, 3, figsize=(15, 4.5))

    for species in CRYSTAL_SPECIES:
        color = colors[species]
        ax_m.plot(t, profiles.crystal_mass[species] * 1e3, color=color, lw=2,
                  label=species)
        ax_s.plot(t, profiles.conc[species] / profiles.solubility[species],
                  color=color, lw=2, label=species)
        ax_f.plot(t, profiles.fraction_crystallized[species] * 100,
                  color=color, lw=2, label=species)

    ax_m.set_ylabel("Crystals in tank [g]")
    ax_m.set_title("Crystals held in D01R")
    ax_s.axhline(1.0, color=TEXT_MUTED, lw=1, ls="--")
    ax_s.annotate("saturated", (t[-1], 1.0), xytext=(0, 4),
                  textcoords="offset points", ha="right", va="bottom",
                  color=TEXT_MUTED, fontsize=9)
    ax_s.set_ylabel("$c_i / c_{sat,i}$ [-]")
    ax_s.set_title("Saturation ratio of the liquid")
    final = ", ".join(f"{s} {profiles.fraction_crystallized[s][-1]:.1%}"
                      for s in CRYSTAL_SPECIES)
    ax_f.set_ylabel("Crystal share of species mass in tank [%]")
    ax_f.set_title(f"Fraction crystallized, by mass (final {final})", fontsize=11)

    for axis in (ax_m, ax_s, ax_f):
        axis.set_xlabel("Time [min]")
        axis.legend(title="i", frameon=False)
        _style(axis)

    fig.suptitle(f"D01R - antisolvent crystallizer for D and E  "
                 f"(residence time {tau:.1f} min, run "
                 f"{t[-1] / tau:.0f} residence times)")
    fig.tight_layout()
    return fig


def plot_csd(tank):
    """Mass-weighted CSD of each crystallizing species at the end."""
    import matplotlib.pyplot as plt

    res = tank.result
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (species, color) in enumerate(zip(SOLID_SPECIES,
                                             SERIES_COLORS)):
        pbm = population_balance(tank, k)
        x, dx = np.asarray(pbm.x_grid), pbm.dx
        mass = np.asarray(getattr(res, f"distrib_solid{k}"))[-1] * x**3 * dx
        total = mass.sum()
        if total <= 0:  # J, unless J crystals were fed
            continue
        w = mass / total / dx
        mean = np.sum(w * x * dx)
        ax.plot(x, w * 100, color=color, lw=2,
                label=f"{species}  (mean {mean:.0f} um)")
    ax.set_xlabel("Crystal size [um]")
    ax.set_ylabel("Mass fraction [% per um]")
    ax.set_title("Crystal size distribution by mass, end of run")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig


def settings_rows(feed, tank, profiles, balance):
    names = species_names()
    liquid = feed.Streams[0]
    tau = residence_time(feed)
    gap = steady_state_gap(balance)
    def solutes(crystallizing):
        return ", ".join(
            f"{n} {w:.3g}" for n, w in zip(names, liquid.mass_frac)
            if n != SOLVENT_NAME and w > 1e-9
            and (n in CRYSTAL_SPECIES) == crystallizing)

    def kinetics(params):
        return ", ".join(f"{p:g}" for p in params)

    rxn = reaction_summary(tank, balance)
    rows = [
        ("Tank", "Charge", f"{INITIAL_MASS:g} kg of {SOLVENT_NAME}"),
        ("Tank", "Temperature",
         f"{rxn.temp_end:.2f} K at the end "
         f"(jacketed; coolant in at {COOLANT_TEMPERATURE:g} K)"),
        ("Reaction", "G + B --> 2 H",
         f"k {RATE_CONSTANTS[0]:g} L/(mol s) at {KINETICS_TEMP_REF:g} K, "
         f"Ea {ACTIVATION_ENERGIES[0] / 1e3:g} kJ/mol, "
         f"dH {HEAT_OF_REACTION[0] / 1e3:g} kJ/mol"),
        ("Reaction", "G converted",
         f"{rxn.conversion:.2%}; heat released "
         f"{rxn.heat_released / 1e3:.2f} kW, jacket duty "
         f"{rxn.jacket_duty / 1e3:.2f} kW"),
        ("Tank", "Residence time",
         f"{tau:.1f} s ({tau / 60:.2f} min) = charge / feed"),
        ("Feeds", "Slurry feed",
         f"{float(np.sum(liquid.mass_flow)) * 1e3:.4g} g/s at "
         f"{float(liquid.temp):.4g} K"),
        ("Feeds", "Feed products (w)", solutes(True)),
        ("Feeds", "Feed others (w)", solutes(False)),
        ("Feeds", f"Antisolvent {ANTISOLVENT_NAME}",
         f"{ANTISOLVENT_FLOW * 1e3:g} g/s at {ANTISOLVENT_TEMPERATURE:g} K"),
        ("Solubility", "Model",
         f"S0 exp(-{ANTISOLVENT_K_B:g} [{ANTISOLVENT_NAME}]) mol/L"),
        ("Solubility", "S0",
         ", ".join(f"{s} {SOLUBILITY_S0[s]:g}" for s in CRYSTAL_SPECIES)
         + " mol/L"),
    ]
    for species in CRYSTAL_SPECIES:
        rows.append((f"Kinetics {species}", "Nucl. / growth / dissol.",
                     f"({kinetics(NUCL_PRIM[species])}) / "
                     f"({kinetics(GROWTH[species])}) / "
                     f"({kinetics(DISSOLUTION[species])})"))
    rows += [
        ("Run", "Runtime", f"{profiles.time[-1]:.0f} s "
                           f"({NUM_RESIDENCE_TIMES:g} residence times)"),
        ("Run", "Steady state",
         f"accumulation {gap:.2%} of feed "
         f"({'reached' if gap < STEADY_STATE_TOL else 'NOT reached'})"),
        ("Run", "Fraction crystallized (mass, in tank)",
         ", ".join(f"{s} {profiles.fraction_crystallized[s][-1]:.1%}"
                   for s in CRYSTAL_SPECIES)),
    ]
    return rows


def _table_figure(columns, rows, title, col_widths=None, align="left",
                  width=9):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, 0.32 * len(rows) + 0.9))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, colWidths=col_widths,
                     cellLoc=align, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID_COLOR)
        if col == 0:
            cell.set_text_props(ha="left")
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0efec")
    ax.set_title(title, pad=12)
    fig.tight_layout()
    return fig


def plot_settings(feed, tank, profiles, balance):
    rows, previous = [], None
    for group, setting, value in settings_rows(feed, tank, profiles,
                                               balance):
        rows.append([group if group != previous else "", setting, value])
        previous = group
    return _table_figure(["Group", "Setting", "Value"], rows,
                         "D01R settings and initial conditions",
                         col_widths=[0.16, 0.24, 0.60], width=10)


def plot_mass_balance(balance):
    def cell(value):
        return "0" if abs(value) < 5e-10 else f"{value * 1e3:.5f}"

    rows = [[name] + [cell(v) for v in values]
            for name, *values in balance_rows(balance)]
    return _table_figure(
        ["Component", "Feed in [g/s]", f"{ANTISOLVENT_NAME} in [g/s]",
         "Reacted [g/s]", "To crystals [g/s]", "Out [g/s]",
         "Accumulated [g/s]"], rows,
        f"D01R mass balance at t = {balance.time:.0f} s\n'To crystals' leaves "
        "a dissolved row and enters a crystal row; crystal 'feed in' is "
        "the fed crystals plus PharmaPy's dilution term",
        align="right", width=11)


def save_figures(feed, tank, out_dir: Path = RESULTS_DIR,
                 balance: SimpleNamespace | None = None):
    profiles = history(tank)
    if balance is None:
        balance = final_balance(tank)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "D01R_profiles": plot_profiles(feed, profiles),
        "D01R_csd": plot_csd(tank),
        "D01R_settings": plot_settings(feed, tank, profiles, balance),
        "D01R_mass_balance": plot_mass_balance(balance),
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return figures


# ---------------------------------------------------------------- report
def print_report(feed, tank, balance: SimpleNamespace):
    profiles = history(tank)
    tau = residence_time(feed)
    print(f"D01R: {INITIAL_MASS:g} kg {SOLVENT_NAME} charge, "
          f"tau = {tau:.1f} s, run {profiles.time[-1]:.0f} s\n")

    print(f"  {'species':<8}{'liquid':>10}{'c_sat':>10}{'crystals':>11}"
          f"{'as crystals':>14}")
    print(f"  {'':<8}{'[mol/L]':>10}{'[mol/L]':>10}{'held [g]':>11}"
          f"{'[% fed mass]':>14}")
    names = species_names()
    for species in CRYSTAL_SPECIES:
        j = names.index(species)
        print(f"  {species:<8}{profiles.conc[species][-1]:>10.5f}"
              f"{profiles.solubility[species][-1]:>10.5f}"
              f"{profiles.crystal_mass[species][-1] * 1e3:>11.3f}"
              f"{fraction_out_as_crystals(balance, species):>14.2%}")

    rxn = reaction_summary(tank, balance)
    print(f"\n  G + B --> 2 H: {rxn.conversion:.2%} of the G fed converted, "
          f"{rxn.heat_released / 1e3:.2f} kW released; tank "
          f"{rxn.temp_end:.2f} K (max {rxn.temp_max:.2f} K), jacket duty "
          f"{rxn.jacket_duty / 1e3:.2f} kW")

    print(f"\n  {'component':<16}{'feed in':>11}{'anti. in':>11}"
          f"{'reacted':>11}{'to cryst.':>11}{'out':>11}{'accum.':>11}"
          "   [g/s]")
    for name, *values in balance_rows(balance):
        print(f"  {name:<16}" + "".join(f"{v * 1e3:>11.5f}" for v in values))

    for species in CRYSTAL_SPECIES:
        j = names.index(species)
        past_grid = balance.to_solid[j] - balance.crystal[species]["growth"]
        if past_grid > 0.01 * max(balance.to_solid[j], 1e-30):
            print(f"\n  WARNING: {past_grid / balance.to_solid[j]:.1%} of the "
                  f"{species} crystal mass grows past the last size cell; "
                  "extend CRYSTAL_SIZE_GRID.")
    gap = steady_state_gap(balance)
    if gap >= STEADY_STATE_TOL:
        print(f"\n  WARNING: accumulation is {gap:.2%} of the feed (or of "
              "a crystal's formation rate); increase NUM_RESIDENCE_TIMES.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    d01r_feed, d01r = run_unit()
    d01r_balance = final_balance(d01r)
    print_report(d01r_feed, d01r, d01r_balance)
    save_figures(d01r_feed, d01r, balance=d01r_balance)
    print(f"\nFigures saved to {RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
