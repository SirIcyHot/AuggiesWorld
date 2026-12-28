"""D03R: continuous dissolver on a washed cake of D and E crystals, with L.

The unit::

    washed cake (D, E crystals + mostly-B liquor) --+
                                                    +--> D03R --> solution
    FEED_L (pure L) --------------------------------+     (+ a few crystals)

``D03R`` is a ``PharmaPy.Crystallizers_Refactored.ContinuousCrystallizer``
charged with L and fed two streams: the cake and pure L. L is a new
compound with DUMMY properties in ``compound_databaseActual.json``; replace
them when real data exist.

A filter cake carries its D and E crystals as one mixed population
(``continuous_filter``). Here each species gets its own solid phase,
population balance and kinetics, as in D01R, so each dissolves against its
own solubility. ``split_cake`` splits the mixed population by crystal
volume: every species keeps the cake's size distribution shape, and its own
crystal mass flow exactly. The cake enters as one stream (liquid, then the
D and E solids, in that order); PharmaPy maps a feed's k-th solid onto the
vessel's k-th solid.

Standalone D03R is fed ``DESIGN_FEED``: a fixed washed cake (temperature,
liquid mass flow of each species, and each species' crystals as a mass flow
with its real size distribution (``design_feed_csd.json``)). ``run_unit(cake, cake_flow)`` runs it
on any other cake.

Solubility of each species i in L, as an Apelblat fit (T in K)::

    ln S_i = A_i + B_i / T + C_i ln T        S_i [kg i / kg L]

PharmaPy evaluates it (CrystKinetics, solubility_type="apelblat") and
compares it with the liquid on the same basis, kg of i per kg of L
(solubility_basis="mass_per_mass_solvent"). Only L counts as solvent:
the H that arrives with the cake liquid is not in the denominator.
L_FLOW is set so the liquid stays below saturation and D and E dissolve
almost completely; lower it and the liquid saturates instead.

Crystallization rates (PharmaPy's CrystKinetics), relative supersaturation
sigma_i = (c_i - c_sat,i) / c_sat,i::

    nucleation   B = k_b * exp(-E_b / (R T)) * sigma**b      [#/(s m**3)]
    growth       G = k_g * exp(-E_g / (R T)) * sigma**g      [um/s]
    dissolution  D = k_d * exp(-E_d / (R T)) * sigma*|sigma|**(d-1) [um/s]

Growth and nucleation act when sigma > 0, dissolution when sigma < 0.

The residence time comes from the solvent charge::

    tau = INITIAL_MASS / (cake mass flow + L_FLOW)

and the run lasts ``NUM_RESIDENCE_TIMES`` of them, enough to reach steady
state.

Run it with::

    python D03R.py                # solve, save figures, show them
    python D03R.py --no-show      # solve and save figures only

Figures are written to ``results/`` next to this file:

    D03R_profiles.png      crystals held, saturation, fraction dissolved
    D03R_csd.png           D and E size distributions, fed vs leaving
    D03R_settings.png      the settings and initial conditions used
    D03R_mass_balance.png  inlet vs outlet species balance at the final time
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.Crystallizers_Refactored import ContinuousCrystallizer
from PharmaPy.DataClasses import PhaseConnection, PhaseRef
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import (
    OneDFVMMechanism,
    PopulationBalanceMechanism,
    ReversibleTransferMechanism,
)
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.Streams_Refactored import LiquidStream

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/D03R
RESULTS_DIR = HERE / "results"

# R02R is read for its database helpers only; it is not run.
sys.path[:0] = [str(HERE.parent / "R02R"), str(HERE.parents[2] / "CustomUnitOps")]

import R02R  # noqa: E402
from continuous_filter import SlurryFlow  # noqa: E402
import design_feed  # noqa: E402

DB_PATH = R02R.DEFAULT_DATABASE_PATH

# ---------------------------------------------------------------- settings
# Every solid the cake brings, J included. Only DISSOLVING_SPECIES take
# part: J is carried as a solid with zero nucleation, growth and
# dissolution, so D01R's J crystals leave in the product as solid. Leaving
# J out made the flowsheet hand D03R's inlet J as dissolved liquid.
CRYSTAL_SPECIES = ("D", "E", "J")
DISSOLVING_SPECIES = ("D", "E")
SOLVENT_NAME = "L"  # the tank charge (the cake liquid's solvent is B)

# Fresh solvent feed, pure L. Solubility sets the minimum: at the 20 C tank
# the cake's D (~0.93 g/s) needs ~7.1 g/s of L to dissolve fully (E needs
# ~3.9). 8 g/s leaves the liquid at ~86 % of D's saturation, so D still
# dissolves. At the old 2 g/s the liquid saturated and only ~28 % of D
# (51 % of E) dissolved.
# R-side scale (CR02R.R_SIDE_SCALE, 0.191): the L feed, the charge and the
# diameter follow the R side down. The cake's D and E are ~5x less than
# when 8 g/s was set (0.93 g/s of D then, ~0.15 g/s now), so 1.53 g/s of L
# still keeps the liquid under saturation.
R_SIDE_SCALE = 0.191
L_FLOW = 8.0e-3 * R_SIDE_SCALE  # kg/s (was 8 g/s)
L_TEMPERATURE = 25 + 273.15  # K

# Tank charge: pure L. Its mass sets the residence time: 31 kg gives
# ~50 min at the ~10.4 g/s total feed. A shorter stay is kinetics-limited:
# 7.5 kg (12 min) dissolved only ~91 % of D at 8 g/s.
INITIAL_MASS = 31.0 * R_SIDE_SCALE  # kg (was 31 kg)
INITIAL_COMPOSITION = {}  # solute mass fractions; solvent is the remainder
# None: held at the cake temperature (isothermal tank).
DISSOLVER_TEMPERATURE = None  # K
DISSOLVER_DIAMETER = 0.15 * R_SIDE_SCALE ** (1.0 / 3.0)  # m (was 0.15)

# Apelblat coefficients (A, B, C) of each species in L:
# ln S = A + B/T + C ln T, S in kg solute / kg L, T in K. At 25 C they give
# D 0.147 and E 0.211 kg/kg L. (Replaced the earlier S0 exp(K_L [L]) mol/L
# model, S0 = 0.0886 mol/L and K_L = 0.166 L/mol.)
SOLUBILITY_APELBLAT = {
    "D": (-40.8721, -0.00214, 6.836632),
    "E": (-21.0593, -0.01149, 3.422698),
    # J does not dissolve here (its kinetics are all zero), so this entry
    # only gives CrystKinetics a saturation to measure against; no rate
    # reads it. D's coefficients stand in for it.
    "J": (-40.8721, -0.00214, 6.836632),
}
SOLUBILITY_BASIS = "mass_per_mass_solvent"

# Kinetics per species, (k, E_a [J/mol], order), D01R's nucleation and
# growth. Units: nucleation #/(s m**3 slurry), growth and dissolution um/s.
NUCL_PRIM = {name: (1.0e10, 0.0, 2.0) if name in DISSOLVING_SPECIES
             else (0.0, 0.0, 2.0) for name in CRYSTAL_SPECIES}
NUCL_SEC = {name: (0.0, 0.0, 0.0, 0.0) for name in CRYSTAL_SPECIES}
GROWTH = {name: (10.0, 0.0, 1.0) if name in DISSOLVING_SPECIES
          else (0.0, 0.0, 1.0) for name in CRYSTAL_SPECIES}
# k_d is the shrink rate [um/s] at sigma = -1 (crystals in solute-free
# liquid). 10 um/s: a 1 mm crystal dissolves in ~100 s at sigma = -1, well
# inside the ~50 min residence time. At 50 um/s (D01R's) the leading edge of
# the crystal distribution crossed a cell every ~0.2-0.4 s, which held a
# coupled solver to sub-second steps for hours.
# The dissolution eigenvalues are now near k_d / dx ~1 /s on the 10 um grid.
DISSOLUTION = {name: (10.0, 0.0, 1.0) if name in DISSOLVING_SPECIES
               else (0.0, 0.0, 1.0) for name in CRYSTAL_SPECIES}

# um. The cake's crystals are put on this grid. 10 um, not 20: the crystals
# dissolve to nothing, and on 20 um cells the crystal loss and liquid gain
# differ by 0.27 % (under 0.1 % at 10 um, 0.015 % at 5 um).
CRYSTAL_SIZE_GRID = np.arange(1.0, 2002.0, 10.0)
CRYSTAL_KV = 1.0

NUM_RESIDENCE_TIMES = 10.0
# Accumulation / feed mass flow per liquid species, and accumulation /
# crystal feed per crystal species.
STEADY_STATE_TOL = 1.0e-2

# The washed cake fed standalone [kg/s]; crystals as (mass flow [kg/s],
# mean [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json.
DESIGN_FEED = {  # F02R cake, full/Coupled flowsheet, 16 h, no recycle (2026-12-02); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 293.15,  # K
    "liquid": {"B": 0.00012789, "G": 6.5119e-06, "H": 5.1363e-06,
               "A": 2.9063e-06, "I": 9.9853e-07, "J": 2.3918e-08,
               "F": 8.5305e-10, "D": 4.1425e-10, "E": 2.9282e-10},
    "crystals": {"D": (0.00011644, 385, 191), "E": (0.00021832, 431, 214)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")

DESIGN_FEED_SOLVENT = "B"  # the cake liquor's solvent

# Categorical slots 1-3 (blue, orange, aqua), one per species.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"


# ---------------------------------------------------------------- builders
def species_names() -> tuple[str, ...]:
    return R02R.database_species(DB_PATH)


def split_cake(cake_flow: SlurryFlow) -> dict[str, np.ndarray]:
    """Crystal number flow [#/(um s)] of each species in the mixed cake.

    Each species takes its share of the crystal volume, w_i rho_mix /
    rho_i, at every size: the shares sum to one, so the crystal count is
    kept, and species i carries w_i of the crystal mass.
    """
    names = list(cake_flow.name_species)
    densities = design_feed.solid_densities(DB_PATH, CRYSTAL_SPECIES)
    return {name: (np.asarray(cake_flow.crystal_flow)
                   * cake_flow.solid_mass_frac[names.index(name)]
                   * cake_flow.solid_density / densities[name])
            for name in CRYSTAL_SPECIES}


def crystal_mass_flow(number_flow, density: float) -> float:
    """Crystal mass flow [kg/s] of a number flow [#/(um s)]."""
    grid = np.asarray(CRYSTAL_SIZE_GRID, dtype=float)
    dx = OneDFVMMechanism._cell_widths(grid)
    return float(density * CRYSTAL_KV * 1e-18
                 * np.sum(np.asarray(number_flow) * grid**3 * dx))


def cake_stream(cake_flow: SlurryFlow) -> MixedStream:
    """The cake as one stream: its liquid, then a D and an E solid.

    Follows the convention ``continuous_filter.stream_from_flow`` uses for
    one solid: each solid's crystal density is per m**3 of the whole
    stream, so the vessel, which multiplies it by the stream's total
    volumetric flow, reads back exactly that species' crystal flow.
    """
    names = list(cake_flow.name_species)
    densities = design_feed.solid_densities(DB_PATH, CRYSTAL_SPECIES)
    numbers = split_cake(cake_flow)

    liquid = LiquidStream(
        str(DB_PATH), mass_flow=cake_flow.liquid_mass_flow,
        mass_frac=cake_flow.liquid_mass_j / cake_flow.liquid_mass_flow,
        temp=cake_flow.temp, name_solv=cake_flow.name_solv, verbose=False)
    slurry_vol_flow = float(liquid.vol_flow) + sum(
        crystal_mass_flow(numbers[n], densities[n]) / densities[n]
        for n in CRYSTAL_SPECIES)

    solids = []
    for name in CRYSTAL_SPECIES:
        mass_frac = np.zeros(len(names))
        mass_frac[names.index(name)] = 1.0
        solid = SolidPhase(str(DB_PATH), mass=0, mass_frac=mass_frac,
                           temp=cake_flow.temp, verbose=False)
        mechanism = OneDFVMMechanism(
            solid, target_components=name, solvent_name=cake_flow.name_solv,
            x_grid=CRYSTAL_SIZE_GRID,
            distrib_init=numbers[name] / slurry_vol_flow,
            density=densities[name], kv=CRYSTAL_KV)
        # A stream's "volume" is its slurry flow, so the solid's mass reads
        # as its crystal mass flow.
        mechanism.slurry_volume = slurry_vol_flow
        solid.mechanisms = mechanism
        solids.append(solid.to_stream())

    return MixedStream([liquid] + solids)


def design_cake():
    """``DESIGN_FEED`` as (cake MixedStream, cake SlurryFlow), its D and E
    crystals one mixed population on ``CRYSTAL_SIZE_GRID``."""
    cake_flow = design_feed.slurry_flow(
        DESIGN_FEED, DB_PATH, species_names(), DESIGN_FEED_SOLVENT,
        CRYSTAL_SIZE_GRID, CRYSTAL_KV, CRYSTAL_SPECIES)
    return cake_stream(cake_flow), cake_flow


def l_stream(names) -> LiquidStream:
    """Fresh L feed."""
    return LiquidStream(
        str(DB_PATH), mass_flow=L_FLOW, temp=L_TEMPERATURE,
        mass_frac=R02R.named_mass_fraction({}, names, SOLVENT_NAME),
        name_solv=SOLVENT_NAME, verbose=False)


def solubility(species: str, temp):
    """Apelblat solubility of ``species`` [kg/kg L] at ``temp`` [K]; the
    same expression PharmaPy's CrystKinetics evaluates."""
    a, b, c = SOLUBILITY_APELBLAT[species]
    temp = np.asarray(temp, dtype=float)
    return np.exp(a + b / temp + c * np.log(temp))


def mass_per_mass_solvent(names, mole_conc) -> np.ndarray:
    """Liquid composition [mol/L, species last] -> kg of each species per
    kg of L, the basis the solubility is stated in."""
    with open(DB_PATH) as handle:
        db = json.load(handle)
    mw = np.array([db[n]["mw"] for n in names], dtype=float)
    mass_conc = np.asarray(mole_conc, dtype=float) * mw
    return mass_conc / mass_conc[..., [names.index(SOLVENT_NAME)]]


def dissolver_temperature(cake: MixedStream) -> float:
    if DISSOLVER_TEMPERATURE is None:
        return float(cake.Phases[0].temp)
    return DISSOLVER_TEMPERATURE


def feed_mass_flow(cake: MixedStream) -> float:
    """Total mass flow into the tank: cake (liquid + crystals) plus L."""
    return sum(float(np.sum(s.mass_flow)) for s in cake.Streams) + L_FLOW


def residence_time(cake: MixedStream) -> float:
    """Nominal residence time [s] from the solvent charge."""
    return INITIAL_MASS / feed_mass_flow(cake)


def build_dissolver(cake: MixedStream) -> ContinuousCrystallizer:
    """D03R: a ContinuousCrystallizer charged with L, one solid per species.

    The CrystKinetics convenience setter only links liquid 0 to solid 0, so
    each species' liquid <-> solid connection is built by hand, a forward
    (nucleation and growth) and a reverse (dissolution) transfer, both
    driven by that species' population balance, as in D01R.
    """
    names = species_names()
    temp = dissolver_temperature(cake)
    liquid_ref = PhaseRef("liquid", 0)

    tank = ContinuousCrystallizer(integrator=ScipyBackend(), h_conv=0,
                                  diam=DISSOLVER_DIAMETER, isothermal=True)

    liquid = LiquidPhase(
        str(DB_PATH), temp=temp, mass=INITIAL_MASS,
        mass_frac=R02R.named_mass_fraction(INITIAL_COMPOSITION, names,
                                           SOLVENT_NAME),
        name_solv=SOLVENT_NAME)

    solids = []
    for species in CRYSTAL_SPECIES:
        mass_frac = np.zeros(len(names))
        mass_frac[names.index(species)] = 1.0
        solid = SolidPhase(str(DB_PATH), temp=temp, mass=0.0,
                           mass_frac=mass_frac, name_solv=SOLVENT_NAME)
        solid.mechanisms = OneDFVMMechanism(
            solid, target_components=species, solvent_name=SOLVENT_NAME,
            x_grid=CRYSTAL_SIZE_GRID,
            distrib_init=np.zeros(len(CRYSTAL_SIZE_GRID)), kv=CRYSTAL_KV)
        solids.append(solid)
    tank.Phases = [liquid] + solids

    connections = []
    for k, species in enumerate(CRYSTAL_SPECIES):
        solid_ref = PhaseRef("solid", k)
        kinetics = CrystKinetics(
            coeff_solub=SOLUBILITY_APELBLAT[species],
            solubility_type="apelblat",
            nucl_prim=NUCL_PRIM[species], nucl_sec=NUCL_SEC[species],
            growth=GROWTH[species], dissolution=DISSOLUTION[species],
            solubility_basis=SOLUBILITY_BASIS)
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
    tank.nomenclature(overwrite=True)
    tank.Inlet = [cake, l_stream(names)]
    return tank


def run_unit(cake: MixedStream | None = None,
             cake_flow: SlurryFlow | None = None,
             runtime: float | None = None):
    """Solve D03R on ``cake`` (default: ``DESIGN_FEED``). ``cake_flow`` is
    the same cake as a SlurryFlow. Returns (cake, cake flow, dissolver)."""
    if cake is None:
        cake, cake_flow = design_cake()
    tank = build_dissolver(cake)

    if runtime is None:
        runtime = NUM_RESIDENCE_TIMES * residence_time(cake)

    tank.solve_unit(runtime=runtime, verbose=False)
    return cake, cake_flow, tank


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
    phis = [np.asarray(d) @ crystal_weight(tank, k)
            / population_balance(tank, k).density
            for k, d in enumerate(distribs)]
    v_liquid = np.asarray(vessel_vol) / (1.0 + sum(p / (1.0 - p)
                                                   for p in phis))
    return [v_liquid / (1.0 - p) for p in phis]


def crystals_fed(cake_flow: SlurryFlow) -> dict[str, float]:
    """Crystal mass flow of each species in the cake [kg/s]."""
    names = list(cake_flow.name_species)
    return {name: cake_flow.solid_mass_flow
            * cake_flow.solid_mass_frac[names.index(name)]
            for name in CRYSTAL_SPECIES}


def history(tank, cake_flow) -> SimpleNamespace:
    """Time profiles read from the solved tank.

    ``time`` [s]; per species (dicts keyed by name): ``crystal_mass`` held
    [kg], ``crystal_out`` [kg/s], liquid ``conc`` and ``solubility``
    [kg/kg L], and ``fraction_dissolved`` [-], 1 - crystals out / crystals
    fed (meaningful at steady state; during start-up it includes the
    crystals the tank is still accumulating).
    """
    res = tank.result
    names = species_names()
    time = np.asarray(res.time)
    vessel_vol = np.ravel(res.vessel_vol)
    vol_flow = np.ravel(tank.outputs["vol_flow"])
    conc = mass_per_mass_solvent(
        names, np.asarray(res.mole_conc_liquid0, dtype=float))
    temp = float(tank.Phases.Liquids[0].temp)
    fed = crystals_fed(cake_flow)

    distribs = [np.asarray(getattr(res, f"distrib_solid{k}"), dtype=float)
                for k in range(len(CRYSTAL_SPECIES))]
    volumes = slurry_volumes(tank, distribs, vessel_vol)

    out = SimpleNamespace(time=time, crystal_mass={}, crystal_out={},
                          conc={}, solubility={}, fraction_dissolved={})
    for k, species in enumerate(CRYSTAL_SPECIES):
        crystal_kg_m3 = distribs[k] @ crystal_weight(tank, k)
        out.crystal_mass[species] = crystal_kg_m3 * volumes[k]
        out.crystal_out[species] = crystal_kg_m3 * vol_flow
        out.conc[species] = conc[:, names.index(species)]
        out.solubility[species] = np.full_like(time, solubility(species,
                                                                temp))
        out.fraction_dissolved[species] = (1.0 - out.crystal_out[species]
                                           / fed[species])
    return out


def final_balance(tank) -> SimpleNamespace:
    """PharmaPy's own balance terms at the final time [kg/s].

    The final solver state is set on an independent copy of the vessel and
    its ``material_balances`` called, as the integrator does; each term is
    read from the contribution buffer rather than re-derived.

    ``feeds`` (feed phase, species) inlet flows and ``feed_phases`` their
    phase types, in the order cake liquid, cake D and E solids, L; liquid
    ``inlet``, ``to_liquid`` (dissolved), ``outlet``, ``accumulation``
    (species); and per species ``crystal`` {name: {inlet, dissolved,
    outlet, accumulation}}, each weighted by that solid's own slurry
    volume (``slurry_volumes``). Crystal ``inlet`` is PharmaPy's feed term
    on the population balance, which includes its dilution term.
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
            for name in ("INLET", "CROSSPHASE", "OUTLET")}
    rates = np.asarray(rates, dtype=float)
    volumes = slurry_volumes(
        tank, [np.asarray(getattr(res, f"distrib_solid{k}"))[-1]
               for k in range(len(CRYSTAL_SPECIES))],
        float(np.ravel(res.vessel_vol)[-1]))

    crystal = {}
    for k, species in enumerate(CRYSTAL_SPECIES):
        cells = slices[next(key for key in slices
                            if key.name == "distrib"
                            and key.phaseref == PhaseRef("solid", k))]
        weight = crystal_weight(tank, k) * float(volumes[k])

        def mass_rate(row):
            return float(weight @ row[cells])

        crystal[species] = {
            "inlet": mass_rate(rows["INLET"]),
            "dissolved": -mass_rate(rows["CROSSPHASE"]),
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
        to_liquid=rows["CROSSPHASE"][liquid],
        outlet=-rows["OUTLET"][liquid],
        accumulation=rates[liquid],
        crystal=crystal,
    )


def steady_state_gap(balance: SimpleNamespace) -> float:
    """Largest relative accumulation: liquid species against the liquid
    feed, each crystal species against its crystal feed."""
    liquid = np.abs(balance.accumulation).max() / balance.inlet.sum()
    crystals = [abs(t["accumulation"]) / max(abs(t["inlet"]), 1e-30)
                for t in balance.crystal.values()]
    return float(max([liquid] + crystals))


def fraction_dissolved(balance: SimpleNamespace,
                       cake_flow: SlurryFlow) -> dict[str, float]:
    """Share of each species' fed crystal mass that dissolves, final time:
    what the liquid gains over the crystals the cake carries."""
    names = species_names()
    fed = crystals_fed(cake_flow)
    return {name: balance.to_liquid[names.index(name)] / fed[name]
            for name in CRYSTAL_SPECIES}


def liquid_feeds(balance: SimpleNamespace):
    """(cake liquid, L) species flows [kg/s] from the inlet transfers."""
    liquids = [f for f, phase in zip(balance.feeds, balance.feed_phases)
               if phase == "liquid"]
    return liquids[0], liquids[-1]


def balance_rows(balance: SimpleNamespace) -> list[list]:
    """[component, cake in, L in, dissolved, out, accumulated] [kg/s]."""
    names = species_names()
    cake, fresh = liquid_feeds(balance)
    rows = []
    for j, name in enumerate(names):
        values = [cake[j], fresh[j], balance.to_liquid[j],
                  balance.outlet[j], balance.accumulation[j]]
        if max(abs(v) for v in values) > 1e-12:
            rows.append([f"{name} (dissolved)"] + values)
    for species, t in balance.crystal.items():
        rows.append([f"{species} (crystals)", t["inlet"], 0.0,
                     -t["dissolved"], t["outlet"], t["accumulation"]])
    crystals = balance.crystal.values()
    rows.append(["Total", cake.sum() + sum(t["inlet"] for t in crystals),
                 fresh.sum(),
                 balance.to_liquid.sum() - sum(t["dissolved"]
                                               for t in crystals),
                 balance.outlet.sum() + sum(t["outlet"] for t in crystals),
                 balance.accumulation.sum()
                 + sum(t["accumulation"] for t in crystals)])
    return rows


# ---------------------------------------------------------------- plotting
def _style(axis):
    axis.grid(True, color=GRID_COLOR, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_profiles(cake, profiles):
    """Crystals held, saturation ratio and fraction dissolved vs time."""
    import matplotlib.pyplot as plt

    t = profiles.time / 60.0
    tau = residence_time(cake) / 60.0
    colors = dict(zip(CRYSTAL_SPECIES, SERIES_COLORS))
    fig, (ax_m, ax_s, ax_f) = plt.subplots(1, 3, figsize=(15, 4.5))

    for species in CRYSTAL_SPECIES:
        color = colors[species]
        ax_m.plot(t, profiles.crystal_mass[species] * 1e3, color=color, lw=2,
                  label=species)
        ax_s.plot(t, profiles.conc[species] / profiles.solubility[species],
                  color=color, lw=2, label=species)
        ax_f.plot(t, profiles.fraction_dissolved[species] * 100,
                  color=color, lw=2, label=species)

    ax_m.set_ylabel("Crystals in tank [g]")
    ax_m.set_title("Crystals held in D03R")
    ax_s.axhline(1.0, color=TEXT_MUTED, lw=1, ls="--")
    ax_s.annotate("saturated", (t[-1], 1.0), xytext=(0, -4),
                  textcoords="offset points", ha="right", va="top",
                  color=TEXT_MUTED, fontsize=9)
    ax_s.set_ylabel("$c_i / c_{sat,i}$ [-]")
    ax_s.set_title("Saturation ratio of the liquid")
    final = ", ".join(f"{s} {profiles.fraction_dissolved[s][-1]:.1%}"
                      for s in CRYSTAL_SPECIES)
    ax_f.set_ylim(0, 105)
    ax_f.set_ylabel("Fed crystals dissolved [%]")
    ax_f.set_title(f"Fraction dissolved (final {final})", fontsize=11)

    for axis in (ax_m, ax_s, ax_f):
        axis.set_xlabel("Time [min]")
        axis.legend(title="i", frameon=False)
        _style(axis)

    fig.suptitle(f"D03R - L dissolver on a washed D/E cake  (residence time "
                 f"{tau:.1f} min, run {t[-1] / tau:.0f} residence times)")
    fig.tight_layout()
    return fig


def plot_csd(tank, cake_flow):
    """Each species' crystal mass flow by size, fed vs leaving.

    Absolute flows on a log axis, so the few crystals left are visible
    next to the cake they came from.
    """
    import matplotlib.pyplot as plt

    numbers = split_cake(cake_flow)
    vol_flow = float(np.ravel(tank.outputs["vol_flow"])[-1])
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (species, color) in enumerate(zip(CRYSTAL_SPECIES,
                                             SERIES_COLORS)):
        pbm = population_balance(tank, k)
        x = np.asarray(pbm.x_grid)
        per_um = pbm.density * pbm.kv * x**3 * 1e-18 * 1e3  # g/(s um)
        leaving = np.asarray(getattr(tank.result,
                                     f"distrib_solid{k}"))[-1] * vol_flow
        ax.plot(x, numbers[species] * per_um, color=color, lw=2,
                label=f"{species} fed")
        ax.plot(x, leaving * per_um, color=color, lw=2, ls="--",
                label=f"{species} leaving")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-9)
    ax.set_xlabel("Crystal size [um]")
    ax.set_ylabel("Crystal mass flow [g/(s um)]")
    ax.set_title("Crystal size distribution by mass flow, end of run")
    ax.legend(frameon=False, ncol=3)
    _style(ax)
    fig.tight_layout()
    return fig


def settings_rows(cake, cake_flow, profiles, balance):
    names = species_names()
    tau = residence_time(cake)
    gap = steady_state_gap(balance)
    fed = crystals_fed(cake_flow)
    liquid = ", ".join(
        f"{n} {w:.3g}" for n, w in zip(names, cake.Phases[0].mass_frac)
        if w > 1e-9)

    def kinetics(params):
        return ", ".join(f"{p:g}" for p in params)

    rows = [
        ("Tank", "Charge", f"{INITIAL_MASS:g} kg of {SOLVENT_NAME}"),
        ("Tank", "Temperature",
         f"{dissolver_temperature(cake):.2f} K (isothermal, cake T)"),
        ("Tank", "Residence time",
         f"{tau:.1f} s ({tau / 60:.2f} min) = charge / feed"),
        ("Feeds", "Cake crystals",
         ", ".join(f"{n} {fed[n] * 1e3:.4g}" for n in CRYSTAL_SPECIES)
         + " g/s"),
        ("Feeds", "Cake liquid",
         f"{cake_flow.liquid_mass_flow * 1e3:.4g} g/s at "
         f"{cake_flow.temp:.4g} K (w: {liquid})"),
        ("Feeds", f"Fresh {SOLVENT_NAME}",
         f"{L_FLOW * 1e3:g} g/s at {L_TEMPERATURE:g} K"),
        ("Solubility", "Model",
         f"ln S = A + B/T + C ln T, S in kg/kg {SOLVENT_NAME}, T in K"),
    ]
    temp = dissolver_temperature(cake)
    for species in CRYSTAL_SPECIES:
        a, b, c = SOLUBILITY_APELBLAT[species]
        rows.append(("Solubility", f"{species} (A, B, C)",
                     f"({a:g}, {b:g}, {c:g}); S = "
                     f"{float(solubility(species, temp)):.4g} kg/kg "
                     f"{SOLVENT_NAME} at {temp:.2f} K"))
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
        ("Run", "Crystals dissolved",
         ", ".join(f"{s} {v:.2%}"
                   for s, v in fraction_dissolved(balance,
                                                  cake_flow).items())),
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


def plot_settings(cake, cake_flow, profiles, balance):
    rows, previous = [], None
    for group, setting, value in settings_rows(cake, cake_flow, profiles,
                                               balance):
        rows.append([group if group != previous else "", setting, value])
        previous = group
    return _table_figure(["Group", "Setting", "Value"], rows,
                         "D03R settings and initial conditions",
                         col_widths=[0.16, 0.22, 0.62], width=11)


def plot_mass_balance(balance):
    def cell(value):
        return "0" if abs(value) < 5e-10 else f"{value * 1e3:.5f}"

    rows = [[name] + [cell(v) for v in values]
            for name, *values in balance_rows(balance)]
    return _table_figure(
        ["Component", "Cake in [g/s]", f"{SOLVENT_NAME} in [g/s]",
         "Dissolved [g/s]", "Out [g/s]", "Accumulated [g/s]"], rows,
        f"D03R mass balance at t = {balance.time:.0f} s\n'Dissolved' leaves "
        "a crystal row and enters its dissolved row; crystal 'Cake in' is "
        "PharmaPy's feed term",
        align="right", width=11)


def save_figures(cake, cake_flow, tank, out_dir: Path = RESULTS_DIR,
                 balance: SimpleNamespace | None = None):
    profiles = history(tank, cake_flow)
    if balance is None:
        balance = final_balance(tank)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "D03R_profiles": plot_profiles(cake, profiles),
        "D03R_csd": plot_csd(tank, cake_flow),
        "D03R_settings": plot_settings(cake, cake_flow, profiles, balance),
        "D03R_mass_balance": plot_mass_balance(balance),
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return figures


# ---------------------------------------------------------------- report
def print_report(cake, cake_flow, tank, balance: SimpleNamespace):
    profiles = history(tank, cake_flow)
    tau = residence_time(cake)
    fed = crystals_fed(cake_flow)
    dissolved = fraction_dissolved(balance, cake_flow)
    print(f"D03R: {INITIAL_MASS:g} kg {SOLVENT_NAME} charge, "
          f"tau = {tau:.1f} s, run {profiles.time[-1]:.0f} s\n")

    print(f"  {'species':<8}{'liquid':>10}{'c_sat':>10}{'fed':>10}"
          f"{'held':>10}{'dissolved':>11}")
    print(f"  {'':<8}{'[kg/kgL]':>10}{'[kg/kgL]':>10}{'[g/s]':>10}"
          f"{'[g]':>10}{'[% fed]':>11}")
    for species in CRYSTAL_SPECIES:
        print(f"  {species:<8}{profiles.conc[species][-1]:>10.5f}"
              f"{profiles.solubility[species][-1]:>10.5f}"
              f"{fed[species] * 1e3:>10.5f}"
              f"{profiles.crystal_mass[species][-1] * 1e3:>10.3f}"
              f"{dissolved[species]:>11.2%}")

    print(f"\n  {'component':<16}{'cake in':>11}{'L in':>11}"
          f"{'dissolved':>11}{'out':>11}{'accum.':>11}   [g/s]")
    for name, *values in balance_rows(balance):
        print(f"  {name:<16}" + "".join(f"{v * 1e3:>11.5f}" for v in values))

    gap = steady_state_gap(balance)
    if gap >= STEADY_STATE_TOL:
        print(f"\n  WARNING: accumulation is {gap:.2%} of the feed (or of "
              "a crystal feed); increase NUM_RESIDENCE_TIMES.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    d03r_cake, d03r_cake_flow, d03r = run_unit()
    d03r_balance = final_balance(d03r)
    print_report(d03r_cake, d03r_cake_flow, d03r, d03r_balance)
    save_figures(d03r_cake, d03r_cake_flow, d03r, balance=d03r_balance)
    print(f"\nFigures saved to {RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
