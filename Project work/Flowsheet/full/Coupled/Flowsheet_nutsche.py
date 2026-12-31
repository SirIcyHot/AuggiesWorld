"""The full flowsheet with Nutsche filters in place of the ContinuousFilters.

A variant of ``full/Coupled/Flowsheet.py``: same chemistry, same vessels,
same grids, but the four zero-state filter splits and the two reslurry
wash vessels are replaced by two pairs of Nutsche chambers that filter,
wash and deliquor the cake in place.

What changes::

    before   CR02H --[F01H]--> D02H --[F02H]--> D01H
             D01R  --[F01R]--> D02R --[F02R]--> D03R

    after    CR02H --> N01HA |--> D01H          (D02H gone)
                   \\-> N01HB |
             D01R  --> N01RA |--> D03R          (D02R gone)
                   \\-> N01RB |

F01H, F02H, F01R and F02R were ``CustomUnitOps/continuous_filter.py``
splits sitting INSIDE the links, with no states; D02H and D02R were
vessels that reslurried the cake in wash solvent. A Nutsche chamber does
all of it, with cake physics, and has states of its own.

Why two chambers a position. A Nutsche is a batch unit, so one cannot
take a continuous feed. Two on the same cycle, offset by one fill, means
exactly one is filling at any moment. ``switch_feed`` routes the
upstream vessel's outlet to whichever is filling and checks the
arithmetic: N chambers of equal cycle need a fill of cycle / N and start
times 0, cycle / N, ... Here N = 2, fill 300 s, cycle 600 s.

Both chambers of a pair feed the SAME downstream vessel. The first link
replaces its cake inlet (index 0); the second passes ``inlet=None``, so
``add_link`` appends a fresh inlet connection rather than fighting over
index 0 (two links on one index is refused).

Outlets, and this is the part that has to be right::

    Outlet['cake']          -> D01H / D03R   (today's W02H / W02R cake)
    Outlet['filtrate']      -> Filtrate 1 / Filtrate 2   (mother liquor)
    Outlet['wash_filtrate'] -> W02H / W02R filtrate      (the recycles)
    Outlet['vapour']        -> only if a step dries; see DRY_R

``separate_wash_filtrate=True`` keeps the mother liquor and the wash
filtrate apart. Pooling them would send H back to CR01H with Filtrate 1,
which is the whole feed recycle.

Sizing and cake constants come from ``CarouselSizing/carousel_sizing.py``
and were checked by simulation in ``Project work/N01H`` and
``Project work/N01R`` (phase 0). Two findings from those carry into this
file as real differences from the base flowsheet, not as bugs:

- The H cake lands on the base's assumption almost exactly: Nutsche LOD
  0.1502 against ``F01H.CAKE_MOISTURE`` 0.15.
- The R cake does NOT. Cake physics gives LOD 0.0667 undried against
  ``F01R.CAKE_MOISTURE`` 0.30, because the R cake is 2.5 mm deep on a
  0.22 m plate and deliquors in 3.5 s. So this flowsheet sends much less
  liquid into D03R than the base does. That is the model disagreeing with
  a specified number, and the number is the thing to check.
- Neither pair loses solids, against the 1 % ``SOLIDS_LOSS`` the base
  asserts on both sides.

``DRY_R`` is off by default. A drying step takes the R cake to LOD
0.0000, but it evaporates 0.027 g/s as a vapour stream the flowsheet has
no plant outlet for, and it leaves the cake at 353.15 K -- the 80 C
product limit, with no margin -- where D03R sees 333 K today.

Run it with::

    python Flowsheet_nutsche.py
"""

from __future__ import annotations

import argparse
import sys
import time as clock
from pathlib import Path

from PharmaPy import xp as np  # numpy outside a trace
from types import SimpleNamespace  # noqa: E402
from PharmaPy import xp  # for of_time, which a trace needs for the valve

from PharmaPy.ConcurrentVessel import StreamLink
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                        # Project work
sys.path.insert(0, str(HERE.parents[1]))         # Project work/Flowsheet
sys.path.insert(0, str(PROJECT.parent / "CustomUnitOps"))

from flowsheet_tiers import load  # noqa: E402
from NutscheFilter_Refactored import (NutscheFilter, Step,  # noqa: E402
                                      check_switching, switch_feed)
from continuous_filter import SlurryFlow, stream_from_flow  # noqa: E402

#: The base flowsheet, loaded at import because MixedCakeInlet has to
#: subclass its AlgebraicInlet -- a plain object in a DynamicInlet slot is
#: not picked up by the ConcurrentVessel's evaluation ordering, and
#: CoupledInlet.__deepcopy__ would flatten it in the results replay.
#: Importing it also applies its unit-module grid overrides, which every
#: vessel here depends on.
BASE = load("full", "Coupled", "Flowsheet")

# ------------------------------------------------------------- the schedule
FILL_TIME = 300.0        # s; with two chambers the cycle is 2 x this
FILTER_TIME = 30.0       # s  (sizing: H 18.4 s, R 29.2 s)
WASH_TIME = 40.0         # s  (sizing: H 27 s, R 0.85 s)
DISCHARGE_TIME = 30.0    # s
DRY_TIME = 120.0         # s, only when DRY_R
VALVE_TIME = 1.0         # s
FILTER_DP = 5.0e4        # Pa
WASH_DP = 5.0e4          # Pa
DELIQUOR_DP = 8.0e4      # Pa
CYCLE_TIME = 2 * FILL_TIME

#: Dry the R cake. Off: see the module docstring -- it adds a vapour
#: stream with no plant outlet and hands D03R an 80 C cake.
DRY_R = False

#: Chambers, from carousel_sizing. The H one is set by cake height, the R
#: one by the LIQUID it has to hold per charge (10.96 L against 0.385 L).
CHAMBER_DIAM = {"H": 0.0653, "R": 0.22}          # m
RESIST_MEDIUM = 1.0e10   # 1/m -- and it controls the flow on both sides
POROSITY = 0.4
LOD_CRITICAL = 0.02
LOD_EQUILIBRIUM = 0.0
# alpha, sat_inf and p_thresh are left None: estimated per charge from the
# charge's own CSD, which is the point of having cake physics here.

CHAMBERS = {"H": ("N01HA", "N01HB"), "R": ("N01RA", "N01RB")}


# --------------------------------------------------------------- the R side
#: Both sides now. The H side wires straight in: a Nutsche carries exactly
#: ONE solid phase and D01H also carries one. D03R carries THREE -- a D, an
#: E and a J -- so the mixed cake is split on the way out (MixedCakeInlet).
#:
#: It is split rather than D03R being given one mixed solid, because D03R
#: gives EVERY species its own CrystKinetics: its own Apelblat solubility,
#: its own nucleation, growth and dissolution. That is how J stays inert
#: while D and E dissolve -- GROWTH["J"] and DISSOLUTION["J"] are zero,
#: which is what commit 7cc2975 established. One phase carries one kinetics
#: object, so collapsing the three would dissolve J at D and E's rate and
#: the product would carry dissolved J instead of solid J.
#:
#: THE R SIDE DOES NOT SOLVE YET, and the reason is a second shape
#: mismatch, on the INLET. D01R is a crystallizer with three solid phases,
#: so the link hands the chamber a three-solid stream and PharmaPy stops
#: with "NutscheFilter is fed a solid phase but has none to receive it".
#: So the R swap needs a pair of couplings, not one:
#:
#:   D01R (3 solids) --merge--> N01R (1 mixed) --split--> D03R (3 solids)
#:
#: ``MixedCakeInlet`` below is the SPLIT, and it builds and reports correct
#: factors. The MERGE is the missing piece, and it is harder than the
#: split: summing three populations into one is easy (n_mix = sum n_i
#: rho_i / rho_mix, which keeps the total mass exact), but it has to
#: compose with ``switch_feed``, which installs its own ``SwitchedInlet``
#: coupling to route the feed to whichever chamber is filling. One
#: coupling has to do both jobs.
#:
#: It also carries an approximation worth stating. A Nutsche fixes its
#: solid density at build time, so a merge can keep the cake's mass exact
#: or its volume exact, not both, whenever the live D/E/J split drifts
#: from R_CRYSTAL_SHARES. Mass is the one to keep: the flowsheet's
#: balances are in mass.
NUTSCHE_SIDES = ("H", "R")

#: The R cake's crystal composition, by mass. A Nutsche fixes its solid
#: composition at build time (``cake.solid_frac`` is read once from the
#: phase), as the carousel does, so this is a constant where the real D/E/J
#: shares drift a little with the upstream crystallizers. Taken from D01R
#: out in the 16 h run 20261229-194623: D 0.1540, E 0.1713, J 0.0321 g/s.
R_CRYSTAL_SHARES = {"D": 0.4309, "E": 0.4793, "J": 0.0898}


class MixedCakeInlet(BASE.AlgebraicInlet):
    """Serves D03R's three solids from a Nutsche's one mixed population.

    A Nutsche discharges one solid phase whose crystals are a mixture; D03R
    wants a D, an E and a J, each with its own kinetics. The split is
    ``D03R.split_cake``'s, as a scalar per species::

        n_i(x) = n_mix(x) . w_i . rho_mix / rho_i

    Each species takes its share of the crystal VOLUME, and those shares sum
    to one, so the total crystal volume is unchanged and species i carries
    exactly w_i of the crystal mass. The liquid, temperature and volumetric
    flow pass through untouched.

    This is not a SlurryInlet. SlurryInlet reads a vessel's population
    states through SlurryShape, which takes one species per solid phase from
    ``pbm.target_ind[0]`` -- for a mixed solid that is only its first
    species, and asking for the other two raises. A Nutsche's cake is
    published by the unit itself through ``outlet_values()``, already
    per m3 of the cake stream, so this reads that instead and only
    redistributes it.
    """

    follows_state = True

    def __init__(self, source, sink_species, shares, densities):
        super().__init__(source)
        self.sink_species = tuple(sink_species)
        #: w_i rho_mix / rho_i, one per sink solid, in the sink's solid order
        mixed_density = sum(shares[s] for s in self.sink_species) / sum(
            shares[s] / densities[s] for s in self.sink_species)
        self.factors = [shares[s] * mixed_density / densities[s]
                        for s in self.sink_species]
        self.solids = None
        self.controllable = ()
        self.parent_instance = None

    def live_values(self):
        if self.source is None:
            raise RuntimeError("This cake inlet was copied without its "
                               "source; solve through the ConcurrentVessel.")
        values = self.source.outlet_values()
        distrib = np.maximum(np.asarray(values["distrib"], dtype=float), 0.0)
        self.solids = [distrib * factor for factor in self.factors]
        return {"vol_flow": np.maximum(values["vol_flow"], 0.0),
                "mole_conc": np.maximum(
                    np.asarray(values["mole_conc"], dtype=float), 0.0),
                "temp": np.as_float(values["temp"]),
                # One trajectory stands for all of a connection's solids;
                # SolidCakeInlet then serves each its own, as in the base.
                "distrib": np.mean(np.stack(self.solids), axis=0)}

    def evaluate_inputs(self, time):
        return self.live_values()


def steps(side: str) -> list[Step]:
    """One cycle. The deliquor takes whatever the other steps leave."""
    dry = side == "R" and DRY_R
    worked = (FILTER_TIME + WASH_TIME + DISCHARGE_TIME
              + (DRY_TIME if dry else 0.0))
    deliquor = FILL_TIME - worked
    if deliquor <= 0:
        raise ValueError(
            f"{side}: filter + wash + discharge is {worked:.0f} s, which does "
            f"not fit in the {FILL_TIME:.0f} s the other chamber's fill gives.")
    out = [Step("fill", FILL_TIME, FILTER_DP, fill=True),
           Step("filter", FILTER_TIME, FILTER_DP),
           Step("wash", WASH_TIME, WASH_DP, wash=True),
           Step("deliquor", deliquor, DELIQUOR_DP)]
    if dry:
        out.append(Step("dry", DRY_TIME, DELIQUOR_DP, drying=True,
                        gas_temp=353.15))
    out.append(Step("discharge", DISCHARGE_TIME, discharge=True))
    return out


def wash_stream(base, side: str):
    """The position's wash, at the flow a gated wash needs.

    The base washes continuously: W02H takes 0.5 g/s of H. A Nutsche pair
    washes only during its two wash windows, 2 x WASH_TIME out of every
    CYCLE_TIME, so to deliver the same solvent per kg of crystals each
    chamber draws the continuous rate x FILL_TIME / WASH_TIME.
    """
    names = list(base.species_names())
    stream = (base.D02H.h_stream(names) if side == "H"
              else base.D02R.b_stream(names))
    stream.mass_flow = float(stream.mass_flow) * FILL_TIME / WASH_TIME
    return stream


def chamber(base, side: str, start_time: float) -> NutscheFilter:
    """One Nutsche chamber, on the flowsheet's own grid for that side."""
    names = list(base.species_names())
    if side == "H":
        species, grid, solvent = ("F",), base.H_CRYSTAL_SIZE_GRID, "B"
        density = base.F01H.solid_density(base.DB_PATH)
    else:
        species = tuple(base.D03R.CRYSTAL_SPECIES)
        grid, solvent = base.R_CRYSTAL_SIZE_GRID, "H"
        # Weighted by the real D/E/J split, not equally: this density is
        # what MergedCakeInlet divides by to keep the cake's mass exact.
        density = base.F01R.mixed_density(
            {s: R_CRYSTAL_SHARES[s] for s in species},
            base.F01R.solid_densities(base.DB_PATH, species))

    unit = NutscheFilter(
        steps(side), chamber_diam=CHAMBER_DIAM[side], start_time=start_time,
        valve_time=VALVE_TIME,
        # switch_feed turns gate_feed off itself: the switch meters instead.
        gate_feed=True,
        separate_wash_filtrate=True,
        alpha=None, resist_medium=RESIST_MEDIUM, porosity=POROSITY,
        sat_inf=None, p_thresh=None, axial_cells=None,
        lod_critical=LOD_CRITICAL, lod_equilibrium=LOD_EQUILIBRIUM)

    liquid_frac = np.zeros(len(names))
    liquid_frac[names.index(solvent)] = 1.0
    liquid = LiquidPhase(str(base.DB_PATH), mass=1e-6, mass_frac=liquid_frac,
                         temp=base.CAKE_TEMPERATURE_DESIGN,
                         name_solv=solvent, verbose=False)
    solid_frac = np.zeros(len(names))
    if side == "R":
        for name, share in R_CRYSTAL_SHARES.items():
            solid_frac[names.index(name)] = share
    else:
        solid_frac[[names.index(s) for s in species]] = 1.0 / len(species)
    solid = SolidPhase(str(base.DB_PATH), mass=0.0, mass_frac=solid_frac,
                       temp=base.CAKE_TEMPERATURE_DESIGN, verbose=False)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components=list(species), solvent_name=solvent,
        x_grid=np.asarray(grid, dtype=float),
        distrib_init=np.zeros_like(np.asarray(grid, dtype=float)),
        density=density, kv=1.0)
    unit.Phases = [liquid, solid]
    unit.WashInlet = wash_stream(base, side)
    return unit


def build_flowsheet(base, drum=None):
    """The base flowsheet with the H filters replaced by a Nutsche pair.

    ``drum`` is the hook for phase 1 of ``NUTSCHE_STARTUP_PLAN.md``: a
    callable ``drum(base, names)`` returning a holdup vessel to sit between
    D01H and CR02R. Default None leaves the flowsheet exactly as it was --
    the member list, the links and every measured result are unchanged --
    because a member has to be in the dict before ``ConcurrentVessel`` is
    constructed, so the insertion cannot be done by re-wiring afterwards.
    """
    names = base.species_names()

    cr01 = base.CR01H.build_reactor(base.DB_PATH)
    cr02 = base.with_true_slurry_feed(base.CR02H.build_reactor(
        base.DB_PATH, feed=base.liquid_template(names, "H")))
    d01h = base.with_true_slurry_feed(
        base.D01H.build_dissolver(base.cake_template_f01h(names)))
    cr02r = base.with_true_slurry_feed(base.CR02R.build_reactor(
        feed=base.cake_template_f01h(names),
        makeup=base.CR02R.makeup_stream(names)))
    d01r = base.with_true_slurry_feed(
        base.D01R.build_crystallizer(base.product_template(names)))
    d03r = base.with_true_slurry_feed(
        base.D03R.build_dissolver(base.cake_template_r(names, base.D03R)))

    members = {"CR01H": cr01, "CR02H": cr02}
    for name, start in zip(CHAMBERS["H"], (0.0, FILL_TIME)):
        members[name] = chamber(base, "H", start)
    members["D01H"] = d01h
    # In PROCESS order, not appended at the end. A member listed after its
    # consumer is evaluated after it, and CR02R then reads the drum's
    # outlet_values() before the drum's controller has published vol_flow --
    # which fails as a bare KeyError deep in live_outlet.
    v01h = None if drum is None else drum(base, names)
    if v01h is not None:
        members["V01H"] = v01h
    members.update({"CR02R": cr02r, "D01R": d01r})
    for name, start in zip(CHAMBERS["R"], (0.0, FILL_TIME)):
        members[name] = chamber(base, "R", start)
    members["D03R"] = d03r

    cv = base.ConcurrentVessel(
        members,
        integrator=base.AssimuloBackend(options=dict(base.SOLVER_OPTIONS)),
    )

    cv.add_link(StreamLink("CR01H", "CR02H", inlet=0))
    # The switch routes CR02H's outlet to whichever chamber is filling, and
    # checks that the fills tile the cycle exactly. It also clears
    # gate_feed, because the metering is now its job.
    switch_feed(cv, "CR02H", list(CHAMBERS["H"]))
    # Both cakes go to D01H. The first takes its cake inlet; the second
    # passes inlet=None so add_link APPENDS a connection -- two links on
    # one index is refused outright.
    cv.add_link(StreamLink(CHAMBERS["H"][0], "D01H", inlet=0,
                           name="N01HA cake"))
    cv.add_link(StreamLink(CHAMBERS["H"][1], "D01H", inlet=None,
                           name="N01HB cake"))
    if v01h is None:
        base.attach(cv,
                    StreamLink("D01H", "CR02R", inlet=0, name="D01H->CR02R"),
                    base.SlurryInlet(d01h, ("F",)),
                    base.cake_template_f01h(names))
    else:
        # D01H -> V01H -> CR02R. A slurry drum carries the same single F
        # solid at both ends, so the same cake template shapes both sinks.
        # A drum may instead declare its own shape, which is what lets a
        # LIQUID-ONLY drum be swapped in without editing this: it sets
        # feed_solids/outlet_solids to () and gets liquid templates.
        feed_solids = getattr(v01h, "feed_solids", ("F",))
        send_solids = getattr(v01h, "outlet_solids", ("F",))
        shape = (lambda solids: base.cake_template_f01h(names) if solids
                 else base.liquid_template(names, "H"))
        base.attach(cv,
                    # inlet=None APPENDS: the drum is built with no feed
                    # connection, so there is no index 0 to replace.
                    StreamLink("D01H", "V01H", inlet=None,
                               name="D01H->V01H"),
                    base.SlurryInlet(d01h, feed_solids),
                    shape(feed_solids))
        base.attach(cv,
                    StreamLink("V01H", "CR02R", inlet=0, name="V01H->CR02R"),
                    base.SlurryInlet(v01h, send_solids),
                    shape(send_solids))
    base.attach(cv, StreamLink("CR02R", "D01R", inlet=0, name="CR02R->D01R"),
                base.SlurryInlet(cr02r, base.D01R.SOLID_SPECIES),
                base.product_template(names))
    # The R pair. switch_feed cannot be used: it installs its own
    # SwitchedInlet, and this link needs the three-solid read as well as
    # the valve, so MergedCakeInlet does both. The guarantee switch_feed
    # enforces is kept by calling its checker directly.
    species = tuple(base.D03R.CRYSTAL_SPECIES)
    densities = base.F01R.solid_densities(base.DB_PATH, species)
    r_chambers = [members[name] for name in CHAMBERS["R"]]
    check_switching([unit.schedule for unit in r_chambers],
                    list(CHAMBERS["R"]))
    for name, unit in zip(CHAMBERS["R"], r_chambers):
        base.attach(
            cv, StreamLink("D01R", name, inlet=None, name=f"D01R->{name}",
                           # Bookkeeping only, as switch_feed does it:
                           # _check_links refuses links summing to more than
                           # all of a source's outlet, while the real
                           # metering is the feed valve in the coupling.
                           fraction=1.0 / len(CHAMBERS["R"])),
            MergedCakeInlet(d01r, species, unit.schedule,
                            float(unit.Phases[1].getDensity()), densities),
            r_feed_template(base, names))
    # ... and out again, split back into D03R's three solids.
    for name, inlet in zip(CHAMBERS["R"], (0, None)):
        base.attach(
            cv, StreamLink(name, "D03R", inlet=inlet, name=f"{name} cake"),
            MixedCakeInlet(members[name], species, R_CRYSTAL_SHARES,
                           densities),
            base.cake_template_r(names, base.D03R))
    return cv


def r_feed_template(base, names) -> object:
    """Inlet template for an R chamber: a liquid and ONE mixed solid.

    attach builds the sink's connection from this rather than from a copy
    of the source's outlet, which is the whole point -- D01R's outlet
    carries three solids and the chamber has one phase to put them in.
    """
    species = tuple(base.D03R.CRYSTAL_SPECIES)
    liquid = np.zeros(len(names))
    liquid[names.index("H")] = 1.0e-4
    solid_frac = np.zeros(len(names))
    for name, share in R_CRYSTAL_SHARES.items():
        solid_frac[names.index(name)] = share
    density = base.F01R.mixed_density(
        {s: R_CRYSTAL_SHARES[s] for s in species},
        base.F01R.solid_densities(base.DB_PATH, species))
    flow = SlurryFlow(
        path_thermo=str(base.DB_PATH), name_species=list(names),
        temp=base.D01R.CRYSTALLIZER_TEMPERATURE, liquid_mass_j=liquid,
        name_solv="H",
        x_grid=np.asarray(base.R_CRYSTAL_SIZE_GRID, dtype=float),
        crystal_flow=base.F01R.crystal_number_flow(1.0e-4, density),
        solid_mass_frac=solid_frac, solid_density=density,
        kv=base.D03R.CRYSTAL_KV, target_components=list(species),
        solvent_name="H")
    return stream_from_flow(flow, include_solid=True)


def r_split_factors(base):
    """The split a Nutsche's R cake would need, for the record.

    Each species takes its share of the crystal volume, w_i rho_mix /
    rho_i; the three sum to one, so the cake's volume is unchanged and
    species i carries exactly w_i of its mass. Checked against
    D03R.split_cake's formula.
    """
    species = tuple(base.D03R.CRYSTAL_SPECIES)
    densities = base.F01R.solid_densities(base.DB_PATH, species)
    inlet = MixedCakeInlet.__new__(MixedCakeInlet)
    MixedCakeInlet.__init__(inlet, None, species, R_CRYSTAL_SHARES, densities)
    return dict(zip(species, inlet.factors))


def run_flowsheet(runtime: float | None = None, points: int | None = None):
    base = load("full", "Coupled", "Flowsheet")
    cv = build_flowsheet(base)
    runtime = base.RUNTIME if runtime is None else runtime
    points = base.REPORT_POINTS if points is None else points
    cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
    return cv


def main() -> None:
    parser = argparse.ArgumentParser(description="full flowsheet, Nutsche H")
    parser.add_argument("--runtime", type=float, default=None)
    parser.add_argument("--points", type=int, default=None)
    args = parser.parse_args()
    start = clock.time()
    cv = run_flowsheet(args.runtime, args.points)
    print(f"solved in {(clock.time() - start) / 60:.2f} min, "
          f"{cv.solver_state_collection.dim} states")


if __name__ == "__main__":
    main()


class MergedCakeInlet(BASE.SlurryInlet):
    """Feeds a Nutsche chamber from a crystallizer with several solids.

    The other half of the R swap. D01R carries a D, an E and a J; a
    Nutsche carries exactly one solid phase, so the three populations have
    to arrive as one. This does both jobs the link needs:

    MERGE. ``SlurryInlet`` already does the hard part -- it reads every
    population through ``SlurryShape`` and ``_state_value_at`` (the
    vessel's own ``outlet_values()`` publishes solid 0 only, which is why
    a plain ``SwitchedInlet`` on D01R would silently drop E and J) and
    normalises each per m3 of stream. This adds the one step after::

        n_mix = sum_i n_i . rho_i / rho_mix

    which keeps the TOTAL CRYSTAL MASS exact: rho_mix (n_mix @ vol) =
    sum_i rho_i (n_i @ vol). The approximation is on the other side. A
    Nutsche fixes its solid density at build, so when the live D/E/J split
    drifts from ``R_CRYSTAL_SHARES`` the cake's volume is off by the same
    ratio the mass is kept by. Mass is the one to keep: the flowsheet's
    balances are in mass, and the cake's volume only sets its depth, which
    the duty times are insensitive to here (carousel_sizing puts the R
    deliquor at 3.5 s against a 90 s window).

    SWITCH. ``switch_feed`` cannot be used on this link, because it
    installs its own ``SwitchedInlet``. So the feed valve is applied here,
    exactly as that class does it -- through ``xp.of_time``, because the
    valve is a function of time alone and this runs inside a traced
    right-hand side. ``build_flowsheet`` still calls ``check_switching``
    on the pair, so the guarantee switch_feed enforces (the valves add up
    to one at all times, or slurry is lost or invented) is not given up.
    """

    def __init__(self, source, sink_species, schedule, sink_density,
                 densities):
        # Every source species is a sink species: nothing may dissolve on
        # the way in. SlurryInlet's `dissolve` list is empty as a result.
        super().__init__(source, sink_species)
        self.schedule = schedule
        #: rho_i / rho_mix, in the source's solid order
        self.weights = [densities[s] / sink_density for s in self.sink_species]

    def live_values(self):
        values = super().live_values()
        # super() leaves self.solids as one normalised population per
        # species, in sink_species order; collapse them into the single
        # population the chamber carries.
        merged = sum(n * w for n, w in zip(self.solids, self.weights))
        self.solids = [merged]
        values["distrib"] = merged
        return values

    def evaluate_inputs(self, time):
        if self.frozen is not None:
            self.last_served = self.frozen
        else:
            values = dict(self.live_values())
            values["vol_flow"] = (
                values["vol_flow"]
                * xp.of_time(self.schedule.feed_opening, time))
            self.last_served = self.physical(values)
        return {name: value.copy() if isinstance(value, np.ndarray) else value
                for name, value in self.last_served.items()}


# ---------------------------------------------------------------- reporting
#
# The base's stream_table cannot be reused: it calls filter_streams on
# F01H, F02H, F01R and F02R, and all four are gone. The rows they produced
# are now INSIDE the chambers, which raises a reporting question the base
# never had.
#
# A ContinuousFilter is a steady split, so its rows are rates and that is
# that. A Nutsche is a batch: it discharges a cake every CYCLE_TIME and
# sends filtrate only during its filter and wash steps. So every row below
# is a rate averaged over a whole cycle, which is the only quantity
# comparable with the base's.
#
# Two different averages are used, because they have different exactness:
#
# CAKES come from cycle_log, which records each discharge as it happens.
# Dividing the LAST COMPLETE CYCLE by CYCLE_TIME gives a cycle-exact rate
# at the state the plant has reached -- no startup in it.
#
# FILTRATES come from the cumulative receiver totals in inventory(), which
# the solver integrates exactly whatever the report grid is. Dividing by
# the elapsed time averages over the WHOLE RUN, startup included. That is
# deliberate: the per-receiver instantaneous outputs (filtrate_mass_flow
# and friends) are sampled on the 120 s report grid, and the filter and
# wash steps are 30 s and 40 s, so averaging those would miss most of the
# flow. An exact cumulative with a known startup bias beats an
# instantaneous average on too coarse a grid.
#
# So: cake rows are steady-state, filtrate rows carry the startup of the
# run. On the H side that is about two cycles in ninety-six; on the R side
# D01R fills over hours, so its filtrate rows read low until the run is
# long enough. Check a filtrate row against the balance, never on its own.

def pair_streams(cv, side, species, elapsed):
    """The cake and the two filtrates of one chamber pair [kg/s].

    Both chambers of a pair do the same job half a cycle apart, so the
    pair's rate is the sum of the two -- each contributes one cake per
    CYCLE_TIME.
    """
    names = list(BASE.species_names())
    cake_solid = {s: 0.0 for s in species}
    cake_liquid = np.zeros(len(names))
    receivers = {}
    temp = float("nan")

    for name in CHAMBERS[side]:
        unit = cv.members[name]
        if unit.cycle_log:
            last = unit.cycle_log[-1]
            temp = float(last["discharged_temp"])
            # One mixed population in, D03R's three species out: the cake's
            # solid mass splits by the same shares MixedCakeInlet uses.
            total = float(last["discharged_solids"])
            for s in species:
                share = (R_CRYSTAL_SHARES[s] if side == "R"
                         else 1.0 / len(species))
                cake_solid[s] += total * share / CYCLE_TIME
            cake_liquid += (np.asarray(last["discharged_liquid"], dtype=float)
                            / CYCLE_TIME)
        for receiver, amounts in unit.inventory()["receiver_liquid"].items():
            if receiver == "cake":
                continue
            row = receivers.setdefault(receiver, np.zeros(len(names)))
            row += np.asarray(amounts, dtype=float) / elapsed

    out = {"cake": BASE.stream(temp, cake_liquid, cake_solid.items())}
    for receiver, row in receivers.items():
        # A filtrate carries no crystals: the solids_loss a ContinuousFilter
        # had is zero here, which is one of the differences the comparison
        # against the base is meant to show.
        out[receiver] = BASE.stream(temp, row, ())
    return out


#: Report step for this variant [s]. The base reports every 120 s, which
#: is useless here: a vessel fed by a Nutsche does not run at a steady
#: rate, it spikes at each discharge. D01H's outlet was MEASURED swinging
#: 130 % of its own cycle mean -- 0.502 g/s between discharges, 1.44 g/s
#: at one -- and a 120 s grid puts only five points in a 600 s cycle, so
#: it either lands on a spike or misses it. 30 s gives twenty, and matches
#: maxh = 15 s at two integrator steps per reported point.
REPORT_STEP = 30.0
RUNTIME = BASE.RUNTIME
#: ui.runner._default_points reads this off the module, so the variant
#: reports on its own grid rather than inheriting the base's 481 points.
REPORT_POINTS = int(round(RUNTIME / REPORT_STEP)) + 1


def cycle_mean(base, unit, species, cycle=None):
    """A vessel's outlet averaged over the last whole cycle [kg/s].

    Downstream of a Nutsche this is the only honest way to state a rate.
    Reading the outlet at one instant is what made the first 10 h
    checkpoint report D01H 77 % above the base: every checkpoint fell on a
    multiple of 7200 s, which is exactly twelve cycles, so every one of
    them sampled just after a discharge -- MEASURED at +100.5 % of the
    cycle mean. The cakes were already averaged this way; the vessels were
    not, and mixing the two bases is what the balances caught.
    """
    cycle = CYCLE_TIME if cycle is None else cycle
    time = np.asarray(unit.result.time, dtype=float)
    window = time >= time.max() - cycle
    if window.sum() < 2:
        return base.from_outlet(base.outlet_at(unit), species)
    index = np.flatnonzero(window)
    entries = [base.from_outlet(base.outlet_at(unit, int(i)), species)
               for i in index]
    # Trapezoid over the window, so an uneven grid cannot bias it.
    span = time[index]
    weight = np.gradient(span)
    weight = weight / weight.sum()
    liquid = sum(w * np.ravel(e.liquid) for w, e in zip(weight, entries))
    solids = {s: float(sum(w * e.solids[s] for w, e in zip(weight, entries)))
              for s in species}
    temp = float(sum(w * e.temp for w, e in zip(weight, entries)))
    return base.stream(temp, liquid, solids.items())


def stream_table(cv, elapsed=None) -> dict:
    """Every stream at the final time, in process order.

    Mirrors the base's row names wherever a stream survives the swap, so
    the two tables can be put side by side. The rows that go are F01H
    cake, W02H cake, F01R cake and W02R cake -- a Nutsche washes the cake
    it just made, so there is no intermediate cake to report -- and what
    was "Filtrate 1" plus "W02H filtrate" is now the two receivers of the
    H pair.
    """
    elapsed = float(BASE.RUNTIME if elapsed is None else elapsed)
    names = BASE.species_names()
    entries = {name: cycle_mean(BASE, unit, BASE.UNIT_CRYSTALS.get(
        name, tuple(BASE.D03R.CRYSTAL_SPECIES)))
        for name, unit in cv.members.items()
        if not isinstance(unit, NutscheFilter)}
    h = pair_streams(cv, "H", ("F",), elapsed)
    r = pair_streams(cv, "R", tuple(BASE.D03R.CRYSTAL_SPECIES), elapsed)

    table = {
        "Feed A": BASE.fresh_feed(BASE.CR01H.make_feed(
            BASE.DB_PATH, BASE.CR01H.FEED_A, BASE.CR01H.FLOW_A, names,
            BASE.CR_SOLVENT)),
        "Feed C": BASE.fresh_feed(BASE.CR01H.make_feed(
            BASE.DB_PATH, BASE.CR01H.FEED_B, BASE.CR01H.FLOW_B, names,
            BASE.CR_SOLVENT)),
        "CR01H out": entries["CR01H"],
        "A push": BASE.fresh_feed(BASE.CR01H.make_feed(
            BASE.DB_PATH, BASE.CR02H.FEED_A_PUSH, BASE.CR02H.FLOW_A_PUSH,
            names, BASE.CR_SOLVENT)),
        "CR02H out": entries["CR02H"],
        "N01H wash H": BASE.fresh_feed(BASE.D02H.h_stream(names)),
        "N01H cake": h["cake"],
        "Filtrate 1": h["filtrate"],
        "N01H wash filtrate": h["wash_filtrate"],
        "Feed H": BASE.fresh_feed(BASE.D01H.h_stream(names)),
        "D01H out": entries["D01H"],
        "CR02R makeup": BASE.fresh_feed(BASE.CR02R.makeup_stream(names)),
        "CR02R out": entries["CR02R"],
        "Feed B": BASE.fresh_feed(BASE.D01R.antisolvent_stream(names)),
        "D01R out": entries["D01R"],
        "N01R wash B": BASE.fresh_feed(BASE.D02R.b_stream(names)),
        "N01R cake": r["cake"],
        "Filtrate 2": r["filtrate"],
        "N01R wash filtrate": r["wash_filtrate"],
        "Feed L": BASE.fresh_feed(BASE.D03R.l_stream(names)),
        "D03R product": entries["D03R"],
    }
    return table


PLANT_IN = ("Feed A", "Feed C", "A push", "N01H wash H", "Feed H",
            "CR02R makeup", "Feed B", "N01R wash B", "Feed L")
PLANT_OUT = ("Filtrate 1", "N01H wash filtrate", "Filtrate 2",
             "N01R wash filtrate", "D03R product")
#: One entry per unit, as the base has, with the two filter/wash pairs
#: collapsed into one block each -- a Nutsche does both jobs, so there is
#: no cake between them to balance on.
UNIT_BALANCES = {
    "CR01H": (("Feed A", "Feed C"), ("CR01H out",)),
    "CR02H": (("CR01H out", "A push"), ("CR02H out",)),
    "N01H": (("CR02H out", "N01H wash H"),
             ("N01H cake", "Filtrate 1", "N01H wash filtrate")),
    "D01H": (("N01H cake", "Feed H"), ("D01H out",)),
    "CR02R": (("D01H out", "CR02R makeup"), ("CR02R out",)),
    "D01R": (("CR02R out", "Feed B"), ("D01R out",)),
    "N01R": (("D01R out", "N01R wash B"),
             ("N01R cake", "Filtrate 2", "N01R wash filtrate")),
    "D03R": (("N01R cake", "Feed L"), ("D03R product",)),
}


def pulse_stats(cv, cycle=None):
    """How hard each vessel downstream of a chamber pulses [kg/s].

    The cycle mean in ``stream_table`` is the right quantity to compare
    with the base -- at steady state it must equal the base's steady rate,
    or mass is not conserved -- but on its own it HIDES the thing that
    makes this flowsheet different from the base, so it is reported
    alongside the peak rather than instead of it.

    The pulse is real, not an artefact of reporting. MEASURED on D01H:
    the vessel holds its volume to 1.85 % over a cycle while its outlet
    flow swings 185 %, so it is passing the discharge straight through.
    Charging it ten times as much barely helps -- 186 % to 165 %, with the
    volume held to 0.61 % -- because a constant-volume vessel damps
    composition, not flow. Damping the flow would need surge volume with
    the level free to move, which is a different vessel, not a bigger
    charge.

    So: `mean` is what to compare, `peak` and `swing_pct` are what to
    design for, and a downstream vessel sized on the mean alone would be
    undersized by `peak / mean`.
    """
    cycle = CYCLE_TIME if cycle is None else cycle
    out = {}
    for name, unit in cv.members.items():
        if isinstance(unit, NutscheFilter):
            continue
        species = BASE.UNIT_CRYSTALS.get(
            name, tuple(BASE.D03R.CRYSTAL_SPECIES))
        time = np.asarray(unit.result.time, dtype=float)
        window = np.flatnonzero(time >= time.max() - cycle)
        if window.size < 2:
            continue
        totals = np.array([
            BASE.total(BASE.from_outlet(BASE.outlet_at(unit, int(i)), species))
            for i in window])
        mean = float(totals.mean())
        out[name] = {
            "mean": mean, "peak": float(totals.max()),
            "trough": float(totals.min()),
            "swing_pct": (float(totals.max() / totals.min() - 1.0) * 100.0
                          if totals.min() > 0 else None),
            "peak_over_mean": float(totals.max() / mean) if mean else None,
            "points_in_cycle": int(window.size)}
    return out
